"""Streaming Cloud TTS Router for GCP Cloud Run L4 (Parallel CUDA Stream / Remote Maya2 Sidecar).

Supports three true full-duplex modes without blocking Gemma 4 E4B on a shared GPU mutex:
  1. **Dedicated Parallel CUDA Stream** (default on 1x NVIDIA L4): runs Maya2-Native CUDA on its
     own `torch.cuda.Stream()` so Gemma 4 overlap probes / prefill and Maya2 Mimi decoding execute
     concurrently on L4 SMs with zero host-mutex serialization.
  2. **Remote Maya2 Sidecar (`TTS_REMOTE_URL`)**: streams 24 kHz float32 PCM chunks over HTTP from
     a dedicated Maya2 microservice (`cloud/tts_sidecar.py`), eliminating all TTS VRAM & SM usage
     on the Gemma 4 container for independent autoscaling.
  3. **Zero-TTS / Mock** (`tts=false` or `backend=none|mock`): 0 ms TTS overhead for edge/CI.

Applies `BroadcastMasteringChain` + `clean_maya2_tail_chunk` for click-free, noise-free endings.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import numpy as np

from indic_maya2_tts import DEFAULT_MAYA2_VOICES, clean_maya2_tail_chunk, resolve_maya2_voice
from voice_dsp_engine import PLAY_SR, BroadcastMasteringChain, detect_script_lang


class CloudTTSRouter:
    """Lock-free parallel streaming 24 kHz Maya2 TTS router for Linux CUDA & multi-container cloud."""

    def __init__(
        self,
        backend: str = "maya2",
        *,
        gender: str = "Female",
        voice_override: Optional[str] = None,
        gpu_lock: Optional[threading.RLock] = None,
        share_gpu_lock: Optional[bool] = None,
        remote_url: Optional[str] = None,
    ) -> None:
        self.remote_url = str(remote_url if remote_url is not None else os.environ.get("TTS_REMOTE_URL", "")).strip().rstrip("/")
        req_backend = str(backend or "maya2").strip().lower()
        self.backend = "remote_maya2" if (self.remote_url and req_backend not in ("none", "mock")) else req_backend
        self.gender = "Male" if str(gender).lower().startswith("m") else "Female"
        self.voice_override = voice_override

        # True hardware parallelism by default: NEVER share Gemma 4's GPU mutex unless explicitly requested
        if share_gpu_lock is None:
            share_gpu_lock = os.environ.get("TTS_SHARE_GPU_LOCK", "0").strip().lower() in ("1", "true", "yes")
        self._share_gpu_lock = bool(share_gpu_lock)
        self._tts_lock = threading.RLock()
        self._gpu_lock = gpu_lock if (self._share_gpu_lock and gpu_lock is not None) else self._tts_lock
        self._cuda_stream: Any = None
        self._model: Any = None
        self._kokoro_pipes: Dict[str, Any] = {}
        self.load_time_s = 0.0

        self._backchannel_clips: List[Tuple[str, bytes]] = []
        self._bc_idx: int = 0
        self._bc_lock = threading.Lock()
        self._live_pending = threading.Event()
        self._live_inflight: int = 0
        self._live_lock = threading.Lock()
        self._closed: bool = False

        if self.backend == "none":
            print("[CloudTTS] Zero-TTS mode enabled (text + app-control only).", flush=True)
            return
        if self.backend == "mock":
            print("[CloudTTS] Mock 24 kHz sine TTS ready.", flush=True)
            return
        if self.backend == "remote_maya2":
            print(f"[CloudTTS] Parallel remote Maya2 sidecar enabled -> {self.remote_url}", flush=True)
            return
        self._load_backend()

    @property
    def is_parallel(self) -> bool:
        return (self.backend == "remote_maya2") or (not self._share_gpu_lock)

    def _load_backend(self) -> None:
        t0 = time.monotonic()
        if self.backend == "kokoro":
            try:
                from kokoro import KPipeline  # type: ignore

                en_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
                try:
                    en_pipe.load_voice("af_heart")
                except Exception:
                    pass
                self._kokoro_pipes["en"] = (en_pipe, "af_heart")
                try:
                    hi_pipe = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M", model=en_pipe.model)
                    self._kokoro_pipes["hi"] = (hi_pipe, "hf_alpha")
                except Exception:
                    pass
                self.load_time_s = time.monotonic() - t0
                print(f"[CloudTTS] Kokoro-82M ready in {self.load_time_s:.2f}s (lock-free CPU)", flush=True)
            except Exception as exc:
                print(f"[CloudTTS] Kokoro-82M unavailable ({exc}); falling back to zero-TTS mode.", flush=True)
                self.backend = "none"
            return

        # Default: Maya2-Native PyTorch CUDA (`maya-research/maya2-native`) on a dedicated CUDA stream!
        try:
            import torch
            from maya2 import Maya2TTS  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                self._cuda_stream = torch.cuda.Stream()
                with torch.cuda.stream(self._cuda_stream):
                    self._model = Maya2TTS.from_pretrained(
                        "maya-research/maya2-native", device=device, dtype=torch.bfloat16
                    )
            else:
                self._model = Maya2TTS.from_pretrained("maya-research/maya2-native", device=device, dtype=torch.float32)
            self.load_time_s = time.monotonic() - t0
            mode_tag = "shared-lock" if self._share_gpu_lock else "parallel-cuda-stream"
            print(
                f"[CloudTTS] Maya2-Native CUDA ready in {self.load_time_s:.2f}s on {device} ({mode_tag})",
                flush=True,
            )
            threading.Thread(target=self._prewarm_backchannels, daemon=True).start()
        except Exception as exc:
            print(f"[CloudTTS] Maya2 CUDA package unavailable ({exc}); falling back to Kokoro-82M.", flush=True)
            self.backend = "kokoro"
            try:
                self._load_backend()
            except Exception as exc2:
                print(f"[CloudTTS] Kokoro also unavailable ({exc2}); running in zero-TTS mode.", flush=True)
                self.backend = "none"

    def _prewarm_backchannels(self) -> None:
        """Pre-synthesize tiny backchannels lazily, yielding immediately to live turns."""
        time.sleep(0.20)
        for phrase in ("Mm-hmm.", "Right.", "Got it."):
            if self._closed:
                return
            while self._live_pending.is_set() and not self._closed:
                time.sleep(0.05)
            try:
                parts: List[np.ndarray] = []
                for wav, _ in self._synthesize_local(
                    phrase,
                    cancel_check=lambda: self._live_pending.is_set() or self._closed,
                ):
                    if self._live_pending.is_set() or self._closed:
                        parts.clear()
                        break
                    parts.append(np.asarray(wav, dtype=np.float32).reshape(-1))
                if parts:
                    clip = np.concatenate(parts)[: int(0.55 * PLAY_SR)] * 0.42
                    with self._bc_lock:
                        self._backchannel_clips.append((phrase, clip.astype(np.float32).tobytes()))
            except Exception:
                continue

    def get_backchannel_clip(self) -> Optional[Tuple[str, bytes]]:
        with self._bc_lock:
            if not self._backchannel_clips:
                return None
            item = self._backchannel_clips[self._bc_idx % len(self._backchannel_clips)]
            self._bc_idx += 1
            return item

    def _synthesize_remote(
        self,
        text: str,
        *,
        lang: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Generator[Tuple[np.ndarray, Dict[str, Any]], None, None]:
        """Stream raw 24 kHz float32 PCM chunks from a remote Maya2 sidecar (`cloud/tts_sidecar.py`)."""
        import httpx

        url = f"{self.remote_url}/v1/tts/stream"
        payload = {
            "text": text,
            "gender": self.gender,
            "voice": self.voice_override,
            "lang_code": lang,
        }
        buf = bytearray()
        # 160 ms @ 24 kHz float32 = 3840 samples = 15360 bytes per yielded chunk
        min_bytes = 3840 * 4
        with httpx.Client(timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                idx = 0
                for raw in resp.iter_bytes(chunk_size=min_bytes):
                    if cancel_check is not None and cancel_check():
                        break
                    if not raw:
                        continue
                    buf.extend(raw)
                    usable = (len(buf) // 4) * 4
                    if usable >= min_bytes:
                        arr = np.frombuffer(bytes(buf[:usable]), dtype=np.float32).copy()
                        del buf[:usable]
                        yield arr, {
                            "engine": "maya2_remote",
                            "lang": lang,
                            "subclause_idx": idx,
                            "parallel_remote": True,
                        }
                        idx += 1
                if not (cancel_check is not None and cancel_check()):
                    usable = (len(buf) // 4) * 4
                    if usable >= 256:
                        arr = np.frombuffer(bytes(buf[:usable]), dtype=np.float32).copy()
                        yield arr, {
                            "engine": "maya2_remote",
                            "lang": lang,
                            "subclause_idx": idx,
                            "parallel_remote": True,
                        }

    def _synthesize_local(
        self,
        s: str,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Generator[Tuple[np.ndarray, Dict[str, Any]], None, None]:
        lang = detect_script_lang(s)
        mastering = BroadcastMasteringChain(sr=PLAY_SR)
        mastering.reset()

        if self.backend == "kokoro":
            pipe, voice = self._kokoro_pipes.get(lang, self._kokoro_pipes.get("en", (None, None)))
            if pipe is None:
                return
            # CPU-only Kokoro never touches Gemma 4's GPU lock!
            with self._tts_lock:
                for _, _, audio in pipe(s, voice=voice, speed=1.04):
                    if cancel_check is not None and cancel_check():
                        break
                    if audio is None or len(audio) == 0:
                        continue
                    w = np.asarray(audio, dtype=np.float32).reshape(-1)
                    w = mastering.process(w, streaming_chunk=True)
                    yield w, {"engine": "kokoro", "voice": voice, "lang": lang}
            return

        # Maya2-Native PyTorch CUDA streaming on dedicated parallel CUDA stream!
        import torch

        voice = resolve_maya2_voice(lang, self.gender, self.voice_override)
        trailing_sil_ms = 0.0
        gen = self._model.generate_stream(s, voice=voice, lang_code=lang, temperature=0.75)
        idx = 0
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    break
                # Acquire lock ONLY per chunk (and NEVER shared with Gemma 4 unless TTS_SHARE_GPU_LOCK=1)
                with self._gpu_lock, torch.no_grad():
                    if self._cuda_stream is not None:
                        with torch.cuda.stream(self._cuda_stream):
                            try:
                                chunk = next(gen)
                            except StopIteration:
                                break
                        # Synchronize only the TTS stream (never blocks Gemma 4's stream!)
                        self._cuda_stream.synchronize()
                    else:
                        try:
                            chunk = next(gen)
                        except StopIteration:
                            break
                if cancel_check is not None and cancel_check():
                    break
                w = np.asarray(chunk.audio if hasattr(chunk, "audio") else chunk, dtype=np.float32).reshape(-1)
                is_final = bool(getattr(chunk, "is_final_chunk", False))
                w, trailing_sil_ms = clean_maya2_tail_chunk(
                    w, prev_trailing_silence_ms=trailing_sil_ms, is_final=is_final, sr=PLAY_SR
                )
                if w.size < 64:
                    continue
                w = mastering.process(w, streaming_chunk=True, freeze_gain=is_final)
                yield w, {
                    "engine": "maya2_cuda",
                    "voice": voice,
                    "lang": lang,
                    "subclause_idx": idx,
                    "parallel_cuda_stream": self._cuda_stream is not None and not self._share_gpu_lock,
                }
                idx += 1
        finally:
            try:
                gen.close()
            except Exception:
                pass

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Generator[Tuple[np.ndarray, Dict[str, Any]], None, None]:
        s = re.sub(r"[\uAC00-\uD7AF\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF]+", "", str(text or "")).strip()
        if not s or self.backend == "none":
            return

        lang = detect_script_lang(s)
        if self.backend == "mock":
            n = min(PLAY_SR, max(2400, len(s) * 240))
            t = np.arange(n, dtype=np.float32) / float(PLAY_SR)
            wav = (0.12 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
            yield wav, {"engine": "mock", "lang": lang}
            return

        with self._live_lock:
            self._live_inflight += 1
            self._live_pending.set()
        try:
            if self.backend == "remote_maya2":
                yield from self._synthesize_remote(s, lang=lang, cancel_check=cancel_check)
            else:
                yield from self._synthesize_local(s, cancel_check=cancel_check)
        finally:
            with self._live_lock:
                self._live_inflight = max(0, self._live_inflight - 1)
                if self._live_inflight == 0:
                    self._live_pending.clear()
