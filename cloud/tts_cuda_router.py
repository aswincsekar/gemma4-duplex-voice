"""Streaming Cloud TTS Router for GCP Cloud Run L4 (Maya2-Native CUDA / Kokoro / Zero-TTS Edge).

Supports per-session TTS toggling so the exact same Cloud Run L4 container can serve:
  - Full-duplex multilingual voice calls (`tts=true` -> Maya2-Native 24 kHz or Kokoro-82M)
  - Zero-TTS screen/app-control edge clients (`tts=false` -> 0 ms TTS overhead!)
Applies our utterance-locked `BroadcastMasteringChain` + `clean_maya2_tail_chunk` for click-free,
noise-free sentence endings across all streaming chunks.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable, Dict, Generator, Optional, Tuple

import numpy as np

from indic_maya2_tts import DEFAULT_MAYA2_VOICES, clean_maya2_tail_chunk, resolve_maya2_voice
from voice_dsp_engine import PLAY_SR, BroadcastMasteringChain, detect_script_lang


class CloudTTSRouter:
    """Thread-safe streaming 24 kHz TTS backend for Linux CUDA Cloud Run containers."""

    def __init__(
        self,
        backend: str = "maya2",
        *,
        gender: str = "Female",
        voice_override: Optional[str] = None,
        gpu_lock: Optional[threading.RLock] = None,
    ) -> None:
        self.backend = str(backend or "maya2").strip().lower()
        self.gender = "Male" if str(gender).lower().startswith("m") else "Female"
        self.voice_override = voice_override
        self._gpu_lock = gpu_lock or threading.RLock()
        self._model: Any = None
        self._kokoro_pipes: Dict[str, Any] = {}
        self.load_time_s = 0.0

        if self.backend == "none":
            print("[CloudTTS] Zero-TTS mode enabled (text + app-control only).", flush=True)
            return
        if self.backend == "mock":
            print("[CloudTTS] Mock 24 kHz sine TTS ready.", flush=True)
            return
        self._load_backend()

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
                print(f"[CloudTTS] Kokoro-82M ready in {self.load_time_s:.2f}s", flush=True)
            except Exception as exc:
                print(f"[CloudTTS] Kokoro-82M unavailable ({exc}); falling back to zero-TTS mode.", flush=True)
                self.backend = "none"
            return

        # Default: Maya2-Native PyTorch CUDA (`maya-research/maya2-native`)
        try:
            import torch
            from maya2 import Maya2TTS  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = Maya2TTS.from_pretrained("maya-research/maya2-native", device=device, dtype=torch.bfloat16)
            self.load_time_s = time.monotonic() - t0
            print(f"[CloudTTS] Maya2-Native CUDA ready in {self.load_time_s:.2f}s on {device}", flush=True)
        except Exception as exc:
            print(f"[CloudTTS] Maya2 CUDA package unavailable ({exc}); falling back to Kokoro-82M.", flush=True)
            self.backend = "kokoro"
            try:
                self._load_backend()
            except Exception as exc2:
                print(f"[CloudTTS] Kokoro also unavailable ({exc2}); running in zero-TTS mode.", flush=True)
                self.backend = "none"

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

        mastering = BroadcastMasteringChain(sr=PLAY_SR)
        mastering.reset()

        if self.backend == "kokoro":
            pipe, voice = self._kokoro_pipes.get(lang, self._kokoro_pipes.get("en", (None, None)))
            if pipe is None:
                return
            with self._gpu_lock:
                for _, _, audio in pipe(s, voice=voice, speed=1.04):
                    if cancel_check is not None and cancel_check():
                        break
                    if audio is None or len(audio) == 0:
                        continue
                    w = np.asarray(audio, dtype=np.float32).reshape(-1)
                    w = mastering.process(w, streaming_chunk=True)
                    yield w, {"engine": "kokoro", "voice": voice, "lang": lang}
            return

        # Maya2-Native PyTorch CUDA streaming
        voice = resolve_maya2_voice(lang, self.gender, self.voice_override)
        trailing_sil_ms = 0.0
        with self._gpu_lock:
            gen = self._model.generate_stream(s, voice=voice, lang_code=lang, temperature=0.75)
            for chunk in gen:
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
                yield w, {"engine": "maya2_cuda", "voice": voice, "lang": lang}
