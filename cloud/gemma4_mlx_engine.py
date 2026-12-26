"""Apple Silicon MLX Voice Engine & TTS Adapter for `voice-agent serve` (`cloud/gemma4_mlx_engine.py`).

Enables `voice-agent serve` on macOS Apple Silicon (M1–M4) to run the REAL local
Gemma 4 E4B v14 MLX streaming engine (with Speculative Listening, LoRA adapter, and
Maya2-Native MLX / Kokoro TTS) instead of requiring NVIDIA CUDA or mock mode!

Key safety guarantee:
  - MLX Metal streams are thread-affine. Both `Gemma4MlxVoiceEngine` and `MlxTTSRouter`
    execute all MLX model load and inference calls on their own dedicated single worker
    thread (`max_workers=1`), streaming tokens and 24 kHz PCM chunks back to FastAPI /
    WebSocket coroutines via thread-safe queues with `<20 ms` barge-in cancellation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import numpy as np


@dataclass
class MlxTokenStep:
    token_id: int
    text_piece: str


class Gemma4MlxSession:
    """WebSocket session backed by the shared Apple Silicon MLX `Gemma4StreamingEngine`."""

    def __init__(self, engine: "Gemma4MlxVoiceEngine", system_prompt: str, session_id: str) -> None:
        self.engine = engine
        self.session_id = session_id
        self.system_prompt = system_prompt
        self._active_turn_open = False
        self.engine._ensure_session_active(self.session_id, self.system_prompt, force_reset=True)

    def reset(self, system_prompt: Optional[str] = None) -> None:
        if system_prompt is not None:
            self.system_prompt = system_prompt
        self._active_turn_open = False
        self.engine._ensure_session_active(self.session_id, self.system_prompt, force_reset=True)

    def probe_turn_completeness(self, pcm_16k: np.ndarray) -> Dict[str, Any]:
        """Run zero-weight Gemma 4 E4B frozen-KV turn-taking probe (COMPLETE vs WAIT) on MLX thread."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)

        def _probe() -> Dict[str, Any]:
            assert self.engine._eng is not None
            return self.engine._eng.classify_turn_completeness(wav)

        return self.engine._executor.submit(_probe).result()

    def transcribe_audio(self, pcm_16k: np.ndarray, *, max_tokens: int = 48) -> Dict[str, Any]:
        """Run zero-weight Gemma 4 E4B detached ASR probe ('what the model heard') on MLX thread."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)

        def _transcribe() -> Dict[str, Any]:
            assert self.engine._eng is not None
            return self.engine._eng.transcribe_audio_clip(wav, max_tokens=max_tokens)

        return self.engine._executor.submit(_transcribe).result()

    def analyze_overlap(
        self,
        pcm_16k: np.ndarray,
        *,
        active_assistant_text: str = "",
        last_tool_hint: str = "",
        active_tools_hint: str = "",
        tools_hint: str = "",
        available_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run zero-weight Gemma 4 E4B dual-lane overlap, steering & background tool-fork probe on MLX thread."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)

        def _analyze() -> Dict[str, Any]:
            assert self.engine._eng is not None
            return self.engine._eng.analyze_overlap_and_fork(
                wav,
                active_assistant_text=active_assistant_text,
                last_tool_hint=last_tool_hint,
                active_tools_hint=active_tools_hint,
                tools_hint=tools_hint,
                available_tools=available_tools,
            )

        return self.engine._executor.submit(_analyze).result()

    def prefetch_tools(
        self,
        pcm_16k: np.ndarray,
        *,
        available_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run zero-weight mid-sentence read-only tool pre-fetch probe on MLX thread."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)

        def _prefetch() -> Dict[str, Any]:
            assert self.engine._eng is not None
            return self.engine._eng.prefetch_tools_from_partial_audio(
                wav,
                available_tools=available_tools,
            )

        return self.engine._executor.submit(_prefetch).result()

    def push_streaming_audio(self, pcm_16k: np.ndarray, *, prefix_text: str = "") -> int:
        """Incrementally prefill 16 kHz audio into Gemma 4 Conformer + L0..23 while the user is speaking!"""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return 0

        def _push() -> int:
            eng = self.engine._eng
            assert eng is not None
            if self.engine._current_session_id != self.session_id:
                eng.set_system_prompt(self.system_prompt)
                self.engine._current_session_id = self.session_id
                self._active_turn_open = False
            elif not self._active_turn_open and getattr(eng, "kv_seq_len", 0) > 10000:
                print(f"[MlxServerEngine] KV hygiene reset (kv={eng.kv_seq_len} > 10000)", flush=True)
                eng.reset_conversation()

            if not self._active_turn_open:
                eng.begin_user_audio_turn(prefix_text=prefix_text)
                self._active_turn_open = True
            elif bool(getattr(eng, "has_active_speculative_draft", False)):
                # Only abort an active idle speculative draft if this incoming chunk actually has speech!
                # Trailing silence frames during an EoT pause should keep the draft intact (no churn).
                chunk_peak = float(np.max(np.abs(wav))) if wav.size else 0.0
                chunk_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12)) if wav.size else 0.0
                if chunk_peak < 0.018 and chunk_rms < 0.006:
                    return 0
                # User resumed talking after a pause -> <0.3 ms lossless rollback!
                eng.abort_speculative_draft()

            n_tok, _ = eng.stream_user_audio_chunk(wav, min_tokens=4)
            return int(n_tok)

        return self.engine._executor.submit(_push).result()

    def speculative_idle_step(self, *, budget_ms: float = 140.0, max_draft_tokens: int = 20) -> Dict[str, Any]:
        """Pre-decode under silence hypothesis while waiting on EoT (0-1 ms post-endpoint TTFT!)."""

        def _draft() -> Dict[str, Any]:
            eng = self.engine._eng
            if eng is None or not self._active_turn_open or not getattr(eng, "_audio_turn_open", False):
                return {"drafted_tokens": 0, "finished": False}
            if bool(getattr(eng, "has_active_speculative_draft", False)):
                return {
                    "drafted_tokens": int(getattr(eng, "speculative_draft_token_count", 0)),
                    "finished": bool(getattr(eng, "speculative_draft_done", False)),
                }
            d = eng.speculative_draft_during_idle(
                max_draft_tokens=max_draft_tokens,
                budget_ms=budget_ms,
                temperature=0.0,
                tool_temperature=0.15,
            )
            if d is None:
                return {"drafted_tokens": 0, "finished": False}
            return {"drafted_tokens": len(d.draft_ids), "finished": bool(d.finished_eos)}

        return self.engine._executor.submit(_draft).result()

    def abort_streaming_audio(self) -> None:
        """Roll back an open streaming user audio turn losslessly."""

        def _abort() -> None:
            eng = self.engine._eng
            if eng is not None and (self._active_turn_open or getattr(eng, "_audio_turn_open", False)):
                eng.abort_user_audio_turn()
            self._active_turn_open = False

        self.engine._executor.submit(_abort).result()

    def stream_audio_turn(
        self,
        pcm_16k: np.ndarray,
        *,
        prefix_text: str = "",
        already_streamed_samples: int = 0,
        max_tokens: int = 140,
        temperature: float = 0.50,
        top_p: float = 0.90,
        repetition_penalty: float = 1.06,
        tool_temperature: Optional[float] = 0.15,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[MlxTokenStep, None, Dict[str, Any]]:
        """Stream a 16 kHz float32 user audio clip through Gemma 4 E4B MLX."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        out_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

        def _worker() -> None:
            try:
                eng = self.engine._eng
                assert eng is not None
                if self.engine._current_session_id != self.session_id:
                    eng.set_system_prompt(self.system_prompt)
                    self.engine._current_session_id = self.session_id
                    self._active_turn_open = False
                elif not self._active_turn_open and getattr(eng, "kv_seq_len", 0) > 10000:
                    print(f"[MlxServerEngine] KV hygiene reset (kv={eng.kv_seq_len} > 10000)", flush=True)
                    eng.reset_conversation()

                # Reuse live incrementally-prefilled Conformer + KV state when available!
                if self._active_turn_open and getattr(eng, "_audio_turn_open", False) and already_streamed_samples > 0:
                    tail = wav[already_streamed_samples:]
                    if tail.size > 0:
                        if bool(getattr(eng, "has_active_speculative_draft", False)):
                            # Check peak and 80ms-windowed max RMS so trailing words ("... and Canada")
                            # padded with endpoint silence are NEVER silently dropped!
                            tail_peak = float(np.max(np.abs(tail)))
                            win = 1280  # 80 ms @ 16 kHz
                            max_win_rms = 0.0
                            for w0 in range(0, tail.size, win):
                                seg = tail[w0 : w0 + win]
                                if seg.size > 0:
                                    r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
                                    if r > max_win_rms:
                                        max_win_rms = r
                            if max_win_rms > 0.007 or tail_peak > 0.022:
                                eng.abort_speculative_draft()
                                eng.stream_user_audio_chunk(tail, min_tokens=1)
                        else:
                            eng.stream_user_audio_chunk(tail, min_tokens=1)
                else:
                    if self._active_turn_open or getattr(eng, "_audio_turn_open", False):
                        eng.abort_user_audio_turn()
                    eng.begin_user_audio_turn(prefix_text=prefix_text)
                    self._active_turn_open = True
                    step_n = 2560  # 160 ms @ 16 kHz
                    for pos in range(0, wav.size, step_n):
                        if cancel_event is not None and cancel_event.is_set():
                            eng.abort_user_audio_turn()
                            self._active_turn_open = False
                            out_q.put(("done", {"text": "", "ttft_ms": 0.0, "decode_tok_per_sec": 0.0, "cancelled": True}))
                            return
                        chunk = wav[pos : pos + step_n]
                        if chunk.size > 0:
                            eng.stream_user_audio_chunk(chunk, min_tokens=1)

                use_spec = bool(getattr(eng, "has_active_speculative_draft", False)) or hasattr(
                    eng, "finish_user_audio_with_speculative_listening"
                )
                if use_spec:
                    gen = eng.finish_user_audio_with_speculative_listening(
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        tool_temperature=tool_temperature,
                        cancel_event=cancel_event,
                    )
                else:
                    gen = eng.finish_user_audio_and_start_reply(
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        tool_temperature=tool_temperature,
                        cancel_event=cancel_event,
                    )

                try:
                    while True:
                        step = next(gen)
                        piece = getattr(step, "piece", getattr(step, "text_piece", ""))
                        tok_id = int(getattr(step, "token_id", 0))
                        out_q.put(("step", MlxTokenStep(token_id=tok_id, text_piece=str(piece))))
                except StopIteration as stop:
                    stats = stop.value or {}
                finally:
                    self._active_turn_open = False
                # If user barged in mid-reply, cleanly close the interrupted `<|turn>model\n` turn so
                # the next user turn is NEVER concatenated inside an unclosed model turn!
                if (
                    cancel_event is not None
                    and cancel_event.is_set()
                    and not stats.get("finished_naturally", False)
                    and hasattr(eng, "_model_close_ids")
                ):
                    eng.prefill_text_ids_fast(eng._model_close_ids)
                out_q.put(("done", stats))
            except Exception as exc:
                self._active_turn_open = False
                out_q.put(("error", exc))

        self.engine._executor.submit(_worker)
        while True:
            kind, payload = out_q.get()
            if kind == "step":
                yield payload
            elif kind == "done":
                return payload
            elif kind == "error":
                raise payload

    def stream_text_turn(
        self,
        text: str,
        *,
        max_tokens: int = 140,
        temperature: float = 0.50,
        top_p: float = 0.90,
        repetition_penalty: float = 1.06,
        tool_temperature: Optional[float] = None,
        forbid_tool_tags: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[MlxTokenStep, None, Dict[str, Any]]:
        """Stream a text turn (typed prompt or `[TOOL_RESULT]` briefing) through Gemma 4 MLX."""
        out_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

        def _worker() -> None:
            try:
                eng = self.engine._eng
                assert eng is not None
                if self.engine._current_session_id != self.session_id:
                    eng.set_system_prompt(self.system_prompt)
                    self.engine._current_session_id = self.session_id
                    self._active_turn_open = False
                else:
                    if self._active_turn_open or getattr(eng, "_audio_turn_open", False):
                        eng.abort_user_audio_turn()
                        self._active_turn_open = False
                    if getattr(eng, "kv_seq_len", 0) > 10000:
                        print(f"[MlxServerEngine] KV hygiene reset (kv={eng.kv_seq_len} > 10000)", flush=True)
                        eng.reset_conversation()

                gen = eng.stream_reply_from_text_turn(
                    str(text),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    tool_temperature=tool_temperature,
                    forbid_tool_tags=forbid_tool_tags,
                    cancel_event=cancel_event,
                )
                try:
                    while True:
                        step = next(gen)
                        piece = getattr(step, "piece", getattr(step, "text_piece", ""))
                        tok_id = int(getattr(step, "token_id", 0))
                        out_q.put(("step", MlxTokenStep(token_id=tok_id, text_piece=str(piece))))
                except StopIteration as stop:
                    stats = stop.value or {}
                # If user barged in mid-reply, cleanly close the interrupted `<|turn>model\n` turn so
                # the next user turn is NEVER concatenated inside an unclosed model turn!
                if (
                    cancel_event is not None
                    and cancel_event.is_set()
                    and not stats.get("finished_naturally", False)
                    and hasattr(eng, "_model_close_ids")
                ):
                    eng.prefill_text_ids_fast(eng._model_close_ids)
                out_q.put(("done", stats))
            except Exception as exc:
                out_q.put(("error", exc))

        self.engine._executor.submit(_worker)
        while True:
            kind, payload = out_q.get()
            if kind == "step":
                yield payload
            elif kind == "done":
                return payload
            elif kind == "error":
                raise payload


class Gemma4MlxVoiceEngine:
    """Thread-pinned Apple Silicon MLX Gemma 4 E4B v14 engine for `cloud/server.py`."""

    backend: str = "mlx"

    def __init__(
        self,
        *,
        model_id: Optional[str] = None,
        adapter_path: Optional[str] = None,
        stage_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma4_mlx_gpu")
        self._eng: Any = None
        self._current_session_id: Optional[str] = None
        self.model_id = model_id
        self.adapter_path = adapter_path

        def _load_on_mlx_thread() -> None:
            from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine
            from gemma4_versions import resolve_lora_adapter
            from indic_svara_tts import SHARED_MLX_LOCK

            mid = self.model_id or os.environ.get("MLX_MODEL_ID") or DEFAULT_GEMMA4_E4B_MODEL
            repo_root = Path(__file__).resolve().parents[1]
            req_adapter = self.adapter_path or os.environ.get("ADAPTER_PATH")
            # Prefer local artifacts/gemma4_v10_dialogue_lora (repo root or parent workspace), else HF root
            local_cand = repo_root / "artifacts" / "gemma4_v10_dialogue_lora"
            if not (local_cand / "adapters.safetensors").exists():
                parent_cand = repo_root.parent.parent / "artifacts" / "gemma4_v10_dialogue_lora"
                if (parent_cand / "adapters.safetensors").exists():
                    local_cand = parent_cand
            resolved_adapter = resolve_lora_adapter(
                req_adapter,
                default_local=str(local_cand),
            )
            if stage_cb is not None:
                stage_cb(f"loading_gemma4_mlx:{mid}")
            t0 = time.monotonic()
            self._eng = StreamingGemma4VoiceEngine(
                model_id=mid,
                adapter_path=resolved_adapter,
                mmap_ple=True,
                audio_quant_bits=0,
                mlx_lock=SHARED_MLX_LOCK,
            )
            eot_ms = self._eng.init_eot_probe()
            asr_ms = self._eng.init_asr_probe()
            fork_ms = self._eng.init_overlap_fork_probe()
            pf_ms = self._eng.init_prefetch_probe()
            dt = time.monotonic() - t0
            print(
                f"[MlxServerEngine] Gemma 4 E4B MLX ready in {dt:.1f}s "
                f"(EoT={eot_ms:.0f}ms, ASR={asr_ms:.0f}ms, Fork={fork_ms:.0f}ms, Prefetch={pf_ms:.0f}ms) | "
                f"model={mid} | adapter={resolved_adapter or 'none'}",
                flush=True,
            )

        self._executor.submit(_load_on_mlx_thread).result()

    def _ensure_session_active(self, session_id: str, system_prompt: str, *, force_reset: bool = False) -> None:
        def _init() -> None:
            assert self._eng is not None
            if force_reset or self._current_session_id != session_id:
                self._eng.set_system_prompt(system_prompt)
                self._current_session_id = session_id

        self._executor.submit(_init).result()

    def create_session(self, system_prompt: str, session_id: str) -> Gemma4MlxSession:
        return Gemma4MlxSession(self, system_prompt=system_prompt, session_id=session_id)


class MlxTTSRouter:
    """Lock-free parallel Apple Silicon Maya2 TTS Router (out-of-process Metal queue / remote sidecar).

    By default (`TTS_PARALLEL_PROCESS=1`), spawns `OutOfProcessMaya2TTSEngine` in its own OS
    process with a dedicated Metal command queue and Python GIL so Gemma 4 E4B and Maya2-Native
    MLX execute concurrently without `SHARED_MLX_LOCK` serialization.
    """

    def __init__(
        self,
        backend: str = "maya2",
        *,
        gender: str = "Female",
        voice_override: Optional[str] = None,
        parallel_process: Optional[bool] = None,
        remote_url: Optional[str] = None,
    ) -> None:
        self.remote_url = str(remote_url if remote_url is not None else os.environ.get("TTS_REMOTE_URL", "")).strip().rstrip("/")
        req_backend = str(backend or "maya2").strip().lower()
        self.backend = "remote_maya2" if (self.remote_url and req_backend not in ("none", "mock")) else req_backend
        self.gender = "Male" if str(gender).lower().startswith("m") else "Female"
        self.voice_override = voice_override
        if parallel_process is None:
            parallel_process = os.environ.get("TTS_PARALLEL_PROCESS", "1").strip().lower() not in ("0", "false", "no")
        self._parallel_process = bool(parallel_process)
        self.parallel_mode: str = "none"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma4_mlx_tts")
        self._engine: Any = None
        self._backchannel_clips: List[Tuple[str, bytes]] = []
        self._bc_idx: int = 0
        self._bc_lock = threading.Lock()
        self._live_pending = threading.Event()
        self._live_inflight: int = 0
        self._live_lock = threading.Lock()
        self._closed: bool = False

        if self.backend == "none":
            print("[MlxTTS] Zero-TTS mode enabled.", flush=True)
            return

        if self.backend == "remote_maya2":
            from cloud.tts_cuda_router import CloudTTSRouter

            self._engine = CloudTTSRouter(
                backend="maya2",
                gender=self.gender,
                voice_override=self.voice_override,
                remote_url=self.remote_url,
            )
            self.parallel_mode = "remote"
            print(f"[MlxTTS] Parallel remote Maya2 sidecar ready -> {self.remote_url}", flush=True)
            return

        def _load() -> None:
            if self.backend == "kokoro":
                try:
                    from voice_dsp_engine import StudioKokoroVoiceEngine

                    self._engine = StudioKokoroVoiceEngine(voice=self.voice_override or "af_heart")
                    self.parallel_mode = "cpu"
                    print("[MlxTTS] Kokoro-82M ready.", flush=True)
                    return
                except Exception as exc:
                    print(f"[MlxTTS] Kokoro unavailable ({exc}); falling back to Maya2-Native MLX.", flush=True)
                    self.backend = "maya2"

            try:
                if self._parallel_process:
                    from indic_maya2_tts import OutOfProcessMaya2TTSEngine

                    self._engine = OutOfProcessMaya2TTSEngine(
                        gender=self.gender,
                        voice_override=self.voice_override,
                        preload=True,
                    )
                    self.parallel_mode = "process"
                    print(
                        f"[MlxTTS] Maya2-Native MLX ready in PARALLEL Metal process (gender={self.gender}, lock-free!).",
                        flush=True,
                    )
                else:
                    from indic_maya2_tts import Maya2IndicTTSEngine
                    from indic_svara_tts import SHARED_MLX_LOCK

                    self._engine = Maya2IndicTTSEngine(
                        gender=self.gender,
                        voice_override=self.voice_override,
                        preload=True,
                        mlx_lock=SHARED_MLX_LOCK,
                    )
                    self.parallel_mode = "in_process"
                    print(f"[MlxTTS] Maya2-Native MLX ready in-process (gender={self.gender}).", flush=True)
            except Exception as exc:
                print(f"[MlxTTS] Maya2-Native MLX unavailable ({exc}); running in zero-TTS mode.", flush=True)
                self.backend = "none"
                self.parallel_mode = "none"

        self._executor.submit(_load).result()
        if self.backend != "none" and self._engine is not None:
            threading.Thread(target=self._prewarm_backchannels, daemon=True).start()

    @property
    def is_parallel(self) -> bool:
        return self.parallel_mode in ("process", "remote", "cpu")

    def close(self) -> None:
        self._closed = True
        eng = self._engine
        if eng is not None and hasattr(eng, "close"):
            try:
                eng.close()
            except Exception:
                pass

    def _prewarm_backchannels(self) -> None:
        """Pre-synthesize tiny soft active-listening backchannel clips (0 ms runtime cost!).

        Always yields immediately to live user synthesis (`self._live_pending`) so backchannel
        prewarming NEVER stalls first-turn TTFA after startup.
        """
        # Brief grace window so an immediate live turn isn't raced on startup
        time.sleep(0.15)
        remaining = ["Mm-hmm.", "Right.", "Got it."]
        attempts = 0
        while remaining and not self._closed and attempts < 12:
            attempts += 1
            if self._live_pending.is_set():
                time.sleep(0.05)
                continue
            phrase = remaining[0]
            aborted = False
            try:
                parts: List[np.ndarray] = []

                def _run_one(p: str = phrase) -> Tuple[List[np.ndarray], bool]:
                    out_parts: List[np.ndarray] = []
                    if self._live_pending.is_set() or self._closed or self._engine is None:
                        return out_parts, True
                    was_aborted = False
                    for wav, _ in self._engine.synthesize_stream(
                        p,
                        cancel_check=lambda: self._live_pending.is_set() or self._closed,
                    ):
                        if self._live_pending.is_set() or self._closed:
                            was_aborted = True
                            break
                        out_parts.append(np.asarray(wav, dtype=np.float32).reshape(-1))
                    if self._live_pending.is_set() or self._closed:
                        was_aborted = True
                    return out_parts, was_aborted

                parts, aborted = self._executor.submit(_run_one).result()
                if aborted:
                    time.sleep(0.08)
                    continue
                if parts:
                    clip = np.concatenate(parts)
                    clip = clip[: int(0.55 * 24000)] * 0.42
                    with self._bc_lock:
                        self._backchannel_clips.append((phrase, clip.astype(np.float32).tobytes()))
                remaining.pop(0)
            except Exception:
                remaining.pop(0)

    def get_backchannel_clip(self) -> Optional[Tuple[str, bytes]]:
        """Return the next pre-cached soft active-listening backchannel `(label, pcm24k_f32_bytes)`."""
        with self._bc_lock:
            if not self._backchannel_clips:
                return None
            item = self._backchannel_clips[self._bc_idx % len(self._backchannel_clips)]
            self._bc_idx += 1
            return item

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Generator[Tuple[np.ndarray, Dict[str, Any]], None, None]:
        s = str(text or "").strip()
        if not s or self.backend == "none" or self._engine is None:
            return

        q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        with self._live_lock:
            self._live_inflight += 1
            self._live_pending.set()

        def _run() -> None:
            try:
                for wav, meta in self._engine.synthesize_stream(s, cancel_check=cancel_check):
                    if cancel_check is not None and cancel_check():
                        break
                    q.put(("chunk", (np.asarray(wav, dtype=np.float32), meta)))
                q.put(("done", None))
            except Exception as exc:
                q.put(("error", exc))

        self._executor.submit(_run)
        try:
            while True:
                kind, payload = q.get()
                if kind == "chunk":
                    yield payload
                elif kind == "done":
                    return
                elif kind == "error":
                    raise payload
        finally:
            with self._live_lock:
                self._live_inflight = max(0, self._live_inflight - 1)
                if self._live_inflight == 0:
                    self._live_pending.clear()
