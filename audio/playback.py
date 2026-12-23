"""Thread-safe 24 kHz streaming audio playback, dBFS helpers, and lightweight TTS fallback backend."""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

PLAY_SR: int = 24000
SAMPLE_RATE: int = PLAY_SR
SAMPLES_PER_FRAME: int = 4800  # 200 ms @ 24 kHz
FADE_OUT_SAMPLES: int = 480    # 20 ms smooth cosine fade-out on barge-in


def rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def clean_for_tts(text: str) -> str:
    text = re.sub(r"(?:^|\n)\s*\d{1,2}\.\s+", " ", text)
    text = re.sub(r"[*_`#>\[\]]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _estimate_word_timings(text: str, total_dur_s: float, offset_sec: float = 0.0) -> List[Dict[str, Any]]:
    words = [w for w in str(text or "").strip().split() if w]
    if not words:
        return []
    weights = [max(1, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in words]
    tot_w = float(sum(weights))
    out: List[Dict[str, Any]] = []
    cur = offset_sec
    for w, wt in zip(words, weights):
        dur = total_dur_s * (wt / tot_w)
        out.append({"word": w, "start": round(cur, 4), "end": round(cur + dur, 4)})
        cur += dur
    return out


class StreamingAudioPlayer:
    """Thread-safe 24 kHz output buffer with instant 20 ms cosine fade-out & rolling echo telemetry."""

    def __init__(self, record_output: bool = False) -> None:
        self._lock = threading.Lock()
        self._chunks: Deque[Tuple[np.ndarray, str, int]] = deque()
        self._cur_audio: Optional[np.ndarray] = None
        self._cur_text: str = ""
        self._cur_seg_idx: int = -1
        self._cur_pos: int = 0
        self._spoken_texts: List[str] = []
        self._segments: List[Dict[str, Any]] = []
        self.last_interrupted_transcript: str = ""
        self.last_unspoken_remainder: str = ""
        self._fading_tail: Optional[np.ndarray] = None
        self._paused: bool = False
        self._paused_at: float = 0.0
        self._utterance_start_t: float = 0.0
        self._cur_gain: float = 1.0
        self._target_gain: float = 1.0
        self._record_output = record_output
        self.recorded_blocks: List[np.ndarray] = []
        self.current_output_dbfs: float = -100.0
        self._recent_out_dbs: Deque[float] = deque(maxlen=12)  # 12 * 40 ms = 480 ms echo window
        self.last_spoke_monotonic: float = 0.0

    def recent_out_db(self) -> float:
        with self._lock:
            return float(max(self._recent_out_dbs)) if self._recent_out_dbs else -100.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            if self._paused:
                return False
            return (
                self._cur_audio is not None
                or len(self._chunks) > 0
                or self._fading_tail is not None
            )

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def speech_elapsed_sec(self) -> float:
        with self._lock:
            if self._utterance_start_t <= 0.0:
                return 0.0
            ref_t = self._paused_at if self._paused else time.monotonic()
            return max(0.0, ref_t - self._utterance_start_t)

    def reset_turn_transcript(self) -> None:
        with self._lock:
            self._spoken_texts.clear()
            self._segments.clear()
            self._utterance_start_t = 0.0
            self._paused = False
            self._paused_at = 0.0
            self.last_interrupted_transcript = ""
            self.last_unspoken_remainder = ""

    def enqueue(self, wav_24k: np.ndarray, text_label: str) -> None:
        wav = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(wav) == 0:
            return
        now = time.monotonic()
        with self._lock:
            if not self._segments and self._cur_audio is None:
                self._utterance_start_t = now
            if text_label:
                seg_idx = len(self._segments)
                self._segments.append({"text": text_label, "total_samples": len(wav), "played_samples": 0})
            elif self._segments:
                seg_idx = len(self._segments) - 1
                self._segments[seg_idx]["total_samples"] += len(wav)
            else:
                seg_idx = -1
            self._chunks.append((wav, text_label, seg_idx))

    def _segment_progress_locked(self) -> List[Tuple[str, float, float]]:
        return [
            (
                str(seg["text"]),
                float(seg["played_samples"]) / float(PLAY_SR),
                float(seg["total_samples"]) / float(PLAY_SR),
            )
            for seg in self._segments
        ]

    def get_played_transcript(self, mark_interrupted: bool = False) -> str:
        """Return exact heard word prefix based on audio samples actually played through output callback."""
        from agents.multiturn_state import truncate_spoken_segments

        with self._lock:
            seg_progress = self._segment_progress_locked()
        return truncate_spoken_segments(seg_progress, mark_interrupted=mark_interrupted)

    def get_played_and_remaining(self) -> Tuple[str, str]:
        """Return `(heard_prefix, unspoken_remainder)` at the current sample cursor."""
        from agents.multiturn_state import split_spoken_segments

        with self._lock:
            seg_progress = self._segment_progress_locked()
        return split_spoken_segments(seg_progress)

    def set_gain(self, gain: float) -> None:
        """Set smooth target playback gain in [0.0, 1.0] for semantic barge-in ducking/restore."""
        with self._lock:
            self._target_gain = float(max(0.0, min(1.0, gain)))

    def pause(self) -> Tuple[str, str]:
        """Non-destructively pause playback with a 20 ms cosine fade-out, keeping queued audio."""
        from agents.multiturn_state import split_spoken_segments

        now = time.monotonic()
        with self._lock:
            if not self._paused:
                self._paused = True
                self._paused_at = now
                if self._cur_audio is not None:
                    remaining = self._cur_audio[self._cur_pos :]
                    fade_n = min(FADE_OUT_SAMPLES, len(remaining))
                    if fade_n > 0:
                        curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                        self._fading_tail = (remaining[:fade_n] * curve * self._cur_gain).astype(np.float32)
            seg_progress = self._segment_progress_locked()
            heard, remaining_txt = split_spoken_segments(seg_progress)
            self.last_interrupted_transcript = heard
            self.last_unspoken_remainder = remaining_txt
        return heard, remaining_txt

    def resume(self) -> bool:
        """Resume paused audio playback smoothly from the exact paused sample."""
        now = time.monotonic()
        with self._lock:
            if not self._paused:
                return False
            pause_dur = max(0.0, now - self._paused_at)
            self._paused = False
            self._paused_at = 0.0
            if self._utterance_start_t > 0.0:
                self._utterance_start_t += pause_dur
            self._cur_gain = 0.0
            self._target_gain = 1.0
            return self._cur_audio is not None or len(self._chunks) > 0

    def discard_paused(self) -> str:
        return self.interrupt()

    def interrupt(self) -> str:
        from agents.multiturn_state import split_spoken_segments, truncate_spoken_segments

        with self._lock:
            seg_progress = self._segment_progress_locked()
            heard = truncate_spoken_segments(seg_progress, mark_interrupted=True)
            _, remaining_txt = split_spoken_segments(seg_progress)
            self.last_interrupted_transcript = heard
            self.last_unspoken_remainder = remaining_txt

            if self._cur_audio is not None and not self._paused:
                remaining = self._cur_audio[self._cur_pos :]
                fade_n = min(FADE_OUT_SAMPLES, len(remaining))
                if fade_n > 0:
                    curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    self._fading_tail = (remaining[:fade_n] * curve * self._cur_gain).astype(np.float32)

            self._cur_audio = None
            self._cur_text = ""
            self._cur_seg_idx = -1
            self._cur_pos = 0
            self._utterance_start_t = 0.0
            self._paused = False
            self._paused_at = 0.0
            self._cur_gain = 1.0
            self._target_gain = 1.0
            self._chunks.clear()
            self._segments.clear()
            self._spoken_texts.clear()
            self._recent_out_dbs.clear()
            return heard

    def get_spoken_text(self) -> str:
        with self._lock:
            parts = list(self._spoken_texts)
            if self._cur_text:
                parts.append(self._cur_text)
            return " ".join(parts).strip()

    def read_block(self, n_samples: int) -> np.ndarray:
        out = np.zeros(n_samples, dtype=np.float32)
        filled = 0

        with self._lock:
            if self._fading_tail is not None:
                take = min(n_samples, len(self._fading_tail))
                out[:take] = self._fading_tail[:take]
                if take < len(self._fading_tail):
                    self._fading_tail = self._fading_tail[take:]
                else:
                    self._fading_tail = None
                filled = take

            while filled < n_samples and not self._paused:
                if self._cur_audio is None:
                    if not self._chunks:
                        break
                    self._cur_audio, self._cur_text, self._cur_seg_idx = self._chunks.popleft()
                    self._cur_pos = 0

                avail = len(self._cur_audio) - self._cur_pos
                need = n_samples - filled
                take = min(avail, need)
                out[filled : filled + take] = self._cur_audio[self._cur_pos : self._cur_pos + take]
                self._cur_pos += take
                filled += take
                if 0 <= self._cur_seg_idx < len(self._segments):
                    self._segments[self._cur_seg_idx]["played_samples"] += take

                if self._cur_pos >= len(self._cur_audio):
                    if self._cur_text:
                        self._spoken_texts.append(self._cur_text)
                    self._cur_audio = None
                    self._cur_text = ""
                    self._cur_seg_idx = -1
                    self._cur_pos = 0

            if self._cur_gain != 1.0 or self._target_gain != 1.0:
                if abs(self._target_gain - self._cur_gain) > 1e-4:
                    ramp = np.linspace(self._cur_gain, self._target_gain, n_samples, dtype=np.float32)
                    out *= ramp
                    self._cur_gain = self._target_gain
                else:
                    out *= self._cur_gain

        db = rms_dbfs(out)
        with self._lock:
            self.current_output_dbfs = db
            self._recent_out_dbs.append(db)
        if db > -60.0:
            self.last_spoke_monotonic = time.monotonic()

        if self._record_output:
            self.recorded_blocks.append(out.copy())
        return out


class TTSBackend:
    """Unified fallback TTS wrapper supporting kokoro, macOS say, edge-tts, and offline synthetic audio."""

    def __init__(self, engine: str = "auto", kokoro_voice: Optional[str] = None) -> None:
        self.engine = self._resolve_engine(engine)
        self.kokoro_voice = kokoro_voice
        self._kokoro_pipe = None
        if self.engine == "kokoro":
            from kokoro import KPipeline  # type: ignore

            self._kokoro_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        print(f"[TTSBackend] Selected engine: {self.engine}", flush=True)

    @staticmethod
    def _resolve_engine(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import kokoro  # noqa: F401

            return "kokoro"
        except Exception:
            pass
        if shutil.which("say") is not None:
            return "macos_say"
        try:
            import edge_tts  # noqa: F401

            return "edge-tts"
        except Exception:
            pass
        return "synthetic"

    def synthesize(self, text: str, role: str = "assistant") -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Return (mono float32 24 kHz waveform, relative word timings)."""
        if self.engine == "kokoro":
            return self._synth_kokoro(text, role)
        if self.engine == "macos_say":
            return self._synth_macos_say(text, role)
        if self.engine == "edge-tts":
            return self._synth_edge_tts(text, role)
        return self._synth_fallback(text, role)

    def _synth_macos_say(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        import soundfile as sf

        voice = "Daniel" if role == "user" else "Samantha"
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "utt.wav"
            subprocess.run(
                ["say", "-v", voice, "-o", str(wav_path), "--data-format=LEI16@24000", text],
                check=True,
            )
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE and wav.size > 0:
                n_out = max(1, int(round(wav.size * (SAMPLE_RATE / float(sr)))))
                wav = np.interp(
                    np.linspace(0.0, 1.0, n_out, endpoint=False),
                    np.linspace(0.0, 1.0, wav.size, endpoint=False),
                    wav,
                ).astype(np.float32)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        return wav, _estimate_word_timings(text, len(wav) / SAMPLE_RATE)

    def _synth_kokoro(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        voice = self.kokoro_voice if (self.kokoro_voice and role == "assistant") else ("am_michael" if role == "user" else "af_heart")
        chunks: List[np.ndarray] = []
        for _, _, audio in self._kokoro_pipe(text, voice=voice, speed=1.05):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                chunks.append(arr)
        if not chunks:
            return self._synth_fallback(text, role)
        wav = np.concatenate(chunks, axis=0)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        return wav, _estimate_word_timings(text, len(wav) / SAMPLE_RATE)

    def _synth_edge_tts(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        import edge_tts  # type: ignore
        import soundfile as sf

        voice = "en-US-GuyNeural" if role == "user" else "en-US-AriaNeural"

        async def _run() -> Tuple[bytes, List[Dict[str, Any]]]:
            comm = edge_tts.Communicate(text, voice=voice, boundary="WordBoundary")
            audio_buf = bytearray()
            words: List[Dict[str, Any]] = []
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio_buf.extend(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    start_s = chunk["offset"] / 1e7
                    dur_s = chunk["duration"] / 1e7
                    words.append({"word": chunk["text"], "start": round(start_s, 4), "end": round(start_s + dur_s, 4)})
            return bytes(audio_buf), words

        mp3_bytes, word_timings = asyncio.run(_run())
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "utt.mp3"
            wav_path = Path(tmpdir) / "utt.wav"
            mp3_path.write_bytes(mp3_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav_path)],
                check=True,
            )
            wav, _ = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        if not word_timings:
            word_timings = _estimate_word_timings(text, len(wav) / SAMPLE_RATE)
        return wav, word_timings

    def _synth_fallback(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        words = [w for w in text.strip().split() if w]
        base_f0 = 135.0 if role == "user" else 225.0
        rng = np.random.default_rng(abs(hash((text, role))) % (2**32))
        segments: List[np.ndarray] = []
        timings: List[Dict[str, Any]] = []
        cursor_samples = 0
        for w in words:
            w_dur = max(0.16, min(0.55, 0.065 * len(w) + 0.08))
            n = int(w_dur * SAMPLE_RATE)
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
            f0 = base_f0 * (1.0 + 0.12 * rng.standard_normal())
            sig = (
                0.5 * np.sin(2.0 * np.pi * f0 * t)
                + 0.3 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
                + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
            )
            word_wav = (sig * np.hanning(n).astype(np.float32) * 0.35).astype(np.float32)
            gap = np.zeros(int(0.04 * SAMPLE_RATE), dtype=np.float32)
            timings.append({"word": w, "start": round(cursor_samples / SAMPLE_RATE, 4), "end": round((cursor_samples + n) / SAMPLE_RATE, 4)})
            segments.extend([word_wav, gap])
            cursor_samples += n + len(gap)
        wav = np.concatenate(segments, axis=0) if segments else np.zeros(SAMPLES_PER_FRAME, dtype=np.float32)
        return wav, timings
