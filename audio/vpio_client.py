"""Python client for the native macOS CoreAudio VoiceProcessingIO full-duplex hardware AEC bridge.

Spawns `artifacts/vpio_duplex` (compiled from `audio/vpio_duplex.swift`), which runs Apple's
native `AVAudioEngine` with `VoiceProcessingIO` enabled on both input and output — giving
FaceTime-grade (-30+ dB) hardware acoustic echo cancellation on bare MacBook speakers with
zero drift and zero startup calibration!
"""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from agents.multiturn_state import split_spoken_segments, truncate_spoken_segments

PLAY_SR = 24000
MIC_SR = 16000


def ensure_vpio_binary(
    swift_src: Path = Path("audio/vpio_duplex.swift"),
    binary_path: Path = Path("artifacts/vpio_duplex"),
) -> Path:
    """Compile `audio/vpio_duplex.swift` -> `artifacts/vpio_duplex` if missing or stale."""
    if binary_path.exists() and (
        not swift_src.exists() or binary_path.stat().st_mtime >= swift_src.stat().st_mtime
    ):
        return binary_path
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "swiftc",
        "-O",
        "-module-cache-path",
        "/tmp/swift_modcache",
        "-framework",
        "AVFoundation",
        "-framework",
        "Foundation",
        str(swift_src),
        "-o",
        str(binary_path),
    ]
    subprocess.run(cmd, check=True)
    return binary_path


class VPIODuplexPlayer:
    """Drop-in full-duplex player + hardware-AEC mic receiver backed by Apple `VoiceProcessingIO`."""

    def __init__(
        self,
        on_mic_chunk: Callable[[np.ndarray, bool], None],
        binary_path: Path = Path("artifacts/vpio_duplex"),
        record_output: bool = False,
    ) -> None:
        self._bin = ensure_vpio_binary(binary_path=binary_path)
        self._on_mic_chunk = on_mic_chunk
        self._record_output = record_output
        self.recorded_blocks: List[np.ndarray] = []

        self._lock = threading.Lock()
        self._hw_playing: bool = False
        self._paused: bool = False
        self._paused_at: float = 0.0
        self._pending_until: float = 0.0
        self._queue_end_t: float = 0.0
        self._utterance_start_t: float = 0.0
        self.last_spoke_monotonic: float = 0.0
        self._spoken_texts: List[str] = []
        self._segments: List[Dict[str, Any]] = []
        self.last_interrupted_transcript: str = ""
        self.last_unspoken_remainder: str = ""
        self._stop_ev = threading.Event()

        self._proc = subprocess.Popen(
            [str(self._bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stdout_thread.start()

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            txt = line.decode(errors="ignore").rstrip()
            if txt:
                print(txt, flush=True)

    @staticmethod
    def _read_exact(stream, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        while not self._stop_ev.is_set():
            hdr = self._read_exact(self._proc.stdout, 6)
            if hdr is None:
                break
            tag, playing_byte, nbytes = struct.unpack("<BBI", hdr)
            payload = self._read_exact(self._proc.stdout, nbytes)
            if payload is None:
                break
            if tag != 0x01:
                continue
            arr = np.frombuffer(payload, dtype=np.float32).copy()
            playing = bool(playing_byte)
            now = time.monotonic()
            with self._lock:
                self._hw_playing = playing
                if playing:
                    self.last_spoke_monotonic = now
            self._on_mic_chunk(arr, playing)

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            if self._paused:
                return False
            return self._hw_playing or (time.monotonic() < self._pending_until)

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def speech_elapsed_sec(self) -> float:
        """Seconds elapsed since the current assistant utterance started playing (0.0 if idle)."""
        with self._lock:
            if self._utterance_start_t <= 0.0:
                return 0.0
            ref_t = self._paused_at if self._paused else time.monotonic()
            return max(0.0, ref_t - self._utterance_start_t)

    def reset_turn_transcript(self) -> None:
        with self._lock:
            self._spoken_texts.clear()
            self._segments.clear()
            self._queue_end_t = 0.0
            self._utterance_start_t = 0.0
            self._paused = False
            self._paused_at = 0.0
            self.last_interrupted_transcript = ""
            self.last_unspoken_remainder = ""

    def enqueue(self, wav_24k: np.ndarray, clause_text: str = "") -> None:
        pcm = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(pcm) == 0:
            return
        payload = pcm.tobytes()
        dur = len(pcm) / float(PLAY_SR)
        now = time.monotonic()
        with self._lock:
            if not self._segments or (not self._hw_playing and not self._paused and now >= self._queue_end_t):
                self._utterance_start_t = now
            seg_start = max(now, self._queue_end_t)
            seg_end = seg_start + dur
            self._queue_end_t = seg_end
            if clause_text:
                self._spoken_texts.append(clause_text)
                self._segments.append({"text": clause_text, "start_t": seg_start, "end_t": seg_end})
            elif self._segments:
                # Streamed continuation chunk belongs to the active clause segment
                self._segments[-1]["end_t"] = seg_end
            if self._record_output:
                self.recorded_blocks.append(pcm.copy())
            # Guarantee is_speaking flips True immediately until CoreAudio confirms playback
            if not self._paused:
                base = max(now, self._pending_until)
                self._pending_until = min(base + dur, now + dur + 0.35)
                self.last_spoke_monotonic = now
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 1, len(payload)) + payload)
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass

    def _segment_progress_locked(self, ref_t: float) -> List[tuple]:
        audible_t = ref_t - 0.04
        seg_progress = []
        for seg in self._segments:
            dur = max(0.0, float(seg["end_t"]) - float(seg["start_t"]))
            played = max(0.0, min(dur, audible_t - float(seg["start_t"])))
            seg_progress.append((str(seg["text"]), played, dur))
        return seg_progress

    def get_played_transcript(self, now: Optional[float] = None, mark_interrupted: bool = False) -> str:
        """Return exact heard word prefix played through speakers up to `now` (CoreAudio FIFO timeline)."""
        with self._lock:
            ref_t = self._paused_at if (self._paused and now is None) else (time.monotonic() if now is None else float(now))
            seg_progress = self._segment_progress_locked(ref_t)
        return truncate_spoken_segments(seg_progress, mark_interrupted=mark_interrupted)

    def get_played_and_remaining(self, now: Optional[float] = None) -> tuple[str, str]:
        """Return `(heard_prefix, unspoken_remainder)` at the current/paused audio cursor."""
        with self._lock:
            ref_t = self._paused_at if (self._paused and now is None) else (time.monotonic() if now is None else float(now))
            seg_progress = self._segment_progress_locked(ref_t)
        return split_spoken_segments(seg_progress)

    def set_gain(self, gain: float) -> None:
        """Smoothly ramp playback volume in [0.0, 1.0] (for semantic barge-in ducking/restore)."""
        g = float(max(0.0, min(1.0, gain)))
        payload = struct.pack("<f", g)
        with self._lock:
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 4, len(payload)) + payload)
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass

    def pause(self) -> tuple[str, str]:
        """Non-destructively fade out & pause CoreAudio playback (keeps queued audio for `resume()`)."""
        now = time.monotonic()
        with self._lock:
            if not self._paused:
                self._paused = True
                self._paused_at = now
                self._hw_playing = False
                if self._proc.stdin is not None and not self._stop_ev.is_set():
                    try:
                        self._proc.stdin.write(struct.pack("<BI", 5, 0))
                        self._proc.stdin.flush()
                    except BrokenPipeError:
                        pass
            seg_progress = self._segment_progress_locked(self._paused_at)
            heard, remaining = split_spoken_segments(seg_progress)
            self.last_interrupted_transcript = heard
            self.last_unspoken_remainder = remaining
        return heard, remaining

    def resume(self) -> bool:
        """Resume paused CoreAudio playback right where it stopped, shifting segment timelines."""
        now = time.monotonic()
        with self._lock:
            if not self._paused:
                return False
            pause_dur = max(0.0, now - self._paused_at)
            self._paused = False
            self._paused_at = 0.0
            for seg in self._segments:
                seg["start_t"] = float(seg["start_t"]) + pause_dur
                seg["end_t"] = float(seg["end_t"]) + pause_dur
            if self._queue_end_t > 0.0:
                self._queue_end_t += pause_dur
            if self._utterance_start_t > 0.0:
                self._utterance_start_t += pause_dur
            has_remaining = self._queue_end_t > now
            if has_remaining:
                self._pending_until = max(self._pending_until + pause_dur, now + 0.25)
                self.last_spoke_monotonic = now
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 6, 0))
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass
            return has_remaining

    def discard_paused(self) -> str:
        """Discard any paused audio buffers cleanly (e.g. when user's interruption starts a new topic)."""
        return self.interrupt()

    def interrupt(self) -> str:
        """Smoothly fade out (~24 ms) and halt playback inside CoreAudio VoiceProcessingIO."""
        now = time.monotonic()
        with self._lock:
            ref_t = self._paused_at if self._paused else now
            seg_progress = self._segment_progress_locked(ref_t)
            spoken = truncate_spoken_segments(seg_progress, mark_interrupted=True)
            _, remaining = split_spoken_segments(seg_progress)
            self.last_interrupted_transcript = spoken
            self.last_unspoken_remainder = remaining
            self._spoken_texts.clear()
            self._segments.clear()
            self._queue_end_t = 0.0
            self._utterance_start_t = 0.0
            self._hw_playing = False
            self._paused = False
            self._paused_at = 0.0
            self._pending_until = 0.0
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 2, 0))
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass
        return spoken

    def close(self) -> None:
        self._stop_ev.set()
        with self._lock:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(struct.pack("<BI", 3, 0))
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except Exception:
                    pass
        try:
            self._proc.wait(timeout=2.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
