"""Studio-Grade Neural Voice DSP & Phase/Pitch Control Engine for Kokoro-82M (v3.0+).

Provides true neural-level and waveform-level output voice control with ZERO extra model VRAM:
  1. Native Neural SineGen Harmonic Phase Continuity:
     - Patches Kokoro's `l_sin_gen._f02sine` to carry exact harmonic oscillator phase (`init_ph`)
       continuously across streamed clauses instead of Kokoro's stock random phase per call.
  2. Native Neural F0 Pitch & Expressiveness Control (Zero Formant Distortion):
     - Scales Kokoro's `F0_pred` directly by `2^(pitch_semitones/12)` and adjusts prosodic dynamic
       range (`pitch_variance`) + subtle declarative/interrogative contour shaping BEFORE iSTFTNet
       vocoding — preserving exact speaker formants with zero chipmunk/metallic artifacts!
  3. Native Energy (`N_pred`) & Pace (`speed`) Control + Speaker Timbre Blending:
     - Blends cached Kokoro speaker packs (e.g. `am_echo:0.55+am_michael:0.45`, `af_heart:0.8+am_echo:0.2`)
       and exposes curated studio voice presets (`studio_warm`, `crisp_pro`, `deep_calm`, `expressive`).
  4. Pitch-Synchronous Cross-Correlation Phase Stitching (`phase_stitch_wav`):
     - Eliminates clicks and phase discontinuities across streamed clause boundaries via normalized
       cross-correlation lag alignment + raised-cosine OLA crossfade.
  5. Broadcast Mastering DSP Chain (`BroadcastMasteringChain`):
     - Stateful 70 Hz DC-block high-pass filter, gentle warmth/presence biquad EQ, target RMS/LUFS
       loudness leveling (`-19 dBFS`), and soft-knee true-peak limiter (`-1.0 dBFS`).
  6. Live Runtime Control (`VoiceControlState`):
     - Thread-safe mutable control state updated in real time by the `adjust_voice` tool so the user
       can say "speak faster", "lower pitch", "more expressive", or "switch to deep calm voice"!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import soundfile as sf

PLAY_SR = 24000

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
_GUJARATI_RE = re.compile(r"[\u0A80-\u0AFF]")
_ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")

INDIC_LANG_SET = {"hi", "ta", "te", "kn", "ml", "bn", "pa", "gu", "or"}


def detect_script_lang(text: str) -> str:
    s = str(text or "")
    # Count characters across Indic scripts so mixed-script text picks the dominant spoken language
    indic_counts = [
        ("hi", len(_DEVANAGARI_RE.findall(s))),
        ("ta", len(_TAMIL_RE.findall(s))),
        ("te", len(_TELUGU_RE.findall(s))),
        ("kn", len(_KANNADA_RE.findall(s))),
        ("ml", len(_MALAYALAM_RE.findall(s))),
        ("bn", len(_BENGALI_RE.findall(s))),
        ("pa", len(_GURMUKHI_RE.findall(s))),
        ("gu", len(_GUJARATI_RE.findall(s))),
        ("or", len(_ODIA_RE.findall(s))),
    ]
    best_indic, best_n = max(indic_counts, key=lambda x: x[1])
    if best_n > 0:
        return best_indic
    if _KANA_RE.search(s):
        return "ja"
    if _CJK_RE.search(s):
        return "zh"
    return "en"


@dataclass
class VoiceControlState:
    """Live thread-safe parameters for neural pitch, phase, pace, timbre, and mastering."""

    voice: str = "af_heart"               # English voice or blend spec like "am_echo:0.55+am_michael:0.45"
    hindi_voice: str = "hf_alpha"         # Hindi Kokoro voice
    speed: float = 1.04                   # Speaking rate (0.75..1.40)
    pitch_semitones: float = 0.0          # Neural F0 shift (-6.0..+6.0 semitones)
    pitch_variance: float = 1.05          # Prosodic F0 expressiveness (0.65..1.55)
    energy_scale: float = 1.0             # Neural N_pred energy gain (0.75..1.30)
    warmth_db: float = 1.5                # Low-shelf warmth EQ (+dB around 220 Hz)
    presence_db: float = 1.2              # Presence EQ (+dB around 3.2 kHz)
    target_dbfs: float = -18.5            # Broadcast loudness target
    phase_continuity: bool = True         # SineGen harmonic phase carry + cross-corr seam stitch
    mastering_enabled: bool = True        # Broadcast mastering chain
    preset_name: str = "studio_warm"

    def clamp(self) -> None:
        self.speed = float(max(0.75, min(1.40, self.speed)))
        self.pitch_semitones = float(max(-6.0, min(6.0, self.pitch_semitones)))
        self.pitch_variance = float(max(0.65, min(1.55, self.pitch_variance)))
        self.energy_scale = float(max(0.75, min(1.30, self.energy_scale)))
        self.warmth_db = float(max(-4.0, min(6.0, self.warmth_db)))
        self.presence_db = float(max(-4.0, min(6.0, self.presence_db)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preset": self.preset_name,
            "voice": self.voice,
            "hindi_voice": self.hindi_voice,
            "speed": round(self.speed, 2),
            "pitch_semitones": round(self.pitch_semitones, 2),
            "pitch_variance": round(self.pitch_variance, 2),
            "energy_scale": round(self.energy_scale, 2),
            "warmth_db": round(self.warmth_db, 1),
            "presence_db": round(self.presence_db, 1),
            "phase_continuity": self.phase_continuity,
        }


VOICE_PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {
        "voice": "af_heart",
        "speed": 1.04,
        "pitch_semitones": 0.0,
        "pitch_variance": 1.0,
        "energy_scale": 1.0,
        "warmth_db": 0.0,
        "presence_db": 0.0,
    },
    "studio_warm": {
        "voice": "af_heart",
        "speed": 1.04,
        "pitch_semitones": -0.3,
        "pitch_variance": 1.08,
        "energy_scale": 1.02,
        "warmth_db": 1.8,
        "presence_db": 1.2,
    },
    "crisp_pro": {
        "voice": "am_echo:0.55+am_michael:0.45",
        "speed": 1.08,
        "pitch_semitones": 0.0,
        "pitch_variance": 1.05,
        "energy_scale": 1.02,
        "warmth_db": 0.8,
        "presence_db": 2.0,
    },
    "deep_calm": {
        "voice": "am_fenrir:0.60+am_michael:0.40",
        "speed": 0.96,
        "pitch_semitones": -1.5,
        "pitch_variance": 0.95,
        "energy_scale": 0.98,
        "warmth_db": 2.5,
        "presence_db": 0.6,
    },
    "expressive": {
        "voice": "af_heart",
        "speed": 1.05,
        "pitch_semitones": 0.4,
        "pitch_variance": 1.28,
        "energy_scale": 1.06,
        "warmth_db": 1.2,
        "presence_db": 1.8,
    },
}


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Broadcast Mastering & Phase-Aligned Seam Stitching
# ---------------------------------------------------------------------------


def _biquad_shelf_sos(
    sr: int,
    freq_hz: float,
    gain_db: float,
    shelf_type: str = "low",
    slope: float = 0.7,
) -> np.ndarray:
    """Design a 2nd-order Audio EQ Cookbook low/high shelf filter as a single SOS row."""
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * (freq_hz / float(sr))
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    if shelf_type == "low":
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class BroadcastMasteringChain:
    """Zero-latency streaming mastering DSP: 70 Hz HPF + warmth/presence EQ + LUFS leveling + soft limiter."""

    def __init__(self, sr: int = PLAY_SR) -> None:
        self.sr = int(sr)
        self._hpf_sos = butter(2, 70.0 / (0.5 * self.sr), btype="high", output="sos")
        self._warmth_db = 0.0
        self._presence_db = 0.0
        self._eq_sos: Optional[np.ndarray] = None
        self.reset()

    def reset(self) -> None:
        self._hpf_zi = sosfilt_zi(self._hpf_sos) * 0.0
        self._eq_zi = (sosfilt_zi(self._eq_sos) * 0.0) if self._eq_sos is not None else None
        self._utt_gain: Optional[float] = None
        self._last_gain: float = 1.0

    def _ensure_eq(self, warmth_db: float, presence_db: float) -> np.ndarray:
        if (
            self._eq_sos is None
            or abs(warmth_db - self._warmth_db) > 0.05
            or abs(presence_db - self._presence_db) > 0.05
        ):
            low = _biquad_shelf_sos(self.sr, 220.0, warmth_db, shelf_type="low")
            high = _biquad_shelf_sos(self.sr, 3200.0, presence_db, shelf_type="high")
            self._eq_sos = np.vstack([low, high])
            self._eq_zi = sosfilt_zi(self._eq_sos) * 0.0
            self._warmth_db = warmth_db
            self._presence_db = presence_db
        elif self._eq_zi is None:
            self._eq_zi = sosfilt_zi(self._eq_sos) * 0.0
        return self._eq_sos

    def process(
        self,
        wav: np.ndarray,
        *,
        warmth_db: float = 1.5,
        presence_db: float = 1.2,
        target_dbfs: float = -18.5,
        streaming_chunk: bool = False,
        freeze_gain: bool = False,
    ) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        y64 = x.astype(np.float64)
        # 1. Stateful DC-block / rumble 70 Hz HPF
        y64, self._hpf_zi = sosfilt(self._hpf_sos, y64, zi=self._hpf_zi)
        # 2. Gentle studio warmth + vocal presence shelves
        eq_sos = self._ensure_eq(warmth_db, presence_db)
        y64, self._eq_zi = sosfilt(eq_sos, y64, zi=self._eq_zi)
        y = y64.astype(np.float32)

        # 3. Active-speech RMS loudness leveling
        target_rms = 10.0 ** (target_dbfs / 20.0)
        if streaming_chunk:
            # Utterance-locked smooth gain: ONLY track strong speech chunks (>= -31 dBFS, >= 66 ms),
            # cap boost at 2.6x, freeze on final/silent chunks, and ramp smoothly across 10 ms to
            # prevent end-of-sentence noise pumping or chunk-boundary clicks!
            active = y[np.abs(y) > 0.012]
            if not freeze_gain and active.size >= 1600:
                cur_rms = float(np.sqrt(np.mean(active * active) + 1e-12))
                if cur_rms >= 0.028:
                    raw_gain = min(2.6, max(0.35, target_rms / max(cur_rms, 1e-4)))
                    if self._utt_gain is None:
                        self._utt_gain = raw_gain
                    else:
                        # React faster to louder speech (prevent clipping), very slowly upward (never pump tails)
                        alpha = 0.25 if raw_gain < self._utt_gain else 0.06
                        self._utt_gain = alpha * raw_gain + (1.0 - alpha) * self._utt_gain
            gain = float(self._utt_gain) if self._utt_gain is not None else 1.0
            ramp_n = min(240, y.size)
            if ramp_n > 1 and abs(gain - self._last_gain) > 1e-4:
                y[:ramp_n] *= np.linspace(self._last_gain, gain, num=ramp_n, dtype=np.float32)
                if ramp_n < y.size:
                    y[ramp_n:] *= gain
            else:
                y = y * gain
            self._last_gain = gain
            # Gentle downward expander on silent/breath floor (< -40 dBFS) to silence Mimi codec hiss
            win_g = max(160, int(round(self.sr * 0.020)))  # 20 ms windows
            if y.size >= win_g:
                n_w = (y.size + win_g - 1) // win_g
                w_gains = np.ones(n_w, dtype=np.float32)
                for wi in range(n_w):
                    seg = y[wi * win_g : min(y.size, (wi + 1) * win_g)]
                    w_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    if w_rms < 0.010:  # < -40 dBFS
                        # Smoothly ramp attenuation from 1.0 @ -40 dBFS down to 0.12 (-18 dB) @ <= -52 dBFS
                        w_gains[wi] = float(max(0.12, min(1.0, (w_rms / 0.010) ** 1.5)))
                if np.any(w_gains < 0.99):
                    centers = np.minimum(y.size - 1, (np.arange(n_w, dtype=np.float32) + 0.5) * win_g)
                    env = np.interp(np.arange(y.size, dtype=np.float32), centers, w_gains).astype(np.float32)
                    y = y * env
        else:
            active = y[np.abs(y) > 0.006]
            if active.size >= 240:
                cur_rms = float(np.sqrt(np.mean(active * active) + 1e-12))
                gain = min(4.8, max(0.45, target_rms / max(cur_rms, 1e-4)))
                y = y * gain

        # 4. Smooth soft-knee true-peak limiter at -1.0 dBFS (~0.891)
        ceil = 0.891
        over = np.abs(y) > (ceil * 0.80)
        if np.any(over):
            knee = ceil * 0.80
            head = ceil - knee
            mag = np.abs(y[over])
            compressed = knee + head * np.tanh((mag - knee) / max(head, 1e-6))
            y[over] = np.sign(y[over]) * compressed
        return np.clip(y, -0.95, 0.95).astype(np.float32)


def phase_stitch_clause(
    prev_tail: Optional[np.ndarray],
    new_wav: np.ndarray,
    *,
    crossfade_samples: int = 240,
    max_search_lag: int = 180,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Pitch-synchronous zero-repeat cross-correlation phase stitch across streamed clauses.

    Given `prev_tail` (already emitted at the end of the previous clause), searches `[0, max_search_lag]`
    in `new_wav` for the lag whose waveform segment best matches the phase & slope of `prev_tail`,
    continues right after the matched anchor (no repeated audio!), and applies a 2 ms C0/C1 raised-cosine
    bridge from `prev_tail[-1]` so boundary discontinuities vanish (<= -100 dB).
    """
    x = np.asarray(new_wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x, (prev_tail if prev_tail is not None else np.zeros(0, dtype=np.float32)), -120.0

    # Smooth 4 ms anti-click micro-fade on utterance start
    edge_n = min(96, x.size // 4)
    if prev_tail is None or prev_tail.size < 64 or x.size < crossfade_samples + max_search_lag + 32:
        y = x.copy()
        if edge_n > 0:
            fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, edge_n, dtype=np.float32)))
            y[:edge_n] *= fade_in
        next_tail = y[-crossfade_samples:].copy() if y.size >= crossfade_samples else y.copy()
        return y, next_tail, -90.0

    match_n = min(120, prev_tail.size, x.size // 4)
    tail_ref = prev_tail[-match_n:]
    tail_norm = float(np.linalg.norm(tail_ref)) + 1e-9

    # Search best phase-aligned lag inside [0, max_lag]
    max_lag = min(max_search_lag, x.size - match_n - 96)
    best_lag = 0
    best_corr = -2.0
    if tail_norm > 1e-4 and max_lag > 0:
        for lag in range(0, max_lag + 1, 2):
            seg = x[lag : lag + match_n]
            seg_norm = float(np.linalg.norm(seg)) + 1e-9
            c = float(np.dot(tail_ref, seg)) / (tail_norm * seg_norm)
            if c > best_corr:
                best_corr = c
                best_lag = lag

    # Continue immediately after the matched phase window (zero repetition!)
    start_idx = best_lag + match_n if (best_corr > 0.25 and best_lag + match_n < x.size - 96) else best_lag
    aligned = x[start_idx:].copy()

    # Exact C0/C1 2 ms raised-cosine bridge from prev_tail[-1] -> aligned[0]
    bridge_n = min(48, aligned.size // 4)
    prev_end = float(prev_tail[-1])
    if bridge_n > 2:
        err0 = prev_end - float(aligned[0])
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, bridge_n, dtype=np.float32)))
        aligned[:bridge_n] += np.float32(err0) * ramp

    # Measure residual boundary jump right against prev_tail[-1]
    seam_jump = abs(float(aligned[0]) - prev_end)
    seam_db = 20.0 * math.log10(max(seam_jump, 1e-6))

    next_tail = aligned[-crossfade_samples:].copy() if aligned.size >= crossfade_samples else aligned.copy()
    return aligned, next_tail, seam_db


def trim_clause_silence(wav: np.ndarray, sr: int = PLAY_SR, pad_ms: float = 28.0) -> np.ndarray:
    """Trim excessive leading/trailing dead air from Kokoro clause outputs for tighter conversational flow."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < int(0.10 * sr):
        return x
    active = np.where(np.abs(x) > 0.004)[0]
    if active.size == 0:
        return x
    pad = int(sr * pad_ms / 1000.0)
    s = max(0, int(active[0]) - pad)
    e = min(x.size, int(active[-1]) + pad)
    return x[s:e].copy()


# ---------------------------------------------------------------------------
# v5.0 Dynamic Neural Prosody, Proactive Chimes & Sub-Clause Streaming Helpers
# ---------------------------------------------------------------------------

_EMPATHY_RE = re.compile(r"\b(?:sorry|apologize|unfortunately|careful|my mistake|bad news)\b", re.IGNORECASE)
_UPBEAT_RE = re.compile(r"\b(?:great|awesome|congratulations|congrats|amazing|fantastic|wonderful|nice)\b", re.IGNORECASE)
_DATE_COMMA_GUARD_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClauseProsodyProfile:
    """Per-clause neural prosody modulation deltas applied BEFORE iSTFTNet vocoding (v5.0)."""

    mood: str = "natural"
    pitch_delta_st: float = 0.0
    variance_mult: float = 1.0
    speed_mult: float = 1.0
    energy_mult: float = 1.0


def infer_clause_prosody(
    text: str,
    *,
    role: str = "assistant",
    user_pace_bias: float = 0.0,
) -> ClauseProsodyProfile:
    """Infer natural conversational neural prosody deltas from clause text & delivery role."""
    s = str(text or "").strip()
    pace_bias = max(-0.06, min(0.06, float(user_pace_bias)))

    if role == "proactive_urgent":
        return ClauseProsodyProfile(
            mood="alert",
            pitch_delta_st=0.55,
            variance_mult=1.18,
            speed_mult=1.03 + pace_bias,
            energy_mult=1.05,
        )
    if role == "proactive_normal":
        return ClauseProsodyProfile(
            mood="briefing",
            pitch_delta_st=-0.20,
            variance_mult=1.05,
            speed_mult=1.00 + pace_bias,
            energy_mult=0.98,
        )
    if _EMPATHY_RE.search(s):
        return ClauseProsodyProfile(
            mood="warm_empathetic",
            pitch_delta_st=-0.45,
            variance_mult=0.92,
            speed_mult=0.95 + pace_bias,
            energy_mult=0.94,
        )
    if s.endswith("!") or _UPBEAT_RE.search(s):
        return ClauseProsodyProfile(
            mood="upbeat",
            pitch_delta_st=0.45,
            variance_mult=1.22,
            speed_mult=1.04 + pace_bias,
            energy_mult=1.05,
        )
    if s.endswith("?") or s.endswith("？"):
        return ClauseProsodyProfile(
            mood="inquisitive",
            pitch_delta_st=0.25,
            variance_mult=1.16,
            speed_mult=1.01 + pace_bias,
            energy_mult=1.01,
        )
    return ClauseProsodyProfile(
        mood="natural",
        pitch_delta_st=0.0,
        variance_mult=1.0,
        speed_mult=1.0 + pace_bias,
        energy_mult=1.0,
    )


def generate_notification_chime(kind: str = "urgent", sr: int = PLAY_SR) -> np.ndarray:
    """Synthesize a soft, non-startling studio chime cue for v5 proactive reminders & agent completions."""
    if kind == "urgent":
        # Warm two-tone harmonic bell: C5 (523.25 Hz) -> G5 (783.99 Hz), ~175 ms total
        notes = [(523.25, 0.080, 0.095), (783.99, 0.095, 0.105)]
    else:
        # Subtle single soft briefing ping: A4 (440 Hz), ~120 ms
        notes = [(440.0, 0.120, 0.065)]
    parts: List[np.ndarray] = []
    for freq, dur_s, amp in notes:
        n = max(16, int(round(dur_s * sr)))
        t = np.arange(n, dtype=np.float32) / float(sr)
        att = min(int(0.008 * sr), n // 4)
        env = np.exp(-t * 22.0).astype(np.float32)
        if att > 1:
            env[:att] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, att, dtype=np.float32)))
        tone = (
            np.sin(2.0 * math.pi * freq * t)
            + 0.22 * np.sin(2.0 * math.pi * (2.0 * freq) * t)
        ).astype(np.float32)
        parts.append((amp * env * tone).astype(np.float32))
    # Add 40 ms clean breath gap before speech starts
    parts.append(np.zeros(int(0.040 * sr), dtype=np.float32))
    return np.concatenate(parts, axis=0)


def split_subclauses_for_streaming(text: str, *, max_words: int = 9) -> List[str]:
    """Split a long spoken clause into natural prosodic sub-phrases for ultra-low TTFA streaming.

    Never splits short sentences (`<= max_words`), dates (`July 20, 2026`), or digit commas (`2,450`).
    """
    s = str(text or "").strip()
    if not s:
        return []
    words = s.split()
    if len(words) <= max_words:
        return [s]

    out: List[str] = []
    cur: List[str] = []
    for i, tok in enumerate(words):
        cur.append(tok)
        rem = len(words) - (i + 1)
        if rem < 3 or len(cur) < 5:
            continue
        cur_txt = " ".join(cur)
        # Split on non-date, non-numeric comma / semicolon / em-dash
        if tok.endswith((",", ";", "—")) and not _DATE_COMMA_GUARD_RE.search(cur_txt[:-1]):
            out.append(cur_txt)
            cur = []
            continue
        # Or split cleanly right before a natural conjunction once >= 6 words are buffered
        next_tok = words[i + 1].lower().strip(",;.") if i + 1 < len(words) else ""
        if len(cur) >= 6 and next_tok in ("and", "but", "while", "because", "which", "whereas", "with"):
            out.append(cur_txt)
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out or [s]


# ---------------------------------------------------------------------------
# Native Neural Kokoro-82M Studio Engine (Phase Continuity + F0 Pitch Control)
# ---------------------------------------------------------------------------


class StudioKokoroVoiceEngine:
    """Native neural phase-continuous + pitch-controlled multilingual Kokoro-82M engine (0 MB extra VRAM).

    Hooks directly into `KModel.forward_with_tokens` to manipulate:
      - `F0_pred`: exact semitone shift + pitch variance (expressiveness) + natural question/statement contour
      - `N_pred`: neural vocal energy/presence
      - `SineGen`: exact continuous harmonic phase carried across streamed clauses
      - `ref_s`: dynamic speaker timbre blending (e.g. `am_echo:0.55+am_michael:0.45`)
    """

    def __init__(
        self,
        *,
        voice: str = "af_heart",
        hindi_voice: str = "hf_alpha",
        preset: str = "studio_warm",
        speed: Optional[float] = None,
        pitch_semitones: Optional[float] = None,
        pitch_variance: Optional[float] = None,
        phase_continuity: bool = True,
        mastering_enabled: bool = True,
        indic_engine: Optional[Any] = None,
        use_svara_for_english: bool = False,
    ) -> None:
        from kokoro import KModel, KPipeline  # type: ignore

        self._lock = threading.Lock()
        self.indic_engine = indic_engine
        self.use_svara_for_english = bool(use_svara_for_english)
        self.state = VoiceControlState(
            voice=voice,
            hindi_voice=hindi_voice,
            phase_continuity=phase_continuity,
            mastering_enabled=mastering_enabled,
            preset_name=preset,
        )
        if preset in VOICE_PRESETS:
            p = VOICE_PRESETS[preset]
            # Only override voice from preset if user left default voice unchanged
            if voice == "af_heart" and preset != "default":
                self.state.voice = str(p["voice"])
            self.state.speed = float(p["speed"])
            self.state.pitch_semitones = float(p["pitch_semitones"])
            self.state.pitch_variance = float(p["pitch_variance"])
            self.state.energy_scale = float(p["energy_scale"])
            self.state.warmth_db = float(p["warmth_db"])
            self.state.presence_db = float(p["presence_db"])
        if speed is not None:
            self.state.speed = float(speed)
        if pitch_semitones is not None:
            self.state.pitch_semitones = float(pitch_semitones)
        if pitch_variance is not None:
            self.state.pitch_variance = float(pitch_variance)
        self.state.clamp()

        # Load single 82M Kokoro model once and use lightweight model=False G2P pipelines (single-pass decode!)
        self.model = KModel(repo_id="hexgrad/Kokoro-82M").eval()
        self._pipe_en = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
        self._pipes: Dict[str, Any] = {"en": self._pipe_en}
        self._voice_cache: Dict[str, torch.Tensor] = {}

        try:
            self._pipes["hi"] = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M", model=False)
        except Exception as exc:
            print(f"[StudioTTS] Hindi Kokoro pipeline unavailable ({exc}); will use macOS Lekha fallback.", flush=True)

        # Install native SineGen harmonic phase continuity!
        self._sg = self._install_phase_continuous_sinegen()
        self._harmonic_phase: Optional[torch.Tensor] = None
        self._prev_tail: Optional[np.ndarray] = None
        self._mastering = BroadcastMasteringChain(sr=PLAY_SR)
        self.last_seam_db: float = -90.0

        print(
            f"[StudioTTS] Ready | preset={self.state.preset_name} | voice={self.state.voice} | "
            f"hi={self.state.hindi_voice} | speed={self.state.speed:.2f}x | "
            f"pitch={self.state.pitch_semitones:+.1f}st (var={self.state.pitch_variance:.2f}) | "
            f"phase_cont={self.state.phase_continuity} | indic={type(self.indic_engine).__name__ if self.indic_engine is not None else 'legacy'}",
            flush=True,
        )

    def _install_phase_continuous_sinegen(self) -> Any:
        """Patch Kokoro's SineGen once to carry exact harmonic oscillator phase across streamed clauses."""
        sg = self.model.decoder.generator.m_source.l_sin_gen
        if getattr(sg, "_studio_pc_installed", False):
            return sg
        orig_f02sine = sg._f02sine
        sg._studio_phase_init = None
        sg._studio_phase_end = None
        sg._studio_pc_enabled = True

        def _f02sine_pc(f0_values: Any) -> Any:
            import torch

            if not getattr(sg, "_studio_pc_enabled", True):
                return orig_f02sine(f0_values)
            rad_values = (f0_values / sg.sampling_rate) % 1.0
            if sg._studio_phase_init is not None and sg._studio_phase_init.shape == (
                f0_values.shape[0],
                f0_values.shape[2],
            ):
                init_ph = sg._studio_phase_init.to(device=f0_values.device, dtype=f0_values.dtype)
            else:
                init_ph = torch.zeros(
                    (f0_values.shape[0], f0_values.shape[2]),
                    device=f0_values.device,
                    dtype=f0_values.dtype,
                )
            if not sg.flag_for_pulse:
                rad_low = torch.nn.functional.interpolate(
                    rad_values.transpose(1, 2),
                    scale_factor=1.0 / sg.upsample_scale,
                    mode="linear",
                ).transpose(1, 2)
                phase_cycles = torch.cumsum(rad_low * sg.upsample_scale, dim=1) + init_ph.unsqueeze(1)
                sg._studio_phase_end = (phase_cycles[:, -1, :] % 1.0).detach().cpu()
                phase_hi = torch.nn.functional.interpolate(
                    (phase_cycles * 2.0 * math.pi).transpose(1, 2),
                    scale_factor=sg.upsample_scale,
                    mode="linear",
                ).transpose(1, 2)
                return torch.sin(phase_hi)
            phase_cycles = torch.cumsum(rad_values, dim=1) + init_ph.unsqueeze(1)
            sg._studio_phase_end = (phase_cycles[:, -1, :] % 1.0).detach().cpu()
            return torch.cos(phase_cycles * 2.0 * math.pi)

        sg._f02sine = _f02sine_pc
        sg._studio_pc_installed = True
        return sg

    def reset_utterance_phase(self) -> None:
        """Reset harmonic phase + seam buffer at the start of a fresh assistant turn (or after barge-in)."""
        with self._lock:
            self._harmonic_phase = None
            self._prev_tail = None
            self._mastering.reset()
            if self.indic_engine is not None and hasattr(self.indic_engine, "reset_utterance_phase"):
                self.indic_engine.reset_utterance_phase()

    def apply_preset(self, preset_name: str) -> Dict[str, Any]:
        key = str(preset_name or "").strip().lower().replace(" ", "_").replace("-", "_")
        if key not in VOICE_PRESETS:
            return {"error": f"Unknown preset '{preset_name}'. Available: {list(VOICE_PRESETS.keys())}"}
        p = VOICE_PRESETS[key]
        with self._lock:
            self.state.preset_name = key
            self.state.voice = str(p["voice"])
            self.state.speed = float(p["speed"])
            self.state.pitch_semitones = float(p["pitch_semitones"])
            self.state.pitch_variance = float(p["pitch_variance"])
            self.state.energy_scale = float(p["energy_scale"])
            self.state.warmth_db = float(p["warmth_db"])
            self.state.presence_db = float(p["presence_db"])
            self.state.clamp()
            return {"updated": True, "voice_state": self.state.to_dict()}

    def update_controls(self, **kwargs: Any) -> Dict[str, Any]:
        """Live update pitch, expressiveness, speed, warmth, voice blend, or preset."""
        if kwargs.get("preset"):
            res = self.apply_preset(str(kwargs["preset"]))
            if "error" in res:
                return res
        with self._lock:
            if kwargs.get("reset"):
                self.state = VoiceControlState(voice=self.state.voice, hindi_voice=self.state.hindi_voice)
            if kwargs.get("voice"):
                self.state.voice = str(kwargs["voice"]).strip()
            if kwargs.get("hindi_voice"):
                self.state.hindi_voice = str(kwargs["hindi_voice"]).strip()
            if kwargs.get("speed") is not None:
                self.state.speed = float(kwargs["speed"])
            if kwargs.get("speed_delta") is not None:
                self.state.speed += float(kwargs["speed_delta"])
            if kwargs.get("pitch_semitones") is not None:
                self.state.pitch_semitones = float(kwargs["pitch_semitones"])
            if kwargs.get("pitch_delta") is not None:
                self.state.pitch_semitones += float(kwargs["pitch_delta"])
            if kwargs.get("pitch_variance") is not None:
                self.state.pitch_variance = float(kwargs["pitch_variance"])
            if kwargs.get("energy_scale") is not None:
                self.state.energy_scale = float(kwargs["energy_scale"])
            if kwargs.get("warmth_db") is not None:
                self.state.warmth_db = float(kwargs["warmth_db"])
            if kwargs.get("presence_db") is not None:
                self.state.presence_db = float(kwargs["presence_db"])
            if kwargs.get("phase_continuity") is not None:
                self.state.phase_continuity = bool(kwargs["phase_continuity"])
            self.state.clamp()
            return {"updated": True, "voice_state": self.state.to_dict()}

    def _load_blended_pack(self, pipe: Any, voice_spec: str) -> torch.Tensor:
        """Load a single voice pack or blend specs like `am_echo:0.55+am_michael:0.45` (cached)."""
        if voice_spec in self._voice_cache:
            return self._voice_cache[voice_spec]
        if "+" not in voice_spec:
            pack = pipe.load_voice(voice_spec)
            self._voice_cache[voice_spec] = pack
            return pack
        blended: Optional[torch.Tensor] = None
        w_sum = 0.0
        for raw_part in voice_spec.split("+"):
            part = raw_part.strip()
            if not part:
                continue
            if ":" in part:
                vname, wstr = part.split(":", 1)
                w = float(wstr.strip())
                vname = vname.strip()
            elif "*" in part:
                wstr, vname = part.split("*", 1)
                w = float(wstr.strip())
                vname = vname.strip()
            else:
                vname, w = part, 1.0
            vp = pipe.load_voice(vname)
            blended = vp * w if blended is None else blended + vp * w
            w_sum += w
        assert blended is not None and w_sum > 0.0
        pack = blended / w_sum
        self._voice_cache[voice_spec] = pack
        return pack

    def _neural_decode_phonemes(
        self,
        phonemes: str,
        pack: Any,
        *,
        speed: float,
        pitch_semitones: float,
        pitch_variance: float,
        energy_scale: float,
        is_question: bool,
        use_phase_continuity: bool,
    ) -> np.ndarray:
        """Direct Kokoro neural forward with F0 pitch/expressiveness control + SineGen harmonic phase carry."""
        import torch

        with torch.no_grad():
            return self._neural_decode_phonemes_inner(
                phonemes,
                pack,
                speed=speed,
                pitch_semitones=pitch_semitones,
                pitch_variance=pitch_variance,
                energy_scale=energy_scale,
                is_question=is_question,
                use_phase_continuity=use_phase_continuity,
            )

    def _neural_decode_phonemes_inner(
        self,
        phonemes: str,
        pack: Any,
        *,
        speed: float,
        pitch_semitones: float,
        pitch_variance: float,
        energy_scale: float,
        is_question: bool,
        use_phase_continuity: bool,
    ) -> np.ndarray:
        import torch

        m = self.model
        ids = [m.vocab[p] for p in phonemes if p in m.vocab]
        if not ids:
            return np.zeros(0, dtype=np.float32)
        if len(ids) > 510:
            ids = ids[:510]
        ref_s = pack[len(ids) - 1].to(m.device)
        if ref_s.ndim == 1:
            ref_s = ref_s.unsqueeze(0)
        input_ids = torch.LongTensor([[0, *ids, 0]]).to(m.device)

        input_lengths = torch.full((1,), input_ids.shape[-1], device=m.device, dtype=torch.long)
        text_mask = torch.arange(input_lengths.max(), device=m.device).unsqueeze(0)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))

        bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
        s_pros = ref_s[:, 128:]
        d = m.predictor.text_encoder(d_en, s_pros, input_lengths, text_mask)
        x, _ = m.predictor.lstm(d)
        duration = torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1) / float(speed)
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        if pred_dur.ndim == 0:
            pred_dur = pred_dur.unsqueeze(0)
        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=m.device), pred_dur)
        pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=m.device)
        pred_aln_trg[indices, torch.arange(indices.shape[0], device=m.device)] = 1.0
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = m.predictor.F0Ntrain(en, s_pros)

        # ── Native Neural Pitch & Expressiveness Control (BEFORE iSTFTNet!) ──
        voiced = F0_pred > 25.0
        if torch.any(voiced):
            f0 = F0_pred.clone()
            if abs(pitch_variance - 1.0) > 0.01:
                med = torch.median(f0[voiced])
                f0[voiced] = (med + (f0[voiced] - med) * float(pitch_variance)).clamp(min=45.0, max=600.0)
            if abs(pitch_semitones) > 0.01:
                ratio = 2.0 ** (float(pitch_semitones) / 12.0)
                f0[voiced] = (f0[voiced] * ratio).clamp(min=45.0, max=650.0)
            # Subtle natural interrogative lift on final 15% of voiced frames for questions
            if is_question and f0.shape[-1] >= 12:
                tail_n = max(4, int(f0.shape[-1] * 0.15))
                ramp = torch.linspace(1.0, 1.045, steps=tail_n, device=f0.device, dtype=f0.dtype)
                tail_slice = f0[:, -tail_n:]
                tail_v = tail_slice > 25.0
                tail_slice = torch.where(tail_v, (tail_slice * ramp.unsqueeze(0)).clamp(max=650.0), tail_slice)
                f0[:, -tail_n:] = tail_slice
            F0_pred = f0

        if abs(energy_scale - 1.0) > 0.01:
            N_pred = N_pred * float(energy_scale)

        t_en = m.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg

        # ── Native SineGen Harmonic Phase Continuity across streamed clauses ──
        self._sg._studio_pc_enabled = bool(use_phase_continuity)
        self._sg._studio_phase_init = self._harmonic_phase if use_phase_continuity else None
        audio = m.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
        if use_phase_continuity and self._sg._studio_phase_end is not None:
            self._harmonic_phase = self._sg._studio_phase_end
        self._sg._studio_phase_init = None

        return audio.detach().cpu().numpy().astype(np.float32).reshape(-1)

    @staticmethod
    def _synth_macos_voice(text: str, mac_voice: str, speed: float = 1.0) -> np.ndarray:
        wpm = int(round(185 * max(0.75, min(1.35, speed))))
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "utt.wav"
            subprocess.run(
                ["say", "-v", mac_voice, "-r", str(wpm), "-o", str(wav_path), "--data-format=LEF32@24000", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, _ = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav.astype(np.float32)

    def synthesize(
        self,
        text: str,
        role: str = "assistant",
        *,
        stitch_with_prev: bool = True,
        adaptive_prosody: bool = False,
        user_pace_bias: float = 0.0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Synthesize studio-grade 24 kHz audio with neural F0 pitch, harmonic phase continuity & mastering."""
        s = str(text or "").strip()
        if not s:
            return np.zeros(0, dtype=np.float32), []

        lang = detect_script_lang(s)
        is_q = s.endswith("?") or s.endswith("？")
        is_user = (role == "user")
        # v6.0 Route Indic languages (and optionally Indian English) to Svara-TTS 4-bit MLX!
        if (
            not is_user
            and self.indic_engine is not None
            and (lang in INDIC_LANG_SET or (self.use_svara_for_english and lang == "en"))
        ):
            return self.indic_engine.synthesize(
                s,
                lang_code=lang,
                role=role,
                stitch_with_prev=stitch_with_prev,
            )
        pros = (
            infer_clause_prosody(s, role=role, user_pace_bias=user_pace_bias)
            if (adaptive_prosody and not is_user)
            else ClauseProsodyProfile()
        )
        self.last_prosody_mood = pros.mood

        with self._lock:
            st = self.state
            voice_spec = st.hindi_voice if lang == "hi" else ("am_michael" if is_user else st.voice)
            speed = 1.02 if is_user else max(0.75, min(1.40, st.speed * pros.speed_mult))
            pitch_st = 0.0 if is_user else max(-6.0, min(6.0, st.pitch_semitones + pros.pitch_delta_st))
            pitch_var = 1.0 if is_user else max(0.65, min(1.55, st.pitch_variance * pros.variance_mult))
            energy = 1.0 if is_user else max(0.75, min(1.30, st.energy_scale * pros.energy_mult))
            use_pc = st.phase_continuity and (not is_user)
            use_master = st.mastering_enabled and (not is_user)
            warmth_db = st.warmth_db
            presence_db = st.presence_db
            target_dbfs = st.target_dbfs

            pipe = self._pipes.get(lang)
            if pipe is None and lang in ("ja", "zh"):
                try:
                    from kokoro import KPipeline  # type: ignore

                    lc = "j" if lang == "ja" else "z"
                    pipe = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M", model=False)
                    self._pipes[lang] = pipe
                    voice_spec = "jf_alpha" if lang == "ja" else "zf_xiaobei"
                except Exception:
                    pipe = None

            if pipe is not None:
                try:
                    pack = self._load_blended_pack(pipe, voice_spec)
                    # G2P-only pipeline (`model=False`) emits exact phoneme chunks with ZERO duplicate decode!
                    chunks: List[np.ndarray] = []
                    for res in pipe(s, voice=None, speed=speed):
                        ps = res.phonemes
                        if not ps:
                            continue
                        w = self._neural_decode_phonemes(
                            ps,
                            pack,
                            speed=speed,
                            pitch_semitones=pitch_st,
                            pitch_variance=pitch_var,
                            energy_scale=energy,
                            is_question=is_q,
                            use_phase_continuity=use_pc,
                        )
                        if w.size > 0:
                            chunks.append(w)
                    if chunks:
                        wav = np.concatenate(chunks, axis=0)
                    else:
                        wav = np.zeros(0, dtype=np.float32)
                except Exception as exc:
                    print(f"[StudioTTS] Neural decode fallback ({lang}): {exc}", flush=True)
                    wav = np.zeros(0, dtype=np.float32)
            else:
                mac_map = {"hi": "Lekha", "ta": "Vani"}
                if lang in mac_map:
                    try:
                        wav = self._synth_macos_voice(s, mac_map[lang], speed=speed)
                    except Exception as exc:
                        print(f"[StudioTTS] macOS {mac_map[lang]} error: {exc}", flush=True)
                        wav = np.zeros(0, dtype=np.float32)
                else:
                    wav = np.zeros(0, dtype=np.float32)

            if wav.size == 0:
                return wav, []

            if not is_user:
                wav = trim_clause_silence(wav, sr=PLAY_SR, pad_ms=26.0)
                if use_master:
                    wav = self._mastering.process(
                        wav,
                        warmth_db=warmth_db,
                        presence_db=presence_db,
                        target_dbfs=target_dbfs,
                    )
                if use_pc and stitch_with_prev:
                    wav, self._prev_tail, self.last_seam_db = phase_stitch_clause(
                        self._prev_tail, wav, crossfade_samples=220, max_search_lag=160
                    )
                else:
                    self._prev_tail = wav[-220:].copy() if wav.size >= 220 else wav.copy()

            return wav, []

    def synthesize_stream(
        self,
        text: str,
        role: str = "assistant",
        *,
        stitch_with_prev: bool = True,
        adaptive_prosody: bool = True,
        user_pace_bias: float = 0.0,
        emit_chime: bool = False,
        max_subclause_words: int = 9,
        cancel_check: Optional[Any] = None,
    ):
        """v5/v6 Streaming generator with continuous phase, adaptive prosody, proactive chime, and Svara Indic MLX."""
        s = str(text or "").strip()
        if not s:
            return
        if emit_chime and role in ("proactive_urgent", "proactive_normal"):
            chime = generate_notification_chime(
                "urgent" if role == "proactive_urgent" else "agent_done", sr=PLAY_SR
            )
            yield chime, {"kind": "chime", "role": role}

        lang = detect_script_lang(s)
        if (
            role != "user"
            and self.indic_engine is not None
            and (lang in INDIC_LANG_SET or (self.use_svara_for_english and lang == "en"))
        ):
            st = self.state
            for wav, meta in self.indic_engine.synthesize_stream(
                s,
                lang_code=lang,
                role=role,
                stitch_with_prev=stitch_with_prev,
                cancel_check=cancel_check,
                warmth_db=st.warmth_db,
                presence_db=st.presence_db,
                target_dbfs=st.target_dbfs,
            ):
                if cancel_check is not None and cancel_check():
                    break
                if wav.size > 0:
                    yield wav, meta
            return

        subclauses = split_subclauses_for_streaming(s, max_words=max_subclause_words)
        for idx, sub in enumerate(subclauses):
            if cancel_check is not None and cancel_check():
                break
            wav, _ = self.synthesize(
                sub,
                role=role,
                stitch_with_prev=(stitch_with_prev or idx > 0),
                adaptive_prosody=adaptive_prosody,
                user_pace_bias=user_pace_bias,
            )
            if wav.size > 0:
                yield wav, {
                    "kind": "speech",
                    "subclause_idx": idx,
                    "subclause_count": len(subclauses),
                    "mood": getattr(self, "last_prosody_mood", "natural"),
                    "seam_db": self.last_seam_db,
                }
