"""v13 Semantic Full-Duplex Overlap & Floor Control Engine.

Handles all three natural human overlap dynamics in the same live voice call:
  1. Talking Over Each Other (Simultaneous-Start Collision + Mutual Yield & Tie-Breaking):
     When user and assistant start speaking at the same time (within `collision_window_sec`
     or while LLM is decoding its first clause), the assistant yields quickly via a
     non-destructive audio pause, remembers its deferred spoken/unspoken plan, and either:
       - Resumes cleanly if the user yields ("You go first", "Go ahead", "After you")
       - Politely yields once ("Go ahead.") on a brief mutual silent cutoff ("I..."),
         and breaks the tie on a second consecutive collision so neither side deadlocks
       - Yields completely and answers if the user takes the floor with a real utterance.
  2. Continuer / Backchannel ("Mm" — Keeps Talking After Hearing It):
     During mid-turn assistant speech, short overlapping voice triggers a subtle micro-duck
     (default 0.58x, never stopping playback) while buffering clean AEC audio. A fast
     semantic audio probe (~100 ms, zero extra weights on Gemma 4 E4B) distinguishes
     backchannels ("Mm", "Uh-huh", "Yeah", "Okay", "हाँ", "ஆமா") from interruptions:
     confirmed backchannels restore volume to 1.0x seamlessly without pausing playback,
     cancelling the LLM, or mutating the conversation KV cache.
  3. Interruptive Overlap ("Wait" — Pause First, Then Answer):
     Short interruptive cues ("Wait", "Hold on", "Stop", "Sorry?", "रुको", "நில்லு") or
     sustained user speech immediately trigger a non-destructive 16 ms cosine pause,
     preserve ALL overlap audio (never clipping the word "Wait"), capture BOTH the exact
     `heard_prefix` and `unspoken_remainder`, and apply a post-interrupt continuation grace
     window so "Wait, ... what time did you just say?" is captured as a single fluent turn.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from agents.background_worker import ToolAwareClauseParser, normalize_tool_args

OverlapLabel = Literal["BACKCHANNEL", "INTERRUPT", "YIELD", "NOISE"]
OverlapForkIntent = Literal["BACKCHANNEL", "ADDITIVE", "REPLACE_TOOL", "CANCEL_TOOL", "INTERRUPT", "NOISE"]
OverlapForkAction = Literal[
    "KEEP_TALKING",
    "KEEP_TALKING_AND_FORK",
    "REPLACE_TOOL",
    "CANCEL_TOOL",
    "HARD_INTERRUPT",
]

# Read-only, idempotent tools safe to pre-fetch speculatively mid-sentence before EoT
SAFE_PREFETCH_TOOLS = frozenset(
    {
        "check_weather",
        "world_fact",
        "web_search",
        "get_time",
        "latest_news",
        "currency_rate",
        "convert_units",
        "calculate",
    }
)
ActionKind = Literal[
    "NONE",
    "DUCK",
    "KEEP_TALKING",
    "PAUSE_AND_LISTEN",
    "RESUME_PAUSED_AUDIO",
    "YIELD_PROMPT",
]


@dataclass
class OverlapVerdict:
    label: OverlapLabel
    probs: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    source: str = "semantic"  # "semantic" | "collision" | "duration" | "silence"


@dataclass
class FloorState:
    """Tracks paused/interrupted assistant speech & simultaneous-start collision state."""

    collision_active: bool = False
    collision_count: int = 0
    last_collision_t: float = 0.0
    paused_audio: bool = False
    heard_prefix: str = ""
    unspoken_remainder: str = ""
    full_planned_text: str = ""
    turn_started_via_interrupt: bool = False
    turn_started_via_collision: bool = False
    backchannel_count: int = 0


@dataclass
class OverlapAction:
    kind: ActionKind = "NONE"
    gain: float = 1.0
    overlap_pcm: Optional[np.ndarray] = None
    verdict: Optional[OverlapVerdict] = None
    is_collision: bool = False
    extra_endpoint_ms: int = 0
    prompt_text: str = ""
    context_prefix: str = ""
    log_msg: str = ""


# Pluggable classifier signature: (pcm_16k) -> {"label": ..., "probs": ..., "latency_ms": ...}
OverlapClassifierFn = Callable[[np.ndarray], Dict[str, Any]]


def build_overlap_context_prefix(
    heard_prefix: str,
    unspoken_remainder: str,
    *,
    is_collision: bool = False,
    user_yielded: bool = False,
) -> str:
    """Build compact, high-signal turn grounding tags for Gemma 4 after an overlap pause."""
    parts: List[str] = []
    hp = " ".join(str(heard_prefix or "").strip().split())
    rem = " ".join(str(unspoken_remainder or "").strip().split())
    if is_collision and user_yielded:
        full_plan = f"{hp} {rem}".strip()
        if full_plan:
            parts.append(f'[FLOOR_HANDOFF: user yielded ("you go first"). Smoothly continue: "{full_plan[:220]}"]')
    elif is_collision:
        if hp or rem:
            parts.append(
                f'[SIMULTANEOUS_START: you started "{hp[:100]}", unspoken "{rem[:160]}". '
                "If user yielded ('you go first'/'go ahead'), resume your point; if user asked something new, answer them.]"
            )
    else:
        if hp:
            clean_hp = hp if hp.endswith("[interrupted]") else (hp.rstrip(".") + "... [interrupted]")
            parts.append(f'[INTERRUPTED_AT: "{clean_hp[:160]}"]')
        if rem:
            parts.append(f'[UNSPOKEN_REMAINDER: "{rem[:180]}"]')
    return " ".join(parts)


class FullDuplexOverlapController:
    """Frame-by-frame (32 ms @ 16 kHz) semantic full-duplex overlap & floor controller."""

    def __init__(
        self,
        classify_fn: Optional[OverlapClassifierFn] = None,
        *,
        frame_ms: float = 32.0,
        duck_start_frames: int = 3,           # ~96 ms -> subtle micro-duck (0.58x)
        duck_gain: float = 0.58,
        collision_window_sec: float = 0.90,   # simultaneous start window at beginning of assistant speech
        collision_pause_frames: int = 4,      # ~128 ms fast polite yield on simultaneous start
        mid_speech_probe_frames: int = 9,     # ~288 ms mid-overlap semantic check ("Wait" vs "Mm")
        short_end_silence_frames: int = 3,    # ~96 ms silence closes a short burst ("Mm" / "Wait")
        max_backchannel_frames: int = 19,     # ~608 ms continuous voice always escalates to INTERRUPT
        loud_override_margin_db: float = 10.0,
        interrupt_grace_endpoint_ms: int = 1050,
        collision_memory_ttl_sec: float = 12.0,
        pre_roll_frames: int = 6,             # ~192 ms pre-roll so word onset ("Mm"/"Wait") is never clipped
    ) -> None:
        self.classify_fn = classify_fn
        self.frame_ms = float(frame_ms)
        self.duck_start_frames = int(duck_start_frames)
        self.duck_gain = float(duck_gain)
        self.collision_window_sec = float(collision_window_sec)
        self.collision_pause_frames = int(collision_pause_frames)
        self.mid_speech_probe_frames = int(mid_speech_probe_frames)
        self.short_end_silence_frames = int(short_end_silence_frames)
        self.max_backchannel_frames = int(max_backchannel_frames)
        self.loud_override_margin_db = float(loud_override_margin_db)
        self.interrupt_grace_endpoint_ms = int(interrupt_grace_endpoint_ms)
        self.collision_memory_ttl_sec = float(collision_memory_ttl_sec)

        self.floor = FloorState()
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=max(1, int(pre_roll_frames)))
        self._overlap_frames: List[np.ndarray] = []
        self._voice_frames: int = 0
        self._silence_frames: int = 0
        self._is_ducked: bool = False
        self._mid_probed: bool = False
        self._mid_verdict: Optional[OverlapVerdict] = None

    @property
    def is_probing(self) -> bool:
        return self._voice_frames > 0

    @property
    def is_ducked(self) -> bool:
        return self._is_ducked

    def reset_probe(self) -> None:
        self._overlap_frames.clear()
        self._voice_frames = 0
        self._silence_frames = 0
        self._is_ducked = False
        self._mid_probed = False
        self._mid_verdict = None

    def note_assistant_plan(self, full_text: str) -> None:
        """Record the assistant's current planned text so collisions/pauses know what was deferred."""
        self.floor.full_planned_text = " ".join(str(full_text or "").strip().split())

    def note_assistant_turn_finished(self) -> None:
        """Reset transient pause/collision markers once an assistant reply plays to natural completion."""
        now = time.monotonic()
        self.floor.paused_audio = False
        self.floor.heard_prefix = ""
        self.floor.unspoken_remainder = ""
        self.floor.turn_started_via_interrupt = False
        self.floor.turn_started_via_collision = False
        if (now - self.floor.last_collision_t) > self.collision_memory_ttl_sec:
            self.floor.collision_active = False
            self.floor.collision_count = 0

    def record_pause_snapshot(
        self,
        heard_prefix: str,
        unspoken_remainder: str,
        *,
        is_collision: bool,
        paused_audio: bool,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        self.floor.heard_prefix = heard_prefix
        self.floor.unspoken_remainder = unspoken_remainder
        self.floor.paused_audio = bool(paused_audio)
        self.floor.turn_started_via_interrupt = not is_collision
        self.floor.turn_started_via_collision = bool(is_collision)
        if is_collision:
            if (t - self.floor.last_collision_t) > self.collision_memory_ttl_sec:
                self.floor.collision_count = 0
            self.floor.collision_active = True
            self.floor.collision_count += 1
            self.floor.last_collision_t = t

    def _run_classifier(self, pcm: np.ndarray) -> OverlapVerdict:
        if self.classify_fn is None:
            # Fallback acoustic-only heuristic when no semantic classifier is configured:
            # short (<420ms) clips lean BACKCHANNEL; longer clips lean INTERRUPT.
            dur_ms = (pcm.size / 16000.0) * 1000.0
            if dur_ms <= 420.0:
                return OverlapVerdict(
                    label="BACKCHANNEL",
                    probs={"B": 0.70, "I": 0.30, "Y": 0.0, "N": 0.0},
                    latency_ms=0.0,
                    source="duration",
                )
            return OverlapVerdict(
                label="INTERRUPT",
                probs={"B": 0.15, "I": 0.85, "Y": 0.0, "N": 0.0},
                latency_ms=0.0,
                source="duration",
            )
        raw = self.classify_fn(pcm)
        lbl = str(raw.get("label", "INTERRUPT")).upper()
        if lbl not in ("BACKCHANNEL", "INTERRUPT", "YIELD", "NOISE"):
            lbl = "INTERRUPT"
        return OverlapVerdict(
            label=lbl,  # type: ignore[arg-type]
            probs=dict(raw.get("probs") or {}),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            source="semantic",
        )

    def _collect_overlap_pcm(self) -> np.ndarray:
        if not self._overlap_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._overlap_frames).astype(np.float32, copy=False)

    def on_playback_frame(
        self,
        frame: np.ndarray,
        *,
        is_voice: bool,
        frame_db: float,
        bargein_wake_db: float,
        speech_elapsed_sec: float,
        llm_busy: bool = False,
        now: Optional[float] = None,
    ) -> OverlapAction:
        """Process one 32 ms AEC mic frame WHILE the assistant is speaking (and not yet in a user turn)."""
        _ = now
        if self._voice_frames == 0:
            self._pre_roll.append(frame)

        in_collision_window = bool(llm_busy) or (0.0 <= speech_elapsed_sec < self.collision_window_sec)

        if is_voice:
            if self._voice_frames == 0:
                # Seed overlap buffer with pre-roll so initial consonant ("W" in "Wait" / "M" in "Mm") is intact!
                self._overlap_frames = list(self._pre_roll)
                self._pre_roll.clear()
            else:
                self._overlap_frames.append(frame)
            self._voice_frames += 1
            self._silence_frames = 0

            # 1. Scenario 1: Simultaneous-Start Collision -> yield fast so we don't talk over each other!
            if in_collision_window and self._voice_frames >= self.collision_pause_frames:
                pcm = self._collect_overlap_pcm()
                verdict = OverlapVerdict(
                    label="INTERRUPT",
                    probs={"B": 0.0, "I": 1.0, "Y": 0.0, "N": 0.0},
                    latency_ms=0.0,
                    source="collision",
                )
                self.reset_probe()
                return OverlapAction(
                    kind="PAUSE_AND_LISTEN",
                    gain=1.0,
                    overlap_pcm=pcm,
                    verdict=verdict,
                    is_collision=True,
                    extra_endpoint_ms=700,
                    log_msg=(
                        f"[Overlap: COLLISION @ {speech_elapsed_sec*1000:.0f}ms] "
                        "Simultaneous start -> pausing & yielding floor..."
                    ),
                )

            # 2. Gentle micro-duck at ~96 ms (NEVER stops playback!) while we listen to distinguish Mm vs Wait
            if self._voice_frames == self.duck_start_frames and not self._is_ducked:
                self._is_ducked = True
                return OverlapAction(
                    kind="DUCK",
                    gain=self.duck_gain,
                    log_msg=f"[Overlap: PROBING] Soft duck {self.duck_gain:.2f}x (mic={frame_db:.1f} dBFS)",
                )

            # 3. Loud deliberate shout / sustained speech past max_backchannel_frames -> immediate PAUSE
            loud_interrupt = (
                frame_db >= (bargein_wake_db + self.loud_override_margin_db)
                and self._voice_frames >= self.mid_speech_probe_frames
            )
            if self._voice_frames >= self.max_backchannel_frames or loud_interrupt:
                pcm = self._collect_overlap_pcm()
                verdict = self._mid_verdict or OverlapVerdict(
                    label="INTERRUPT",
                    probs={"B": 0.0, "I": 1.0, "Y": 0.0, "N": 0.0},
                    latency_ms=0.0,
                    source="duration",
                )
                self.reset_probe()
                return OverlapAction(
                    kind="PAUSE_AND_LISTEN",
                    gain=1.0,
                    overlap_pcm=pcm,
                    verdict=verdict,
                    is_collision=False,
                    extra_endpoint_ms=0,
                    log_msg=(
                        f"[Overlap: INTERRUPT ({verdict.source}, {int(self._voice_frames * self.frame_ms) or int(pcm.size/16)}ms)] "
                        "Sustained speech -> paused playback & listening..."
                    ),
                )

            # 4. Scenario 2 vs 3 key discriminator: mid-speech semantic probe at ~288 ms!
            #    "Wait, what time..." -> INTERRUPT at ~288ms (+~95ms probe) -> PAUSE immediately!
            #    "Mmmm" / "Uh-huh"    -> BACKCHANNEL -> stay smoothly talking!
            if (
                not self._mid_probed
                and not llm_busy
                and self._voice_frames >= self.mid_speech_probe_frames
            ):
                self._mid_probed = True
                pcm = self._collect_overlap_pcm()
                verdict = self._run_classifier(pcm)
                self._mid_verdict = verdict
                if verdict.label == "INTERRUPT":
                    self.reset_probe()
                    p_i = verdict.probs.get("I", 0.0)
                    return OverlapAction(
                        kind="PAUSE_AND_LISTEN",
                        gain=1.0,
                        overlap_pcm=pcm,
                        verdict=verdict,
                        is_collision=False,
                        extra_endpoint_ms=self.interrupt_grace_endpoint_ms,
                        log_msg=(
                            f"[Overlap: INTERRUPT p={p_i:.2f} ({verdict.latency_ms:.0f}ms)] "
                            "Pause first, then answer -> listening..."
                        ),
                    )
                if verdict.label in ("BACKCHANNEL", "YIELD", "NOISE"):
                    # Keep talking! Gently keep or restore gain while waiting for burst to end
                    return OverlapAction(kind="NONE")

            return OverlapAction(kind="NONE")

        # Non-voice frame while we were probing a short overlapping burst!
        if self._voice_frames > 0:
            self._silence_frames += 1
            if self._silence_frames <= self.short_end_silence_frames:
                # Keep trailing tail frames in overlap_pcm so final syllable is intact
                self._overlap_frames.append(frame)
            if self._silence_frames < self.short_end_silence_frames:
                return OverlapAction(kind="NONE")

            # Short overlapping burst ended! Decide: "Mm" (KEEP_TALKING) vs "Wait" (PAUSE_AND_LISTEN)!
            pcm = self._collect_overlap_pcm()
            v_frames = self._voice_frames
            was_ducked = self._is_ducked
            if v_frames < self.duck_start_frames:
                # Ultra-short <96 ms blip -> ignore cleanly
                self.reset_probe()
                return OverlapAction(kind="KEEP_TALKING", gain=1.0) if was_ducked else OverlapAction(kind="NONE")

            verdict = self._mid_verdict if (self._mid_probed and self._mid_verdict is not None) else (
                self._run_classifier(pcm) if not llm_busy else OverlapVerdict(label="BACKCHANNEL", source="duration")
            )
            self.reset_probe()

            if verdict.label in ("BACKCHANNEL", "YIELD", "NOISE"):
                if verdict.label == "BACKCHANNEL":
                    self.floor.backchannel_count += 1
                p_b = verdict.probs.get("B", verdict.probs.get("Y", 0.0))
                return OverlapAction(
                    kind="KEEP_TALKING",
                    gain=1.0,
                    verdict=verdict,
                    log_msg=(
                        f"[Overlap: {verdict.label} p={p_b:.2f} ({verdict.latency_ms:.0f}ms)] "
                        "Keeping floor seamlessly (gain -> 1.0x)"
                    ),
                )

            # Short sharp "Wait" / "Hold on" / "Stop" / "Sorry?"!
            # Pause playback immediately AND open user turn with post-interrupt continuation grace window!
            p_i = verdict.probs.get("I", 0.0)
            return OverlapAction(
                kind="PAUSE_AND_LISTEN",
                gain=1.0,
                overlap_pcm=pcm,
                verdict=verdict,
                is_collision=in_collision_window,
                extra_endpoint_ms=self.interrupt_grace_endpoint_ms,
                log_msg=(
                    f"[Overlap: INTERRUPT p={p_i:.2f} ({verdict.latency_ms:.0f}ms)] "
                    "Short stop-cue ('Wait') -> paused playback & waiting for question..."
                ),
            )

        return OverlapAction(kind="NONE")

    def compute_endpoint_override_ms(
        self,
        speech_sec: float,
        base_endpoint_ms: int,
    ) -> int:
        """Apply post-interrupt continuation grace window for short 'Wait,' cues before a question."""
        if self.floor.turn_started_via_interrupt and speech_sec < 0.65:
            return max(base_endpoint_ms, self.interrupt_grace_endpoint_ms)
        if self.floor.turn_started_via_collision and speech_sec < 0.55:
            return max(base_endpoint_ms, 750)
        return base_endpoint_ms

    def resolve_post_pause_user_turn(
        self,
        user_pcm: np.ndarray,
        speech_sec: float,
        *,
        now: Optional[float] = None,
    ) -> OverlapAction:
        """Decide at user-turn endpoint whether to RESUME paused audio, YIELD, or let Gemma 4 answer.

        Handles:
          - User said "You go first" / "Go ahead" / "Keep going" after collision or "Wait" -> RESUME_PAUSED_AUDIO!
          - Both started "I..." and user cut off silently (<0.55s) ->
              * collision #1: YIELD_PROMPT ("Oh, go ahead.")
              * collision #2+: RESUME_PAUSED_AUDIO (tie-breaker — never deadlock!)
          - User asked a real question ("Wait, what time did you just say?") ->
              NONE (caller discards paused audio and runs Gemma 4 with `[INTERRUPTED_AT]` + `[UNSPOKEN_REMAINDER]`).
        """
        _ = now
        if not self.floor.paused_audio and not self.floor.turn_started_via_collision:
            return OverlapAction(kind="NONE")

        # Long utterances (>1.6s) are definitely real user turns taking the floor
        if speech_sec > 1.60:
            self.floor.collision_active = False
            self.floor.collision_count = 0
            return OverlapAction(kind="NONE")

        verdict = self._run_classifier(user_pcm)

        # Case A: User explicitly yielded the floor ("You go first", "Go ahead", "After you", "Keep going")
        if verdict.label == "YIELD":
            p_y = verdict.probs.get("Y", 0.0)
            ctx = build_overlap_context_prefix(
                self.floor.heard_prefix,
                self.floor.unspoken_remainder,
                is_collision=True,
                user_yielded=True,
            )
            self.floor.collision_active = False
            self.floor.collision_count = 0
            return OverlapAction(
                kind="RESUME_PAUSED_AUDIO",
                verdict=verdict,
                context_prefix=ctx,
                log_msg=(
                    f"[Overlap: YIELD p={p_y:.2f} ({verdict.latency_ms:.0f}ms)] "
                    "User yielded floor ('you go first') -> resuming assistant speech!"
                ),
            )

        # Case B: After a simultaneous-start collision, user cut off very briefly (<0.55s) and stayed quiet
        # (classic "I..." + mutual pause)
        if (
            self.floor.turn_started_via_collision
            and speech_sec <= 0.55
            and verdict.label in ("BACKCHANNEL", "NOISE")
        ):
            if self.floor.collision_count >= 2:
                # Break the tie cleanly so both sides don't keep yielding forever!
                ctx = build_overlap_context_prefix(
                    self.floor.heard_prefix,
                    self.floor.unspoken_remainder,
                    is_collision=True,
                    user_yielded=True,
                )
                self.floor.collision_count = 0
                self.floor.collision_active = False
                return OverlapAction(
                    kind="RESUME_PAUSED_AUDIO",
                    verdict=verdict,
                    context_prefix=ctx,
                    log_msg="[Overlap: COLLISION TIE-BREAK] Both yielded twice -> assistant smoothly resumes!",
                )
            return OverlapAction(
                kind="YIELD_PROMPT",
                verdict=verdict,
                prompt_text="Oh, go ahead.",
                log_msg="[Overlap: MUTUAL YIELD] Both cut off -> politely yielding ('Oh, go ahead.')",
            )

        # Case C: User asked a real question/command ("Wait, what time did you just say?") -> normal LLM reply
        self.floor.collision_active = False
        self.floor.collision_count = 0
        return OverlapAction(kind="NONE", verdict=verdict)


# ── v14.4 Dual-Lane Full-Duplex Overlap & Background Tool-Fork Router ──


@dataclass
class OverlapForkDecision:
    """Result of the detached Gemma 4 dual-lane overlap & background tool-fork probe."""

    intent: OverlapForkIntent = "INTERRUPT"
    action: OverlapForkAction = "HARD_INTERRUPT"
    heard_text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    duration_s: float = 0.0
    audio_tokens: int = 0
    rms_db: float = -60.0
    raw_output: str = ""


_ADDITIVE_CUES_RE = re.compile(
    r"^\s*(?:and\s+also|also|and\s+what\s+about|what\s+about|how\s+about|oh\s+and|plus|too\b|maybe\s+in\b|और\s+|அப்புறம்|மேலும்)",
    re.IGNORECASE,
)
_REPLACE_CUES_RE = re.compile(
    r"(?:\b(?:i\s+meant|instead\b|not\s+[a-z]+[\s,]+(?:check|try|make\s+it|use|do)|switch\s+(?:it|that)\s+to|change\s+(?:it|that)\s+to|badle|bajay|badhila|maathi)\b"
    r"|मेरा\s+मतलब|के\s+बजाय|के\s+बदले|नहीं\s+बल्कि|மாத்தி|பதிலா|இல்ல\s+இல்ல)",
    re.IGNORECASE,
)
_CANCEL_TOOL_CUES_RE = re.compile(
    r"(?:\b(?:cancel\s+(?:that|it|the\s+(?:search|check|lookup|weather|request))|never\s*mind\s+(?:checking|searching|looking)|forget\s+(?:checking|searching|that\s+lookup)|don'?t\s+(?:check|search|bother)|mat\s+(?:check|search|dhundo)|vendaam|venam)\b"
    r"|कैंसिल\s+कर|मत\s+(?:चेक|ढूंढ|सर्च)|छोड़ो\s+मत|கேன்சல்\s+பண்ண|பண்ண\s+(?:வேணாம்|வேண்டாம்)|(?:வேணாம்|வேண்டாம்)\s+அதை|தேடாதீங்க|டேடா)",
    re.IGNORECASE,
)
_FLOOR_STOP_RE = re.compile(
    r"(?:\b(?:wait|stop|hold\s+on|pause|shut\s+up|ruko|nillu|nillunga|niruthunga)\b"
    r"|रुको|बंद\s+करो|रुकिए|நில்லு|நில்லுங்க|நிறுத்து|நிறுத்துங்க|போதும்\s+நிறுத்து)",
    re.IGNORECASE,
)
_HARD_STOP_CUES_RE = re.compile(
    r"(?:\b(?:stop|hold\s+on|wait\s+a\s+sec|never\s*mind|forget\s+(?:that|it|about)|cancel|no\s+no|actually\s+no|shut\s+up|pause|ruko|chhodo|nillu|vidunga)\b"
    r"|रुको|बंद\s+करो|छोड़ो\s+जाने\s+दो|நில்லு|நிறுத்து|அதை\s+விடுங்க|வேற\s+கேள்வி)",
    re.IGNORECASE,
)


def build_tools_hint_line(task_mgr: Any, *, max_tools: int = 12) -> str:
    """Build a compact `name(arg1, arg2)` tool signature line for the detached overlap fork probe."""
    specs = getattr(task_mgr, "_specs", None)
    if not isinstance(specs, dict) or not specs:
        return "check_weather(location), world_fact(query), web_search(query), get_time(timezone), set_timer(duration_seconds, label), set_reminder(time, message)"
    parts: List[str] = []
    # Prioritize common fast voice tools first, then any profile-specific tools
    priority = (
        "check_weather",
        "world_fact",
        "web_search",
        "get_time",
        "set_timer",
        "set_reminder",
        "convert_units",
        "currency_rate",
        "calculate",
        "latest_news",
    )
    ordered = [n for n in priority if n in specs] + [n for n in specs.keys() if n not in priority]
    for name in ordered[:max_tools]:
        sp = specs.get(name)
        params = getattr(sp, "parameters", None)
        arg_names: List[str] = []
        if isinstance(params, dict):
            props = params.get("properties") if isinstance(params.get("properties"), dict) else params
            if isinstance(props, dict):
                arg_names = [str(k) for k in list(props.keys())[:3]]
        sig = f"{name}({', '.join(arg_names)})" if arg_names else f"{name}()"
        parts.append(sig)
    return ", ".join(parts)


def parse_overlap_fork_output(
    raw_text: str,
    *,
    available_tools: Optional[Sequence[str]] = None,
) -> OverlapForkDecision:
    """Parse structured `INTENT / HEARD / TOOL` output from the detached overlap fork probe."""
    txt = str(raw_text or "").strip()
    intent: OverlapForkIntent = "INTERRUPT"
    heard = ""
    tool_calls: List[Dict[str, Any]] = []
    avail_set = {str(t).strip().lower() for t in (available_tools or []) if str(t).strip()}

    def _extract_tagged_cmds(chunk: str) -> List[Dict[str, Any]]:
        p = ToolAwareClauseParser()
        _, c1 = p.feed(chunk)
        _, c2 = p.flush()
        return list(c1) + list(c2)

    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        m_int = re.match(r"^INTENT\s*:\s*([A-Za-z_]+)", s, re.IGNORECASE)
        if m_int:
            val = m_int.group(1).strip().upper()
            if val in ("BACKCHANNEL", "ADDITIVE", "REPLACE_TOOL", "CANCEL_TOOL", "INTERRUPT", "NOISE"):
                intent = val  # type: ignore[assignment]
            elif val in ("B", "CONTINUE"):
                intent = "BACKCHANNEL"
            elif val in ("A", "FORK"):
                intent = "ADDITIVE"
            elif val in ("REPLACE", "UPDATE_TOOL", "STEER"):
                intent = "REPLACE_TOOL"
            elif val in ("CANCEL", "ABORT_TOOL"):
                intent = "CANCEL_TOOL"
            elif val in ("N", "SILENCE"):
                intent = "NOISE"
            else:
                intent = "INTERRUPT"
            continue

        m_heard = re.match(r"^HEARD\s*:\s*(.*)$", s, re.IGNORECASE)
        if m_heard:
            heard = m_heard.group(1).strip().strip('"').strip("'")
            continue

        m_tool = re.match(r"^TOOL\s*:\s*(.*)$", s, re.IGNORECASE)
        if m_tool:
            rest = m_tool.group(1).strip()
            if not rest or rest.lower() in ("none", "null", "n/a", "-"):
                continue
            # First try XML / native call parser (`<TOOL .../>` or `call:name{...}`)
            parsed_cmds = _extract_tagged_cmds(rest)
            if parsed_cmds:
                for c in parsed_cmds:
                    cname = str(c.get("name") or "").strip()
                    if cname:
                        tool_calls.append(
                            {"action": "TOOL", "name": cname, "args": normalize_tool_args(cname, c.get("args") or {})}
                        )
                continue
            # Parse `tool_name {"k": "v"}` or `tool_name({"k": "v"})`
            m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*)?(\{.*\})(?:\s*\))?\s*$", rest)
            if m_call:
                cname = m_call.group(1).strip()
                raw_json = m_call.group(2).strip()
                args_obj: Any = {}
                try:
                    args_obj = json.loads(raw_json)
                except Exception:
                    try:
                        args_obj = json.loads(raw_json.replace("'", '"'))
                    except Exception:
                        args_obj = raw_json
                tool_calls.append({"action": "TOOL", "name": cname, "args": normalize_tool_args(cname, args_obj)})

    # Also catch any standalone XML/native tool tag emitted outside a `TOOL:` prefix
    if not tool_calls and ("<TOOL" in txt or "call:" in txt):
        for c in _extract_tagged_cmds(txt):
            cname = str(c.get("name") or "").strip()
            if cname:
                tool_calls.append(
                    {"action": "TOOL", "name": cname, "args": normalize_tool_args(cname, c.get("args") or {})}
                )

    # Filter unknown tool names if an allow-list was provided
    if avail_set and tool_calls:
        tool_calls = [c for c in tool_calls if str(c.get("name", "")).lower() in avail_set]

    # Guardrails:
    # 1. Mid-flight tool replacement ("oh wait, I meant Kochi instead") -> REPLACE_TOOL when a replacement call is present
    if intent == "REPLACE_TOOL" and tool_calls:
        pass
    elif tool_calls and heard and _REPLACE_CUES_RE.search(heard):
        intent = "REPLACE_TOOL"
    # 2. Explicit floor-stop words ("wait", "stop", "hold on") without a tool-cancel cue ALWAYS hard-interrupt
    elif heard and _FLOOR_STOP_RE.search(heard) and not _CANCEL_TOOL_CUES_RE.search(heard):
        intent = "INTERRUPT"
        tool_calls = []
    # 3. Explicit tool cancellation ("cancel that lookup" / "don't check that" / Hindi / Tamil cancel cues) -> CANCEL_TOOL
    elif intent == "CANCEL_TOOL" or (heard and _CANCEL_TOOL_CUES_RE.search(heard) and not _REPLACE_CUES_RE.search(heard)):
        intent = "CANCEL_TOOL"
        tool_calls = []
    # 4. Other hard-stop cues ("never mind", "forget it", "no no") override to INTERRUPT
    elif heard and _HARD_STOP_CUES_RE.search(heard):
        intent = "INTERRUPT"
        tool_calls = []
    # 4. Pure noise / inaudible -> keep talking without interrupting
    # Preserve explicit INTERRUPT / BACKCHANNEL / CANCEL_TOOL if early-stopped before HEARD
    elif (
        intent == "NOISE"
        or (not heard and not tool_calls and intent not in ("INTERRUPT", "BACKCHANNEL", "CANCEL_TOOL"))
        or heard.lower() in ("[inaudible]", "inaudible", "none")
    ):
        intent = "NOISE"
        tool_calls = []
    # 5. If model emitted a valid tool call on an additive phrase (e.g. "and also New Delhi"), ensure ADDITIVE
    elif tool_calls and intent != "INTERRUPT" and (intent == "ADDITIVE" or _ADDITIVE_CUES_RE.search(heard)):
        intent = "ADDITIVE"

    if intent in ("BACKCHANNEL", "NOISE"):
        action: OverlapForkAction = "KEEP_TALKING"
    elif intent == "ADDITIVE":
        action = "KEEP_TALKING_AND_FORK"
    elif intent == "REPLACE_TOOL" and tool_calls:
        action = "REPLACE_TOOL"
    elif intent == "CANCEL_TOOL":
        action = "CANCEL_TOOL"
        tool_calls = []
    else:
        action = "HARD_INTERRUPT"
        tool_calls = []

    return OverlapForkDecision(
        intent=intent,
        action=action,
        heard_text=heard,
        tool_calls=tool_calls,
        raw_output=txt,
    )


def parse_prefetch_tool_output(
    raw_text: str,
    *,
    available_tools: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Parse zero-side-effect read-only tool calls from the mid-sentence anticipatory pre-fetch probe."""
    txt = str(raw_text or "").strip()
    if not txt or txt.upper() == "NONE":
        return []
    avail_set = {str(t).strip().lower() for t in (available_tools or []) if str(t).strip()}
    allowed = (avail_set & SAFE_PREFETCH_TOOLS) if avail_set else set(SAFE_PREFETCH_TOOLS)
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def _add(cname: str, args_obj: Any) -> None:
        key_name = cname.strip().lower()
        if not key_name or key_name not in allowed:
            return
        norm = normalize_tool_args(cname.strip(), args_obj)
        sig = f"{key_name}:{json.dumps(norm, sort_keys=True)}"
        if sig in seen:
            return
        seen.add(sig)
        out.append({"action": "TOOL", "name": cname.strip(), "args": norm})

    for line in txt.splitlines():
        s = line.strip()
        if not s or s.upper() == "NONE":
            continue
        m_tool = re.match(r"^TOOL\s*:\s*(.*)$", s, re.IGNORECASE)
        body = m_tool.group(1).strip() if m_tool else s
        if not body or body.lower() in ("none", "null", "n/a"):
            continue
        p = ToolAwareClauseParser()
        _, c1 = p.feed(body)
        _, c2 = p.flush()
        tagged = list(c1) + list(c2)
        if tagged:
            for c in tagged:
                _add(str(c.get("name") or ""), c.get("args") or {})
            continue
        m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*)?(\{.*\})(?:\s*\))?\s*$", body)
        if m_call:
            cname = m_call.group(1).strip()
            raw_j = m_call.group(2).strip()
            try:
                args_obj: Any = json.loads(raw_j)
            except Exception:
                try:
                    args_obj = json.loads(raw_j.replace("'", '"'))
                except Exception:
                    args_obj = raw_j
            _add(cname, args_obj)
    return out


_ENTITY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "uk": ("uk", "u.k.", "united kingdom", "britain", "great britain"),
    "u.k.": ("uk", "u.k.", "united kingdom", "britain", "great britain"),
    "united kingdom": ("uk", "u.k.", "united kingdom", "britain", "great britain"),
    "us": ("us", "u.s.", "usa", "united states", "america"),
    "usa": ("us", "u.s.", "usa", "united states", "america"),
    "united states": ("us", "u.s.", "usa", "united states", "america"),
    "uae": ("uae", "united arab emirates"),
    "united arab emirates": ("uae", "united arab emirates"),
}

_COMPOUND_FACT_RE = re.compile(
    r"\b(?P<role>(?:current\s+)?(?:prime\s+minister|chief\s+minister|president|governor|mayor|capital|population|ceo|leader))\s+"
    r"(?:of|for)\s+"
    r"(?P<a>(?:the\s+)?[A-Za-z][A-Za-z.\s]{1,26}?)\s+"
    r"(?:and|&|as\s+well\s+as)\s+"
    r"(?P<b>(?:the\s+)?[A-Za-z][A-Za-z.\s]{1,26}?)"
    r"(?=\s*(?:[?.!,]|$|\b(?:right\s+now|currently|today|now|please)\b))",
    re.IGNORECASE,
)

_COMPOUND_WEATHER_RE = re.compile(
    r"\b(?:weather|temperature|forecast)\s+(?:in|for|at)\s+"
    r"(?P<a>[A-Za-z][A-Za-z.\s]{1,24}?)\s+"
    r"(?:and|&)\s+"
    r"(?P<b>[A-Za-z][A-Za-z.\s]{1,24}?)"
    r"(?=\s*(?:[?.!,]|$|\b(?:right\s+now|currently|today|tomorrow|now|please)\b))",
    re.IGNORECASE,
)

_COMPOUND_TIME_RE = re.compile(
    r"\btime\s+(?:in|at)\s+"
    r"(?P<a>[A-Za-z][A-Za-z.\s]{1,24}?)\s+"
    r"(?:and|&)\s+"
    r"(?P<b>[A-Za-z][A-Za-z.\s]{1,24}?)"
    r"(?=\s*(?:[?.!,]|$|\b(?:right\s+now|currently|now|please)\b))",
    re.IGNORECASE,
)


def _clean_entity(raw: str) -> str:
    s = " ".join(str(raw or "").strip().strip(".,?!\"'").split())
    s = re.sub(r"^(?:the|in|of|for)\s+", "", s, flags=re.IGNORECASE).strip()
    return s


def _entity_already_queried(entity: str, dispatched_texts: Sequence[str]) -> bool:
    ent_l = _clean_entity(entity).lower()
    if not ent_l:
        return True
    forms = _ENTITY_ALIASES.get(ent_l, (ent_l,))
    for txt in dispatched_texts:
        tl = txt.lower()
        for f in forms:
            if re.search(rf"\b{re.escape(f)}\b", tl):
                return True
    return False


def detect_missing_compound_tool_calls(
    heard_text: str,
    dispatched_calls: Sequence[Dict[str, Any]],
    *,
    available_tools: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Detect a dropped second entity in a compound single-turn question (e.g. 'PM of UK and Canada').

    When Gemma 4 emits only 1 tool call for a 2-entity question, returns the missing companion
    read-only tool call(s) so both entities run in parallel and coalesce into one reply.
    """
    txt = " ".join(str(heard_text or "").strip().split())
    if not txt or not dispatched_calls:
        return []
    avail_set = {str(t).strip().lower() for t in (available_tools or []) if str(t).strip()}
    by_tool: Dict[str, List[str]] = {}
    for c in dispatched_calls:
        if not isinstance(c, dict):
            continue
        nm = str(c.get("name") or "").strip().lower()
        args = c.get("args") or {}
        if nm:
            by_tool.setdefault(nm, []).append(json.dumps(args, ensure_ascii=False))

    missing: List[Dict[str, Any]] = []

    if "world_fact" in by_tool and (not avail_set or "world_fact" in avail_set):
        m = _COMPOUND_FACT_RE.search(txt)
        if m:
            role = " ".join(m.group("role").split())
            if not role.lower().startswith("current "):
                role = f"current {role}"
            for grp in ("a", "b"):
                ent = _clean_entity(m.group(grp))
                if ent and len(ent.split()) <= 4 and not _entity_already_queried(ent, by_tool["world_fact"]):
                    missing.append(
                        {"action": "TOOL", "name": "world_fact", "args": {"query": f"{role} of {ent}"}}
                    )

    if "check_weather" in by_tool and (not avail_set or "check_weather" in avail_set):
        m = _COMPOUND_WEATHER_RE.search(txt)
        if m:
            for grp in ("a", "b"):
                ent = _clean_entity(m.group(grp))
                if ent and len(ent.split()) <= 3 and not _entity_already_queried(ent, by_tool["check_weather"]):
                    missing.append({"action": "TOOL", "name": "check_weather", "args": {"location": ent}})

    if "get_time" in by_tool and (not avail_set or "get_time" in avail_set):
        m = _COMPOUND_TIME_RE.search(txt)
        if m:
            for grp in ("a", "b"):
                ent = _clean_entity(m.group(grp))
                if ent and len(ent.split()) <= 3 and not _entity_already_queried(ent, by_tool["get_time"]):
                    missing.append({"action": "TOOL", "name": "get_time", "args": {"timezone": ent}})

    return missing
