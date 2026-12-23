"""Comprehensive unit tests for v13 Semantic Full-Duplex Overlap & Floor Control.

Directly tests all three overlap scenarios in the same call:
  1. Talking Over Each Other (Both Sides Yield at Once) -> simultaneous-start collision,
     mutual-yield prompt ("Oh, go ahead."), user floor handoff ("You go first" -> resume),
     and consecutive-collision tie-breaking (never deadlocks).
  2. "Mm" (Keeps Talking After Hearing It) -> gentle micro-duck during probe, semantic
     BACKCHANNEL verdict restores gain to 1.0x seamlessly with ZERO pause/cancel.
  3. "Wait" (Pause First, Then Answer) -> mid-speech or short-cue semantic INTERRUPT
     triggers immediate non-destructive pause, preserves all overlap PCM (zero clipping),
     captures exact `heard_prefix` + `unspoken_remainder`, applies post-interrupt grace
     endpointing, and either answers the follow-up question or resumes if user says "go ahead".
"""

from __future__ import annotations

import numpy as np

from agents.duplex_overlap import (
    FullDuplexOverlapController,
    build_overlap_context_prefix,
)
from agents.multiturn_state import split_spoken_segments
from gemma4_versions import VERSION_SPECS, format_version_banner, resolve_version


def _voice_frame(amp: float = 0.08) -> np.ndarray:
    t = np.arange(512, dtype=np.float32) / 16000.0
    return (amp * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)


def _silent_frame() -> np.ndarray:
    return np.zeros(512, dtype=np.float32)


def test_v13_version_registry_and_banner() -> None:
    spec = resolve_version("v13")
    assert spec.tag == "v13"
    assert spec.semver == "13.0.0"
    assert spec.semantic_overlap_control is True
    assert spec.symbolic_world_model is True
    assert spec.async_escalation is True
    assert spec.speculative_listening is False
    assert "v13_semantic_overlap" in format_version_banner(spec)
    assert "v13" in VERSION_SPECS
    # v12 remains selectable without overlap control
    v12 = resolve_version("v12")
    assert v12.tag == "v12" and v12.semantic_overlap_control is False


def test_split_spoken_segments_exact_heard_and_unspoken_remainder() -> None:
    segs = [
        ("I just said three o'clock.", 0.60, 1.50),
        ("See you at the door.", 0.0, 1.20),
    ]
    heard, rem = split_spoken_segments(segs)
    assert heard.startswith("I just")
    assert "three o'clock." in rem
    assert "See you at the door." in rem

    ctx = build_overlap_context_prefix(heard, rem, is_collision=False)
    assert "[INTERRUPTED_AT:" in ctx
    assert "[UNSPOKEN_REMAINDER:" in ctx
    assert "three o'clock." in ctx


def test_overlap_scenario_2_mm_backchannel_keeps_talking_without_pause() -> None:
    """Scenario 2 ('Mm'): Assistant gently ducks, classifies BACKCHANNEL, restores gain, NEVER pauses."""
    calls = []

    def fake_classifier(pcm: np.ndarray):
        calls.append(pcm.size)
        return {"label": "BACKCHANNEL", "probs": {"B": 0.99, "I": 0.01, "Y": 0.0, "N": 0.0}, "latency_ms": 95.0}

    ctrl = FullDuplexOverlapController(classify_fn=fake_classifier)
    actions = []

    # 2 frames of ambient silence before user says "Mm"
    for _ in range(2):
        actions.append(
            ctrl.on_playback_frame(
                _silent_frame(),
                is_voice=False,
                frame_db=-65.0,
                bargein_wake_db=-32.0,
                speech_elapsed_sec=1.6,
            ).kind
        )

    # 8 frames (~256 ms) of "Mm" while assistant is speaking mid-turn (1.6s in)
    for _ in range(8):
        act = ctrl.on_playback_frame(
            _voice_frame(),
            is_voice=True,
            frame_db=-22.0,
            bargein_wake_db=-32.0,
            speech_elapsed_sec=1.6,
        )
        actions.append(act.kind)

    # 3 frames (~96 ms) of silence after "Mm" finishes
    final_act = None
    for _ in range(3):
        final_act = ctrl.on_playback_frame(
            _silent_frame(),
            is_voice=False,
            frame_db=-65.0,
            bargein_wake_db=-32.0,
            speech_elapsed_sec=1.9,
        )
        actions.append(final_act.kind)

    assert "DUCK" in actions
    assert "PAUSE_AND_LISTEN" not in actions
    assert final_act is not None and final_act.kind == "KEEP_TALKING"
    assert final_act.gain == 1.0
    assert ctrl.floor.backchannel_count == 1
    assert len(calls) == 1


def test_overlap_scenario_3_wait_pauses_first_then_answers() -> None:
    """Scenario 3 ('Wait'): Short or mid-speech 'Wait' pauses immediately, preserves PCM & adds grace window."""

    def fake_classifier(_pcm: np.ndarray):
        return {"label": "INTERRUPT", "probs": {"B": 0.01, "I": 0.99, "Y": 0.0, "N": 0.0}, "latency_ms": 99.0}

    # Case 3A: Short 'Wait,' (~224 ms) followed by brief pause before 'what time did you just say?'
    ctrl = FullDuplexOverlapController(classify_fn=fake_classifier)
    for _ in range(3):
        ctrl.on_playback_frame(_silent_frame(), is_voice=False, frame_db=-65.0, bargein_wake_db=-32.0, speech_elapsed_sec=1.5)
    for _ in range(7):
        act = ctrl.on_playback_frame(_voice_frame(), is_voice=True, frame_db=-20.0, bargein_wake_db=-32.0, speech_elapsed_sec=1.5)
        assert act.kind in ("NONE", "DUCK")

    pause_act = None
    for _ in range(3):
        pause_act = ctrl.on_playback_frame(_silent_frame(), is_voice=False, frame_db=-65.0, bargein_wake_db=-32.0, speech_elapsed_sec=1.8)
    assert pause_act is not None and pause_act.kind == "PAUSE_AND_LISTEN"
    assert pause_act.is_collision is False
    assert pause_act.overlap_pcm is not None and pause_act.overlap_pcm.size >= 7 * 512

    # Record pause snapshot & verify post-interrupt continuation grace window (>1000ms for short 'Wait,')
    ctrl.record_pause_snapshot("I just said", "three o'clock. See you at the door.", is_collision=False, paused_audio=True)
    assert ctrl.compute_endpoint_override_ms(speech_sec=0.35, base_endpoint_ms=576) >= 1050

    # User finishes full question 'Wait, what time did you just say?' (>1.6s) -> resolves to NONE (let LLM answer!)
    post = ctrl.resolve_post_pause_user_turn(np.ones(32000, dtype=np.float32), speech_sec=1.85)
    assert post.kind == "NONE"

    # Case 3B: Continuous 'Wait, what time...' triggers mid-speech probe at frame 9 (~288ms) -> immediate PAUSE!
    ctrl2 = FullDuplexOverlapController(classify_fn=fake_classifier)
    mid_pause = None
    for _ in range(10):
        act = ctrl2.on_playback_frame(_voice_frame(), is_voice=True, frame_db=-20.0, bargein_wake_db=-32.0, speech_elapsed_sec=1.5)
        if act.kind == "PAUSE_AND_LISTEN":
            mid_pause = act
            break
    assert mid_pause is not None and mid_pause.kind == "PAUSE_AND_LISTEN"


def test_overlap_scenario_1_collision_mutual_yield_and_tiebreak() -> None:
    """Scenario 1 (Talking Over Each Other): simultaneous start -> yield -> 'You go first' resumes & tie-breaks."""
    mode = ["YIELD"]

    def fake_classifier(_pcm: np.ndarray):
        lbl = mode[0]
        probs = {"B": 0.0, "I": 0.0, "Y": 0.0, "N": 0.0}
        probs[lbl[0]] = 0.92
        return {"label": lbl, "probs": probs, "latency_ms": 98.0}

    ctrl = FullDuplexOverlapController(classify_fn=fake_classifier)

    # 1. Simultaneous start @ 0.15s into assistant speech -> fast PAUSE_AND_LISTEN(is_collision=True) by frame 4
    col_act = None
    for _ in range(5):
        act = ctrl.on_playback_frame(
            _voice_frame(),
            is_voice=True,
            frame_db=-20.0,
            bargein_wake_db=-32.0,
            speech_elapsed_sec=0.15,
        )
        if act.kind == "PAUSE_AND_LISTEN":
            col_act = act
            break
    assert col_act is not None and col_act.is_collision is True

    # 2. User says "You go first" -> resolves directly to RESUME_PAUSED_AUDIO!
    ctrl.record_pause_snapshot("I", "just wanted to check the 3 PM slot.", is_collision=True, paused_audio=True, now=100.0)
    mode[0] = "YIELD"
    res = ctrl.resolve_post_pause_user_turn(_voice_frame(), speech_sec=0.75, now=101.0)
    assert res.kind == "RESUME_PAUSED_AUDIO"
    assert "[FLOOR_HANDOFF:" in res.context_prefix

    # 3. Both start "I..." and cut off silently -> collision #1 yields politely ('Oh, go ahead.'),
    #    collision #2 breaks the tie with RESUME_PAUSED_AUDIO (zero deadlock!).
    mode[0] = "BACKCHANNEL"
    ctrl.record_pause_snapshot("I", "had one quick update.", is_collision=True, paused_audio=True, now=200.0)
    res1 = ctrl.resolve_post_pause_user_turn(_voice_frame(), speech_sec=0.35, now=201.0)
    assert res1.kind == "YIELD_PROMPT"
    assert "go ahead" in res1.prompt_text.lower()

    ctrl.record_pause_snapshot("I", "had one quick update.", is_collision=True, paused_audio=True, now=203.0)
    res2 = ctrl.resolve_post_pause_user_turn(_voice_frame(), speech_sec=0.35, now=204.0)
    assert res2.kind == "RESUME_PAUSED_AUDIO"


def test_streaming_audio_player_pause_and_resume_preserves_queue() -> None:
    """Verify StreamingAudioPlayer non-destructive pause() -> silence -> resume() plays exact remainder."""
    import sys
    from pathlib import Path

    rel_root = Path(__file__).resolve().parent.parent / "release" / "gemma4-duplex-voice"
    if rel_root.exists() and str(rel_root) not in sys.path:
        sys.path.insert(0, str(rel_root))
    from audio.playback import StreamingAudioPlayer

    player = StreamingAudioPlayer()
    wav1 = np.full(24000, 0.2, dtype=np.float32)  # 1.0s
    wav2 = np.full(24000, 0.3, dtype=np.float32)  # 1.0s
    player.enqueue(wav1, "I just said three o'clock.")
    player.enqueue(wav2, "See you at the door.")

    # Play 0.5s (half of clause 1)
    blk = player.read_block(12000)
    assert float(np.max(np.abs(blk))) > 0.15

    heard, rem = player.pause()
    assert player.is_paused is True
    assert player.is_speaking is False
    assert heard != "" and "See you at the door." in rem

    # While paused, after fade tail drains, output is pure silence and played_samples stops advancing!
    _ = player.read_block(4800)  # fade tail
    sil = player.read_block(4800)
    assert float(np.max(np.abs(sil))) < 1e-6

    # Resume -> picks up exact remaining audio!
    assert player.resume() is True
    assert player.is_paused is False
    assert player.is_speaking is True
    resumed_blk = player.read_block(12000)
    assert float(np.max(np.abs(resumed_blk))) > 0.15
