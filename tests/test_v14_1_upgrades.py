"""Tests for v14.1 upgrades: Semantic EoT, Speculative TTS, MLX/Web UI server, and Streaming Realtime WS."""

from __future__ import annotations

import base64
import sys
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from agents.eot_detector import (
    SemanticEoTDetector,
    decide_turn_completeness,
    estimate_acoustic_completeness,
    score_speculative_draft_completeness,
)
from audio.speculative_tts import SpeculativeTTSBuffer, extract_first_speakable_clause


def test_model_driven_turn_completeness_decision_and_ws_pause_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # Incomplete / mid-sentence model probability -> WAIT
    d_wait = decide_turn_completeness(
        speech_ms=1400,
        silence_ms=520,
        in_turn_pauses=0,
        acoustic_score=0.55,
        model_prob_complete=0.28,
        patience="balanced",
    )
    assert d_wait.action == "WAIT"
    assert d_wait.suggested_extra_wait_ms >= 400

    # Complete question/command model probability -> COMMIT
    d_commit = decide_turn_completeness(
        speech_ms=1600,
        silence_ms=520,
        in_turn_pauses=0,
        acoustic_score=0.72,
        model_prob_complete=0.91,
        patience="balanced",
    )
    assert d_commit.action == "COMMIT"

    # Hard ceiling commits even if model unsure so call never hangs
    d_ceil = decide_turn_completeness(
        speech_ms=1600,
        silence_ms=1800,
        in_turn_pauses=0,
        acoustic_score=0.40,
        model_prob_complete=0.35,
        patience="balanced",
    )
    assert d_ceil.action == "COMMIT"
    assert d_ceil.reason == "max_silence_reached"

    # WebSocket /ws/voice pause_check integration test
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.delenv("VOICE_AGENT_API_KEY", raising=False)
    import cloud.server as srv

    with TestClient(srv.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            _ = ws.receive_json()  # ready
            pcm = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(8000) / 16000.0)).astype(np.float32)
            ws.send_bytes(pcm.tobytes())
            # Early short pause -> WAIT (keeps buffered audio!)
            ws.send_json({"type": "pause_check", "speech_ms": 250, "silence_ms": 480, "in_turn_pauses": 0, "patience": "balanced"})
            ev_wait = ws.receive_json()
            assert ev_wait["type"] == "eot_decision"
            assert ev_wait["action"] == "WAIT"

            # Extended max silence -> COMMIT and triggers turn automatically!
            ws.send_json({"type": "pause_check", "speech_ms": 1400, "silence_ms": 1700, "in_turn_pauses": 0, "patience": "balanced"})
            ev_com = ws.receive_json()
            assert ev_com["type"] == "eot_decision"
            assert ev_com["action"] == "COMMIT"
            seen_done = False
            for _ in range(10):
                msg = ws.receive()
                if msg.get("text"):
                    d = srv.json.loads(msg["text"])
                    if d.get("type") == "turn_done":
                        seen_done = True
                        break
            assert seen_done


def test_semantic_eot_shortens_complete_turns_and_holds_uncertain_turns() -> None:
    det = SemanticEoTDetector(fast_ep_frames=12, min_speech_frames_for_fast=18, enabled=True)

    # Falling energy contour (natural phrase end) + falling pitch sinusoid
    sr = 16000
    t = np.arange(int(sr * 0.48), dtype=np.float32) / float(sr)
    freq = np.linspace(210.0, 145.0, t.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    env = np.linspace(0.35, 0.08, t.size, dtype=np.float32)
    falling_pcm = (env * np.sin(phase)).astype(np.float32)
    falling_dbs = [-14.0, -14.5, -15.0, -16.0, -18.0, -21.0, -24.0, -27.0]

    ac_score = estimate_acoustic_completeness(falling_pcm, falling_dbs)
    assert ac_score >= 0.65

    # Case 1: High-confidence <TOOL ... /> speculative draft -> shortens 18 -> 12 frames (384 ms)
    dec_tool = det.evaluate(
        base_ep_frames=18,
        speech_frames=28,
        silence_frames=12,
        in_turn_pauses=0,
        recent_pcm=falling_pcm,
        recent_speech_dbs=falling_dbs,
        draft_text='<TOOL name="find_loads" args=\'{"origin": "Dallas"}\' />',
        drafted_tokens=9,
        draft_done=False,
    )
    assert dec_tool.recommended_ep_frames == 12
    assert dec_tool.should_commit_early is True
    assert dec_tool.reason == "high_conf_eot"

    # Case 2: Uncertain / hesitation speculative draft -> stays conservative (>= 20 frames)
    dec_uncertain = det.evaluate(
        base_ep_frames=18,
        speech_frames=28,
        silence_frames=12,
        in_turn_pauses=0,
        recent_pcm=falling_pcm,
        recent_speech_dbs=falling_dbs,
        draft_text="I'm sorry, I didn't quite catch that.",
        drafted_tokens=7,
        draft_done=False,
    )
    assert dec_uncertain.recommended_ep_frames >= 20
    assert dec_uncertain.should_commit_early is False
    assert dec_uncertain.reason == "draft_uncertain_hold"

    # Case 3: Mid-thought pause (in_turn_pauses > 0) -> stays at baseline
    dec_paused = det.evaluate(
        base_ep_frames=24,
        speech_frames=40,
        silence_frames=12,
        in_turn_pauses=1,
        recent_pcm=falling_pcm,
        recent_speech_dbs=falling_dbs,
        draft_text="The reefer load is two thousand eight hundred dollars.",
        drafted_tokens=10,
        draft_done=True,
    )
    assert dec_paused.recommended_ep_frames == 24
    assert dec_paused.should_commit_early is False

    # Case 4: Explicit user override_ms always wins
    dec_ovr = det.evaluate(
        base_ep_frames=18,
        speech_frames=28,
        silence_frames=12,
        override_ms=600,
    )
    assert dec_ovr.recommended_ep_frames == 18
    assert dec_ovr.should_commit_early is False
    assert score_speculative_draft_completeness("[IGNORE]", 2) < 0.2


def test_speculative_tts_buffer_hit_miss_and_cancel() -> None:
    # Clause extraction safety
    assert extract_first_speakable_clause('<TOOL name="get_time" /> One sec.') is None
    assert extract_first_speakable_clause("[IGNORE]") is None
    assert extract_first_speakable_clause("Sure, let me check that.") == "Sure, let me check that."
    assert extract_first_speakable_clause("The weather in Tokyo today is sunny ") == "The weather in Tokyo today is sunny"

    buf = SpeculativeTTSBuffer()
    sid, _ = buf.begin("The reefer load is ready.")

    def _fake_synth(text: str, cancel_check):
        for i in range(3):
            if cancel_check():
                break
            yield np.full(480, 0.1 * (i + 1), dtype=np.float32), {"subclause_idx": i}

    n = buf.run_synthesis(sid, _fake_synth)
    assert n == 3

    hit = buf.take_if_matching("  The   reefer load is ready. ")
    assert hit is not None
    chunks, synth_ms = hit
    assert len(chunks) == 3
    assert synth_ms >= 0.0
    assert buf.hits == 1

    # Mismatch cleanly discards buffer
    sid2, _ = buf.begin("First draft clause.")
    buf.run_synthesis(sid2, _fake_synth)
    assert buf.take_if_matching("Completely different clause.") is None
    assert buf.misses == 1

    # Cancel aborts mid-synthesis
    sid3, _ = buf.begin("Cancel me mid stream.")
    started = threading.Event()

    def _slow_synth(text: str, cancel_check):
        started.set()
        for _ in range(20):
            if cancel_check():
                return
            time.sleep(0.01)
            yield np.zeros(240, dtype=np.float32), {}

    t = threading.Thread(target=buf.run_synthesis, args=(sid3, _slow_synth), daemon=True)
    t.start()
    assert started.wait(timeout=1.0)
    buf.cancel()
    t.join(timeout=1.0)
    assert buf.cancels == 1
    assert buf.take_if_matching("Cancel me mid stream.") is None


def test_web_ui_profile_reload_and_streaming_realtime_server_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.delenv("VOICE_AGENT_API_KEY", raising=False)

    import cloud.server as srv

    with TestClient(srv.app) as client:
        # Upgraded v14 web UI checks
        html = client.get("/").text
        assert "Gemma 4 E4B v14" in html
        assert "ensureAudioContext" in html
        assert "stopAllPlayback" in html
        assert "AudioWorklet" in html
        assert "selProfile" in html

        # /readyz reports engine_backend + version
        rd = client.get("/readyz").json()
        assert rd["version"] == "14.0.0"
        assert rd["engine_backend"] == "mock"

        # Profile short-name reload works
        r_log = client.post("/v1/reload-tools", json={"profile": "logistics"})
        assert r_log.status_code == 200
        assert r_log.json()["profile"] == "freight_dispatch"

        r_asst = client.post("/v1/reload-tools", json={"profile": "assistant"})
        assert r_asst.status_code == 200

        # /ws/voice sends upgraded ready metadata and supports profile config switch + barge-in
        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["engine_backend"] == "mock"
            assert "world_model_rules" in ready

            ws.send_json({"type": "config", "profile": "logistics", "lang": "en", "tts": True})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["profile"] == "freight_dispatch"

            ws.send_json({"type": "barge_in"})
            assert ws.receive_json()["type"] == "barge_in_ack"

        # /v1/realtime streaming text+audio deltas & server_vad configuration
        with client.websocket_connect("/v1/realtime") as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["session"]["engine_backend"] == "mock"

            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "modalities": ["audio", "text"],
                        "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 256},
                    },
                }
            )
            upd = ws.receive_json()
            assert upd["type"] == "session.updated"
            assert upd["session"]["turn_detection"]["type"] == "server_vad"

            ws.send_json(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
                }
            )
            assert ws.receive_json()["type"] == "conversation.item.created"

            ws.send_json({"type": "response.create"})
            ev_types = []
            while True:
                ev = ws.receive_json()
                ev_types.append(ev["type"])
                if ev["type"] == "response.done":
                    assert ev["response"]["status"] == "completed"
                    assert ev["response"]["output_text"]
                    break
            assert "response.created" in ev_types
            assert "response.text.delta" in ev_types
            assert "response.audio.delta" in ev_types


def test_new_v14_1_modules_do_not_import_torch() -> None:
    import agents.eot_detector
    import audio.speculative_tts
    import cloud.gemma4_mlx_engine
    import gemma4_voice

    assert gemma4_voice.SemanticEoTDetector is agents.eot_detector.SemanticEoTDetector
    assert gemma4_voice.SpeculativeTTSBuffer is audio.speculative_tts.SpeculativeTTSBuffer
    assert hasattr(cloud.gemma4_mlx_engine, "Gemma4MlxVoiceEngine")
    # Note: torch may already be loaded if another test imported kokoro; verify our modules don't require it
    assert "torch" not in agents.eot_detector.__dict__
    assert "torch" not in audio.speculative_tts.__dict__
    assert "torch" not in cloud.gemma4_mlx_engine.__dict__
