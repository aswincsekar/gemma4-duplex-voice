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


def test_tool_arg_normalization_unwraps_raw_and_xml_attrs() -> None:
    from agents.background_worker import ToolAwareClauseParser, normalize_tool_args

    # Bare string args previously became {"raw": "..."} and broke web_search
    p = ToolAwareClauseParser()
    _, cmds1 = p.feed('<TOOL name="web_search" args="capital of Maharashtra" />')
    assert len(cmds1) == 1
    assert cmds1[0]["name"] == "web_search"
    assert cmds1[0]["args"]["query"] == "capital of Maharashtra"

    # XML-style attribute args without args='{...}'
    p2 = ToolAwareClauseParser()
    _, cmds2 = p2.feed('<TOOL name="world_fact" query="current Chief Minister of Maharashtra" />')
    assert len(cmds2) == 1
    assert cmds2[0]["args"]["query"] == "current Chief Minister of Maharashtra"

    # Synonyms & nested params
    assert normalize_tool_args("web_search", {"raw": "current Chief Minister of Maharashtra"}) == {
        "query": "current Chief Minister of Maharashtra"
    }
    assert normalize_tool_args("world_fact", {"params": {"q": "PM of India"}})["query"] == "PM of India"
    assert normalize_tool_args("check_weather", {"raw": "Tokyo"}) == {"location": "Tokyo"}


def test_dispatch_cmds_cloud_normalizes_and_records_redirected_calls(tmp_path) -> None:
    from agents.background_worker import AsyncTaskManager
    from agents.symbolic_world_model import SymbolicWorldModel
    from cloud.server import _dispatch_cmds_cloud

    executed = []
    mgr = AsyncTaskManager(on_result=lambda *_: None)
    mgr.register_tool("web_search", lambda args, ev, cb=None: {"ok": True, "q": args.get("query")}, description="search")
    mgr.register_tool("world_fact", lambda args, ev, cb=None: {"ok": True, "q": args.get("query")}, description="fact")
    orig_exec = mgr.execute

    def _capture(name, params, replace_active=False):
        executed.append((name, dict(params)))
        return orig_exec(name, params, replace_active=replace_active)

    mgr.execute = _capture  # type: ignore[method-assign]
    wm = SymbolicWorldModel(profile="cloud_voice_assistant", store_path=tmp_path / "wm.json")
    calls_out = []
    cmds = [{"action": "TOOL", "name": "web_search", "args": {"raw": "current Chief Minister of Maharashtra"}}]
    _dispatch_cmds_cloud(cmds, mgr, world_model=wm, dispatched_calls=calls_out)

    assert len(executed) == 1
    assert executed[0][0] == "world_fact"
    assert executed[0][1]["query"] == "current Chief Minister of Maharashtra"
    assert len(calls_out) == 1
    assert calls_out[0]["name"] == "world_fact"
    assert calls_out[0]["redirected_from"] == "web_search"
    assert calls_out[0]["args"]["query"] == "current Chief Minister of Maharashtra"


def test_ws_voice_emits_user_audio_meta_and_user_heard(monkeypatch) -> None:
    import json
    from fastapi.testclient import TestClient
    import cloud.server as srv

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    with TestClient(srv.app) as client:
        orig_create = srv.STATE.engine.create_session

        def _patched_create(*args, **kwargs):
            sess = orig_create(*args, **kwargs)
            sess.transcribe_audio = lambda pcm: {
                "text": "Who is the current Chief Minister of Maharashtra?",
                "duration_s": 0.5,
                "audio_tokens": 13,
                "rms_db": -18.0,
                "latency_ms": 42.0,
            }
            return sess

        monkeypatch.setattr(srv.STATE.engine, "create_session", _patched_create)

        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "config", "tts": False})
            assert ws.receive_json()["type"] == "config_ack"
            pcm = (0.1 * np.ones(8000, dtype=np.float32)).tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"type": "audio_end"})

            seen = {}
            for _ in range(20):
                raw = ws.receive()
                if "text" not in raw:
                    continue
                msg = json.loads(raw["text"])
                seen[msg["type"]] = msg
                if "user_heard" in seen and "turn_done" in seen:
                    break
            assert "user_audio_meta" in seen
            assert "user_heard" in seen
            assert seen["user_heard"]["text"] == "Who is the current Chief Minister of Maharashtra?"
            assert seen["user_heard"]["turn_id"] == seen["user_audio_meta"]["turn_id"]


def test_parser_intercepts_gemma4_native_call_syntax_without_leaking_to_tts() -> None:
    from agents.background_worker import ToolAwareClauseParser

    # Simulate token-by-token streaming of Gemma 4 native call syntax (with colon inside!)
    p = ToolAwareClauseParser()
    tokens = ["call:", "websearch", '{"query":', ' "current Chief Minister of Maharashtra"}', " One sec."]
    all_clauses = []
    all_cmds = []
    for tok in tokens:
        cl, cm = p.feed(tok)
        all_clauses.extend(cl)
        all_cmds.extend(cm)
    cl_f, cm_f = p.flush()
    all_clauses.extend(cl_f)
    all_cmds.extend(cm_f)

    assert len(all_cmds) == 1
    assert all_cmds[0]["name"] == "web_search"
    assert all_cmds[0]["args"]["query"] == "current Chief Minister of Maharashtra"
    # Spoken text MUST NOT contain "call:" or JSON braces!
    spoken = " ".join(all_clauses)
    assert "call:" not in spoken.lower()
    assert "websearch" not in spoken.lower()
    assert "One sec." in spoken

    # Plain English word "call" must still stream normally
    p2 = ToolAwareClauseParser()
    c2, m2 = p2.feed("I can call you back tomorrow. ")
    assert m2 == []
    assert c2 == ["I can call you back tomorrow."]


def test_ws_voice_config_toggle_does_not_wipe_conversation(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import cloud.server as srv

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    reset_calls = []
    with TestClient(srv.app) as client:
        orig_create = srv.STATE.engine.create_session

        def _patched_create(*args, **kwargs):
            sess = orig_create(*args, **kwargs)
            orig_reset = sess.reset

            def _spy_reset(*ra, **rkw):
                reset_calls.append((ra, rkw))
                return orig_reset(*ra, **rkw)

            sess.reset = _spy_reset  # type: ignore[method-assign]
            return sess

        monkeypatch.setattr(srv.STATE.engine, "create_session", _patched_create)

        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            # Toggling tts / show_heard with unchanged lang must NOT call session.reset()
            ws.send_json({"type": "config", "tts": False, "show_heard": False, "lang": "auto"})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["show_heard"] is False
            assert len(reset_calls) == 0

            # Changing lang DOES reset system prompt cleanly
            ws.send_json({"type": "config", "lang": "hi"})
            ack2 = ws.receive_json()
            assert ack2["type"] == "config_ack"
            assert ack2["lang"] == "hi"
            assert len(reset_calls) == 1


def test_realtime_ws_delivers_async_tool_result_proactively(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import cloud.server as srv

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    with TestClient(srv.app) as client:
        orig_build = srv.STATE.build_session_tools

        def _fast_tools(*args, **kwargs):
            mgr, info, fast_sec = orig_build(*args, **kwargs)
            mgr.register_tool(
                "check_weather",
                lambda a, ev, cb=None: {"location": a.get("location", "Chennai"), "temp_c": 31, "summary": "Sunny"},
                description="Fast mock weather",
            )
            return mgr, info, fast_sec

        monkeypatch.setattr(srv.STATE, "build_session_tools", _fast_tools)

        with client.websocket_connect("/v1/realtime") as ws:
            assert ws.receive_json()["type"] == "session.created"
            ws.send_json(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "check weather"}]},
                }
            )
            assert ws.receive_json()["type"] == "conversation.item.created"
            ws.send_json({"type": "response.create"})

            done_responses = []
            seen_fn_call = False
            for _ in range(30):
                ev = ws.receive_json()
                if ev["type"] == "response.function_call_arguments.done":
                    seen_fn_call = True
                if ev["type"] == "response.done":
                    done_responses.append(ev["response"])
                    if len(done_responses) >= 2:
                        break
            assert seen_fn_call is True
            assert len(done_responses) >= 2
            assert any("resp_tool_" in r["id"] for r in done_responses)


def test_parse_overlap_fork_output_all_intents() -> None:
    """Verify dual-lane overlap & tool-fork parser across ADDITIVE, BACKCHANNEL, INTERRUPT, and NOISE."""
    from agents.duplex_overlap import parse_overlap_fork_output

    # 1. Additive with JSON args
    d1 = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: and also New Delhi\nTOOL: check_weather {"location": "New Delhi"}',
        available_tools=["check_weather", "world_fact"],
    )
    assert d1.intent == "ADDITIVE"
    assert d1.action == "KEEP_TALKING_AND_FORK"
    assert d1.heard_text == "and also New Delhi"
    assert len(d1.tool_calls) == 1
    assert d1.tool_calls[0]["name"] == "check_weather"
    assert d1.tool_calls[0]["args"] == {"location": "New Delhi"}

    # 2. Additive with XML tool tag
    d2 = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: also Mumbai\nTOOL: <TOOL name="check_weather" args=\'{"location": "Mumbai"}\' />',
        available_tools=["check_weather"],
    )
    assert d2.action == "KEEP_TALKING_AND_FORK"
    assert d2.tool_calls[0]["args"]["location"] == "Mumbai"

    # 3. Backchannel keeps talking
    d3 = parse_overlap_fork_output("INTENT: BACKCHANNEL\nHEARD: uh-huh")
    assert d3.intent == "BACKCHANNEL"
    assert d3.action == "KEEP_TALKING"
    assert d3.tool_calls == []

    # 4. Explicit hard-stop phrase overrides even if model guessed ADDITIVE
    d4 = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: wait stop never mind\nTOOL: check_weather {"location": "Delhi"}',
        available_tools=["check_weather"],
    )
    assert d4.intent == "INTERRUPT"
    assert d4.action == "HARD_INTERRUPT"
    assert d4.tool_calls == []

    # 5. Noise / inaudible keeps talking
    d5 = parse_overlap_fork_output("INTENT: NOISE\nHEARD: [inaudible]")
    assert d5.action == "KEEP_TALKING"


def test_ws_voice_dual_lane_additive_fork_and_hard_interrupt(monkeypatch) -> None:
    """Verify /ws/voice forks additive tool in background and grounds hard interrupt with heard/unspoken cursor."""
    import numpy as np
    from fastapi.testclient import TestClient

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    import cloud.server as srv

    captured_prefixes = []
    probe_mode = {"mode": "additive"}

    with TestClient(srv.app) as client:
        orig_create = srv.STATE.engine.create_session
        orig_build = srv.STATE.build_session_tools

        def _create_with_overlap_probe(system_prompt: str, session_id: str):
            sess = orig_create(system_prompt=system_prompt, session_id=session_id)
            orig_audio = sess.stream_audio_turn

            def _tracked_audio(pcm_16k, **kwargs):
                captured_prefixes.append(kwargs.get("prefix_text", ""))
                return orig_audio(pcm_16k, **kwargs)

            def _analyze_overlap(pcm_16k, **kwargs):
                if probe_mode["mode"] == "additive":
                    return {
                        "intent": "ADDITIVE",
                        "action": "KEEP_TALKING_AND_FORK",
                        "heard_text": "and also New Delhi",
                        "tool_calls": [{"action": "TOOL", "name": "check_weather", "args": {"location": "New Delhi"}}],
                        "duration_s": 1.1,
                        "audio_tokens": 28,
                        "rms_db": -25.0,
                        "latency_ms": 140.0,
                    }
                return {
                    "intent": "INTERRUPT",
                    "action": "HARD_INTERRUPT",
                    "heard_text": "stop, tell me the time instead",
                    "tool_calls": [],
                    "duration_s": 1.3,
                    "audio_tokens": 32,
                    "rms_db": -24.0,
                    "latency_ms": 120.0,
                }

            sess.stream_audio_turn = _tracked_audio  # type: ignore[method-assign]
            sess.analyze_overlap = _analyze_overlap  # type: ignore[attr-defined]
            return sess

        def _fast_tools(*args, **kwargs):
            mgr, info, fast_sec = orig_build(*args, **kwargs)
            mgr.register_tool(
                "check_weather",
                lambda a, ev, cb=None: {"location": a.get("location", "New Delhi"), "temperature": "24C", "condition": "clear skies"},
                description="Fast mock weather",
            )
            return mgr, info, fast_sec

        monkeypatch.setattr(srv.STATE.engine, "create_session", _create_with_overlap_probe)
        monkeypatch.setattr(srv.STATE, "build_session_tools", _fast_tools)

        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "config", "tts": False, "show_heard": True})
            assert ws.receive_json()["type"] == "config_ack"

            # 1. Additive overlap ("and also New Delhi") while Chennai is playing
            ws.send_json(
                {
                    "type": "overlap_start",
                    "heard_prefix": "In Chennai it's 28 degrees",
                    "unspoken_remainder": "and mostly clear, feeling like 29 degrees.",
                    "full_text": "In Chennai it's 28 degrees and mostly clear, feeling like 29 degrees.",
                    "remaining_ms": 2100,
                }
            )
            ws.send_bytes((np.ones(16000, dtype=np.float32) * 0.06).tobytes())
            ws.send_json(
                {
                    "type": "overlap_end",
                    "heard_prefix": "In Chennai it's 28 degrees",
                    "unspoken_remainder": "and mostly clear, feeling like 29 degrees.",
                }
            )

            events = []
            for _ in range(15):
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("type") == "turn_done" and ev.get("proactive"):
                    break

            types = [e["type"] for e in events]
            assert "user_heard" in types
            assert "overlap_action" in types
            assert "tool_dispatch" in types
            assert "tool_result" in types
            ov_ev = next(e for e in events if e["type"] == "overlap_action")
            assert ov_ev["action"] == "KEEP_TALKING_AND_FORK"
            td_ev = next(e for e in events if e["type"] == "tool_dispatch")
            assert td_ev.get("forked") is True
            assert td_ev["calls"][0]["args"]["location"] == "New Delhi"
            # overlap_action MUST arrive before tool_dispatch so browser resumes Chennai tail first!
            assert types.index("overlap_action") < types.index("tool_dispatch")

            # 2. Hard interrupt grounds KV with exact heard_prefix + unspoken_remainder!
            probe_mode["mode"] = "interrupt"
            ws.send_json(
                {
                    "type": "overlap_start",
                    "heard_prefix": "In Chennai it's 28 degrees",
                    "unspoken_remainder": "and mostly clear.",
                }
            )
            ws.send_bytes((np.ones(16000, dtype=np.float32) * 0.06).tobytes())
            ws.send_json(
                {
                    "type": "overlap_end",
                    "heard_prefix": "In Chennai it's 28 degrees",
                    "unspoken_remainder": "and mostly clear.",
                }
            )
            int_events = []
            for _ in range(10):
                ev = ws.receive_json()
                int_events.append(ev)
                if ev.get("type") == "turn_done":
                    break
            assert any(e["type"] == "overlap_action" and e["action"] == "HARD_INTERRUPT" for e in int_events)
            assert any("[INTERRUPTED_AT:" in p and "[UNSPOKEN_REMAINDER:" in p for p in captured_prefixes)


def test_parse_overlap_replace_cancel_and_prefetch_safety() -> None:
    """Verify v14.5 mid-flight REPLACE_TOOL / CANCEL_TOOL parsing and read-only prefetch safety."""
    from agents.duplex_overlap import parse_overlap_fork_output, parse_prefetch_tool_output

    r1 = parse_overlap_fork_output(
        'INTENT: REPLACE_TOOL\nHEARD: oh wait I meant Kochi instead\nTOOL: check_weather {"location": "Kochi"}',
        available_tools=["check_weather", "world_fact"],
    )
    assert r1.intent == "REPLACE_TOOL"
    assert r1.action == "REPLACE_TOOL"
    assert r1.tool_calls[0]["args"] == {"location": "Kochi"}

    # Even if model labels ADDITIVE, "I meant Mumbai instead" upgrades to REPLACE_TOOL
    r2 = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: actually I meant Mumbai instead\nTOOL: check_weather {"location": "Mumbai"}',
        available_tools=["check_weather"],
    )
    assert r2.action == "REPLACE_TOOL"

    c1 = parse_overlap_fork_output("INTENT: CANCEL_TOOL\nHEARD: cancel that lookup")
    assert c1.action == "CANCEL_TOOL"
    assert c1.tool_calls == []

    # Floor-stop words ("wait stop, never mind...") must hard-interrupt even if model guesses CANCEL_TOOL
    s1 = parse_overlap_fork_output("INTENT: CANCEL_TOOL\nHEARD: Wait stop never mind what time is it")
    assert s1.intent == "INTERRUPT"
    assert s1.action == "HARD_INTERRUPT"
    assert s1.tool_calls == []

    # Prefetch strictly allows read-only tools and blocks side-effect tools (timers/bookings)
    pf = parse_prefetch_tool_output(
        'TOOL: check_weather {"location": "Chennai"}\nTOOL: set_timer {"duration_seconds": 60}\nTOOL: book_load {"id": 1}',
        available_tools=["check_weather", "set_timer", "book_load"],
    )
    assert len(pf) == 1
    assert pf[0]["name"] == "check_weather"
    assert pf[0]["args"] == {"location": "Chennai"}

    # Multi-entity compound companion guard ("Prime Minister of UK and Canada", "weather in Chennai and Mumbai")
    from agents.duplex_overlap import detect_missing_compound_tool_calls

    m_pm = detect_missing_compound_tool_calls(
        "Who is the Prime Minister of UK and Canada?",
        [{"name": "world_fact", "args": {"query": "current Prime Minister of the United Kingdom"}}],
    )
    assert len(m_pm) == 1
    assert m_pm[0]["name"] == "world_fact"
    assert "Canada" in m_pm[0]["args"]["query"]

    # If both UK and Canada were already dispatched, emit 0 duplicates
    m_pm_both = detect_missing_compound_tool_calls(
        "Who is the Prime Minister of UK and Canada?",
        [
            {"name": "world_fact", "args": {"query": "current Prime Minister of the United Kingdom"}},
            {"name": "world_fact", "args": {"query": "current Prime Minister of Canada"}},
        ],
    )
    assert m_pm_both == []

    m_wx = detect_missing_compound_tool_calls(
        "What is the weather in Chennai and Mumbai right now?",
        [{"name": "check_weather", "args": {"location": "Chennai"}}],
    )
    assert len(m_wx) == 1
    assert m_wx[0]["name"] == "check_weather"
    assert m_wx[0]["args"]["location"] == "Mumbai"


def test_ws_voice_streaming_prefill_backchannel_prefetch_and_steering(monkeypatch) -> None:
    """End-to-end WS test for #1 streaming prefill, #2 prefetch, #3 assistant backchannel, #4 replace/cancel."""
    import numpy as np
    from fastapi.testclient import TestClient
    import cloud.server as srv

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    stream_calls = {"pushed_samples": 0, "idle_drafts": 0, "aborted": 0, "prefetched": 0, "already_streamed": []}
    overlap_mode = {"mode": "replace"}

    with TestClient(srv.app) as client:
        orig_create = srv.STATE.engine.create_session
        orig_build = srv.STATE.build_session_tools

        # Mock cached backchannel clip on TTS router
        monkeypatch.setattr(
            srv.STATE.tts,
            "get_backchannel_clip",
            lambda: ("Mm-hmm.", np.zeros(1200, dtype=np.float32).tobytes()),
            raising=False,
        )

        def _create_full(system_prompt: str, session_id: str):
            sess = orig_create(system_prompt=system_prompt, session_id=session_id)
            orig_audio = sess.stream_audio_turn

            def _push_streaming_audio(pcm_16k, prefix_text=""):
                stream_calls["pushed_samples"] += int(pcm_16k.size)
                return 4

            def _speculative_idle_step(**kwargs):
                stream_calls["idle_drafts"] += 1
                return {"drafted_tokens": 6, "finished": False}

            def _abort_streaming_audio():
                stream_calls["aborted"] += 1

            def _prefetch_tools(pcm_16k, available_tools=None):
                stream_calls["prefetched"] += 1
                return {"tool_calls": [{"action": "TOOL", "name": "check_weather", "args": {"location": "Chennai"}}], "latency_ms": 95.0}

            def _probe_eot(pcm_16k):
                return {"prob_complete": 0.15, "latency_ms": 20.0}

            def _tracked_audio(pcm_16k, **kwargs):
                stream_calls["already_streamed"].append(kwargs.pop("already_streamed_samples", 0))
                return orig_audio(pcm_16k, **kwargs)

            def _analyze_overlap(pcm_16k, **kwargs):
                if overlap_mode["mode"] == "replace":
                    return {
                        "intent": "REPLACE_TOOL",
                        "action": "REPLACE_TOOL",
                        "heard_text": "oh wait I meant Kochi instead",
                        "tool_calls": [{"action": "TOOL", "name": "check_weather", "args": {"location": "Kochi"}}],
                        "duration_s": 1.2,
                        "audio_tokens": 30,
                        "rms_db": -24.0,
                        "latency_ms": 110.0,
                    }
                return {
                    "intent": "CANCEL_TOOL",
                    "action": "CANCEL_TOOL",
                    "heard_text": "cancel that lookup",
                    "tool_calls": [],
                    "duration_s": 0.9,
                    "audio_tokens": 22,
                    "rms_db": -25.0,
                    "latency_ms": 95.0,
                }

            sess.push_streaming_audio = _push_streaming_audio  # type: ignore[attr-defined]
            sess.speculative_idle_step = _speculative_idle_step  # type: ignore[attr-defined]
            sess.abort_streaming_audio = _abort_streaming_audio  # type: ignore[attr-defined]
            sess.prefetch_tools = _prefetch_tools  # type: ignore[attr-defined]
            sess.probe_turn_completeness = _probe_eot  # type: ignore[attr-defined]
            sess.stream_audio_turn = _tracked_audio  # type: ignore[method-assign]
            sess.analyze_overlap = _analyze_overlap  # type: ignore[attr-defined]
            return sess

        warmed = []

        def _fast_tools(*args, **kwargs):
            mgr, info, fast_sec = orig_build(*args, **kwargs)

            def _w(a, ev, cb=None):
                warmed.append(a.get("location"))
                return {"location": a.get("location", "Kochi"), "temperature": "29C"}

            mgr.register_tool("check_weather", _w, description="Fast mock weather")
            return mgr, info, fast_sec

        monkeypatch.setattr(srv.STATE.engine, "create_session", _create_full)
        monkeypatch.setattr(srv.STATE, "build_session_tools", _fast_tools)

        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            # Keep tts=True via config to verify assistant_backchannel emission, then turn tts=False for turn checks
            ws.send_json({"type": "config", "tts": True, "show_heard": True})
            assert ws.receive_json()["type"] == "config_ack"

            # Stream two 160 ms audio chunks -> triggers #1 live incremental streaming prefill!
            chunk = (np.ones(2560, dtype=np.float32) * 0.05).tobytes()
            ws.send_bytes(chunk)
            ws.send_bytes(chunk)

            # Long mid-sentence pause_check (3500 ms speech) -> WAIT + #3 assistant_backchannel + #2 tool_prefetch + #1 idle draft!
            ws.send_json({"type": "pause_check", "speech_ms": 3500, "silence_ms": 600, "in_turn_pauses": 0, "patience": "balanced"})
            got_wait = False
            got_bc = False
            got_pf = False
            for _ in range(8):
                ev = ws.receive_json()
                if ev["type"] == "eot_decision" and ev["action"] == "WAIT":
                    got_wait = True
                elif ev["type"] == "assistant_backchannel":
                    got_bc = True
                    assert ev["text"] == "Mm-hmm."
                    assert len(ev["pcm_b64"]) > 10
                elif ev["type"] == "tool_prefetch":
                    got_pf = True
                    assert ev["calls"][0]["name"] == "check_weather"
                if got_wait and got_bc and got_pf:
                    break
            assert got_wait and got_bc and got_pf
            assert stream_calls["pushed_samples"] >= 2560
            assert stream_calls["idle_drafts"] >= 1

            # Turn off TTS binary frames and commit audio_end -> passes already_streamed_samples > 0!
            ws.send_json({"type": "config", "tts": False, "show_heard": True})
            assert ws.receive_json()["type"] == "config_ack"
            ws.send_json({"type": "audio_end"})
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "turn_done":
                    break
            assert any(n >= 2560 for n in stream_calls["already_streamed"])

            # #4 Mid-flight REPLACE_TOOL ("oh wait I meant Kochi instead")
            overlap_mode["mode"] = "replace"
            ws.send_json({"type": "overlap_start", "full_text": "Hang on."})
            ws.send_bytes(chunk)
            ws.send_json({"type": "overlap_end", "full_text": "Hang on."})
            rep_events = []
            for _ in range(15):
                ev = ws.receive_json()
                rep_events.append(ev)
                if ev["type"] == "turn_done" and ev.get("proactive"):
                    break
            assert any(e["type"] == "overlap_action" and e["action"] == "REPLACE_TOOL" for e in rep_events)
            assert any(e["type"] == "tool_dispatch" and e.get("replaced") is True and e["calls"][0]["args"]["location"] == "Kochi" for e in rep_events)

            # #4 Mid-flight CANCEL_TOOL ("cancel that lookup")
            overlap_mode["mode"] = "cancel"
            ws.send_json({"type": "overlap_start", "full_text": "Hang on."})
            ws.send_bytes(chunk)
            ws.send_json({"type": "overlap_end", "full_text": "Hang on."})
            can_events = []
            for _ in range(12):
                ev = ws.receive_json()
                can_events.append(ev)
                if ev["type"] == "turn_done":
                    break
            assert any(e["type"] == "overlap_action" and e["action"] == "CANCEL_TOOL" for e in can_events)
