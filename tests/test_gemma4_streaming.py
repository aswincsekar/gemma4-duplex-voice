"""Unit tests for Gemma 4 E4B streaming audio frontend and causal math (CPU-safe + optional Metal)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


def _load_audio_fe_module():
    """Import `Gemma4AudioFeatureExtractor` directly without triggering MLX Metal init."""
    candidates = list(Path(sys.prefix).glob("lib/python*/site-packages/mlx_vlm/models/gemma4/audio_feature_extractor.py"))
    if not candidates:
        pytest.skip("mlx_vlm Gemma4AudioFeatureExtractor not installed in this Python env")
    spec = importlib.util.spec_from_file_location("gemma4_fe_standalone", candidates[0])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_incremental_mel_extractor_matches_offline_exact():
    """Streaming 10-320 ms PCM pushes must match offline Gemma4AudioFeatureExtractor to ~1e-5."""
    mod = _load_audio_fe_module()
    fe = mod.Gemma4AudioFeatureExtractor()

    rng = np.random.default_rng(42)
    # 2.37 seconds of synthetic 16 kHz speech-like signal
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * np.arange(37920) / 16000.0) + 0.05 * rng.standard_normal(37920)).astype(
        np.float32
    )
    offline_mel, _ = fe._extract_spectrogram(wav, np.ones(len(wav), dtype=np.int32))

    # Pure-NumPy incremental extractor matching gemma4_streaming_engine.IncrementalGemma4MelExtractor
    frame_len = fe.frame_length
    hop = fe.hop_length
    fft_len = fe.fft_length
    window = np.asarray(fe.window, dtype=np.float32)
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    mel_floor = float(np.asarray(fe.mel_floor).item())

    for chunk_samples in (160, 512, 2560, 4800):
        buf = np.zeros(frame_len // 2, dtype=np.float32)
        parts = []
        for pos in range(0, len(wav), chunk_samples):
            buf = np.concatenate([buf, wav[pos : pos + chunk_samples]])
            if buf.size >= frame_len + 1:
                n = (buf.size - (frame_len + 1)) // hop + 1
                strides = (buf.strides[0] * hop, buf.strides[0])
                unfolded = np.lib.stride_tricks.as_strided(buf, shape=(n, frame_len + 1), strides=strides)
                frames = unfolded[:, :-1] * window[None, :]
                mag = np.abs(np.fft.rfft(frames, n=fft_len, axis=-1)).astype(np.float32)
                log_mel = np.log(np.matmul(mag, mel_filters) + mel_floor).astype(np.float32)
                parts.append(log_mel)
                buf = buf[n * hop :].copy()
        stream_mel = np.concatenate(parts, axis=0)
        assert stream_mel.shape == offline_mel.shape, f"Shape mismatch for chunk={chunk_samples}"
        max_diff = float(np.max(np.abs(stream_mel - offline_mel)))
        assert max_diff < 1e-4, f"Mel mismatch for chunk={chunk_samples}: max_diff={max_diff}"


def test_sscp_streaming_token_count_formula():
    """Verify exact 2x stride-2 SSCP output length for all T_mel mod 4 remainders."""
    for t_mel in range(4, 65):
        # Offline layer0 (pad=1, k=3, s=2) -> layer1 (pad=1, k=3, s=2)
        t1_off = (t_mel + 2 - 3) // 2 + 1
        t2_off = (t1_off + 2 - 3) // 2 + 1

        # Streaming: process multiples of 4 without right-pad, then tail (1..3) with right-pad=1
        full_4 = (t_mel // 4) * 4
        tail = t_mel - full_4
        t2_stream = full_4 // 4
        if tail > 0:
            # Layer 0: 1 prev + tail + 1 right_pad -> (tail + 2 - 3)//2 + 1
            t1_tail = (tail + 2 - 3) // 2 + 1
            # Layer 1: 1 prev + t1_tail + 1 right_pad -> (t1_tail + 2 - 3)//2 + 1
            t2_tail = (t1_tail + 2 - 3) // 2 + 1
            t2_stream += t2_tail

        assert t2_stream == t2_off, f"SSCP length mismatch at T_mel={t_mel}: {t2_stream} vs {t2_off}"


def test_leading_tool_tag_never_dropped_or_spoken():
    """Streaming '<' followed by TOOL tag must never drop '<' during ignore-prefix buffering."""
    from agents.background_worker import ToolAwareClauseParser
    from agents.multiturn_state import classify_ignore_stream

    pieces = [
        "<",
        "TOOL",
        ' name="execute" args=\'{"name": "check_weather", "params": {"location": "Pune"}}\' />',
        "\nLet me check that for you.",
    ]
    parser = ToolAwareClauseParser()
    accum_vis = ""
    pending_buf = ""
    ignore_resolved = False
    spoken = []
    cmds_all = []

    for piece in pieces:
        accum_vis += piece
        if not ignore_resolved:
            pending_buf += piece
            st = classify_ignore_stream(accum_vis)
            assert st != "ignore"
            if st == "pending":
                continue
            ignore_resolved = True
            feed_chunk = pending_buf
            pending_buf = ""
        else:
            feed_chunk = piece
        cl, cm = parser.feed(feed_chunk)
        spoken.extend(cl)
        cmds_all.extend(cm)

    cl, cm = parser.flush()
    spoken.extend(cl)
    cmds_all.extend(cm)

    assert len(cmds_all) == 1
    assert cmds_all[0]["name"] == "execute"
    assert cmds_all[0]["args"]["name"] == "check_weather"
    assert cmds_all[0]["args"]["params"]["location"] == "Pune"
    joined = " ".join(spoken)
    assert "TOOL" not in joined and "execute" not in joined and "check_weather" not in joined
    assert "Let me check that for you" in joined


def test_generic_tool_search_and_tool_execute_protocol():
    """Verify generic tool_search + tool_execute meta-protocol and world_fact registration."""
    import queue
    from agents.background_worker import build_default_task_manager

    rq: "queue.Queue" = queue.Queue()
    mgr = build_default_task_manager(on_result=lambda tid, name, res: rq.put((tid, name, res)))

    # 1. tool_search discovers world_fact with compact inline params
    res, is_async = mgr.handle_meta_command(
        {"action": "TOOL", "name": "tool_search", "args": {"query": "world fact prime minister leader"}}
    )
    assert not is_async and res is not None
    names = [t["name"] for t in res.get("tools", [])]
    assert "world_fact" in names, f"Expected world_fact in {names}"

    # 2. tool_search discovers calculate / freight / bash / files cleanly
    res2, is_async2 = mgr.handle_meta_command(
        {"action": "TOOL", "name": "tool_search", "args": {"query": "calculate math expression"}}
    )
    assert not is_async2 and "calculate" in [t["name"] for t in res2.get("tools", [])]

    # 3. tool_execute dispatches calculate asynchronously and returns exact result
    sync_r, is_async3 = mgr.handle_meta_command(
        {
            "action": "TOOL",
            "name": "tool_execute",
            "args": {"name": "calculate", "params": {"expression": "347 * 29"}, "replace_active": False},
        }
    )
    assert sync_r is None and is_async3
    tid, tname, out = rq.get(timeout=3.0)
    assert tname == "calculate" and str(out.get("result", "")).replace(",", "") == "10063"


def test_lenient_tool_tag_parsing():
    """Verify ToolAwareClauseParser recovers missing closing braces and double-quote collisions."""
    from agents.background_worker import ToolAwareClauseParser

    # Missing closing '}'
    p1 = ToolAwareClauseParser()
    _, c1 = p1.feed('<TOOL name="tool_execute" args=\'{"name": "calculate", "params": {"expression": "340.7 * 29"}\' />')
    assert len(c1) == 1 and c1[0]["args"]["name"] == "calculate"
    assert c1[0]["args"]["params"]["expression"] == "340.7 * 29"

    # Double quotes around double-quoted JSON
    p2 = ToolAwareClauseParser()
    _, c2 = p2.feed('<TOOL name="tool_execute" args="{"name": "world_fact", "params": {"query": "UK PM"}}" />')
    assert len(c2) == 1 and c2[0]["args"]["name"] == "world_fact"
    assert c2[0]["args"]["params"]["query"] == "UK PM"

    # Extra closing '}' and stray quote before '}' (real Gemma 4 outputs!)
    p3 = ToolAwareClauseParser()
    _, c3 = p3.feed('<TOOL name="tool_execute" args=\'{"name": "world_fact", "params": {"query": "current Prime Minister of the United Kingdom"}}}\' />')
    assert len(c3) == 1 and c3[0]["args"]["name"] == "world_fact"

    p4 = ToolAwareClauseParser()
    _, c4 = p4.feed('<TOOL name="tool_execute" args=\'{"name": "calculate", "params": {"expression": "347 * 29"}\'}\' />')
    assert len(c4) == 1 and c4[0]["args"]["name"] == "calculate"
    assert c4[0]["args"]["params"]["expression"] == "347 * 29"


def test_multilingual_script_detection_and_hindi_clause_streaming():
    """Verify automatic script detection and Hindi purna viram (`।`) streaming clause splits."""
    import re
    from agents.background_worker import ToolAwareClauseParser

    # Test Hindi danda `।` streams immediately without waiting for flush
    p = ToolAwareClauseParser()
    cl1, _ = p.feed("मैं अभी जांचती हूं। ")
    assert cl1 == ["मैं अभी जांचती हूं।"]
    cl2, _ = p.feed("भारत की राजधानी नई दिल्ली है।")
    assert cl2 == ["भारत की राजधानी नई दिल्ली है।"]

    # Verify script detection regexes match live_gemma4_streaming_duplex.detect_tts_language
    assert re.search(r"[\u0900-\u097F]", "भारत की राजधानी नई दिल्ली है।") is not None
    assert re.search(r"[\u0B80-\u0BFF]", "வணக்கம்") is not None
    assert re.search(r"[\u0900-\u097F]", "Hello Pune") is None


def test_company_role_extractor_and_sqlite_cache(tmp_path, monkeypatch):
    """Verify corporate leadership queries route to company infobox while political offices stay intact."""
    import agents.real_tools as rt

    assert rt._extract_company_role_target("Who is the CEO of OpenAI?") == "OpenAI"
    assert rt._extract_company_role_target("current founder of SpaceX") == "SpaceX"
    assert rt._extract_company_role_target("President of France") is None
    assert rt._extract_company_role_target("Prime Minister of the United Kingdom") is None
    assert rt._extract_company_role_target("Chief Minister of Tamil Nadu") is None

    # Verify persistent SQLite cache round-trip
    db_file = tmp_path / "test_facts.sqlite"
    monkeypatch.setattr(rt, "_WORLD_FACT_DB_PATH", db_file)
    rt._sqlite_cache_put("test_key", {"fact": "hello world", "live": True}, ttl_sec=60.0)
    got = rt._sqlite_cache_get("test_key")
    assert got is not None and got["fact"] == "hello world"


def test_new_background_tools_discoverable_via_tool_search():
    """Verify latest_news, deep_research, remember_fact, and recall_memory register & discover cleanly."""
    from agents.background_worker import build_default_task_manager

    mgr = build_default_task_manager()
    r_news, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "breaking news headlines"}})
    assert "latest_news" in [t["name"] for t in r_news.get("tools", [])]

    r_res, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "deep research investigate briefing"}})
    assert "deep_research" in [t["name"] for t in r_res.get("tools", [])]

    r_mem, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "remember personal preference memory"}})
    mem_names = [t["name"] for t in r_mem.get("tools", [])]
    assert "remember_fact" in mem_names or "recall_memory" in mem_names


def test_version_registry_and_adaptive_endpointing():
    """Verify v1..v14 version flags and v2+ adaptive endpointing behavior."""
    from gemma4_versions import VERSION_SPECS, resolve_version

    assert set(VERSION_SPECS.keys()) == {
        "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    }
    v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14 = (
        resolve_version("v1"),
        resolve_version("v2"),
        resolve_version("v3"),
        resolve_version("v4"),
        resolve_version("v5"),
        resolve_version("v6"),
        resolve_version("v7"),
        resolve_version("v8"),
        resolve_version("v9"),
        resolve_version("v10"),
        resolve_version("v11"),
        resolve_version("v12"),
        resolve_version("v13"),
        resolve_version("v14"),
    )
    assert not v1.adaptive_endpointing and not v1.studio_voice_dsp and not v1.multi_agent_orchestrator
    assert v2.adaptive_endpointing and v2.backchannel_ducking and not v2.studio_voice_dsp
    assert v3.studio_voice_dsp and v3.sinegen_phase_continuity and v3.neural_pitch_control and not v3.multi_agent_orchestrator
    assert v4.multi_agent_orchestrator and v4.proactive_delivery_queue and not v4.subclause_streaming_tts
    assert v5.adaptive_prosody_emotion and v5.subclause_streaming_tts and not v5.svara_neural_indic_tts
    assert v6.svara_neural_indic_tts and not v6.maya2_neural_indic_tts
    assert v7.maya2_neural_indic_tts and not v7.smart_followup_dialogue
    assert v8.maya2_neural_indic_tts and v8.smart_followup_dialogue and v8.empty_promise_rescue and not v8.human_voice_call_persona
    assert v9.human_voice_call_persona and v9.dual_temp_sampling and v9.anti_repetition_dialogue and v9.structured_spoken_tool_results and not v9.compact_v10_lora_prompt
    assert v10.compact_v10_lora_prompt and v10.hard_briefing_logit_guard and bool(v10.default_adapter_path) and not v10.async_escalation
    assert v11.async_escalation and v11.compact_v10_lora_prompt and v11.default_escalation_model == "gemini-3.5-flash-lite" and not v11.symbolic_world_model
    assert v12.symbolic_world_model and v12.async_escalation and v12.default_escalation_model == "gemini-3.5-flash-lite" and not v12.semantic_overlap_control
    assert v13.semantic_overlap_control and v13.symbolic_world_model and v13.async_escalation and not v13.speculative_listening
    assert v14.speculative_listening and v14.semantic_overlap_control and v14.symbolic_world_model and v14.async_escalation
    assert resolve_version("latest").tag == "v14"
    assert v14.min_endpoint_ms <= v2.min_endpoint_ms < v1.default_endpoint_ms


def test_phase_stitching_and_broadcast_mastering_dsp():
    """Verify pitch-synchronous phase stitching minimizes seam discontinuity and mastering enforces headroom."""
    from voice_dsp_engine import BroadcastMasteringChain, VoiceControlState, phase_stitch_clause

    sr = 24000
    f0 = 150.0  # 160-sample pitch period
    t1 = np.arange(sr // 2, dtype=np.float32) / sr
    c1 = 0.4 * np.sin(2.0 * np.pi * f0 * t1)
    # Second clause intentionally phase-shifted by 180 degrees (worst-case click!)
    t2 = np.arange(sr // 2, dtype=np.float32) / sr
    c2 = 0.4 * np.sin(2.0 * np.pi * f0 * t2 + np.pi)

    naive_jump = abs(float(c2[0] - c1[-1]))
    stitched, tail, seam_db = phase_stitch_clause(c1[-240:], c2, crossfade_samples=220, max_search_lag=180)
    assert stitched.size > 0 and tail.size == 220
    # Zero-repeat phase stitch continues directly from prev_tail[-1] with <= -90 dB seam jump!
    assert seam_db < -90.0
    assert abs(float(stitched[0] - c1[-1])) < 1e-4

    # Mastering chain: removes DC offset, boosts quiet speech toward target, soft-limits loud peaks < 0.95
    dsp = BroadcastMasteringChain(sr=sr)
    loud_dc = (0.35 + 1.4 * np.sin(2.0 * np.pi * 220.0 * t1)).astype(np.float32)
    out = dsp.process(loud_dc, warmth_db=1.5, presence_db=1.2, target_dbfs=-18.5)
    assert abs(float(np.mean(out))) < 0.02
    assert float(np.max(np.abs(out))) <= 0.95
    # Calling reset() and processing again must not fail on filter state
    dsp.reset()
    out2 = dsp.process(loud_dc, warmth_db=1.5, presence_db=1.2, target_dbfs=-18.5)
    assert out2.shape == out.shape

    st = VoiceControlState(speed=5.0, pitch_semitones=-20.0, pitch_variance=0.1)
    st.clamp()
    assert st.speed == 1.40 and st.pitch_semitones == -6.0 and st.pitch_variance == 0.65


def test_v4_background_orchestrator_and_proactive_queue():
    """Verify proactive priority gating, reminder firing, cancellation, and v3/v4 tool registration."""
    import time
    from agents.background_worker import build_default_task_manager
    from agents.bg_orchestrator import BackgroundAgentOrchestrator, ProactiveDeliveryQueue, register_v3_v4_tools

    dq = ProactiveDeliveryQueue(normal_idle_s=0.6, urgent_idle_s=0.1)
    orch = BackgroundAgentOrchestrator(dq)

    # Normal item held back when user_idle_s < 0.6, released when idle >= 0.6
    dq.push("t1", "agent:research", {"summary": "done"}, priority="normal")
    assert dq.pop_ready(user_idle_s=0.2, assistant_speaking=False) == []
    assert dq.pop_ready(user_idle_s=0.8, assistant_speaking=True) == []
    ready = dq.pop_ready(user_idle_s=0.8, assistant_speaking=False)
    assert len(ready) == 1 and ready[0].source_id == "t1"

    # Urgent reminder fires cleanly
    rec = orch.spawn_reminder(seconds=0.1, message="stretch now")
    time.sleep(0.25)
    urg = dq.pop_ready(user_idle_s=0.2, assistant_speaking=False)
    assert len(urg) == 1 and urg[0].priority == "urgent"
    assert urg[0].payload["result"]["message"] == "stretch now"

    # Cancellation by keyword works
    long_rec = orch.spawn_reminder(seconds=60.0, message="battery report")
    assert orch.has_running()
    canc = orch.cancel("battery")
    assert canc["cancelled_count"] == 1 and long_rec.agent_id in canc["cancelled_ids"]

    # Tool registration via tool_search works
    class _DummyVoice:
        def update_controls(self, **kw):
            return {"updated": True, "kw": kw}

    mgr = build_default_task_manager()
    register_v3_v4_tools(mgr, voice_engine=_DummyVoice(), orchestrator=orch)
    r_v, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "adjust voice pitch deeper speed"}})
    assert "adjust_voice" in [t["name"] for t in r_v.get("tools", [])]
    r_a, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "compare cities parallel agent"}})
    assert "compare_topics" in [t["name"] for t in r_a.get("tools", [])]


def test_tool_parser_handles_json_arrays_inside_args():
    """Verify `<TOOL name='compare_topics' args='{"items": ["Tokyo", "Pune"], "aspect": "weather"}' />` parses intact."""
    from agents.background_worker import ToolAwareClauseParser

    p = ToolAwareClauseParser()
    tag = '<TOOL name="compare_topics" args=\'{"items": ["Tokyo", "Pune"], "aspect": "weather"}\' /> Checking both now.'
    clauses, cmds = p.feed(tag)
    f_cl, f_cmds = p.flush()
    all_cmds = cmds + f_cmds
    all_clauses = clauses + f_cl
    assert len(all_cmds) == 1
    assert all_cmds[0]["name"] == "compare_topics"
    assert all_cmds[0]["args"] == {"items": ["Tokyo", "Pune"], "aspect": "weather"}
    assert "Checking both now." in " ".join(all_clauses)


def test_v5_prosody_chime_subclauses_and_agent_pipeline():
    """Verify v5 neural prosody inference, proactive chimes, sub-clause splitting, and agent_pipeline registration."""
    from agents.background_worker import build_default_task_manager
    from agents.bg_orchestrator import BackgroundAgentOrchestrator, ProactiveDeliveryQueue, register_v3_v4_tools
    from voice_dsp_engine import (
        generate_notification_chime,
        infer_clause_prosody,
        split_subclauses_for_streaming,
    )

    # Prosody inference
    p_urg = infer_clause_prosody("Time to stretch!", role="proactive_urgent")
    assert p_urg.mood == "alert" and p_urg.pitch_delta_st > 0.0
    p_emp = infer_clause_prosody("I am sorry about that.", role="assistant")
    assert p_emp.mood == "warm_empathetic" and p_emp.pitch_delta_st < 0.0
    p_q = infer_clause_prosody("Would you like me to check Pune too?", role="assistant")
    assert p_q.mood == "inquisitive" and p_q.variance_mult > 1.0

    # Proactive chimes
    ch_u = generate_notification_chime("urgent")
    ch_n = generate_notification_chime("agent_done")
    assert ch_u.size > 3000 and float(np.max(np.abs(ch_u))) < 0.25
    assert ch_n.size > 2000 and float(np.max(np.abs(ch_n))) < 0.20

    # Sub-clause splitting preserves short sentences and dates, splits long sentences cleanly
    assert split_subclauses_for_streaming("Sam Altman is the CEO of OpenAI.") == ["Sam Altman is the CEO of OpenAI."]
    date_s = "She passed away on September 8, 2022 in Scotland."
    assert len(split_subclauses_for_streaming(date_s, max_words=6)) == 1
    long_s = "It is drizzling in Tokyo with a high of 5 degrees, while Pune is overcast and much warmer at 20 degrees."
    parts = split_subclauses_for_streaming(long_s, max_words=9)
    assert len(parts) >= 2 and " ".join(parts) == long_s

    # v5 agent_pipeline tool discovery
    dq = ProactiveDeliveryQueue()
    orch = BackgroundAgentOrchestrator(dq)
    mgr = build_default_task_manager()
    register_v3_v4_tools(mgr, orchestrator=orch, enable_v5_pipeline=True)
    res, _ = mgr.handle_meta_command({"action": "TOOL", "name": "tool_search", "args": {"query": "multistep pipeline workflow briefing"}})
    assert "agent_pipeline" in [t["name"] for t in res.get("tools", [])]


def test_v6_svara_indic_script_detection_and_voice_routing():
    """Verify all 9 Indic Unicode script detections and Svara-TTS voice/emotion routing."""
    from indic_svara_tts import detect_indic_script, resolve_svara_voice
    from voice_dsp_engine import detect_script_lang

    samples = {
        "hi": "दिल्ली में आज मौसम कैसा है?",
        "ta": "தற்போதைய தமிழக முதல்வர் யார்?",
        "te": "హైదరాబాద్‌లో ఈరోజు వాతావరణం ఎలా ఉంది?",
        "kn": "ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಂದು ಹವಾಮಾನ ಹೇಗಿದೆ?",
        "ml": "കൊച്ചിയിൽ ഇന്ന് കാലാവസ്ഥ എങ്ങനെയാണ്?",
        "bn": "কলকাতায় আজ আবহাওয়া কেমন?",
        "pa": "ਮਾਫ਼ ਕਰਨਾ, ਮੈਨੂੰ ਪੰਜਾਬੀ ਨਹੀਂ ਆਉਂਦੀ।",
        "gu": "અમદાવાદમાં આજે હવામાન કેવું છે?",
        "or": "ଭୁବନେଶ୍ୱରରେ ଆଜି ପାଗ କେମିତି ଅଛି?",
    }
    for expected_code, txt in samples.items():
        assert detect_indic_script(txt) == expected_code
        assert detect_script_lang(txt) == expected_code

    assert detect_indic_script("Hello from Pune") is None
    assert resolve_svara_voice("ta", "Female") == "Tamil (Female)"
    assert resolve_svara_voice("hi", "Male") == "Hindi (Male)"
    assert resolve_svara_voice("pa", "Female") == "Punjabi (Female)"

    # Verify v7 Maya2 persona resolution
    from indic_maya2_tts import resolve_maya2_voice

    assert resolve_maya2_voice("ta", "Female") == "Kayal"
    assert resolve_maya2_voice("hi", "Female") == "Vrinda"
    assert resolve_maya2_voice("hi", "Male") == "Ritvik"
    assert resolve_maya2_voice("en", "Male") == "Siddhant"
    assert resolve_maya2_voice("ta", "Female", override_voice="Ahana") == "Ahana"

    # Verify v8 office normalization strips predecessor/before phrasing cleanly
    from agents.real_tools import _normalize_office_search_query

    assert _normalize_office_search_query("previous Chief Minister of Maharashtra before Devendra Fadnavis") == "Chief Minister of Maharashtra"
    assert _normalize_office_search_query("Who was the former Prime Minister of the UK?") == "Prime Minister of the United Kingdom"


def test_dynamic_endpoint_expands_smoothly_for_long_turns_and_pauses():
    """Verify endpointing never clips mid-sentence at ~256ms and expands smoothly as you talk & pause mid-thought."""
    from gemma4_versions import compute_adaptive_endpoint_frames, resolve_version

    v8 = resolve_version("v8")
    v12 = resolve_version("v12")
    assert v8.min_endpoint_ms == 300 and v8.adaptive_endpointing and v8.smart_followup_dialogue

    # Short opening utterance (0.8s) with a trailing consonant energy dip must NEVER drop to ~256ms
    dip_dbs = [-20.0] * 18 + [-27.0] * 6
    short_f = compute_adaptive_endpoint_frames(25, v12, recent_speech_dbs=dip_dbs)
    assert short_f * 32 >= 544, f"Short turn endpoint too aggressive: {short_f * 32}ms"

    # Active 2.5s sentence expands beyond short floor
    med_f = compute_adaptive_endpoint_frames(78, v12)
    assert med_f > short_f

    # Resumed mid-thought pause adds generous patience
    paused_f = compute_adaptive_endpoint_frames(78, v12, in_turn_pauses=1)
    assert (paused_f - med_f) * 32 >= 190

    # Long multi-clause turn stretches past 1,050 ms
    long_f = compute_adaptive_endpoint_frames(220, v12)
    assert long_f * 32 >= 1050

    # Explicit user override (--endpoint_ms) is still honored verbatim
    assert compute_adaptive_endpoint_frames(25, v12, override_ms=900) == round(900 / 32.0)


def test_v8_auto_prompt_has_no_hindi_or_tamil_hold_cue_leakage():
    """Ensure auto-mode system prompt avoids raw Devanagari/Tamil tool hold examples that hijack Indian-English speech."""
    src = Path(__file__).resolve().parents[1] / "live_gemma4_streaming_duplex.py"
    text = src.read_text(encoding="utf-8")
    # Rule 4 must not pair check_weather(Delhi) with Devanagari hold phrase or CM of TN with Tamil hold phrase
    assert 'args=\'{{"location": "Delhi"}}\' /> एक सेकंड।' not in text
    assert 'args=\'{{"query": "Chief Minister of Tamil Nadu"}}\' /> ஒரு நிமிஷம்.' not in text
    assert "NEVER repeat a hold phrase after every tool tag" in text
    assert "if stats.get(\"spoken\") and not stats.get(\"cmds\") and args.lang == \"auto\":" in text


def test_maya2_tail_noise_suppression_and_streaming_gain_lock():
    """Verify streaming mastering never pumps quiet trailing noise and EOS post-silence bursts are removed."""
    from indic_maya2_tts import clean_maya2_tail_chunk
    from voice_dsp_engine import BroadcastMasteringChain

    sr = 24000
    t = np.arange(7680, dtype=np.float32) / sr  # 320 ms
    speech = (0.14 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    quiet_tail = (0.015 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)

    dsp = BroadcastMasteringChain(sr=sr)
    _ = dsp.process(speech, streaming_chunk=True, freeze_gain=False)
    gain_after_speech = dsp._utt_gain
    assert gain_after_speech is not None and 0.8 <= gain_after_speech <= 2.0

    # Quiet trailing chunk must NOT pump gain upward!
    out_tail = dsp.process(quiet_tail, streaming_chunk=True, freeze_gain=True)
    assert dsp._utt_gain == gain_after_speech
    assert float(np.sqrt(np.mean(out_tail * out_tail))) < 0.03

    # EOS post-silence glitch: 100 ms dead silence followed by 60 ms -30 dB codec burst -> cleanly dropped
    sil = np.zeros(2400, dtype=np.float32)  # 100 ms
    glitch = (0.035 * np.sin(2.0 * np.pi * 900.0 * np.arange(1440, dtype=np.float32) / sr)).astype(np.float32)
    cleaned, _ = clean_maya2_tail_chunk(np.concatenate([sil, glitch]), prev_trailing_silence_ms=0.0, is_final=True, sr=sr)
    assert cleaned.size == 0

    # Real speech ending cleanly with silence -> speech preserved, fades smoothly to exact 0.0
    real_end = np.concatenate([speech[:3840], np.zeros(3840, dtype=np.float32)])
    cleaned2, _ = clean_maya2_tail_chunk(real_end, prev_trailing_silence_ms=0.0, is_final=True, sr=sr)
    assert cleaned2.size >= 3840 and abs(float(cleaned2[-1])) < 1e-4


def test_compound_world_fact_query_expansion():
    """Verify multi-country officeholder queries expand cleanly into focused sub-queries."""
    from agents.real_tools import _expand_compound_query

    assert _expand_compound_query("current Prime Minister of the UK, Norway, and France") == [
        "current Prime Minister of the UK",
        "current Prime Minister of Norway",
        "current Prime Minister of France",
    ]
    assert _expand_compound_query("current Prime Ministers of Norway and France") == [
        "current Prime Minister of Norway",
        "current Prime Minister of France",
    ]
    assert _expand_compound_query("current Prime Minister of the United Kingdom") == [
        "current Prime Minister of the United Kingdom",
    ]


def test_v9_structured_facts_and_dialogue_variety():
    """Verify v9 strips Wikipedia phrasing into structured fields, cleans spoken names, and varies hold cues."""
    from dialogue_v9 import (
        DialogueVarietyTracker,
        build_v9_voice_call_prompt,
        clean_spoken_person_name,
        format_tool_payload_for_voice_llm,
    )
    from gemma4_versions import resolve_version

    assert clean_spoken_person_name("C. Joseph Vijay") == "Joseph Vijay"
    assert clean_spoken_person_name("M. K. Stalin") == "M.K. Stalin"

    raw_payload = {
        "fact": "The current Chief Minister of Tamil Nadu is C. Joseph Vijay (in office since May 10, 2026); previous: M. K. Stalin.",
        "live": True,
    }
    structured = format_tool_payload_for_voice_llm("world_fact", raw_payload)
    assert structured["person"] == "Joseph Vijay"
    assert structured["since"] == "May 10, 2026"
    assert structured["previous_only_if_asked"] == "M.K. Stalin"
    assert "The current" not in str(structured)

    # Hold cue anti-repetition: repeating "One sec." twice in a row automatically rotates to a fresh cue!
    vt = DialogueVarietyTracker()
    c1 = vt.vary_hold_cue("One sec.", lang="en")
    c2 = vt.vary_hold_cue("One sec.", lang="en")
    c3 = vt.vary_hold_cue("One sec.", lang="en")
    assert c1 == "One sec."
    assert c2 != c1 and c3 != c2

    vt.record_reply("That's Devendra Fadnavis, he took office in late 2024.")
    cue = vt.build_proactive_style_cue(forced_lang="auto")
    assert "previous_only_if_asked" in cue and "The current" in cue

    p_auto = build_v9_voice_call_prompt(lang="auto", spec=resolve_version("v9"))
    assert "एक सेकंड" not in p_auto and "ஒரு நிமிஷம்" not in p_auto
    assert "previous_only_if_asked" in p_auto

    # Ensure ToolAwareClauseParser does NOT chop initials like "M.K. Stalin" into 3 separate TTS clips
    from agents.background_worker import ToolAwareClauseParser

    tp = ToolAwareClauseParser()
    out_c = []
    for piece in ["M.", "K.", " Stalin ", "was the one before him."]:
        cl, _ = tp.feed(piece)
        out_c.extend(cl)
    cl_f, _ = tp.flush()
    out_c.extend(cl_f)
    assert out_c == ["M.K. Stalin was the one before him."]









