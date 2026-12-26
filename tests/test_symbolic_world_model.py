"""Comprehensive unit + integration tests for v12 Continual Symbolic World Model (SWM)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
import pytest

from agents.async_escalation import (
    AsyncEscalationManager,
    EscalationConfig,
    HumanEscalationConfig,
    LLMEscalationConfig,
)
from agents.background_worker import build_default_task_manager
from agents.symbolic_world_model import (
    SessionWorldState,
    SymbolicWorldModel,
    WorldModelConfig,
    register_world_model_tools,
)
from agents.tool_config import load_tool_config
from dialogue_v9 import build_v10_compact_prompt
from gemma4_versions import VERSION_SPECS, format_version_banner, resolve_version

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v12_version_registry_and_lean_prompt_budget(tmp_path: Path) -> None:
    spec = resolve_version("v12")
    assert spec.tag == "v12"
    assert spec.semver == "12.0.0"
    assert spec.symbolic_world_model is True
    assert spec.async_escalation is True
    assert "v12_symbolic_world_model" in format_version_banner(spec)
    # All previous versions v1..v13 remain intact and resolvable
    for tag in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13"):
        assert tag in VERSION_SPECS
        assert resolve_version(tag).tag == tag

    # Verify strict prompt budget enforcement (keeps v10 LoRA fast & clean!)
    wm = SymbolicWorldModel(
        profile="cloud_voice_assistant",
        config=WorldModelConfig(max_prompt_rules=3, max_prompt_chars=360),
        store_path=tmp_path / "wm_budget.json",
    )
    for i in range(8):
        wm.upsert_rule(
            kind="policy",
            instruction=f"Operational rule number {i}: always verify customer reference identifier {i} before modifying records.",
            source="user_taught",
            status="active",
        )
    wm_sec = wm.render_prompt_context()
    assert wm_sec.startswith("Domain Rules")
    assert len(wm_sec) <= 360

    full_prompt = build_v10_compact_prompt(
        lang="auto",
        enable_escalation=True,
        world_model_section=wm_sec,
    )
    assert "Domain Rules" in full_prompt
    assert len(full_prompt.split()) < 480


def test_deterministic_pretool_verifier_redirects_transforms_and_preconditions(tmp_path: Path) -> None:
    # 1. Default voice assistant: redirects future election & family bio queries from `world_fact` -> `web_search`!
    wm_default = SymbolicWorldModel(profile="cloud_voice_assistant", store_path=tmp_path / "default_wm.json")
    sess = SessionWorldState(session_id="s1")

    dec_ok = wm_default.verify_and_transform_tool_call(
        "world_fact",
        {"query": "current Prime Minister of Canada"},
        session_state=sess,
        available_tools=["world_fact", "web_search", "escalate"],
    )
    assert dec_ok.decision == "allow"
    assert dec_ok.tool_name == "world_fact"

    # Reverse fast-path: `web_search` called for current officeholder redirects to structured `world_fact` (0.1 ms, no ping-pong!)
    dec_inc = wm_default.verify_and_transform_tool_call(
        "web_search",
        {"query": "current Chief Minister of Andhra Pradesh"},
        session_state=sess,
        available_tools=["world_fact", "web_search", "escalate"],
    )
    assert dec_inc.decision == "redirect"
    assert dec_inc.tool_name == "world_fact"
    assert "SWM-SEED-INCUMBENT-FASTPATH" in dec_inc.matched_rule_ids

    # Detailed relational/historical query ("before Eknath Shinde") redirects straight to `escalate` with `question` param!
    dec_hist = wm_default.verify_and_transform_tool_call(
        "world_fact",
        {"query": "Chief Minister of Maharashtra before Eknath Shinde"},
        session_state=sess,
        available_tools=["world_fact", "web_search", "escalate"],
    )
    assert dec_hist.decision == "redirect"
    assert dec_hist.tool_name == "escalate"
    assert dec_hist.params["question"] == "Chief Minister of Maharashtra before Eknath Shinde"
    assert "SWM-SEED-DETAILED-ESCALATE" in dec_hist.matched_rule_ids

    dec_future = wm_default.verify_and_transform_tool_call(
        "world_fact",
        {"query": "next election date in India"},
        session_state=sess,
        available_tools=["world_fact", "web_search", "escalate"],
    )
    assert dec_future.decision == "redirect"
    assert dec_future.tool_name == "web_search"
    assert dec_future.params["query"] == "next election date in India"
    assert "SWM-SEED-FUTURE-SEARCH" in dec_future.matched_rule_ids

    dec_family = wm_default.verify_and_transform_tool_call(
        "world_fact",
        {"query": "Samrat Choudhary family details"},
        session_state=sess,
        available_tools=["world_fact", "web_search", "escalate"],
    )
    assert dec_family.decision == "redirect"
    assert dec_family.tool_name == "web_search"
    assert dec_family.params["query"] == "Samrat Choudhary family details"

    # Guard against LLM-compiled param_map typos (e.g. `{"query": "user_query"}` on `web_search`)
    wm_default.upsert_rule(
        kind="tool_redirect",
        instruction="Redirect crypto price queries to web_search.",
        applies_to_tools=["world_fact"],
        trigger_patterns=[r"\b(bitcoin|crypto)\b"],
        action={"op": "redirect_tool", "to_tool": "web_search", "param_map": {"query": "user_query"}},
        source="user_taught",
        status="active",
    )
    dec_crypto = wm_default.verify_and_transform_tool_call(
        "world_fact",
        {"query": "bitcoin price today"},
        available_tools=["world_fact", "web_search"],
    )
    assert dec_crypto.decision == "redirect" and dec_crypto.tool_name == "web_search"
    assert dec_crypto.params.get("query") == "bitcoin price today"

    # 2. Freight dispatch profile: param normalization + precondition confirmation gate + explicit state transitions
    wm_freight = SymbolicWorldModel(profile="freight_dispatch", store_path=tmp_path / "freight_wm.json")
    f_sess = SessionWorldState(session_id="drv_1")

    dec_norm = wm_freight.verify_and_transform_tool_call(
        "check_order_status",
        {"shipment_id": " ld-4821 "},
        session_state=f_sess,
    )
    assert dec_norm.decision == "rewrite"
    assert dec_norm.params["shipment_id"] == "LD-4821"

    dec_block = wm_freight.verify_and_transform_tool_call(
        "book_load",
        {"load_id": "LD-4821"},
        session_state=f_sess,
    )
    assert dec_block.decision == "block"
    assert dec_block.block_payload is not None
    assert dec_block.block_payload["needs_confirmation"] is True
    assert "LD-4821" in dec_block.block_payload["ask_user"]

    # Even if the LLM hallucinates `confirmed=True` in tool args, server-owned `driver_confirmed` slot still blocks!
    dec_hallucinated = wm_freight.verify_and_transform_tool_call(
        "book_load",
        {"load_id": "LD-4821", "confirmed": True},
        session_state=f_sess,
    )
    assert dec_hallucinated.decision == "block"
    assert f_sess.verified_slots.get("pending_confirm_slot") == "driver_confirmed"

    # Once the user explicitly confirms in a follow-up turn, SWM unlocks `driver_confirmed`
    wm_freight.learn_from_user_utterance("Yes, go ahead and book it.", session_state=f_sess)
    assert f_sess.has_slot("driver_confirmed")

    dec_allow = wm_freight.verify_and_transform_tool_call(
        "book_load",
        {"load_id": "LD-4821", "confirmed": True},
        session_state=f_sess,
    )
    assert dec_allow.decision == "allow"

    # One-shot consumption: after `book_load` succeeds, `driver_confirmed` resets for the next booking
    wm_freight.observe_tool_result("book_load", {"load_id": "LD-4821", "booked": True}, session_state=f_sess)
    assert not f_sess.has_slot("driver_confirmed")

    # State machine transitions on tool completion
    wm_freight.observe_tool_result("find_loads", {"loads": [{"id": "LD-4821"}]}, session_state=f_sess)
    assert f_sess.current_state == "loads_quoted"
    assert f_sess.has_slot("load_searched")
    compact = f_sess.render_compact()
    assert "loads_quoted" in compact and "load_searched" in compact


def test_compressive_dedup_corroboration_persistence_and_auto_demotion(tmp_path: Path) -> None:
    store = tmp_path / "compress_wm.json"
    wm = SymbolicWorldModel(
        profile="freight_dispatch",
        config=WorldModelConfig(
            corroboration_threshold=2,
            demote_min_hits=4,
            demote_max_failure_rate=0.60,
            max_total_rules=10,
        ),
        store_path=store,
    )

    # First occurrence from LLM escalation -> starts as `candidate` (safe against 1 noisy voice call!)
    r1, op1 = wm.upsert_rule(
        kind="param_transform",
        instruction="Strip leading HASH prefix from dock codes before dock lookup.",
        applies_to_tools=["dock_lookup"],
        action={"op": "param_transform", "field": "dock_id", "transform": "strip_prefix", "prefix": "#"},
        source="llm_escalation",
    )
    assert op1 == "created"
    assert r1.status == "candidate"
    assert r1.corroborations == 1

    # Second equivalent occurrence -> compresses/merges into SAME rule & promotes to `active`!
    r2, op2 = wm.upsert_rule(
        kind="param_transform",
        instruction="Strip leading # prefix from dock codes before calling dock_lookup.",
        applies_to_tools=["dock_lookup"],
        action={"op": "param_transform", "field": "dock_id", "transform": "strip_prefix", "prefix": "#"},
        source="llm_escalation",
    )
    assert op2 == "promoted"
    assert r2.rule_id == r1.rule_id
    assert r2.status == "active"
    assert r2.corroborations == 2

    # Reload from disk and verify exact persistence
    wm_reloaded = SymbolicWorldModel(profile="freight_dispatch", store_path=store)
    dec = wm_reloaded.verify_and_transform_tool_call("dock_lookup", {"dock_id": "#BAY-7"})
    assert dec.decision == "rewrite"
    assert dec.params["dock_id"] == "BAY-7"

    # Self-healing feedback: if a learned rule repeatedly leads to failed outcomes, auto-demote it!
    for _ in range(3):
        wm_reloaded.record_outcome([r1.rule_id], success=False)
    demoted = wm_reloaded.record_outcome([r1.rule_id], success=False)
    assert r1.rule_id in demoted
    # Once demoted, verifier no longer fires it!
    dec_after = wm_reloaded.verify_and_transform_tool_call("dock_lookup", {"dock_id": "#BAY-7"})
    assert dec_after.decision == "allow"
    assert dec_after.params["dock_id"] == "#BAY-7"


def test_continual_learning_loop_gemini_compiler_and_human_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Prove full v11+v12 loop: escalation -> Gemini 3.5 Flash-Lite compiler -> corroboration -> 0-escalation local fix!"""
    compiler_calls: List[Dict[str, Any]] = []

    def _mock_compiler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        compiler_calls.append(body)
        return httpx.Response(
            200,
            json={
                "id": "int_swm_1",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "op": "add_rule",
                                        "kind": "tool_redirect",
                                        "applies_to_tools": ["world_fact"],
                                        "trigger_patterns": [r"\b(stock price|share price|ticker)\b"],
                                        "instruction": "Redirect live stock price queries from world_fact to web_search.",
                                        "action": {
                                            "op": "redirect_tool",
                                            "to_tool": "web_search",
                                            "param_map": {"query": "query"},
                                        },
                                        "confidence": 0.84,
                                    }
                                ),
                            }
                        ],
                    }
                ],
            },
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-swm-key")
    wm = SymbolicWorldModel(
        profile="cloud_voice_assistant",
        config=WorldModelConfig(
            compiler_model="gemini-3.5-flash-lite",
            corroboration_threshold=2,
            auto_promote_human_rules=True,
        ),
        store_path=tmp_path / "loop_wm.json",
        http_client=httpx.Client(transport=httpx.MockTransport(_mock_compiler)),
    )

    # Episode 1: `world_fact` missed a live stock price -> LLM escalated & resolved -> compiler produces `candidate`
    ep1 = {
        "source": "llm_escalation",
        "failed_tool": "world_fact",
        "user_query": "What is Nvidia stock price right now?",
        "reason": "empty_tool_result:world_fact",
        "resolution": "Nvidia shares are trading around 142 dollars.",
    }
    res1 = wm.compile_experience_sync(ep1, use_llm=True)
    assert res1["compiled"] is True
    assert res1["op"] == "created"
    assert res1["rule"]["status"] == "candidate"
    assert compiler_calls[0]["model"] == "gemini-3.5-flash-lite"

    # Before promotion, candidate does NOT redirect live calls yet
    d_before = wm.verify_and_transform_tool_call(
        "world_fact", {"query": "Apple stock price"}, available_tools=["world_fact", "web_search"]
    )
    assert d_before.decision == "allow"

    # Episode 2: Second similar failure corroborates -> auto-promotes to `active`!
    ep2 = {
        "source": "llm_escalation",
        "failed_tool": "world_fact",
        "user_query": "What is Tesla share price today?",
        "reason": "empty_tool_result:world_fact",
        "resolution": "Tesla is trading at 265 dollars.",
    }
    res2 = wm.compile_experience_sync(ep2, use_llm=True)
    assert res2["compiled"] is True
    assert res2["op"] == "promoted"
    assert res2["rule"]["status"] == "active"

    # Episode 3: Future call is deterministically redirected to `web_search` in <1 ms with ZERO escalation!
    d_after = wm.verify_and_transform_tool_call(
        "world_fact", {"query": "Apple stock price"}, available_tools=["world_fact", "web_search"]
    )
    assert d_after.decision == "redirect"
    assert d_after.tool_name == "web_search"

    # Human supervisor ticket resolution via AsyncEscalationManager -> immediately compiles & auto-promotes active rule!
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)  # also tests heuristic offline compiler!
    compiled_ev = threading.Event()
    esc_cfg = EscalationConfig(
        llm=LLMEscalationConfig(enabled=False),
        human=HumanEscalationConfig(ticket_log_path=str(tmp_path / "hum_tickets.jsonl")),
    )
    esc_mgr = AsyncEscalationManager(
        esc_cfg,
        on_experience=lambda ep: wm.compile_experience_async(ep, on_done=lambda _: compiled_ev.set()),
        session_id="hum_sess",
    )
    hum = esc_mgr.run_human_escalation_sync({"summary": "Customer wants refund over 500 dollars"})
    esc_mgr.resolve_human_ticket(
        hum["ticket_id"],
        "Always require manager approval for refunds above 500 dollars.",
        agent_name="OpsLead",
    )
    assert compiled_ev.wait(timeout=3.0)
    active_instructions = [r["instruction"] for r in wm.list_rules(status="active")]
    assert any("refunds above 500" in ins.lower() for ins in active_instructions)


def test_voice_tools_and_cloud_run_world_model_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. Inspectable voice tools (`teach_rule`, `approve_rule`, `world_model_status`)
    wm = SymbolicWorldModel(profile="cloud_voice_assistant", store_path=tmp_path / "tools_wm.json")
    sess = SessionWorldState(session_id="t1")
    mgr = build_default_task_manager()
    register_world_model_tools(mgr, wm, session_state=sess)

    # Teach rule directly via tool
    out_t = mgr._specs["teach_rule"].fn({"instruction": "Never read raw URLs aloud during voice replies."}, threading.Event())
    assert out_t["saved"] is True and out_t["status"] == "active"

    # Add a candidate and approve via tool
    cand, _ = wm.upsert_rule(
        kind="policy",
        instruction="Prefer Celsius temperatures for callers in India.",
        source="llm_escalation",
        status="candidate",
    )
    out_a = mgr._specs["approve_rule"].fn({"rule_id": cand.rule_id}, threading.Event())
    assert out_a["approved"] is True and out_a["status"] == "active"

    st = mgr._specs["world_model_status"].fn({}, threading.Event())
    assert st["active_count"] >= 4

    # 2. All 3 YAML configs load clean `world_model:` sections
    for rel in ("configs/tools_default.yaml", "configs/tools_logistics.yaml", "configs/tools_instore_edge.yaml"):
        b = load_tool_config(REPO_ROOT / rel)
        assert b.world_model.enabled is True
        assert "world_model" in b.enabled_builtin_packs

    # 3. Cloud Run FastAPI `/v1/world-model` CRUD + compile endpoints
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TOOLS_CONFIG", str(REPO_ROOT / "configs" / "tools_default.yaml"))

    from cloud.server import STATE, app

    with TestClient(app) as client:
        # Isolate store path to tmp_path so test doesn't leave extra rules in repo artifacts
        assert STATE.world_model is not None
        STATE.world_model.store_path = tmp_path / "cloud_wm.json"
        STATE.world_model.save()

        rd = client.get("/readyz").json()
        assert rd["status"] == "ready" and rd["version"] == "14.0.0"
        assert rd["world_model_active_rules"] >= 2

        g0 = client.get("/v1/world-model").json()
        assert g0["enabled"] is True and g0["profile"] == "cloud_voice_assistant"

        # Add candidate rule via REST API
        add_r = client.post(
            "/v1/world-model/rules",
            json={
                "kind": "policy",
                "instruction": "Always mention time zone when stating flight arrival times.",
                "status": "candidate",
                "source": "llm_escalation",
            },
        )
        assert add_r.status_code == 200
        rid = add_r.json()["rule"]["rule_id"]
        assert add_r.json()["rule"]["status"] == "candidate"

        # Promote candidate -> active via REST API
        prom_r = client.post(f"/v1/world-model/rules/{rid}/promote")
        assert prom_r.status_code == 200 and prom_r.json()["rule"]["status"] == "active"

        # Compile an episode via REST API (heuristic offline path)
        comp_r = client.post(
            "/v1/world-model/compile",
            json={
                "use_llm": False,
                "source": "human_resolution",
                "user_query": "Can I cancel after dispatch?",
                "resolution": "Always check dispatch status before confirming order cancellation.",
            },
        )
        assert comp_r.status_code == 200 and comp_r.json()["compiled"] is True

        # Demote/delete rule via REST API
        del_r = client.delete(f"/v1/world-model/rules/{rid}?hard=true")
        assert del_r.status_code == 200 and del_r.json()["deleted"] is True


def test_freight_web_search_redirects_to_find_loads_or_escalate(tmp_path: Path) -> None:
    wm = SymbolicWorldModel(profile="freight_dispatch", store_path=tmp_path / "freight_wm.json")
    avail = ["find_loads", "book_load", "estimate_route", "check_order_status", "escalate", "escalate_human"]

    # Freight query accidentally emitted as web_search -> redirected to find_loads with parsed lane/equipment!
    d1 = wm.verify_and_transform_tool_call(
        "web_search",
        {"query": "available reefer loads from Dallas to Atlanta"},
        available_tools=avail,
    )
    assert d1.decision == "redirect"
    assert d1.tool_name == "find_loads"
    assert d1.params.get("origin") == "Dallas"
    assert d1.params.get("destination") == "Atlanta"
    assert d1.params.get("equipment") == "reefer"

    # Generic available-loads query without cities -> still redirects to find_loads({})
    d2 = wm.verify_and_transform_tool_call(
        "web_search",
        {"query": "available loads right now"},
        available_tools=avail,
    )
    assert d2.decision == "redirect" and d2.tool_name == "find_loads"

    # Non-freight question accidentally emitted as web_search -> redirects cleanly to escalate
    d3 = wm.verify_and_transform_tool_call(
        "web_search",
        {"query": "capital of France"},
        available_tools=avail,
    )
    assert d3.decision == "redirect" and d3.tool_name == "escalate"
    assert d3.params.get("question") == "capital of France"


def test_assistant_memory_extractor_ignores_first_person_echoes(tmp_path: Path) -> None:
    from agents.multiturn_state import UserMemoryStore

    store = UserMemoryStore(path=tmp_path / "mem.json")
    # First-person assistant echoes must NEVER overwrite user profile!
    assert store.maybe_extract_from_assistant_reply("I'm from Madhya Pradesh.") == []
    assert store.maybe_extract_from_assistant_reply("Yes, I'm from Madhya Pradesh.") == []
    assert store.maybe_extract_from_assistant_reply("My name is Nova and I live in Seattle.") == []
    assert store.profile == {}

    # Explicit second-person confirmation DOES save cleanly
    saved = store.maybe_extract_from_assistant_reply("Got it, I'll remember that your name is Aswin.")
    assert "name=Aswin" in saved
    assert store.profile["name"] == "Aswin"

    saved_loc = store.maybe_extract_from_assistant_reply("Got it, you're based in Austin.")
    assert "location=Austin" in saved_loc
    assert store.profile["location"] == "Austin"


def test_swm_voice_taught_aliases_slot_carryover_and_local_corrections(tmp_path: Path) -> None:
    """Verify v14.6 High-ROI SWM: voice-taught aliases, deictic slot carryover, and local zero-API learning."""
    wm = SymbolicWorldModel(
        profile="cloud_voice_assistant",
        scope_id="user_aswin",
        store_path=tmp_path / "swm_aswin.json",
    )
    sess = SessionWorldState(session_id="user_aswin")

    # 1. Voice-taught home & unit rules (<1 ms, zero cloud API)
    learned = wm.learn_from_user_utterance(
        "Remember my home city is Chennai and always use Celsius.",
        session_state=sess,
    )
    assert len(learned) == 2
    assert sess.verified_slots["home_city"] == "Chennai"
    assert sess.verified_slots["unit_pref"] == "Celsius"

    # Deterministic pre-tool alias rewrite across check_weather AND get_time
    d_wx = wm.verify_and_transform_tool_call("check_weather", {"location": "home"}, session_state=sess)
    assert d_wx.decision == "rewrite"
    assert d_wx.params["location"] == "Chennai"

    d_tm = wm.verify_and_transform_tool_call("get_time", {"timezone": "home"}, session_state=sess)
    assert d_tm.decision == "rewrite"
    assert d_tm.params["timezone"] == "Chennai"

    # 2. Cross-turn SessionWorldState slot carryover ("there" -> last_location / last_region)
    wm.observe_tool_result(
        "check_weather",
        {"location": "Pune, Maharashtra, India", "temperature": "29°C"},
        session_state=sess,
    )
    assert sess.verified_slots["last_location"] == "Pune"
    assert sess.verified_slots["last_region"] == "Maharashtra"

    d_there_tm = wm.verify_and_transform_tool_call("get_time", {"timezone": "there"}, session_state=sess)
    assert d_there_tm.decision == "rewrite"
    assert d_there_tm.params["timezone"] == "Pune"
    assert "SWM-SLOT-CARRYOVER" in d_there_tm.matched_rule_ids

    d_there_cm = wm.verify_and_transform_tool_call("world_fact", {"query": "current Chief Minister there"}, session_state=sess)
    assert d_there_cm.decision == "rewrite"
    assert "Maharashtra" in d_there_cm.params["query"]

    # 3. Local zero-API correction learning (phonetic mishear promotes on 2nd corroboration; unrelated switch ignored)
    assert wm.learn_from_tool_correction(
        old_tool="check_weather",
        old_args={"location": "Chennai"},
        new_tool="check_weather",
        new_args={"location": "Kochi"},
        heard_text="oh wait I meant Kochi instead",
    ) is None

    c1 = wm.learn_from_tool_correction(
        old_tool="check_weather",
        old_args={"location": "Cochi"},
        new_tool="check_weather",
        new_args={"location": "Kochi"},
    )
    assert c1 is not None and c1["rule"]["status"] == "candidate"
    c2 = wm.learn_from_tool_correction(
        old_tool="check_weather",
        old_args={"location": "Cochi"},
        new_tool="check_weather",
        new_args={"location": "Kochi"},
    )
    assert c2 is not None and c2["rule"]["status"] == "active"

    d_cochi = wm.verify_and_transform_tool_call("check_weather", {"location": "Cochi"}, session_state=sess)
    assert d_cochi.decision == "rewrite"
    assert d_cochi.params["location"] == "Kochi"


def test_cloud_server_session_scoped_swm_multi_tenant_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-tenant Cloud/Local isolation: User A's SWM rules NEVER leak to User B via ?session_id=."""
    from fastapi.testclient import TestClient
    import cloud.server as srv

    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TTS_BACKEND", "none")

    with TestClient(srv.app) as client:
        # User A connects with session_id=tenant_alpha and teaches home=Chennai
        with client.websocket_connect("/ws/voice?session_id=tenant_alpha") as ws_a:
            ready_a = ws_a.receive_json()
            assert ready_a["type"] == "ready"
            assert ready_a["session_id"] == "tenant_alpha"
            ws_a.send_json({"type": "config", "tts": False})
            assert ws_a.receive_json()["type"] == "config_ack"
            ws_a.send_json({"type": "text", "text": "Remember my home city is Chennai"})
            got_update = False
            for _ in range(10):
                ev = ws_a.receive_json()
                if ev.get("type") == "world_model_rules_update":
                    got_update = True
                    assert any("Chennai" in str(x.get("summary", "")) for x in ev.get("learned", []))
                if ev.get("type") == "turn_done":
                    break
            assert got_update

        # REST check: tenant_alpha has the learned rule; tenant_beta has 0 learned rules!
        r_a = client.get("/v1/world-model?session_id=tenant_alpha").json()
        r_b = client.get("/v1/world-model?session_id=tenant_beta").json()
        assert r_a["scope_id"] == "tenant_alpha"
        assert r_b["scope_id"] == "tenant_beta"
        assert r_a["learned_count"] >= 1
        assert r_b["learned_count"] == 0
        assert any("Chennai" in r["instruction"] for r in r_a["active_rules"])
        assert not any("Chennai" in r["instruction"] for r in r_b["active_rules"])

        # Reconnect User A with same session_id -> learned rule persists cleanly!
        with client.websocket_connect("/ws/voice?session_id=tenant_alpha") as ws_a2:
            ready_a2 = ws_a2.receive_json()
            assert any("Chennai" in r["instruction"] for r in ready_a2["world_model_rules"])


def test_render_compact_isolates_persistent_aliases_from_active_location(tmp_path: Path) -> None:
    """Persistent alias `home_city` must NOT collide with transient `last_location` in `[WORLD_STATE]`."""
    wm = SymbolicWorldModel(profile="cloud_voice_assistant", store_path=tmp_path / "slot_iso.json")
    sess = SessionWorldState(session_id="iso_1")
    wm.learn_from_user_utterance("Remember my home city is Chennai.", session_state=sess)
    wm.observe_tool_result("check_weather", {"location": "Pune, Maharashtra, India"}, session_state=sess)

    compact = sess.render_compact()
    assert "last_location=Pune" in compact
    assert "home_city" not in compact
    assert "Chennai" not in compact


def test_multilingual_hindi_tamil_overlap_steering_cues() -> None:
    """Verify Hindi & Tamil cancel/interrupt/replace cues override noisy overlap misclassifications."""
    from agents.duplex_overlap import parse_overlap_fork_output

    d_hi_cancel = parse_overlap_fork_output(
        'INTENT: BACKCHANNEL\nHEARD: छोड़ो मत ढूंढो उसे\nTOOL: none',
        available_tools=["check_weather"],
    )
    assert d_hi_cancel.intent == "CANCEL_TOOL"
    assert d_hi_cancel.action == "CANCEL_TOOL"

    d_ta_cancel = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: அதை செக் பண்ண வேண்டாம்\nTOOL: check_weather {"location": "Chennai"}',
        available_tools=["check_weather"],
    )
    assert d_ta_cancel.intent == "CANCEL_TOOL"
    assert d_ta_cancel.tool_calls == []

    d_ta_int = parse_overlap_fork_output(
        'INTENT: BACKCHANNEL\nHEARD: nillu nillu yenna songingga\nTOOL: none',
        available_tools=["check_weather"],
    )
    assert d_ta_int.intent == "INTERRUPT"
    assert d_ta_int.action == "HARD_INTERRUPT"

    d_ta_repl = parse_overlap_fork_output(
        'INTENT: ADDITIVE\nHEARD: அதை மாத்தி புனே போடுங்க\nTOOL: check_weather {"location": "Pune"}',
        available_tools=["check_weather"],
    )
    assert d_ta_repl.intent == "REPLACE_TOOL"
    assert d_ta_repl.action == "REPLACE_TOOL"


def test_mlx_tts_router_live_turn_preempts_backchannel_prewarm() -> None:
    """Verify MlxTTSRouter yields backchannel prewarming immediately when a live user turn arrives."""
    import time
    import numpy as np
    from cloud.gemma4_mlx_engine import MlxTTSRouter

    router = MlxTTSRouter(backend="none")
    call_order: list[str] = []

    class _FakeTTSEngine:
        def synthesize_stream(self, text: str, *, cancel_check=None):
            call_order.append(f"start:{text}")
            for i in range(4):
                if cancel_check is not None and cancel_check():
                    call_order.append(f"aborted:{text}")
                    return
                time.sleep(0.02)
                yield np.zeros(240, dtype=np.float32), {"chunk": i}
            call_order.append(f"done:{text}")

    router.backend = "maya2"
    router._engine = _FakeTTSEngine()
    t0 = time.monotonic()
    chunks = list(router.synthesize_stream("Live user reply."))
    dt_ms = (time.monotonic() - t0) * 1000.0
    assert len(chunks) == 4
    assert dt_ms < 250.0
    assert call_order[0] == "start:Live user reply."
    router._closed = True
