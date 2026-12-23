"""Comprehensive unit + integration tests for Hybrid Async Escalation (v11.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from agents.async_escalation import (
    AsyncEscalationManager,
    AutoEscalationPolicy,
    EscalationConfig,
    HumanEscalationConfig,
    LLMEscalationConfig,
    extract_interactions_text,
    normalize_escalation_model,
    register_escalation_tools,
)
from agents.background_worker import build_default_task_manager
from agents.bg_orchestrator import ProactiveDeliveryQueue
from agents.tool_config import load_tool_config
from dialogue_v9 import build_v10_compact_prompt, format_tool_payload_for_voice_llm
from gemma4_versions import resolve_version


def test_deprecated_gemini_model_mapping_and_interactions_extraction() -> None:
    model, note = normalize_escalation_model("gemini-3.5-flash")
    assert model == "gemini-helium"
    assert note is not None and "gemini-helium" in note

    model2, note2 = normalize_escalation_model("gemini-helium")
    assert model2 == "gemini-helium"
    assert note2 is None

    # Standard Gemini Interactions API `steps` format
    sample_resp = {
        "id": "int_123",
        "status": "completed",
        "steps": [
            {"type": "thought", "signature": "sig_abc", "summary": "Comparing SQLite and Postgres..."},
            {
                "type": "model_output",
                "content": [
                    {"type": "text", "text": "Use SQLite for single-device kiosks because it needs zero network setup."},
                ],
            },
        ],
    }
    assert extract_interactions_text(sample_resp) == "Use SQLite for single-device kiosks because it needs zero network setup."


def test_gemini_interactions_rest_escalation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: Dict[str, Any] = {}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "int_live_1",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": "**Answer:** SQLite is ideal for offline kiosks, while Postgres shines for multi-store sync.",
                            }
                        ],
                    }
                ],
            },
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    cfg = EscalationConfig(
        enabled=True,
        llm=LLMEscalationConfig(
            provider="gemini",
            model="gemini-3.5-flash",  # verifies automatic mapping -> gemini-helium
            thinking_level="medium",
            google_search=True,
        ),
        human=HumanEscalationConfig(ticket_log_path=str(tmp_path / "tickets.jsonl")),
    )
    mgr = AsyncEscalationManager(cfg, session_id="sess_1")
    mgr._http = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    mgr.record_turn("user", "We are building in-store edge kiosks.")

    res = mgr.run_llm_escalation_sync(
        {"question": "Compare SQLite vs Postgres for edge kiosks", "reason": "architecture", "language": "en"}
    )

    assert res["ticket_id"].startswith("ESC-LLM-")
    assert "gemini-helium" in res["escalated_to"]
    assert "**" not in res["answer"]  # markdown stripped for clean voice TTS
    assert "SQLite" in res["answer"]
    assert captured["url"].endswith("/v1/interactions")
    assert captured["headers"].get("x-goog-api-key") == "test-key-123"
    assert captured["headers"].get("api-revision") == "2026-05-20"
    assert captured["body"]["model"] == "gemini-helium"
    assert captured["body"]["generation_config"]["thinking_level"] == "medium"  # preserves configured medium for architecture
    assert captured["body"]["tools"] == [{"type": "google_search"}]


def test_human_webhook_escalation_and_live_callback_resolution(tmp_path: Path) -> None:
    webhook_hits: List[Dict[str, Any]] = []

    def _hook(request: httpx.Request) -> httpx.Response:
        webhook_hits.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    dq = ProactiveDeliveryQueue(normal_idle_s=0.0, urgent_idle_s=0.0)
    log_file = tmp_path / "tickets.jsonl"
    cfg = EscalationConfig(
        human=HumanEscalationConfig(
            enabled=True,
            webhook_url="https://hooks.example.test/dispatch",
            default_queue="dispatch_supervisor",
            callback_base_url="https://voice.example.test",
            ticket_log_path=str(log_file),
        )
    )
    mgr = AsyncEscalationManager(cfg, delivery_queue=dq, session_id="call_42")
    mgr._http = httpx.Client(transport=httpx.MockTransport(_hook))
    mgr.record_turn("user", "Driver says Bay 4 dock is locked.")

    res = mgr.run_human_escalation_sync(
        {"summary": "Driver stuck at Bay 4 dock", "urgency": "urgent", "reason": "dock_locked"}
    )
    tid = res["ticket_id"]
    assert tid.startswith("ESC-HUM-")
    assert res["webhook_delivered"] is True
    assert res["queue"] == "dispatch_supervisor"
    assert len(webhook_hits) == 1
    assert webhook_hits[0]["callback_url"] == f"https://voice.example.test/v1/escalations/{tid}/resolve"
    assert log_file.exists()

    # Human supervisor resolves ticket asynchronously -> pushes urgent proactive reply into voice queue!
    resolved = mgr.resolve_human_ticket(tid, "Tell the driver Bay 6 is unlocked and ready right now.", agent_name="Sarah")
    assert resolved is not None
    assert resolved.status == "completed"
    ready = dq.pop_ready(user_idle_s=0.2, assistant_speaking=False)
    assert len(ready) == 1
    assert ready[0].priority == "urgent"
    assert ready[0].name == "human_escalation_reply"
    assert "Bay 6" in ready[0].payload["message"]


def test_hybrid_auto_escalation_triggers_and_cooldown(tmp_path: Path) -> None:
    delivered: List[Any] = []
    ev_done = threading.Event()

    def _mock_gemini(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "steps": [
                    {"type": "model_output", "content": [{"type": "text", "text": "Compound interest comes to 16,289 rupees."}]}
                ]
            },
        )

    cfg = EscalationConfig(
        llm=LLMEscalationConfig(provider="gemini", model="gemini-helium", fallback_local=True),
        human=HumanEscalationConfig(ticket_log_path=str(tmp_path / "tickets.jsonl")),
        auto_trigger=AutoEscalationPolicy(enabled=True, cooldown_s=10.0),
    )
    os.environ["GEMINI_API_KEY"] = "test-auto-key"
    try:
        mgr = AsyncEscalationManager(cfg, session_id="auto_test")
        mgr._http = httpx.Client(transport=httpx.MockTransport(_mock_gemini))

        def _on_res(tid: str, name: str, pay: Dict[str, Any]) -> None:
            delivered.append((tid, name, pay))
            ev_done.set()

        # 1. Auto-trigger on E4B low-confidence hedge
        t1 = mgr.maybe_auto_escalate(
            user_text="What is 10000 compounded at 5 percent for 10 years?",
            assistant_spoken="I'm not sure I can calculate that accurately right now.",
            tool_cmds=[],
            on_async_result=_on_res,
        )
        assert t1 is not None
        assert ev_done.wait(timeout=3.0)
        assert delivered[0][1] == "escalate"
        assert "16,289" in delivered[0][2]["answer"]

        # 2. Same topic within cooldown -> suppressed!
        t_dup = mgr.maybe_auto_escalate(
            user_text="What is 10000 compounded at 5 percent for 10 years?",
            assistant_spoken="I'm not sure I can calculate that accurately right now.",
            tool_cmds=[],
            on_async_result=_on_res,
        )
        assert t_dup is None

        # 3. Valid `world_fact` with `fact` key AND valid `web_search` with `answer` key MUST NOT false-positive auto-escalate!
        t_valid = mgr.maybe_auto_escalate(
            failed_tool_result=(
                "world_fact",
                {"query": "current Prime Minister of Canada", "live": True, "fact": "Mark Carney has been PM since March 2025."},
            ),
            on_async_result=_on_res,
        )
        assert t_valid is None
        t_valid_web = mgr.maybe_auto_escalate(
            failed_tool_result=(
                "web_search",
                {"query": "current Chief Minister of Maharashtra", "live": True, "answer": "Devendra Fadnavis has been CM since Dec 2024."},
            ),
            on_async_result=_on_res,
        )
        assert t_valid_web is None

        # 4. Auto-trigger on genuinely empty world_fact tool result
        ev2 = threading.Event()
        delivered2: List[Any] = []
        t2 = mgr.maybe_auto_escalate(
            failed_tool_result=("world_fact", {"found": False, "query": "newly elected mayor of obscure town"}),
            on_async_result=lambda a, b, c: (delivered2.append((a, b, c)), ev2.set()),
        )
        assert t2 is not None
        assert ev2.wait(timeout=3.0)
        assert delivered2[0][1] == "escalate"

        # 5. Auto-rescue when E4B says "I don't have details on..." OR misroutes a fact query to `tool_search`!
        ev3 = threading.Event()
        delivered3: List[Any] = []
        t3 = mgr.maybe_auto_escalate(
            assistant_spoken="Sorry, I couldn't find any information about his family.",
            tool_cmds=[{"action": "TOOL", "name": "tool_search", "args": {"query": "Samrat Choudhary family"}}],
            on_async_result=lambda a, b, c: (delivered3.append((a, b, c)), ev3.set()),
        )
        assert t3 is not None
        assert ev3.wait(timeout=3.0)
        assert delivered3[0][1] == "escalate"
        assert "Samrat Choudhary family" in delivered3[0][2]["question"]
    finally:
        os.environ.pop("GEMINI_API_KEY", None)


def test_yaml_configs_v11_version_and_cloud_ws_human_resolve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. v11 version & prompt hooks (latest is now v12, while v11 remains explicitly selectable)
    spec = resolve_version("v11")
    assert spec.tag == "v11" and spec.async_escalation is True
    assert spec.default_escalation_model == "gemini-3.5-flash-lite"

    prompt = build_v10_compact_prompt(enable_escalation=True)
    assert 'name="escalate"' in prompt and 'name="escalate_human"' in prompt

    formatted = format_tool_payload_for_voice_llm("escalate", {"answer": "Use SQLite.", "escalated_to": "gemini_rest:gemini-helium"})
    assert formatted["escalated_answer"] == "Use SQLite."

    # 2. All 3 YAML profiles load clean escalation blocks
    for rel, expected_queue in (
        ("configs/tools_default.yaml", "general_support"),
        ("configs/tools_logistics.yaml", "dispatch_supervisor"),
        ("configs/tools_instore_edge.yaml", "store_manager"),
    ):
        b = load_tool_config(Path(__file__).resolve().parents[1] / rel)
        assert b.escalation.enabled is True
        assert b.escalation.human.default_queue == expected_queue

    # 3. Cloud Run server WebSocket + live `/v1/escalations/{ticket_id}/resolve` human callback!
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TOOLS_CONFIG", str(Path(__file__).resolve().parents[1] / "configs" / "tools_default.yaml"))
    from cloud.server import STATE, app

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "ready"
            assert "escalate" in hello["tools"] and "escalate_human" in hello["tools"]

            # Trigger explicit human escalation via mock engine
            ws.send_json({"type": "text", "text": "Please connect me to a human supervisor right now"})
            ticket_id = ""
            for _ in range(16):
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    continue
                ev = json.loads(msg["text"])
                if ev.get("type") == "tool_result" and ev.get("tool") == "escalate_human":
                    ticket_id = ev["payload"]["ticket_id"]
                if ev.get("type") == "turn_done" and ev.get("proactive") and ticket_id:
                    break
            assert ticket_id.startswith("ESC-HUM-")

            # Check GET /v1/escalations lists the live ticket
            lst = client.get("/v1/escalations")
            assert lst.status_code == 200
            assert any(t["ticket_id"] == ticket_id for t in lst.json()["tickets"])

            # External ops/Slack resolves the human ticket while call is still open -> proactive briefing fires!
            res_r = client.post(
                f"/v1/escalations/{ticket_id}/resolve",
                json={"reply": "Tell the customer their refund is approved immediately.", "agent_name": "Priya"},
            )
            assert res_r.status_code == 200
            assert res_r.json()["resolved"] is True

            saw_human_reply = False
            for _ in range(12):
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    continue
                ev = json.loads(msg["text"])
                if ev.get("type") == "tool_result" and ev.get("tool") == "human_escalation_reply":
                    saw_human_reply = True
                if ev.get("type") == "turn_done" and ev.get("proactive") and saw_human_reply:
                    break
            assert saw_human_reply
