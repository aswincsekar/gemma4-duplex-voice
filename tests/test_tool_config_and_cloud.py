"""End-to-end tests for declarative YAML tool configs (`agents/tool_config.py`) and Cloud Run server (`cloud/server.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import httpx
import pytest

from agents.background_worker import build_default_task_manager
from agents.bg_orchestrator import BackgroundAgentOrchestrator, ProactiveDeliveryQueue, register_v3_v4_tools
from agents.tool_config import (
    HttpToolConfig,
    apply_tool_config_to_manager,
    expand_env_vars,
    extract_dotted_path,
    load_tool_config,
    make_http_tool_handler,
    render_fast_path_prompt_section,
)
from dialogue_v9 import build_v10_compact_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_and_apply_all_three_yaml_profiles():
    """Verify default cloud, logistics, and in-store edge YAML configs enforce denylists & register HTTP tools."""
    for rel, expected_profile, expected_tts, must_have in [
        ("configs/tools_default.yaml", "cloud_voice_assistant", True, "currency_rate"),
        ("configs/tools_logistics.yaml", "freight_dispatch", True, "check_order_status"),
        ("configs/tools_instore_edge.yaml", "instore_edge_screen", False, "navigate_screen"),
    ]:
        bundle = load_tool_config(REPO_ROOT / rel)
        assert bundle.profile == expected_profile
        assert bundle.default_tts is expected_tts

        mgr = build_default_task_manager()
        dq = ProactiveDeliveryQueue()
        register_v3_v4_tools(mgr, orchestrator=BackgroundAgentOrchestrator(dq), enable_v5_pipeline=True)
        info = apply_tool_config_to_manager(mgr, bundle)

        # Security denylist MUST remove local bash/file tools on every cloud profile!
        for dangerous in ("run_bash", "read_file", "search_files", "grep_code", "system_status"):
            assert dangerous not in mgr._specs
        assert must_have in mgr._specs
        assert must_have in info["added_http_tools"]

        sec = render_fast_path_prompt_section(mgr, bundle)
        prompt = build_v10_compact_prompt(lang="auto", custom_tools_section=sec, persona_hint=bundle.persona_hint)
        assert len(prompt.split()) < 450


def test_http_tool_env_projection_cache_confirm_and_fallback(monkeypatch):
    """Verify REST webhook tool middleware: env secrets, dotted projection, TTL cache, confirmation gate, retries."""
    monkeypatch.setenv("TEST_DEMO_TOKEN", "secret-xyz-123")
    assert expand_env_vars("Bearer ${TEST_DEMO_TOKEN}") == "Bearer secret-xyz-123"
    assert extract_dotted_path({"data": {"items": [{"status": "in_transit"}]}}, "data.items.0.status") == "in_transit"

    call_count = {"n": 0}

    def _mock_transport(req: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        assert req.headers.get("Authorization") == "Bearer secret-xyz-123"
        if "fail" in str(req.url):
            return httpx.Response(503, json={"err": "down"})
        return httpx.Response(
            200,
            json={
                "order": {"id": "ORD-77", "status": "out_for_delivery"},
                "delivery": {"eta_text": "today by 5 PM"},
                "huge_unused_blob": "x" * 4000,
            },
        )

    cli = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    cfg = HttpToolConfig(
        name="track_order",
        description="Track order",
        url="https://api.test.local/orders/{order_id}",
        headers={"Authorization": "Bearer ${TEST_DEMO_TOKEN}"},
        cache_ttl_s=60.0,
        retries=1,
        response_fields={"status": "order.status", "eta": "delivery.eta_text"},
        confirm_before_run=True,
        confirmation_prompt="Should I look up order {order_id}?",
        fallback_message="Order API is offline.",
    )
    fn = make_http_tool_handler(cfg, client=cli)
    ev = threading.Event()

    # 1. Safety confirmation gate triggers before network call
    r_conf = fn({"order_id": "ORD-77"}, ev, None)
    assert r_conf["needs_confirmation"] is True and "ORD-77" in r_conf["ask_user"]
    assert call_count["n"] == 0

    # 2. Confirmed call hits API and projects ONLY crisp voice fields (drops 4 KB blob!)
    r1 = fn({"order_id": "ORD-77", "confirmed": True}, ev, None)
    assert r1 == {"status": "out_for_delivery", "eta": "today by 5 PM"}
    assert call_count["n"] == 1

    # 3. Second identical call hits TTL cache (zero extra network calls!)
    r2 = fn({"order_id": "ORD-77", "confirmed": True}, ev, None)
    assert r2["cached"] is True and r2["status"] == "out_for_delivery"
    assert call_count["n"] == 1

    # 4. Upstream 503 retries cleanly and returns friendly spoken fallback
    r_err = fn({"order_id": "fail-99", "confirmed": True}, ev, None)
    assert r_err["error"] == "Order API is offline." and r_err["live"] is False
    assert call_count["n"] == 3  # 1 initial + 1 retry


def test_cloud_run_fastapi_and_websocket_protocol(monkeypatch):
    """Verify Cloud Run server health, hot-reload tool profiles, full-duplex WS audio & zero-TTS edge toggle."""
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("TOOLS_CONFIG", str(REPO_ROOT / "configs" / "tools_default.yaml"))

    from cloud.server import app

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        rd = client.get("/readyz").json()
        assert rd["status"] == "ready" and rd["profile"] == "cloud_voice_assistant"

        # Inspect active tools
        tl = client.get("/v1/tools").json()
        assert "currency_rate" in tl["summary"]["active_tools"]
        assert "run_bash" not in tl["summary"]["active_tools"]

        # Hot-reload to logistics profile without restarting server!
        rl = client.post("/v1/reload-tools", json={"config_path": "configs/tools_logistics.yaml"})
        assert rl.status_code == 200 and rl.json()["summary"]["profile"] == "freight_dispatch"
        assert "check_order_status" in rl.json()["summary"]["active_tools"]

        # Reset back to default profile
        client.post("/v1/reload-tools", json={"config_path": "configs/tools_default.yaml"})

        # WebSocket session: text turn with TTS=true streams JSON clauses + binary 24 kHz PCM
        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready" and ready["tts"] is True

            ws.send_json({"type": "text", "text": "Hello!"})
            saw_clause = False
            saw_audio_bytes = False
            while True:
                msg = ws.receive()
                if msg.get("bytes"):
                    saw_audio_bytes = True
                elif msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "assistant_clause":
                        saw_clause = True
                    elif ev["type"] == "turn_done":
                        break
            assert saw_clause and saw_audio_bytes

            # Switch same session to zero-TTS edge screen mode (tts=false) -> ZERO audio bytes sent!
            ws.send_json({"type": "config", "tts": False, "config_path": "configs/tools_instore_edge.yaml"})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack" and ack["tts"] is False and ack["profile"] == "instore_edge_screen"

            ws.send_json({"type": "text", "text": "Show checkout"})
            saw_audio_edge = False
            while True:
                msg = ws.receive()
                if msg.get("bytes"):
                    saw_audio_edge = True
                elif msg.get("text"):
                    if json.loads(msg["text"])["type"] == "turn_done":
                        break
            assert not saw_audio_edge

            # Instant barge-in acknowledgment
            ws.send_json({"type": "barge_in"})
            assert ws.receive_json()["type"] == "barge_in_ack"
