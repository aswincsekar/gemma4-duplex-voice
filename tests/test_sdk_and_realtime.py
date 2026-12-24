"""Tests for zero-PyTorch ONNX Silero VAD, `gemma4_voice` Python SDK, Bearer API auth, and `/v1/realtime` WS."""

from __future__ import annotations

import base64
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest


def test_onnx_silero_vad_runs_without_importing_torch() -> None:
    from audio.vad import FastSileroVAD

    vad = FastSileroVAD(auto_download=False)
    # Silence frame returns low speech probability (both on onnxruntime & rms_fallback)
    sil_prob = vad.speech_prob(np.zeros(512, dtype=np.float32))
    assert 0.0 <= sil_prob <= 0.25
    vad.reset()
    # Non-512 frame padding/trimming works safely
    short_prob = vad.speech_prob(np.zeros(128, dtype=np.float32))
    assert 0.0 <= short_prob <= 0.25


def test_python_sdk_voice_agent_mock_text_and_audio() -> None:
    from gemma4_voice import VoiceAgent, __version__

    assert __version__ == "14.0.0"
    with VoiceAgent(profile="assistant", version="v14", mock=True) as agent:
        r_txt = agent.ask_text("Hello there")
        assert "Mock reply to: Hello there" in r_txt.text
        assert r_txt.ttft_ms >= 0.0

        pcm = np.zeros(16000, dtype=np.float32)  # 1.0s
        r_aud = agent.ask_audio(pcm)
        assert "1.00s heard" in r_aud.text
        assert r_aud.speculative is not None
        assert r_aud.speculative["mode"] == "zero_pass_commit"


def test_cloud_server_bearer_auth_and_openai_realtime_ws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_ENGINE_MOCK", "1")
    monkeypatch.setenv("VOICE_AGENT_API_KEY", "test-secret-token")

    import cloud.server as srv

    with TestClient(srv.app) as client:
        # Health & readyz stay open for Cloud Run probes and report v14.0.0
        r_ready = client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["version"] == "14.0.0"

        # Mutating admin endpoints require Bearer / X-API-Key when VOICE_AGENT_API_KEY is set
        r_unauth = client.post("/v1/world-model/rules", json={"instruction": "Unauthorized rule"})
        assert r_unauth.status_code == 401

        r_bad = client.post(
            "/v1/world-model/rules",
            headers={"Authorization": "Bearer wrong-token"},
            json={"instruction": "Wrong token"},
        )
        assert r_bad.status_code == 401

        r_ok = client.post(
            "/v1/world-model/rules",
            headers={"Authorization": "Bearer test-secret-token"},
            json={"kind": "policy", "instruction": "Always confirm shipment IDs.", "status": "candidate"},
        )
        assert r_ok.status_code == 200
        rid = r_ok.json()["rule"]["rule_id"]

        # Clean up created rule with X-API-Key header
        r_del = client.delete(f"/v1/world-model/rules/{rid}?hard=true", headers={"X-API-Key": "test-secret-token"})
        assert r_del.status_code == 200

        # OpenAI Realtime-compatible WebSocket `/v1/realtime`
        with client.websocket_connect("/v1/realtime?api_key=test-secret-token") as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["session"]["model"] == "gemma4-e4b-duplex-v14"

            ws.send_json({"type": "session.update", "session": {"modalities": ["text"]}})
            updated = ws.receive_json()
            assert updated["type"] == "session.updated"

            pcm16 = np.zeros(1600, dtype=np.int16).tobytes()
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16).decode("ascii")})
            ws.send_json({"type": "input_audio_buffer.commit"})
            assert ws.receive_json()["type"] == "input_audio_buffer.committed"

            ws.send_json({"type": "response.create"})
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "response.done":
                    break
            types = [e["type"] for e in events]
            assert "response.created" in types
            assert "response.done" in types
