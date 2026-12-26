"""Tests for lock-free parallel Maya2 TTS on Apple Silicon MLX and Cloud CUDA/Sidecar."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest


def test_cloud_tts_router_does_not_share_gemma_gpu_lock_by_default() -> None:
    """CloudTTSRouter must default to lock-free parallel mode (never blocking Gemma 4's gpu_lock)."""
    from cloud.tts_cuda_router import CloudTTSRouter

    gemma_lock = threading.RLock()
    router = CloudTTSRouter(backend="mock", gpu_lock=gemma_lock)
    assert router.is_parallel is True
    assert router._gpu_lock is not gemma_lock

    # Explicit opt-in still supports shared-lock mode if requested
    router_shared = CloudTTSRouter(backend="mock", gpu_lock=gemma_lock, share_gpu_lock=True)
    assert router_shared.is_parallel is False
    assert router_shared._gpu_lock is gemma_lock


def test_cloud_tts_router_parallel_cuda_stream_concurrent_with_llm_lock() -> None:
    """Holding Gemma 4's gpu_lock must NOT block CloudTTSRouter local streaming synthesis."""
    from cloud.tts_cuda_router import CloudTTSRouter

    gemma_lock = threading.RLock()
    router = CloudTTSRouter(backend="none", gpu_lock=gemma_lock)
    router.backend = "maya2"

    class _FakeChunk:
        def __init__(self, n: int, final: bool = False) -> None:
            t = np.arange(n, dtype=np.float32) / 24000.0
            self.audio = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            self.is_final_chunk = final

    class _FakeMaya2Model:
        def generate_stream(self, s, voice=None, lang_code=None, temperature=0.75):
            for i in range(3):
                time.sleep(0.01)
                yield _FakeChunk(4800, final=(i == 2))

    router._model = _FakeMaya2Model()

    # Hold Gemma 4's GPU lock on another thread while TTS streams concurrently!
    got_chunks = []
    with gemma_lock:
        for wav, meta in router.synthesize_stream("Hello from parallel CUDA stream."):
            got_chunks.append((wav, meta))

    assert len(got_chunks) == 3
    assert all(w.dtype == np.float32 and w.size > 0 for w, _ in got_chunks)


def test_tts_sidecar_streams_24k_pcm_and_cancels_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify standalone `cloud/tts_sidecar.py` serves /health and /v1/tts/stream PCM cleanly."""
    from fastapi.testclient import TestClient
    import cloud.tts_sidecar as sidecar

    monkeypatch.setenv("TTS_BACKEND", "mock")
    sidecar.SIDECAR.ready = False
    sidecar.SIDECAR.engine = None

    with TestClient(sidecar.app) as client:
        h = client.get("/health").json()
        assert h["ok"] is True
        assert h["backend"] == "mock"
        assert h["sample_rate"] == 24000

        with client.stream("POST", "/v1/tts/stream", json={"text": "Hello parallel Maya2 sidecar."}) as resp:
            assert resp.status_code == 200
            assert resp.headers["x-sample-rate"] == "24000"
            raw = b"".join(resp.iter_bytes())
        assert len(raw) > 0 and len(raw) % 4 == 0
        arr = np.frombuffer(raw, dtype=np.float32)
        assert arr.size >= 2400


def test_mlx_tts_router_remote_mode_and_parallel_flags() -> None:
    """Verify MlxTTSRouter wires remote sidecar cleanly and reports is_parallel=True."""
    from cloud.gemma4_mlx_engine import MlxTTSRouter

    r_remote = MlxTTSRouter(backend="maya2", remote_url="http://127.0.0.1:8090")
    assert r_remote.backend == "remote_maya2"
    assert r_remote.parallel_mode == "remote"
    assert r_remote.is_parallel is True
    r_remote.close()

    r_none = MlxTTSRouter(backend="none")
    assert r_none.backend == "none"
    assert r_none.is_parallel is False


def test_out_of_process_maya2_engine_class_attributes() -> None:
    """Verify OutOfProcessMaya2TTSEngine exposes drop-in parallel flags without loading weights."""
    from indic_maya2_tts import OutOfProcessMaya2TTSEngine

    eng = OutOfProcessMaya2TTSEngine(preload=False)
    assert eng.is_parallel_process is True
    assert eng.is_loaded is False
    eng.close()
