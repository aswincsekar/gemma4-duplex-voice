"""Standalone Parallel Maya2-Native Streaming TTS Sidecar (`cloud/tts_sidecar.py`).

Decouples Maya2-Native TTS into its own independent process/container so Gemma 4 E4B owns 100% of
its GPU/Metal device with zero VRAM or compute contention, and LLM + TTS scale independently on
GCP Cloud Run, Kubernetes, or multi-machine local setups.

Run (CUDA L4 or Apple Silicon MLX auto-detected):
  uvicorn cloud.tts_sidecar:app --host 0.0.0.0 --port 8090

Connect the main Gemma 4 voice server:
  TTS_REMOTE_URL=http://127.0.0.1:8090 uvicorn cloud.server:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import time
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import numpy as np
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TTSStreamRequest(BaseModel):
    text: str
    gender: str = "Female"
    voice: Optional[str] = None
    lang_code: Optional[str] = None


class _SidecarState:
    def __init__(self) -> None:
        self.engine: Any = None
        self.backend: str = "uninitialized"
        self.ready: bool = False
        self.load_time_s: float = 0.0

    def load(self) -> None:
        t0 = time.monotonic()
        req = os.environ.get("TTS_BACKEND", "auto").strip().lower()
        gender = os.environ.get("TTS_GENDER", "Female")
        voice_override = os.environ.get("TTS_VOICE") or None

        if req == "mock":
            from cloud.tts_cuda_router import CloudTTSRouter

            self.engine = CloudTTSRouter(backend="mock", gender=gender, voice_override=voice_override)
            self.backend = "mock"
        elif req in ("mlx", "maya2_mlx") or (
            req in ("auto", "maya2") and platform.system() == "Darwin" and platform.machine() == "arm64"
        ):
            from indic_maya2_tts import Maya2IndicTTSEngine

            self.engine = Maya2IndicTTSEngine(
                gender=gender,
                voice_override=voice_override,
                preload=True,
                mlx_lock=threading.RLock(),
            )
            self.backend = "maya2_mlx"
        else:
            from cloud.tts_cuda_router import CloudTTSRouter

            self.engine = CloudTTSRouter(
                backend="maya2" if req == "auto" else req,
                gender=gender,
                voice_override=voice_override,
                share_gpu_lock=False,
            )
            self.backend = self.engine.backend

        self.load_time_s = time.monotonic() - t0
        self.ready = True
        print(f"[Maya2Sidecar] Ready | backend={self.backend} | load={self.load_time_s:.2f}s", flush=True)


SIDECAR = _SidecarState()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    await asyncio.to_thread(SIDECAR.load)
    yield


app = FastAPI(title="Maya2-Native Streaming TTS Sidecar", lifespan=_lifespan)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "ok": SIDECAR.ready,
        "ready": SIDECAR.ready,
        "backend": SIDECAR.backend,
        "sample_rate": 24000,
        "load_time_s": round(SIDECAR.load_time_s, 2),
    }


@app.post("/v1/tts/stream")
async def stream_tts(body: TTSStreamRequest, request: Request) -> StreamingResponse:
    if not SIDECAR.ready or SIDECAR.engine is None:
        await asyncio.to_thread(SIDECAR.load)

    cancel_ev = threading.Event()
    out_q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=16)

    def _produce() -> None:
        try:
            eng = SIDECAR.engine
            kwargs: Dict[str, Any] = {"cancel_check": cancel_ev.is_set}
            if hasattr(eng, "synthesize_stream"):
                # Maya2IndicTTSEngine accepts `lang_code`; CloudTTSRouter detects script automatically
                if SIDECAR.backend == "maya2_mlx" and body.lang_code:
                    kwargs["lang_code"] = body.lang_code
                for wav, _meta in eng.synthesize_stream(body.text, **kwargs):
                    if cancel_ev.is_set():
                        break
                    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
                    if arr.size > 0:
                        out_q.put(arr.tobytes())
        except Exception as exc:
            print(f"[Maya2Sidecar] synthesis error: {exc}", flush=True)
        finally:
            out_q.put(None)

    worker = threading.Thread(target=_produce, daemon=True)
    worker.start()

    async def _aiter() -> AsyncGenerator[bytes, None]:
        try:
            while True:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                try:
                    chunk = await asyncio.to_thread(out_q.get, True, 0.05)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                yield chunk
        finally:
            cancel_ev.set()

    return StreamingResponse(
        _aiter(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": "24000",
            "X-Audio-Format": "pcm_f32le",
            "X-TTS-Backend": SIDECAR.backend,
            "Cache-Control": "no-store",
        },
    )
