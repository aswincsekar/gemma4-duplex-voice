"""GCP Cloud Run Serverless L4 Full-Duplex Voice Agent Server (`cloud/server.py`).

FastAPI + WebSocket bidirectional streaming server hosting Gemma 4 E4B v10 + Cloud TTS +
Declarative Hot-Reloadable Tool Configurations:
  - `GET  /`                -> Built-in browser full-duplex mic client (`cloud/web_client.html`)
  - `GET  /healthz`         -> Liveness probe
  - `GET  /readyz`          -> Startup/readiness probe (ready once GPU model + TTS loaded)
  - `GET  /v1/tools`        -> Inspect active tool profile & registered tool catalog
  - `POST /v1/reload-tools` -> Hot-reload YAML/JSON tool configuration without restarting GPU
  - `WS   /ws/voice`        -> Full-duplex voice/text WebSocket (16 kHz PCM in -> 24 kHz PCM + JSON out)

Environment variables:
  MODEL_ID          default `google/gemma-4-E4B-it` (or `/models/gemma4_v10_merged_bf16`)
  ADAPTER_PATH      default `artifacts/gemma4_v10_l4_peft` (ignored if merged model used)
  LORA_SCALE        default `1.1`
  LOAD_IN_4BIT      default `1` (NF4 ~6.5 GB VRAM -> high concurrency on 24 GB L4)
  TTS_BACKEND       default `maya2` (`maya2` | `kokoro` | `none` | `mock`)
  TOOLS_CONFIG      default `configs/tools_default.yaml`
  VOICE_ENGINE_MOCK default `0` (set `1` for zero-GPU CI & local API smoke testing)
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from contextlib import asynccontextmanager
import hmac
import json
import math
import os
from pathlib import Path
import platform
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np

from agents.async_escalation import (
    AsyncEscalationManager,
    EscalationConfig,
    register_escalation_tools,
)
from agents.duplex_overlap import (
    SAFE_PREFETCH_TOOLS,
    build_overlap_context_prefix,
    build_tools_hint_line,
    detect_missing_compound_tool_calls,
)
from agents.eot_detector import (
    decide_turn_completeness,
    estimate_acoustic_completeness,
)
from agents.symbolic_world_model import (
    SessionWorldState,
    SymbolicWorldModel,
    _sanitize_scope_id,
    register_world_model_tools,
)
from agents.background_worker import (
    ToolAwareClauseParser,
    build_default_task_manager,
    normalize_tool_args,
)
from agents.bg_orchestrator import (
    BackgroundAgentOrchestrator,
    ProactiveDeliveryQueue,
    register_v3_v4_tools,
)
from agents.real_tools import prewarm_web_search_connections
from agents.tool_config import (
    ToolConfigBundle,
    apply_tool_config_to_manager,
    load_tool_config,
    render_fast_path_prompt_section,
)
from cloud.gemma4_cuda_engine import (
    Gemma4CudaVoiceEngine,
    MockGemma4CudaEngine,
)
from cloud.tts_cuda_router import CloudTTSRouter
from dialogue_v9 import (
    DialogueVarietyTracker,
    build_v10_compact_prompt,
    format_tool_payload_for_voice_llm,
)
from voice_dsp_engine import detect_script_lang

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_CLIENT_HTML = Path(__file__).resolve().parent / "web_client.html"

PROFILE_CONFIG_MAP: Dict[str, str] = {
    "assistant": "configs/tools_default.yaml",
    "default": "configs/tools_default.yaml",
    "logistics": "configs/tools_logistics.yaml",
    "freight": "configs/tools_logistics.yaml",
    "retail": "configs/tools_instore_edge.yaml",
    "edge": "configs/tools_instore_edge.yaml",
    "custom": "configs/tools_custom_example.yaml",
}


def _resolve_profile_config_path(profile_or_path: Optional[str]) -> Optional[Path]:
    if not profile_or_path:
        return None
    raw = str(profile_or_path).strip()
    if not raw:
        return None
    mapped = PROFILE_CONFIG_MAP.get(raw.lower())
    if mapped:
        return REPO_ROOT / mapped
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


class CloudRuntimeState:
    """Process-wide shared GPU/MLX models + hot-reloadable tool configuration."""

    def __init__(self) -> None:
        self.ready: bool = False
        self.load_stage: str = "init"
        self.load_error: Optional[str] = None
        self.engine_backend: str = "init"
        self.gpu_lock = threading.RLock()
        self.engine: Any = None
        self.tts: Any = None
        self.tool_bundle: ToolConfigBundle = ToolConfigBundle()
        self.world_model: Optional[SymbolicWorldModel] = None
        self.scoped_world_models: "OrderedDict[Tuple[str, str], SymbolicWorldModel]" = OrderedDict()
        self.tools_summary: Dict[str, Any] = {}
        self.active_sessions: int = 0
        self.started_at: float = time.time()
        self._esc_lock = threading.Lock()
        self.session_escalations: Dict[str, Tuple[AsyncEscalationManager, Callable[[str, str, Dict[str, Any]], None]]] = {}
        self.session_wm_listeners: Dict[str, Tuple[str, Callable[[str, Dict[str, Any]], None]]] = {}

    def _broadcast_wm_event(self, kind: str, payload: Dict[str, Any]) -> None:
        ev_scope = _sanitize_scope_id(payload.get("scope_id")) if isinstance(payload, dict) else ""
        with self._esc_lock:
            listeners = list(self.session_wm_listeners.values())
        for l_scope, fn in listeners:
            # Strict multi-tenant isolation: scoped events ONLY go to matching scope listeners!
            if ev_scope and l_scope != ev_scope:
                continue
            try:
                fn(kind, payload)
            except Exception:
                pass

    def _init_world_model(
        self,
        bundle: ToolConfigBundle,
        *,
        scope_id: Optional[str] = None,
    ) -> Optional[SymbolicWorldModel]:
        if not bundle.world_model.enabled:
            return None
        safe_scope = _sanitize_scope_id(scope_id)
        store_override: Optional[Path] = None
        if os.environ.get("VOICE_ENGINE_MOCK", "0") == "1" and not bundle.world_model.store_path:
            import tempfile

            if safe_scope:
                store_override = Path(tempfile.gettempdir()) / f"swm_mock_{bundle.profile}_{os.getpid()}__{safe_scope}.json"
            else:
                store_override = Path(tempfile.gettempdir()) / f"swm_mock_{bundle.profile}_{os.getpid()}.json"
        return SymbolicWorldModel(
            profile=bundle.profile,
            config=bundle.world_model,
            scope_id=safe_scope or None,
            store_path=store_override,
            on_event=self._broadcast_wm_event,
        )

    def get_world_model(
        self,
        bundle: Optional[ToolConfigBundle] = None,
        *,
        scope_id: Optional[str] = None,
    ) -> Optional[SymbolicWorldModel]:
        """Resolve either the shared profile SWM or a tenant/session-isolated SWM (LRU-capped for Cloud Run)."""
        b = bundle or self.tool_bundle
        if not b.world_model.enabled:
            return None
        safe_scope = _sanitize_scope_id(scope_id)
        if not safe_scope:
            if self.world_model is not None and self.world_model.profile == b.profile:
                return self.world_model
            return self._init_world_model(b)
        key = (b.profile, safe_scope)
        with self._esc_lock:
            existing = self.scoped_world_models.get(key)
            if existing is not None:
                self.scoped_world_models.move_to_end(key)
                return existing
        wm = self._init_world_model(b, scope_id=safe_scope)
        if wm is not None:
            with self._esc_lock:
                self.scoped_world_models[key] = wm
                self.scoped_world_models.move_to_end(key)
                while len(self.scoped_world_models) > 128:
                    self.scoped_world_models.popitem(last=False)
        return wm

    def load_all(self) -> None:
        try:
            self.load_stage = "loading_tool_config"
            prewarm_web_search_connections(blocking=False)
            tools_cfg_path = os.environ.get("TOOLS_CONFIG", str(REPO_ROOT / "configs" / "tools_default.yaml"))
            if Path(tools_cfg_path).exists():
                self.tool_bundle = load_tool_config(tools_cfg_path)
            else:
                self.tool_bundle = ToolConfigBundle()

            use_mock = os.environ.get("VOICE_ENGINE_MOCK", "0") == "1"
            req_backend = (os.environ.get("VOICE_ENGINE_BACKEND") or "auto").strip().lower()
            is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
            use_mlx = (not use_mock) and (req_backend == "mlx" or (req_backend == "auto" and is_apple_silicon))

            if use_mock or req_backend == "mock":
                self.load_stage = "loading_mock"
                self.engine_backend = "mock"
                self.engine = MockGemma4CudaEngine()
                self.tts = CloudTTSRouter(backend="mock", gpu_lock=self.gpu_lock)
            elif use_mlx:
                from cloud.gemma4_mlx_engine import Gemma4MlxVoiceEngine, MlxTTSRouter

                self.engine_backend = "mlx"
                tts_backend = os.environ.get("TTS_BACKEND", "maya2" if self.tool_bundle.default_tts else "none")
                self.load_stage = "loading_gemma4_mlx"
                self.engine = Gemma4MlxVoiceEngine(
                    model_id=os.environ.get("MLX_MODEL_ID") or None,
                    adapter_path=os.environ.get("ADAPTER_PATH") or None,
                    stage_cb=lambda s: setattr(self, "load_stage", s),
                )
                self.load_stage = f"loading_tts_mlx:{tts_backend}"
                self.tts = MlxTTSRouter(
                    backend=tts_backend,
                    gender=os.environ.get("TTS_GENDER", "Female"),
                    voice_override=os.environ.get("TTS_VOICE") or None,
                )
            else:
                self.engine_backend = "cuda"
                model_id = os.environ.get("MODEL_ID", "google/gemma-4-E4B-it")
                from gemma4_versions import resolve_lora_adapter

                req_adapter = os.environ.get("ADAPTER_PATH")
                adapter_path = (
                    resolve_lora_adapter(
                        req_adapter,
                        default_local=str(REPO_ROOT / "artifacts" / "gemma4_v10_l4_peft"),
                        subdir="peft",
                    )
                    or ""
                )
                lora_scale = float(os.environ.get("LORA_SCALE", "1.1"))
                load_in_4bit = os.environ.get("LOAD_IN_4BIT", "1") == "1"
                tts_backend = os.environ.get("TTS_BACKEND", "maya2" if self.tool_bundle.default_tts else "none")
                self.load_stage = f"loading_gemma4:{model_id}"
                self.engine = Gemma4CudaVoiceEngine(
                    model_id=model_id,
                    adapter_path=adapter_path or None,
                    lora_scale=lora_scale,
                    load_in_4bit=load_in_4bit,
                    gpu_lock=self.gpu_lock,
                    stage_cb=lambda s: setattr(self, "load_stage", s),
                )
                self.load_stage = f"loading_tts:{tts_backend}"
                self.tts = CloudTTSRouter(
                    backend=tts_backend,
                    gender=os.environ.get("TTS_GENDER", "Female"),
                    voice_override=os.environ.get("TTS_VOICE") or None,
                    gpu_lock=self.gpu_lock,
                )

            # Build a preview summary of active tools & initialize profile Symbolic World Model
            self.load_stage = "building_tools"
            self.world_model = self._init_world_model(self.tool_bundle)
            tmp_mgr, tmp_info, _ = self.build_session_tools(
                bundle=self.tool_bundle,
                on_result=lambda *_: None,
                world_model=self.world_model,
            )
            self.tools_summary = tmp_info
            self.load_stage = "ready"
            self.ready = True
            wm_active = self.world_model.summary()["active_count"] if self.world_model is not None else 0
            print(
                f"[CloudServer] Ready | profile={self.tool_bundle.profile} | "
                f"tools={len(tmp_info['active_tools'])} | swm_active_rules={wm_active} | "
                f"tts={self.tts.backend} (parallel={getattr(self.tts, 'is_parallel', False)})",
                flush=True,
            )
        except BaseException as exc:
            import traceback

            self.load_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
            self.load_stage = "error"
            print(f"[CloudServer] FATAL load error: {self.load_error}", flush=True)

    def build_session_tools(
        self,
        *,
        bundle: ToolConfigBundle,
        on_result: Any,
        escalation_mgr: Optional[AsyncEscalationManager] = None,
        world_model: Optional[SymbolicWorldModel] = None,
        session_state: Optional[SessionWorldState] = None,
    ) -> Tuple[Any, Dict[str, Any], str]:
        dq = ProactiveDeliveryQueue(normal_idle_s=0.0, urgent_idle_s=0.0)
        orch = BackgroundAgentOrchestrator(dq)
        mgr = build_default_task_manager(on_result=on_result)
        register_v3_v4_tools(mgr, orchestrator=orch, enable_v5_pipeline=True)
        if escalation_mgr is not None:
            register_escalation_tools(mgr, escalation_mgr, orchestrator=orch)
        elif bundle.escalation.enabled:
            register_escalation_tools(mgr, AsyncEscalationManager(bundle.escalation, session_id="preview"), orchestrator=orch)
        if world_model is not None:
            register_world_model_tools(mgr, world_model, session_state=session_state)
        info = apply_tool_config_to_manager(mgr, bundle)
        fast_sec = render_fast_path_prompt_section(mgr, bundle)
        return mgr, info, fast_sec

    def reload_tools(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        resolved = _resolve_profile_config_path(config_path)
        if resolved is None:
            target = self.tool_bundle.source_path or str(REPO_ROOT / "configs" / "tools_default.yaml")
            p = Path(target)
            resolved = p if p.is_absolute() else (REPO_ROOT / p)
        if not resolved.exists():
            raise FileNotFoundError(f"Tool config not found: {resolved}")
        new_bundle = load_tool_config(resolved)
        new_wm = self._init_world_model(new_bundle)
        _, info, _ = self.build_session_tools(bundle=new_bundle, on_result=lambda *_: None, world_model=new_wm)
        self.tool_bundle = new_bundle
        self.world_model = new_wm
        self.tools_summary = info
        return info


STATE = CloudRuntimeState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("VOICE_ENGINE_MOCK", "0") == "1":
        STATE.load_all()
    else:
        # Bind port 8080 immediately for Cloud Run startup probe while GPU weights load cleanly in background
        threading.Thread(target=STATE.load_all, daemon=True).start()
    yield
    if STATE.tts is not None and hasattr(STATE.tts, "close"):
        try:
            STATE.tts.close()
        except Exception:
            pass


app = FastAPI(
    title="Gemma 4 E4B v14 Full-Duplex Voice Agent Server (Speculative Listening + SWM + Realtime WS)",
    version="14.0.0",
    lifespan=lifespan,
)


def _require_api_key(request: Request) -> None:
    """Optional Bearer / X-API-Key protection when `VOICE_AGENT_API_KEY` is set."""
    expected = (os.environ.get("VOICE_AGENT_API_KEY") or "").strip()
    if not expected:
        return
    auth = (request.headers.get("authorization") or "").strip()
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token:
        token = (request.headers.get("x-api-key") or "").strip()
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if WEB_CLIENT_HTML.exists():
        return HTMLResponse(WEB_CLIENT_HTML.read_text(encoding="utf-8"))
    return HTMLResponse("<h3>Gemma 4 E4B v10 Cloud Voice Agent</h3><p>Connect via WebSocket at /ws/voice</p>")


def _runtime_diag() -> Dict[str, Any]:
    diag: Dict[str, Any] = {}
    hf_dir = Path(os.environ.get("HF_HOME", "/models/hf_cache"))
    if hf_dir.exists():
        total_b = 0
        try:
            for p in hf_dir.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    total_b += p.stat().st_size
        except Exception:
            pass
        diag["hf_cache_gb"] = round(total_b / 1e9, 3)
    try:
        import torch

        diag["cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            diag["gpu"] = torch.cuda.get_device_name(0)
            diag["vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    except Exception:
        pass
    return diag


@app.get("/health")
@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "ready": STATE.ready,
            "stage": STATE.load_stage,
            "error": STATE.load_error,
            "uptime_s": round(time.time() - STATE.started_at, 1),
            "diag": _runtime_diag(),
        }
    )


@app.get("/readyz")
async def readyz() -> JSONResponse:
    if STATE.load_error:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "stage": STATE.load_stage, "error": STATE.load_error, "diag": _runtime_diag()},
        )
    if not STATE.ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "warming",
                "stage": STATE.load_stage,
                "uptime_s": round(time.time() - STATE.started_at, 1),
                "diag": _runtime_diag(),
            },
        )
    return JSONResponse(
        {
            "status": "ready",
            "version": "14.0.0",
            "engine_backend": STATE.engine_backend,
            "profile": STATE.tool_bundle.profile,
            "tts_backend": getattr(STATE.tts, "backend", "none"),
            "tts_parallel": bool(getattr(STATE.tts, "is_parallel", False)),
            "active_sessions": STATE.active_sessions,
            "tool_count": len(STATE.tools_summary.get("active_tools") or []),
            "world_model_active_rules": STATE.world_model.summary()["active_count"] if STATE.world_model is not None else 0,
        }
    )


@app.get("/v1/tools")
async def list_tools() -> JSONResponse:
    return JSONResponse(
        {
            "profile": STATE.tool_bundle.profile,
            "default_tts": STATE.tool_bundle.default_tts,
            "fast_path_tools": STATE.tool_bundle.fast_path_tools,
            "summary": STATE.tools_summary,
        }
    )


@app.post("/v1/reload-tools", dependencies=[Depends(_require_api_key)])
async def reload_tools(body: Optional[Dict[str, Any]] = None) -> JSONResponse:
    b = body or {}
    cfg_path = b.get("config_path") or b.get("profile")
    try:
        info = STATE.reload_tools(cfg_path)
        return JSONResponse({"reloaded": True, "profile": STATE.tool_bundle.profile, "summary": info})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/v1/escalations")
async def list_escalations() -> JSONResponse:
    tickets: List[Dict[str, Any]] = []
    with STATE._esc_lock:
        for sid, (emgr, _) in STATE.session_escalations.items():
            tickets.extend(emgr.list_tickets(limit=20))
    tickets.sort(key=lambda t: float(t.get("created_at", 0.0)), reverse=True)
    return JSONResponse(
        {
            "escalation_enabled": STATE.tool_bundle.escalation.enabled,
            "llm_model": STATE.tool_bundle.escalation.llm.model,
            "active_sessions": STATE.active_sessions,
            "tickets": tickets[:50],
        }
    )


@app.post("/v1/escalations/{ticket_id}/resolve", dependencies=[Depends(_require_api_key)])
async def resolve_escalation(ticket_id: str, body: Dict[str, Any]) -> JSONResponse:
    """Live human-in-the-loop callback: injects a human specialist's reply onto the active voice call!"""
    reply_text = str((body or {}).get("reply") or (body or {}).get("message") or "").strip()
    agent_name = str((body or {}).get("agent_name") or (body or {}).get("from") or "Support Specialist").strip()
    if not reply_text:
        raise HTTPException(status_code=400, detail="Missing 'reply' text")

    with STATE._esc_lock:
        items = list(STATE.session_escalations.items())

    for sid, (emgr, push_result) in items:
        if emgr.get_ticket(ticket_id) is not None:
            resolved = emgr.resolve_human_ticket(ticket_id, reply_text, agent_name=agent_name)
            if resolved is not None:
                push_result(
                    resolved.ticket_id,
                    "human_escalation_reply",
                    {
                        "ticket_id": resolved.ticket_id,
                        "from_human": agent_name,
                        "queue": resolved.queue,
                        "message": resolved.answer,
                    },
                )
                return JSONResponse({"resolved": True, "session_id": sid, "ticket": resolved.to_dict()})

    raise HTTPException(status_code=404, detail=f"Active escalation ticket '{ticket_id}' not found")


def _resolve_scope_id_from_http(request: Request, session_id: Optional[str] = None) -> Optional[str]:
    cand = (
        session_id
        or request.query_params.get("session_id")
        or request.query_params.get("client_id")
        or request.query_params.get("user_id")
        or request.headers.get("x-session-id")
        or request.headers.get("x-client-id")
        or request.headers.get("x-user-id")
    )
    safe = _sanitize_scope_id(cand)
    return safe or None


def _resolve_scope_id_from_ws(ws: WebSocket) -> Optional[str]:
    cand = (
        ws.query_params.get("session_id")
        or ws.query_params.get("client_id")
        or ws.query_params.get("user_id")
        or ws.headers.get("x-session-id")
        or ws.headers.get("x-client-id")
        or ws.headers.get("x-user-id")
    )
    safe = _sanitize_scope_id(cand)
    return safe or None


@app.get("/v1/world-model")
async def get_world_model(request: Request, session_id: Optional[str] = None) -> JSONResponse:
    scope = _resolve_scope_id_from_http(request, session_id)
    wm = STATE.get_world_model(scope_id=scope)
    if wm is None:
        return JSONResponse({"enabled": False, "profile": STATE.tool_bundle.profile, "scope_id": scope, "active_rules": [], "candidate_rules": []})
    return JSONResponse(wm.summary())


@app.post("/v1/world-model/rules", dependencies=[Depends(_require_api_key)])
async def add_world_model_rule(request: Request, body: Dict[str, Any], session_id: Optional[str] = None) -> JSONResponse:
    scope = _resolve_scope_id_from_http(request, session_id or (body or {}).get("session_id"))
    wm = STATE.get_world_model(scope_id=scope)
    if wm is None:
        raise HTTPException(status_code=400, detail="Symbolic World Model is disabled")
    instruction = str((body or {}).get("instruction") or "").strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="Missing 'instruction'")
    rule, op = wm.upsert_rule(
        kind=str(body.get("kind") or "policy"),
        instruction=instruction,
        applies_to_tools=list(body.get("applies_to_tools") or []),
        trigger_patterns=list(body.get("trigger_patterns") or []),
        action=dict(body.get("action") or {}),
        source=str(body.get("source") or "user_taught"),
        status=body.get("status"),
        confidence=float(body.get("confidence", 0.90)),
    )
    return JSONResponse({"op": op, "scope_id": scope, "rule": rule.to_dict()})


@app.post("/v1/world-model/rules/{rule_id}/promote", dependencies=[Depends(_require_api_key)])
async def promote_world_model_rule(request: Request, rule_id: str, session_id: Optional[str] = None) -> JSONResponse:
    scope = _resolve_scope_id_from_http(request, session_id)
    wm = STATE.get_world_model(scope_id=scope)
    if wm is None:
        raise HTTPException(status_code=400, detail="Symbolic World Model is disabled")
    promoted = wm.promote_rule(rule_id)
    if promoted is None:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found")
    return JSONResponse({"promoted": True, "scope_id": scope, "rule": promoted.to_dict()})


@app.delete("/v1/world-model/rules/{rule_id}", dependencies=[Depends(_require_api_key)])
async def delete_world_model_rule(request: Request, rule_id: str, hard: bool = False, session_id: Optional[str] = None) -> JSONResponse:
    scope = _resolve_scope_id_from_http(request, session_id)
    wm = STATE.get_world_model(scope_id=scope)
    if wm is None:
        raise HTTPException(status_code=400, detail="Symbolic World Model is disabled")
    removed = wm.demote_or_delete_rule(rule_id, delete=hard)
    if removed is None:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found")
    return JSONResponse({"deleted": hard, "demoted": not hard, "scope_id": scope, "rule": removed})


@app.post("/v1/world-model/compile", dependencies=[Depends(_require_api_key)])
async def compile_world_model_episode(request: Request, body: Dict[str, Any], session_id: Optional[str] = None) -> JSONResponse:
    scope = _resolve_scope_id_from_http(request, session_id or (body or {}).get("session_id"))
    wm = STATE.get_world_model(scope_id=scope)
    if wm is None:
        raise HTTPException(status_code=400, detail="Symbolic World Model is disabled")
    use_llm = bool((body or {}).get("use_llm", True))
    res = wm.compile_experience_sync(dict(body or {}), use_llm=use_llm)
    return JSONResponse(res)


def _dispatch_cmds_cloud(
    cmds: List[Dict[str, Any]],
    task_mgr: Any,
    *,
    world_model: Optional[SymbolicWorldModel] = None,
    session_state: Optional[SessionWorldState] = None,
    applied_rules_by_tool: Optional[Dict[str, List[str]]] = None,
    dispatched_calls: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], bool]:
    instant_meta: List[Tuple[str, Dict[str, Any]]] = []
    any_async = False
    avail_tools = list(getattr(task_mgr, "_specs", {}).keys())
    for cmd in cmds:
        act = str(cmd.get("action", "")).upper()
        if act in ("WAIT", "CONTINUE", "STOP"):
            continue
        cname = str(cmd.get("name", "")).strip()
        is_direct_tool = act == "TOOL" and cname not in (
            "execute",
            "tool_execute",
            "tool_search",
            "get_tools",
            "get_tool_detail",
            "cancel",
        )
        is_wrapped_exec = act == "TOOL" and cname in ("execute", "tool_execute") and isinstance(cmd.get("args"), dict)

        if (is_direct_tool or is_wrapped_exec) and world_model is not None:
            if is_direct_tool:
                t_name = cname
                t_params = normalize_tool_args(t_name, cmd.get("args") or {})
                replace_flag = False
            else:
                t_name = str(cmd["args"].get("name") or "").strip()
                t_params = normalize_tool_args(t_name, cmd["args"].get("params") or {})
                replace_flag = bool(cmd["args"].get("replace_active", False))

            dec = world_model.verify_and_transform_tool_call(
                t_name,
                t_params,
                session_state=session_state,
                available_tools=avail_tools,
            )
            dec_params = normalize_tool_args(dec.tool_name, dec.params)
            if dec.decision == "block" and dec.block_payload is not None:
                instant_meta.append((t_name, dec.block_payload))
                if dispatched_calls is not None:
                    dispatched_calls.append({"name": t_name, "args": t_params, "blocked": True})
                continue
            if dec.matched_rule_ids and applied_rules_by_tool is not None:
                applied_rules_by_tool[dec.tool_name] = list(dec.matched_rule_ids)
            if dispatched_calls is not None:
                call_info: Dict[str, Any] = {"name": dec.tool_name, "args": dec_params}
                if dec.tool_name != t_name:
                    call_info["redirected_from"] = t_name
                if dec.matched_rule_ids:
                    call_info["swm_rules"] = list(dec.matched_rule_ids)
                if dec.notes:
                    call_info["swm_notes"] = list(dec.notes)
                dispatched_calls.append(call_info)
            wrapped = {
                "action": "TOOL",
                "name": "tool_execute",
                "args": {"name": dec.tool_name, "params": dec_params, "replace_active": replace_flag},
            }
            sync_r, is_async = task_mgr.handle_meta_command(wrapped)
            if is_async:
                any_async = True
            elif sync_r is not None:
                instant_meta.append((dec.tool_name, sync_r))
            continue

        if is_direct_tool:
            norm_p = normalize_tool_args(cname, cmd.get("args") or {})
            if dispatched_calls is not None:
                dispatched_calls.append({"name": cname, "args": norm_p})
            wrapped = {
                "action": "TOOL",
                "name": "tool_execute",
                "args": {"name": cname, "params": norm_p, "replace_active": False},
            }
            sync_r, is_async = task_mgr.handle_meta_command(wrapped)
        else:
            if dispatched_calls is not None:
                dispatched_calls.append({"name": cname or act, "args": cmd.get("args", {})})
            sync_r, is_async = task_mgr.handle_meta_command(cmd)
        if is_async:
            any_async = True
        elif sync_r is not None:
            instant_meta.append((cname or act, sync_r))
    return instant_meta, any_async


@app.websocket("/ws/voice")
async def ws_voice(ws: WebSocket) -> None:
    await ws.accept()
    if not STATE.ready:
        await ws.send_json({"type": "error", "message": "Server still initializing"})
        await ws.close(code=1013)
        return

    STATE.active_sessions += 1
    scope_id = _resolve_scope_id_from_ws(ws)
    session_id = scope_id or uuid.uuid4().hex[:10]
    loop = asyncio.get_running_loop()

    # Per-session isolated config, tools, dialogue variety tracker, scoped symbolic world model, and async tool result queue
    bundle = STATE.tool_bundle
    wm: Optional[SymbolicWorldModel] = STATE.get_world_model(bundle, scope_id=scope_id)
    session_state: Optional[SessionWorldState] = SessionWorldState(session_id=session_id) if wm is not None else None
    applied_rules_by_tool: Dict[str, List[str]] = {}
    session_lang = "auto"
    tts_enabled = bool(bundle.default_tts and getattr(STATE.tts, "backend", "none") != "none")
    show_heard = True
    last_eot_prob: Optional[float] = None
    turn_counter = 0
    result_q: asyncio.Queue[Tuple[str, str, Dict[str, Any]]] = asyncio.Queue()

    def _on_tool_done(tid: str, name: str, payload: Dict[str, Any]) -> None:
        if wm is not None:
            wm.observe_tool_result(
                name,
                payload,
                session_state=session_state,
                applied_rule_ids=applied_rules_by_tool.pop(name, ()),
            )
        if esc_mgr is not None and isinstance(payload, dict):
            auto_id = esc_mgr.maybe_auto_escalate(
                failed_tool_result=(name, payload),
                language=session_lang,
                on_async_result=lambda etid, ename, epay: loop.call_soon_threadsafe(
                    result_q.put_nowait, (etid, ename, epay)
                ),
            )
            if auto_id:
                return
        loop.call_soon_threadsafe(result_q.put_nowait, (tid, name, payload))

    def _on_esc_event(ev_kind: str, ev_payload: Dict[str, Any]) -> None:
        async def _send() -> None:
            try:
                await ws.send_json({"type": ev_kind, "escalation": ev_payload})
            except Exception:
                pass

        loop.call_soon_threadsafe(lambda: asyncio.create_task(_send()))

    def _on_wm_event(ev_kind: str, ev_payload: Dict[str, Any]) -> None:
        async def _send() -> None:
            try:
                await ws.send_json({"type": ev_kind, "world_model": ev_payload})
            except Exception:
                pass

        loop.call_soon_threadsafe(lambda: asyncio.create_task(_send()))

    with STATE._esc_lock:
        STATE.session_wm_listeners[session_id] = (scope_id or "", _on_wm_event)

    esc_mgr: Optional[AsyncEscalationManager] = (
        AsyncEscalationManager(
            bundle.escalation,
            on_event=_on_esc_event,
            on_experience=wm.compile_experience_async if wm is not None else None,
            session_id=session_id,
        )
        if bundle.escalation.enabled
        else None
    )
    if esc_mgr is not None:
        with STATE._esc_lock:
            STATE.session_escalations[session_id] = (
                esc_mgr,
                lambda tid, name, pay: loop.call_soon_threadsafe(result_q.put_nowait, (tid, name, pay)),
            )

    task_mgr, t_info, fast_sec = STATE.build_session_tools(
        bundle=bundle,
        on_result=_on_tool_done,
        escalation_mgr=esc_mgr,
        world_model=wm,
        session_state=session_state,
    )
    wm_sec = wm.render_prompt_context(session_state=session_state) if wm is not None else ""
    sys_prompt = build_v10_compact_prompt(
        lang=session_lang,
        custom_tools_section=fast_sec,
        persona_hint=bundle.persona_hint,
        enable_escalation=bundle.escalation.enabled,
        world_model_section=wm_sec,
        enable_overlap_control=True,
    )
    session = STATE.engine.create_session(system_prompt=sys_prompt, session_id=session_id)
    vt = DialogueVarietyTracker()
    cancel_ev = threading.Event()
    pcm_chunks: List[np.ndarray] = []
    pcm_total_samples = 0
    stream_pending_samples: List[np.ndarray] = []
    stream_queued_samples = 0
    streamed_sample_count = 0
    stream_contiguous = True
    stream_prefill_lock = asyncio.Lock()
    prefetch_in_flight = False
    turn_prefetched_sigs: set[str] = set()
    turn_backchannels_sent = 0
    turn_idle_draft_done = False
    overlap_chunks: List[np.ndarray] = []
    overlap_mode = False
    overlap_ctx: Dict[str, Any] = {}
    last_assistant_text = ""
    last_dispatched_tool = ""
    last_dispatched_call_obj: Dict[str, Any] = {}
    pending_overlap_prefix = ""
    pending_additive_notes: List[str] = []

    async def _speak_and_send(text_clause: str, stats_meta: Dict[str, Any]) -> None:
        if cancel_ev.is_set():
            return
        await ws.send_json(
            {
                "type": "assistant_clause",
                "text": text_clause,
                "ttft_ms": stats_meta.get("ttft_ms", 0.0),
                "tok_s": stats_meta.get("decode_tok_per_sec", 0.0),
            }
        )
        if not tts_enabled or cancel_ev.is_set():
            return
        # Run TTS streaming in worker thread so WebSocket stays responsive for instant barge-in!
        audio_q: asyncio.Queue[Optional[bytes]] = asyncio.Queue()

        def _tts_worker() -> None:
            try:
                for wav, _ in STATE.tts.synthesize_stream(text_clause, cancel_check=cancel_ev.is_set):
                    if cancel_ev.is_set():
                        break
                    loop.call_soon_threadsafe(audio_q.put_nowait, wav.astype(np.float32).tobytes())
            finally:
                loop.call_soon_threadsafe(audio_q.put_nowait, None)

        threading.Thread(target=_tts_worker, daemon=True).start()
        while True:
            b = await audio_q.get()
            if b is None:
                break
            if not cancel_ev.is_set():
                await ws.send_bytes(b)

    async def _emit_user_heard_async(
        turn_id: str,
        wav_pcm: np.ndarray,
        eot_prob: Optional[float],
        turn_dispatched_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not hasattr(session, "transcribe_audio"):
            return
        try:
            heard = await loop.run_in_executor(None, session.transcribe_audio, wav_pcm)
            if not isinstance(heard, dict):
                return
            txt = str(heard.get("text") or "").strip()
            print(
                f"  [Gemma4 Heard] ({turn_id}) {txt!r} "
                f"({heard.get('duration_s', 0)}s, {heard.get('audio_tokens', 0)} audio tok, {heard.get('latency_ms', 0)}ms)",
                flush=True,
            )
            await ws.send_json(
                {
                    "type": "user_heard",
                    "turn_id": turn_id,
                    "text": txt,
                    "duration_s": heard.get("duration_s", 0.0),
                    "audio_tokens": heard.get("audio_tokens", 0),
                    "rms_db": heard.get("rms_db", -60.0),
                    "eot_prob": round(eot_prob, 3) if eot_prob is not None else None,
                    "latency_ms": heard.get("latency_ms", 0.0),
                }
            )
            # High-ROI SWM: learn voice-taught personal aliases & preferences locally (<1 ms, zero cloud API!)
            if txt and wm is not None:
                learned_items = wm.learn_from_user_utterance(txt, session_state=session_state)
                if learned_items:
                    print(
                        f"  [WorldModel] Voice-taught rule(s) ({session_id}): "
                        f"{[x.get('summary') for x in learned_items]}",
                        flush=True,
                    )
                    await ws.send_json(
                        {
                            "type": "world_model_rules_update",
                            "scope_id": scope_id,
                            "learned": learned_items,
                            "world_model_rules": _wm_rules_snapshot(),
                            "session_state": session_state.to_dict() if session_state is not None else None,
                        }
                    )
            # Multi-Entity Companion Safety Net: if the user asked about 2 entities in one turn
            # (e.g. "Prime Minister of UK and Canada") and Gemma 4 only emitted 1 tool on Hop 0,
            # immediately dispatch the missing companion read-only tool in parallel so both coalesce!
            if txt and turn_dispatched_calls and not cancel_ev.is_set():
                avail_names = list(getattr(task_mgr, "_specs", {}).keys())
                missing_cmds = detect_missing_compound_tool_calls(
                    txt,
                    turn_dispatched_calls,
                    available_tools=avail_names,
                )
                if missing_cmds:
                    calls_out_c: List[Dict[str, Any]] = []
                    sync_c, _ = _dispatch_cmds_cloud(
                        missing_cmds,
                        task_mgr,
                        world_model=wm,
                        session_state=session_state,
                        applied_rules_by_tool=applied_rules_by_tool,
                        dispatched_calls=calls_out_c,
                    )
                    print(
                        f"  [CompoundGuard] Dispatched missing companion tool(s): "
                        f"{[c.get('args') for c in calls_out_c]}",
                        flush=True,
                    )
                    await ws.send_json(
                        {
                            "type": "tool_dispatch",
                            "tools": [str(c.get("name") or "") for c in calls_out_c],
                            "calls": calls_out_c,
                            "forked": True,
                        }
                    )
                    for s_idx, (s_name, s_pay) in enumerate(sync_c):
                        result_q.put_nowait((f"comp_{turn_id}_{s_idx}", s_name, s_pay))
        except Exception as exc:
            print(f"  [Gemma4 Heard] probe skipped ({exc})", flush=True)

    async def _run_turn(
        audio_pcm: Optional[np.ndarray] = None,
        text_in: Optional[str] = None,
        prefix_text: str = "",
        pre_heard_text: Optional[str] = None,
        suppress_hold_cue: bool = False,
        already_streamed_samples: int = 0,
    ) -> None:
        nonlocal turn_counter, last_eot_prob, last_assistant_text, last_dispatched_tool, last_dispatched_call_obj
        cancel_ev.clear()
        ev_q: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

        turn_id: Optional[str] = None
        turn_eot_prob: Optional[float] = None
        if audio_pcm is not None:
            turn_counter += 1
            turn_id = f"u{turn_counter}"
            turn_eot_prob = last_eot_prob
            last_eot_prob = None
            dur_s = round(float(audio_pcm.size) / 16000.0, 2)
            est_toks = max(1, int(round(dur_s * 25.0)))
            rms = float(np.sqrt(np.mean(audio_pcm.astype(np.float64) ** 2) + 1e-12)) if audio_pcm.size else 0.0
            rms_db = round(float(20.0 * math.log10(max(rms, 1e-6))), 1)
            if pre_heard_text:
                await ws.send_json(
                    {
                        "type": "user_heard",
                        "turn_id": turn_id,
                        "text": pre_heard_text,
                        "duration_s": dur_s,
                        "audio_tokens": est_toks,
                        "rms_db": rms_db,
                        "eot_prob": round(turn_eot_prob, 3) if turn_eot_prob is not None else None,
                        "latency_ms": 0.0,
                    }
                )
            else:
                await ws.send_json(
                    {
                        "type": "user_audio_meta",
                        "turn_id": turn_id,
                        "duration_s": dur_s,
                        "audio_tokens": est_toks,
                        "rms_db": rms_db,
                        "eot_prob": round(turn_eot_prob, 3) if turn_eot_prob is not None else None,
                        "transcribing": bool(show_heard and hasattr(session, "transcribe_audio")),
                    }
                )

        def _gen_worker() -> None:
            try:
                next_meta: Optional[str] = None
                all_cmds: List[Dict[str, Any]] = []
                all_spoken: List[str] = []
                emitted_hold = False
                last_stats: Dict[str, Any] = {"text": "", "ttft_ms": 0.0, "decode_tok_per_sec": 0.0}

                for hop in range(3):
                    if cancel_ev.is_set():
                        break
                    parser = ToolAwareClauseParser()
                    hop_meta: List[Tuple[str, Dict[str, Any]]] = []
                    hop_async = False

                    if hop == 0 and audio_pcm is not None:
                        if already_streamed_samples > 0 and hasattr(session, "push_streaming_audio"):
                            gen = session.stream_audio_turn(
                                audio_pcm,
                                prefix_text=prefix_text,
                                already_streamed_samples=already_streamed_samples,
                                cancel_event=cancel_ev,
                            )
                        else:
                            gen = session.stream_audio_turn(
                                audio_pcm,
                                prefix_text=prefix_text,
                                cancel_event=cancel_ev,
                            )
                    else:
                        msg = next_meta if hop > 0 else str(text_in or "")
                        gen = session.stream_text_turn(msg, tool_temperature=0.15, cancel_event=cancel_ev)

                    try:
                        while True:
                            step = next(gen)
                            clauses, cmds = parser.feed(step.text_piece)
                            if cmds:
                                all_cmds.extend(cmds)
                                calls_out: List[Dict[str, Any]] = []
                                m_res, did_a = _dispatch_cmds_cloud(
                                    cmds,
                                    task_mgr,
                                    world_model=wm,
                                    session_state=session_state,
                                    applied_rules_by_tool=applied_rules_by_tool,
                                    dispatched_calls=calls_out,
                                )
                                hop_meta.extend(m_res)
                                hop_async = hop_async or did_a
                                loop.call_soon_threadsafe(
                                    ev_q.put_nowait,
                                    ("tool_dispatch", calls_out or [{"name": c.get("name"), "args": c.get("args", {})} for c in cmds]),
                                )
                            for c in clauses:
                                is_hold = False
                                if hop_async and len(c.split()) <= 6:
                                    if suppress_hold_cue or emitted_hold:
                                        continue
                                    emitted_hold = True
                                    is_hold = True
                                    c = vt.vary_hold_cue(c, lang=detect_script_lang(c))
                                all_spoken.append(c)
                                loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", (c, last_stats, is_hold)))
                    except StopIteration as stop:
                        last_stats = stop.value or last_stats

                    cl_f, cm_f = parser.flush()
                    if cm_f:
                        all_cmds.extend(cm_f)
                        calls_out_f: List[Dict[str, Any]] = []
                        m_res, did_a = _dispatch_cmds_cloud(
                            cm_f,
                            task_mgr,
                            world_model=wm,
                            session_state=session_state,
                            applied_rules_by_tool=applied_rules_by_tool,
                            dispatched_calls=calls_out_f,
                        )
                        hop_meta.extend(m_res)
                        hop_async = hop_async or did_a
                        loop.call_soon_threadsafe(
                            ev_q.put_nowait,
                            ("tool_dispatch", calls_out_f or [{"name": c.get("name"), "args": c.get("args", {})} for c in cm_f]),
                        )
                    for c in cl_f:
                        is_hold = False
                        if hop_async and len(c.split()) <= 6:
                            if suppress_hold_cue or emitted_hold:
                                continue
                            emitted_hold = True
                            is_hold = True
                            c = vt.vary_hold_cue(c, lang=detect_script_lang(c))
                        all_spoken.append(c)
                        loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", (c, last_stats, is_hold)))

                    if hop_meta and not hop_async and not cancel_ev.is_set():
                        next_meta = "\n".join(f"[TOOL_SEARCH_RESULT tool={n}] {json.dumps(r)}" for n, r in hop_meta)
                        continue
                    break

                loop.call_soon_threadsafe(
                    ev_q.put_nowait,
                    ("done", {"text": " ".join(all_spoken).strip(), "stats": last_stats, "cmds": len(all_cmds), "raw_cmds": all_cmds}),
                )
            except Exception as exc:
                loop.call_soon_threadsafe(ev_q.put_nowait, ("error", str(exc)))

        if esc_mgr is not None and text_in:
            esc_mgr.record_turn("user", text_in)

        turn_dispatched_calls: List[Dict[str, Any]] = []
        threading.Thread(target=_gen_worker, daemon=True).start()
        while True:
            kind, payload = await ev_q.get()
            if kind == "tool_dispatch":
                calls = payload if isinstance(payload, list) else []
                turn_dispatched_calls.extend([c for c in calls if isinstance(c, dict)])
                tool_names = [str(c.get("name") or "") if isinstance(c, dict) else str(c) for c in calls]
                if calls and isinstance(calls[-1], dict):
                    last_dispatched_call_obj = {"name": str(calls[-1].get("name") or ""), "args": dict(calls[-1].get("args") or {})}
                    last_dispatched_tool = f"{calls[-1].get('name', '')}({json.dumps(calls[-1].get('args', {}), ensure_ascii=False)})"
                await ws.send_json({"type": "tool_dispatch", "tools": tool_names, "calls": calls})
            elif kind == "clause":
                cl_txt, st_meta, is_hold = payload
                # Zero-filler optimization: if a pre-fetched / cached tool finishes within 110 ms,
                # skip saying "Hang on." and jump straight to the real answer!
                if is_hold:
                    await asyncio.sleep(0.11)
                    if not result_q.empty() or cancel_ev.is_set():
                        continue
                await _speak_and_send(cl_txt, st_meta)
            elif kind == "done":
                if payload["text"]:
                    last_assistant_text = str(payload["text"])
                if esc_mgr is not None:
                    if payload["text"]:
                        esc_mgr.record_turn("assistant", payload["text"])
                    esc_mgr.maybe_auto_escalate(
                        user_text=str(text_in or ""),
                        assistant_spoken=payload["text"],
                        tool_cmds=payload.get("raw_cmds") or [],
                        language=session_lang,
                        on_async_result=lambda etid, ename, epay: loop.call_soon_threadsafe(
                            result_q.put_nowait, (etid, ename, epay)
                        ),
                    )
                await ws.send_json(
                    {
                        "type": "turn_done",
                        "text": payload["text"],
                        "ttft_ms": payload["stats"].get("ttft_ms", 0.0),
                        "tok_s": payload["stats"].get("decode_tok_per_sec", 0.0),
                        "speculative": payload["stats"].get("speculative"),
                    }
                )
                if (
                    audio_pcm is not None
                    and turn_id is not None
                    and show_heard
                    and not pre_heard_text
                    and not cancel_ev.is_set()
                    and hasattr(session, "transcribe_audio")
                ):
                    asyncio.create_task(
                        _emit_user_heard_async(
                            turn_id,
                            audio_pcm.copy(),
                            turn_eot_prob,
                            list(turn_dispatched_calls),
                        )
                    )
                break
            elif kind == "error":
                await ws.send_json({"type": "error", "message": payload})
                break

    turn_run_lock = asyncio.Lock()
    last_audio_chunk_at = 0.0

    async def _proactive_result_pump() -> None:
        """Listen for async tool completions and stream natural briefings back over WebSocket."""
        try:
            while True:
                tid, tname, payload = await result_q.get()
                notes = [(tid, tname, payload)]
                # Coalesce parallel tools completing together into one natural briefing
                # (wait up to 0.55s if a companion sibling tool is still actively in flight)
                await asyncio.sleep(0.08)
                if bool(getattr(task_mgr, "has_active_tasks", False)):
                    coalesce_deadline = time.monotonic() + 0.55
                    while result_q.empty() and bool(getattr(task_mgr, "has_active_tasks", False)) and time.monotonic() < coalesce_deadline:
                        await asyncio.sleep(0.04)
                while not result_q.empty():
                    notes.append(result_q.get_nowait())

                lines = []
                if pending_additive_notes:
                    lines.extend(pending_additive_notes)
                    pending_additive_notes.clear()
                for n_id, n_name, n_pay in notes:
                    await ws.send_json({"type": "tool_result", "id": n_id, "tool": n_name, "payload": n_pay})
                    p_obj = format_tool_payload_for_voice_llm(n_name, n_pay)
                    lines.append(f"[TOOL_RESULT id={n_id} source={n_name}] {json.dumps(p_obj, ensure_ascii=False)}")
                if session_state is not None and session_state.verified_slots:
                    await ws.send_json({"type": "world_model_state", "session_state": session_state.to_dict()})
                directive = vt.build_proactive_style_cue(forced_lang=session_lang)
                res_msg = "\n".join(lines) + ("\n" + directive if directive else "")

                # If the user just barged in and is actively speaking right now, wait briefly
                # so the proactive briefing doesn't talk over their live utterance.
                wait_deadline = time.monotonic() + 4.0
                while (pcm_chunks or overlap_mode) and (time.monotonic() - last_audio_chunk_at) < 0.55 and time.monotonic() < wait_deadline:
                    await asyncio.sleep(0.05)

                async with turn_run_lock:
                    cancel_ev.clear()
                    ev_q: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

                    def _brief_worker() -> None:
                        try:
                            parser = ToolAwareClauseParser()
                            sr: Dict[str, Any] = {"text": "", "ttft_ms": 0.0, "decode_tok_per_sec": 0.0}
                            gen = session.stream_text_turn(
                                res_msg,
                                max_tokens=140,
                                temperature=0.50,
                                top_p=0.90,
                                repetition_penalty=1.06,
                                forbid_tool_tags=True,  # Hard logit guard -> 0% tool loops!
                                cancel_event=cancel_ev,
                            )
                            try:
                                while True:
                                    step = next(gen)
                                    cl, _ = parser.feed(step.text_piece)
                                    for c in cl:
                                        loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", (c, sr)))
                            except StopIteration as stop:
                                sr = stop.value or sr
                            cl_f, _ = parser.flush()
                            for c in cl_f:
                                loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", (c, sr)))
                            loop.call_soon_threadsafe(ev_q.put_nowait, ("done", sr))
                        except Exception as exc:
                            loop.call_soon_threadsafe(ev_q.put_nowait, ("error", str(exc)))

                    threading.Thread(target=_brief_worker, daemon=True).start()
                    while True:
                        kind, pl = await ev_q.get()
                        if kind == "clause":
                            await _speak_and_send(pl[0], pl[1])
                        elif kind == "done":
                            if pl.get("text"):
                                last_assistant_text = str(pl["text"])
                                vt.record_reply(str(pl["text"]))
                            await ws.send_json(
                                {
                                    "type": "turn_done",
                                    "proactive": True,
                                    "text": pl.get("text", ""),
                                    "ttft_ms": pl.get("ttft_ms", 0.0),
                                    "tok_s": pl.get("decode_tok_per_sec", 0.0),
                                }
                            )
                            break
                        elif kind == "error":
                            await ws.send_json({"type": "error", "message": pl})
                            break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            print(f"[CloudServer] Proactive pump error: {exc}", flush=True)
            return

    pump_task = asyncio.create_task(_proactive_result_pump())
    active_turn_task: Optional[asyncio.Task[Any]] = None

    async def _cancel_active_turn() -> None:
        nonlocal active_turn_task
        cancel_ev.set()
        if active_turn_task is not None and not active_turn_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(active_turn_task), timeout=0.6)
            except Exception:
                active_turn_task.cancel()
        active_turn_task = None

    async def _flush_streaming_audio_chunk(chunk_pcm: np.ndarray, prefix_for_open: str = "") -> None:
        nonlocal streamed_sample_count, stream_contiguous, turn_idle_draft_done
        if not hasattr(session, "push_streaming_audio"):
            return
        async with stream_prefill_lock:
            if turn_run_lock.locked() or overlap_mode or not stream_contiguous:
                stream_contiguous = False
                return
            try:
                pushed_toks = await loop.run_in_executor(
                    None,
                    lambda: session.push_streaming_audio(chunk_pcm, prefix_text=prefix_for_open),
                )
                streamed_sample_count += int(chunk_pcm.size)
                if pushed_toks > 0:
                    turn_idle_draft_done = False
            except Exception as exc:
                stream_contiguous = False
                print(f"  [StreamPrefill] skipped chunk ({exc})", flush=True)

    async def _run_speculative_idle_draft() -> None:
        nonlocal turn_idle_draft_done
        if turn_idle_draft_done or not hasattr(session, "speculative_idle_step"):
            return
        async with stream_prefill_lock:
            if turn_idle_draft_done or turn_run_lock.locked() or overlap_mode or not stream_contiguous or streamed_sample_count <= 0:
                return
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda: session.speculative_idle_step(budget_ms=130.0, max_draft_tokens=18),
                )
                if res.get("drafted_tokens", 0) > 0:
                    turn_idle_draft_done = True
                    print(
                        f"  [SpecListen WS] idle-drafted {res['drafted_tokens']} tok (eos={res.get('finished')})",
                        flush=True,
                    )
            except Exception:
                pass

    async def _maybe_prefetch_tools(partial_pcm: np.ndarray) -> None:
        nonlocal prefetch_in_flight
        if prefetch_in_flight or not hasattr(session, "prefetch_tools"):
            return
        prefetch_in_flight = True
        try:
            avail_names = list(getattr(task_mgr, "_specs", {}).keys())
            res = await loop.run_in_executor(
                None,
                lambda: session.prefetch_tools(partial_pcm, available_tools=avail_names),
            )
            calls = list(res.get("tool_calls") or [])
            new_calls: List[Dict[str, Any]] = []
            for c in calls:
                cname = str(c.get("name") or "").strip()
                cargs = normalize_tool_args(cname, c.get("args") or {})
                if cname not in SAFE_PREFETCH_TOOLS:
                    continue
                sig = f"{cname}:{json.dumps(cargs, sort_keys=True)}"
                if sig in turn_prefetched_sigs:
                    continue
                spec = getattr(task_mgr, "_specs", {}).get(cname)
                if spec is None:
                    continue
                turn_prefetched_sigs.add(sig)
                new_calls.append({"name": cname, "args": cargs})

                def _warm_cache(fn=spec.fn, a=cargs, nm=cname) -> None:
                    try:
                        fn(a, threading.Event())
                        print(f"  [Prefetch] Warmed cache for {nm}({json.dumps(a, ensure_ascii=False)})", flush=True)
                    except Exception:
                        pass

                threading.Thread(target=_warm_cache, daemon=True).start()
            if new_calls:
                await ws.send_json(
                    {
                        "type": "tool_prefetch",
                        "calls": new_calls,
                        "latency_ms": float(res.get("latency_ms") or 0.0),
                    }
                )
        except Exception as exc:
            print(f"  [Prefetch] skipped ({exc})", flush=True)
        finally:
            prefetch_in_flight = False

    async def _abort_streaming_audio_if_open() -> None:
        nonlocal streamed_sample_count, stream_queued_samples, pcm_total_samples, stream_contiguous, turn_idle_draft_done
        stream_pending_samples.clear()
        if streamed_sample_count > 0 and hasattr(session, "abort_streaming_audio"):
            async with stream_prefill_lock:
                try:
                    await loop.run_in_executor(None, session.abort_streaming_audio)
                except Exception:
                    pass
        streamed_sample_count = 0
        stream_queued_samples = 0
        pcm_total_samples = 0
        stream_contiguous = True
        turn_idle_draft_done = False

    async def _launch_turn(
        audio_pcm: Optional[np.ndarray] = None,
        text_in: Optional[str] = None,
        prefix_text: str = "",
        pre_heard_text: Optional[str] = None,
        use_streamed_prefix: bool = False,
    ) -> None:
        nonlocal active_turn_task, pending_overlap_prefix, streamed_sample_count, stream_queued_samples
        nonlocal pcm_total_samples, stream_contiguous, turn_backchannels_sent, turn_idle_draft_done
        await _cancel_active_turn()
        eff_prefix = prefix_text
        if not eff_prefix and pending_overlap_prefix:
            eff_prefix = pending_overlap_prefix
            pending_overlap_prefix = ""

        # Wait for any in-flight incremental Conformer chunk before finalizing the turn;
        # ONLY reuse already_streamed_samples when the streamed prefix is strictly contiguous from index 0!
        async with stream_prefill_lock:
            already_n = (
                streamed_sample_count
                if (use_streamed_prefix and stream_contiguous and audio_pcm is not None and streamed_sample_count <= audio_pcm.size)
                else 0
            )
            streamed_sample_count = 0
            stream_queued_samples = 0
            pcm_total_samples = 0
            stream_contiguous = True
            turn_idle_draft_done = False
            stream_pending_samples.clear()
        turn_prefetched_sigs.clear()
        turn_backchannels_sent = 0

        async def _guarded() -> None:
            async with turn_run_lock:
                await _run_turn(
                    audio_pcm=audio_pcm,
                    text_in=text_in,
                    prefix_text=eff_prefix,
                    pre_heard_text=pre_heard_text,
                    already_streamed_samples=already_n,
                )

        active_turn_task = asyncio.create_task(_guarded())

    async def _queue_followup_text(text_in: str, *, suppress_hold_cue: bool = True) -> None:
        """Queue a non-cancelling continuation behind the current reply (for additive overlap)."""

        async def _run_followup() -> None:
            async with turn_run_lock:
                await _run_turn(text_in=text_in, suppress_hold_cue=suppress_hold_cue)

        asyncio.create_task(_run_followup())

    def _wm_rules_snapshot() -> List[Dict[str, Any]]:
        if wm is None:
            return []
        return [r for r in wm.summary().get("active_rules", [])[:12]]

    try:
        await ws.send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "version": "14.5.0",
                "engine_backend": STATE.engine_backend,
                "tts_backend": getattr(STATE.tts, "backend", "none"),
            "tts_parallel": bool(getattr(STATE.tts, "is_parallel", False)),
                "profile": bundle.profile,
                "tools": t_info["active_tools"],
                "tts": tts_enabled,
                "world_model_rules": _wm_rules_snapshot(),
            }
        )
    except WebSocketDisconnect:
        pump_task.cancel()
        STATE.active_sessions = max(0, STATE.active_sessions - 1)
        return

    try:
        audio_chunk_seq = 0
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                arr = np.frombuffer(msg["bytes"], dtype=np.float32)
                if arr.size > 0:
                    if overlap_mode:
                        overlap_chunks.append(arr)
                    else:
                        prev_total = pcm_total_samples
                        pcm_chunks.append(arr)
                        pcm_total_samples += int(arr.size)
                        # Live incremental Conformer + L0..23 streaming prefill while user speaks!
                        # Enforce strict contiguity from sample 0 so wav[already_streamed_samples:] NEVER misaligns.
                        if hasattr(session, "push_streaming_audio") and stream_contiguous:
                            if turn_run_lock.locked():
                                stream_contiguous = False
                            elif stream_queued_samples == prev_total:
                                stream_pending_samples.append(arr)
                                stream_queued_samples += int(arr.size)
                                pend_n = sum(int(x.size) for x in stream_pending_samples)
                                if pend_n >= 2560 and not stream_prefill_lock.locked():
                                    batch = np.concatenate(stream_pending_samples)
                                    stream_pending_samples.clear()
                                    open_pfx = ""
                                    if streamed_sample_count == 0 and pending_overlap_prefix:
                                        open_pfx = pending_overlap_prefix
                                        pending_overlap_prefix = ""
                                    asyncio.create_task(_flush_streaming_audio_chunk(batch, open_pfx))
                            else:
                                stream_contiguous = False
                    audio_chunk_seq += 1
                    last_audio_chunk_at = time.monotonic()
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                mtype = str(data.get("type", "")).lower()
                if mtype == "overlap_start":
                    overlap_mode = True
                    overlap_chunks.clear()
                    overlap_ctx = {
                        "heard_prefix": str(data.get("heard_prefix") or ""),
                        "unspoken_remainder": str(data.get("unspoken_remainder") or ""),
                        "full_text": str(data.get("full_text") or last_assistant_text),
                        "remaining_ms": float(data.get("remaining_ms") or 0.0),
                    }
                elif mtype == "overlap_end":
                    overlap_mode = False
                    if data.get("heard_prefix") is not None:
                        overlap_ctx["heard_prefix"] = str(data.get("heard_prefix") or overlap_ctx.get("heard_prefix", ""))
                    if data.get("unspoken_remainder") is not None:
                        overlap_ctx["unspoken_remainder"] = str(
                            data.get("unspoken_remainder") or overlap_ctx.get("unspoken_remainder", "")
                        )
                    if data.get("full_text"):
                        overlap_ctx["full_text"] = str(data.get("full_text"))

                    if not overlap_chunks:
                        await ws.send_json({"type": "overlap_action", "action": "KEEP_TALKING", "intent": "NOISE", "heard_text": ""})
                        continue

                    ov_pcm = np.concatenate(overlap_chunks)
                    overlap_chunks.clear()
                    active_txt = str(overlap_ctx.get("full_text") or last_assistant_text or "")
                    avail_names = list(getattr(task_mgr, "_specs", {}).keys())
                    tools_hint = build_tools_hint_line(task_mgr)
                    active_tools_hint = task_mgr.active_tasks_summary() if hasattr(task_mgr, "active_tasks_summary") else ""

                    if hasattr(session, "analyze_overlap"):
                        try:
                            ov_res = await loop.run_in_executor(
                                None,
                                lambda: session.analyze_overlap(
                                    ov_pcm,
                                    active_assistant_text=active_txt,
                                    last_tool_hint=last_dispatched_tool,
                                    active_tools_hint=active_tools_hint,
                                    tools_hint=tools_hint,
                                    available_tools=avail_names,
                                ),
                            )
                        except Exception as exc:
                            print(f"  [DualLane Overlap] probe error ({exc}) -> fallback INTERRUPT", flush=True)
                            ov_res = {"intent": "INTERRUPT", "action": "HARD_INTERRUPT", "heard_text": "", "tool_calls": []}
                    else:
                        ov_res = {"intent": "INTERRUPT", "action": "HARD_INTERRUPT", "heard_text": "", "tool_calls": []}

                    intent = str(ov_res.get("intent") or "INTERRUPT").upper()
                    action = str(ov_res.get("action") or "HARD_INTERRUPT").upper()
                    heard_txt = str(ov_res.get("heard_text") or "").strip()
                    fork_cmds = list(ov_res.get("tool_calls") or [])
                    lat_ms = float(ov_res.get("latency_ms") or 0.0)
                    print(
                        f"  [DualLane Overlap] intent={intent} action={action} heard={heard_txt!r} "
                        f"tools={[c.get('name') for c in fork_cmds]} ({lat_ms:.0f}ms)",
                        flush=True,
                    )

                    if action == "KEEP_TALKING":
                        await ws.send_json(
                            {
                                "type": "overlap_action",
                                "action": "KEEP_TALKING",
                                "intent": intent,
                                "heard_text": heard_txt,
                                "latency_ms": round(lat_ms, 1),
                            }
                        )
                    elif action == "CANCEL_TOOL":
                        cancel_ev.set()
                        cancelled_n = task_mgr.cancel_all(reason="user_cancelled") if hasattr(task_mgr, "cancel_all") else 0
                        while not result_q.empty():
                            try:
                                result_q.get_nowait()
                            except Exception:
                                break
                        if show_heard and heard_txt:
                            turn_counter += 1
                            await ws.send_json(
                                {
                                    "type": "user_heard",
                                    "turn_id": f"u{turn_counter}",
                                    "text": heard_txt,
                                    "duration_s": float(ov_res.get("duration_s") or round(ov_pcm.size / 16000.0, 2)),
                                    "audio_tokens": int(ov_res.get("audio_tokens") or max(1, int(round((ov_pcm.size / 16000.0) * 25.0)))),
                                    "rms_db": float(ov_res.get("rms_db") or -30.0),
                                    "latency_ms": round(lat_ms, 1),
                                    "overlap_intent": "CANCEL_TOOL",
                                }
                            )
                        await ws.send_json(
                            {
                                "type": "overlap_action",
                                "action": "CANCEL_TOOL",
                                "intent": "CANCEL_TOOL",
                                "heard_text": heard_txt,
                                "cancelled_count": cancelled_n,
                                "latency_ms": round(lat_ms, 1),
                            }
                        )
                        await _launch_turn(text_in=f'[USER_CANCELLED_TASK] "{heard_txt or "cancel that"}"\nAcknowledge briefly in 2-4 words (e.g. "Okay, cancelled.").')
                    elif action == "REPLACE_TOOL" and fork_cmds:
                        cancel_ev.set()
                        cancelled_n = task_mgr.cancel_all(reason="replaced_by_user") if hasattr(task_mgr, "cancel_all") else 0
                        while not result_q.empty():
                            try:
                                result_q.get_nowait()
                            except Exception:
                                break
                        if show_heard and heard_txt:
                            turn_counter += 1
                            await ws.send_json(
                                {
                                    "type": "user_heard",
                                    "turn_id": f"u{turn_counter}",
                                    "text": heard_txt,
                                    "duration_s": float(ov_res.get("duration_s") or round(ov_pcm.size / 16000.0, 2)),
                                    "audio_tokens": int(ov_res.get("audio_tokens") or max(1, int(round((ov_pcm.size / 16000.0) * 25.0)))),
                                    "rms_db": float(ov_res.get("rms_db") or -30.0),
                                    "latency_ms": round(lat_ms, 1),
                                    "overlap_intent": "REPLACE_TOOL",
                                }
                            )
                        await ws.send_json(
                            {
                                "type": "overlap_action",
                                "action": "REPLACE_TOOL",
                                "intent": "REPLACE_TOOL",
                                "heard_text": heard_txt,
                                "tools": [str(c.get("name") or "") for c in fork_cmds],
                                "calls": [{"name": c.get("name"), "args": c.get("args", {})} for c in fork_cmds],
                                "cancelled_count": cancelled_n,
                                "latency_ms": round(lat_ms, 1),
                            }
                        )
                        prev_call = dict(last_dispatched_call_obj) if last_dispatched_call_obj else {}
                        calls_out_r: List[Dict[str, Any]] = []
                        sync_r, _ = _dispatch_cmds_cloud(
                            fork_cmds,
                            task_mgr,
                            world_model=wm,
                            session_state=session_state,
                            applied_rules_by_tool=applied_rules_by_tool,
                            dispatched_calls=calls_out_r,
                        )
                        if calls_out_r and isinstance(calls_out_r[-1], dict):
                            last_dispatched_call_obj = {
                                "name": str(calls_out_r[-1].get("name") or ""),
                                "args": dict(calls_out_r[-1].get("args") or {}),
                            }
                            last_dispatched_tool = f"{calls_out_r[-1].get('name', '')}({json.dumps(calls_out_r[-1].get('args', {}), ensure_ascii=False)})"
                            if wm is not None and prev_call.get("name"):
                                wm.learn_from_tool_correction(
                                    old_tool=str(prev_call.get("name") or ""),
                                    old_args=dict(prev_call.get("args") or {}),
                                    new_tool=str(calls_out_r[-1].get("name") or ""),
                                    new_args=dict(calls_out_r[-1].get("args") or {}),
                                    heard_text=heard_txt,
                                )
                        await ws.send_json(
                            {
                                "type": "tool_dispatch",
                                "tools": [str(c.get("name") or "") for c in calls_out_r],
                                "calls": calls_out_r,
                                "replaced": True,
                            }
                        )
                        pending_additive_notes.append(
                            f'[USER_REPLACED_TOOL] The user corrected their request mid-flight to: "{heard_txt}". '
                            "Acknowledge the switch naturally (e.g. 'Got it — in Kochi...') and report ONLY this new result."
                        )
                        for s_idx, (s_name, s_pay) in enumerate(sync_r):
                            result_q.put_nowait((f"repl_{turn_counter}_{s_idx}", s_name, s_pay))
                    elif action == "KEEP_TALKING_AND_FORK":
                        if show_heard and heard_txt:
                            turn_counter += 1
                            await ws.send_json(
                                {
                                    "type": "user_heard",
                                    "turn_id": f"u{turn_counter}",
                                    "text": heard_txt,
                                    "duration_s": float(ov_res.get("duration_s") or round(ov_pcm.size / 16000.0, 2)),
                                    "audio_tokens": int(ov_res.get("audio_tokens") or max(1, int(round((ov_pcm.size / 16000.0) * 25.0)))),
                                    "rms_db": float(ov_res.get("rms_db") or -30.0),
                                    "latency_ms": round(lat_ms, 1),
                                    "overlap_intent": "ADDITIVE",
                                }
                            )
                        # 1. Tell browser FIRST to resume paused playback seamlessly
                        await ws.send_json(
                            {
                                "type": "overlap_action",
                                "action": "KEEP_TALKING_AND_FORK",
                                "intent": "ADDITIVE",
                                "heard_text": heard_txt,
                                "tools": [str(c.get("name") or "") for c in fork_cmds],
                                "calls": [{"name": c.get("name"), "args": c.get("args", {})} for c in fork_cmds],
                                "latency_ms": round(lat_ms, 1),
                            }
                        )
                        # 2. Fork background tool(s) immediately while current reply finishes!
                        if fork_cmds:
                            calls_out: List[Dict[str, Any]] = []
                            sync_res, did_async = _dispatch_cmds_cloud(
                                fork_cmds,
                                task_mgr,
                                world_model=wm,
                                session_state=session_state,
                                applied_rules_by_tool=applied_rules_by_tool,
                                dispatched_calls=calls_out,
                            )
                            tool_names = [str(c.get("name") or "") for c in calls_out]
                            await ws.send_json(
                                {
                                    "type": "tool_dispatch",
                                    "tools": tool_names,
                                    "calls": calls_out,
                                    "forked": True,
                                }
                            )
                            if heard_txt:
                                pending_additive_notes.append(
                                    f'[USER_ADDED_MID_REPLY] While you were finishing your previous reply, the user added: "{heard_txt}". '
                                    "Bridge smoothly into this new result without repeating what you already said."
                                )
                            # If any forked tool completed synchronously, push onto result_q for smooth delivery
                            for s_idx, (s_name, s_pay) in enumerate(sync_res):
                                result_q.put_nowait((f"fork_{turn_counter}_{s_idx}", s_name, s_pay))
                        elif heard_txt:
                            # Fallback additive follow-up: still allow live tool call silently without filler,
                            # or answer concisely in 1 sentence if the info is already in context!
                            pending_additive_notes.append(
                                f'[USER_ADDED_MID_REPLY] While you were finishing your previous reply, the user added: "{heard_txt}". '
                                "Bridge smoothly into this new result without repeating what you already said."
                            )
                            await _queue_followup_text(
                                f'[USER_ADDED_MID_REPLY] "{heard_txt}"\n'
                                "If this requires live information (weather, current facts, search, time, timers, or any tool), "
                                "emit ONLY the `<TOOL .../>` tag with NO filler words and NEVER guess live data from memory. "
                                "Otherwise bridge smoothly in 1 concise sentence without repeating your previous answer."
                            )
                    else:
                        # HARD_INTERRUPT: cancel current reply, ground KV with exact heard/unspoken split, and answer immediately
                        cancel_ev.set()
                        ov_prefix = build_overlap_context_prefix(
                            str(overlap_ctx.get("heard_prefix") or ""),
                            str(overlap_ctx.get("unspoken_remainder") or ""),
                        )
                        await ws.send_json(
                            {
                                "type": "overlap_action",
                                "action": "HARD_INTERRUPT",
                                "intent": "INTERRUPT",
                                "heard_text": heard_txt,
                                "latency_ms": round(lat_ms, 1),
                            }
                        )
                        await _launch_turn(
                            audio_pcm=ov_pcm,
                            prefix_text=ov_prefix,
                            pre_heard_text=heard_txt or None,
                        )
                elif mtype == "barge_in":
                    cancel_ev.set()
                    await _abort_streaming_audio_if_open()
                    keep_audio = bool(data.get("keep_audio", False))
                    if keep_audio and overlap_chunks:
                        pcm_chunks.extend(overlap_chunks)
                        overlap_chunks.clear()
                        pcm_total_samples = sum(int(x.size) for x in pcm_chunks)
                        stream_contiguous = False
                    else:
                        pcm_chunks.clear()
                        overlap_chunks.clear()
                        pcm_total_samples = 0
                        stream_contiguous = True
                    overlap_mode = False
                    hp = str(data.get("heard_prefix") or overlap_ctx.get("heard_prefix") or "")
                    rem = str(data.get("unspoken_remainder") or overlap_ctx.get("unspoken_remainder") or "")
                    if hp or rem:
                        pending_overlap_prefix = build_overlap_context_prefix(hp, rem)
                    print(f"  [VoiceWS] Barge-in received (session={session_id}, keep_audio={keep_audio})", flush=True)
                    await ws.send_json({"type": "barge_in_ack"})
                elif mtype == "pause_check":
                    # Model-driven semantic turn-taking: ask Gemma 4 E4B whether the user
                    # finished their thought (COMMIT) or paused mid-sentence (WAIT)!
                    if not pcm_chunks:
                        await ws.send_json({"type": "eot_decision", "action": "WAIT", "prob_complete": 0.0, "reason": "empty"})
                        continue
                    seq_before = audio_chunk_seq
                    buf_pcm = np.concatenate(pcm_chunks)
                    speech_ms = float(data.get("speech_ms") or (buf_pcm.size / 16.0))
                    silence_ms = float(data.get("silence_ms") or 520.0)
                    in_turn_pauses = int(data.get("in_turn_pauses") or 0)
                    patience = str(data.get("patience") or "balanced")

                    ac_score = estimate_acoustic_completeness(buf_pcm)
                    model_pc: Optional[float] = None
                    probe_ms = 0.0
                    if hasattr(session, "probe_turn_completeness"):
                        t_p = time.monotonic()
                        try:
                            probe_res = await loop.run_in_executor(None, session.probe_turn_completeness, buf_pcm)
                            model_pc = float(probe_res.get("prob_complete", 0.5))
                            probe_ms = float(probe_res.get("latency_ms", (time.monotonic() - t_p) * 1000.0))
                        except Exception as exc:
                            print(f"[EoT Probe] fallback to acoustic ({exc})", flush=True)

                    dec = decide_turn_completeness(
                        speech_ms=speech_ms,
                        silence_ms=silence_ms,
                        in_turn_pauses=in_turn_pauses,
                        acoustic_score=ac_score,
                        model_prob_complete=model_pc,
                        patience=patience,
                    )
                    # If user resumed speaking while the probe ran, NEVER interrupt them!
                    if audio_chunk_seq != seq_before and dec.action == "COMMIT":
                        await ws.send_json(
                            {
                                "type": "eot_decision",
                                "action": "WAIT",
                                "prob_complete": round(dec.prob_complete, 3),
                                "reason": "user_resumed_during_probe",
                                "extra_wait_ms": 500,
                                "latency_ms": round(probe_ms, 1),
                            }
                        )
                    elif dec.action == "COMMIT":
                        last_eot_prob = dec.prob_complete
                        await ws.send_json(
                            {
                                "type": "eot_decision",
                                "action": "COMMIT",
                                "prob_complete": round(dec.prob_complete, 3),
                                "reason": dec.reason,
                                "extra_wait_ms": 0,
                                "latency_ms": round(probe_ms, 1),
                            }
                        )
                        full_pcm = np.concatenate(pcm_chunks)
                        pcm_chunks.clear()
                        await _launch_turn(audio_pcm=full_pcm, use_streamed_prefix=True)
                    else:
                        await ws.send_json(
                            {
                                "type": "eot_decision",
                                "action": "WAIT",
                                "prob_complete": round(dec.prob_complete, 3),
                                "reason": dec.reason,
                                "extra_wait_ms": dec.suggested_extra_wait_ms,
                                "latency_ms": round(probe_ms, 1),
                            }
                        )
                        # #3 Assistant active-listening backchannel on long mid-thought pauses (0 ms cached clip!)
                        if (
                            tts_enabled
                            and speech_ms >= 3200.0
                            and turn_backchannels_sent < 1
                            and hasattr(STATE.tts, "get_backchannel_clip")
                        ):
                            bc_clip = STATE.tts.get_backchannel_clip()
                            if bc_clip is not None:
                                bc_label, bc_bytes = bc_clip
                                turn_backchannels_sent += 1
                                await ws.send_json(
                                    {
                                        "type": "assistant_backchannel",
                                        "text": bc_label,
                                        "pcm_b64": base64.b64encode(bc_bytes).decode("ascii"),
                                    }
                                )
                        # #2 Mid-sentence anticipatory read-only tool pre-fetch on >= 1.8 s partial speech
                        if speech_ms >= 1800.0 and not prefetch_in_flight and hasattr(session, "prefetch_tools"):
                            asyncio.create_task(_maybe_prefetch_tools(buf_pcm.copy()))
                        # #1 Speculative idle drafting under silence hypothesis while waiting!
                        if streamed_sample_count > 0 and not turn_run_lock.locked():
                            asyncio.create_task(_run_speculative_idle_draft())
                elif mtype == "audio_end":
                    if pcm_chunks:
                        full_pcm = np.concatenate(pcm_chunks)
                        pcm_chunks.clear()
                        await _launch_turn(audio_pcm=full_pcm, use_streamed_prefix=True)
                elif mtype == "text":
                    txt = str(data.get("text", "")).strip()
                    if txt:
                        if wm is not None:
                            learned_items = wm.learn_from_user_utterance(txt, session_state=session_state)
                            if learned_items:
                                await ws.send_json(
                                    {
                                        "type": "world_model_rules_update",
                                        "scope_id": scope_id,
                                        "learned": learned_items,
                                        "world_model_rules": _wm_rules_snapshot(),
                                        "session_state": session_state.to_dict() if session_state is not None else None,
                                    }
                                )
                        await _launch_turn(text_in=txt)
                elif mtype == "config":
                    needs_reset = False
                    if "tts" in data:
                        tts_enabled = bool(data["tts"]) and (getattr(STATE.tts, "backend", "none") != "none")
                    if "show_heard" in data:
                        show_heard = bool(data["show_heard"])
                    if "lang" in data:
                        new_lang = str(data["lang"])
                        if new_lang != session_lang:
                            session_lang = new_lang
                            needs_reset = True
                    cfg_req = data.get("config_path") or data.get("profile")
                    if cfg_req:
                        p_cfg = _resolve_profile_config_path(str(cfg_req))
                        if p_cfg is not None and p_cfg.exists():
                            bundle = load_tool_config(p_cfg)
                            wm = STATE.get_world_model(bundle, scope_id=scope_id)
                            session_state = SessionWorldState(session_id=session_id) if wm is not None else None
                            if esc_mgr is not None:
                                esc_mgr.on_experience = wm.compile_experience_async if wm is not None else None
                            task_mgr, t_info, fast_sec = STATE.build_session_tools(
                                bundle=bundle,
                                on_result=_on_tool_done,
                                escalation_mgr=esc_mgr,
                                world_model=wm,
                                session_state=session_state,
                            )
                            if "tts" not in data:
                                tts_enabled = bool(bundle.default_tts) and (getattr(STATE.tts, "backend", "none") != "none")
                            needs_reset = True
                    if needs_reset:
                        wm_sec = wm.render_prompt_context(session_state=session_state) if wm is not None else ""
                        sys_prompt = build_v10_compact_prompt(
                            lang=session_lang,
                            custom_tools_section=fast_sec,
                            persona_hint=bundle.persona_hint,
                            enable_escalation=bundle.escalation.enabled,
                            world_model_section=wm_sec,
                            enable_overlap_control=True,
                        )
                        await _cancel_active_turn()
                        await _abort_streaming_audio_if_open()
                        session.reset(system_prompt=sys_prompt)
                    await ws.send_json(
                        {
                            "type": "config_ack",
                            "profile": bundle.profile,
                            "lang": session_lang,
                            "tts": tts_enabled,
                            "show_heard": show_heard,
                            "tools": t_info["active_tools"],
                            "world_model_rules": _wm_rules_snapshot(),
                        }
                    )
                elif mtype == "reset":
                    await _cancel_active_turn()
                    await _abort_streaming_audio_if_open()
                    pcm_chunks.clear()
                    overlap_chunks.clear()
                    overlap_mode = False
                    turn_prefetched_sigs.clear()
                    turn_backchannels_sent = 0
                    session.reset()
                    await ws.send_json({"type": "reset_ack"})
    except WebSocketDisconnect:
        pass
    finally:
        cancel_ev.set()
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
        pump_task.cancel()
        with STATE._esc_lock:
            STATE.session_escalations.pop(session_id, None)
            STATE.session_wm_listeners.pop(session_id, None)
        STATE.active_sessions = max(0, STATE.active_sessions - 1)


@app.websocket("/v1/realtime")
async def ws_openai_realtime(ws: WebSocket) -> None:
    """OpenAI Realtime-compatible streaming WebSocket endpoint for drop-in voice clients.

    Supports:
      - `session.update` (modalities, instructions, `turn_detection: {type: "server_vad", threshold, silence_duration_ms}`)
      - `input_audio_buffer.append` (base64 PCM16 16 kHz) with optional server-side ONNX Silero VAD
      - `input_audio_buffer.clear`, `input_audio_buffer.commit`
      - `conversation.item.create`
      - `response.create` (clause-level streaming `response.text.delta` + chunk-level `response.audio.delta` + tool calls)
      - `response.cancel` (instant <20 ms cancellation of active streaming LLM + TTS)
    """
    expected_key = (os.environ.get("VOICE_AGENT_API_KEY") or "").strip()
    if expected_key:
        auth = (ws.headers.get("authorization") or "").strip()
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else (ws.query_params.get("api_key") or "")
        if not tok or not hmac.compare_digest(tok, expected_key):
            await ws.close(code=1008, reason="Unauthorized")
            return

    await ws.accept()
    if not STATE.ready:
        await ws.send_json({"type": "error", "error": {"message": f"Server warming up (stage={STATE.load_stage})"}})
        await ws.close(code=1013)
        return

    from audio.vad import FastSileroVAD

    loop = asyncio.get_running_loop()
    rt_scope = _resolve_scope_id_from_ws(ws)
    session_id = rt_scope or f"rt_{uuid.uuid4().hex[:10]}"
    bundle = STATE.tool_bundle
    wm = STATE.get_world_model(bundle, scope_id=rt_scope)
    session_state = SessionWorldState(session_id=session_id) if wm is not None else None
    tts_enabled = bool(bundle.default_tts) and (getattr(STATE.tts, "backend", "none") != "none")
    applied_rules_by_tool: Dict[str, List[str]] = {}
    result_q: asyncio.Queue[Tuple[str, str, Dict[str, Any]]] = asyncio.Queue()

    def _on_tool_done(tid: str, tname: str, payload: Dict[str, Any]) -> None:
        if wm is not None:
            wm.observe_tool_result(
                tname,
                payload,
                session_state=session_state,
                applied_rule_ids=applied_rules_by_tool.pop(tname, ()),
            )
        loop.call_soon_threadsafe(result_q.put_nowait, (tid, tname, payload))

    task_mgr, t_info, fast_sec = STATE.build_session_tools(
        bundle=bundle,
        on_result=_on_tool_done,
        world_model=wm,
        session_state=session_state,
    )
    wm_sec = wm.render_prompt_context(session_state=session_state) if wm is not None else ""
    sys_prompt = build_v10_compact_prompt(
        lang="auto",
        custom_tools_section=fast_sec,
        persona_hint=bundle.persona_hint,
        enable_escalation=bundle.escalation.enabled,
        world_model_section=wm_sec,
    )
    session = STATE.engine.create_session(system_prompt=sys_prompt, session_id=session_id)
    pcm_chunks: List[np.ndarray] = []
    pending_text: Optional[str] = None
    cancel_ev = threading.Event()
    ws_send_lock = asyncio.Lock()
    resp_run_lock = asyncio.Lock()
    rt_vt = DialogueVarietyTracker()
    active_resp_task: Optional[asyncio.Task[Any]] = None

    # Optional server-side ONNX Silero VAD state (activated via `turn_detection.type == "server_vad"`)
    server_vad_enabled = False
    vad_threshold = 0.50
    vad_silence_ms = 480
    vad_inst: Optional[FastSileroVAD] = None
    vad_buf = np.zeros(0, dtype=np.float32)
    vad_in_speech = False
    vad_speech_frames = 0
    vad_silence_frames = 0

    STATE.active_sessions += 1

    async def _send_json(obj: Dict[str, Any]) -> None:
        async with ws_send_lock:
            await ws.send_json(obj)

    async def _stream_tts_clause(resp_id: str, text_clause: str) -> None:
        if not tts_enabled or STATE.tts is None or cancel_ev.is_set():
            return
        audio_q: asyncio.Queue[Optional[bytes]] = asyncio.Queue()

        def _tts_worker() -> None:
            try:
                for wav, _meta in STATE.tts.synthesize_stream(text_clause, cancel_check=cancel_ev.is_set):
                    if cancel_ev.is_set():
                        break
                    if wav is not None and len(wav) > 0:
                        pcm16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                        loop.call_soon_threadsafe(audio_q.put_nowait, pcm16)
            finally:
                loop.call_soon_threadsafe(audio_q.put_nowait, None)

        threading.Thread(target=_tts_worker, daemon=True).start()
        while True:
            b = await audio_q.get()
            if b is None:
                break
            if not cancel_ev.is_set():
                await _send_json(
                    {
                        "type": "response.audio.delta",
                        "response_id": resp_id,
                        "delta": base64.b64encode(b).decode("ascii"),
                    }
                )

    async def _run_streaming_response(
        resp_id: str,
        *,
        audio_pcm: Optional[np.ndarray] = None,
        txt_in: Optional[str] = None,
        forbid_tool_tags: bool = False,
    ) -> None:
        async with resp_run_lock:
            cancel_ev.clear()
            await _send_json({"type": "response.created", "response": {"id": resp_id, "status": "in_progress"}})
            if audio_pcm is None and not txt_in:
                await _send_json(
                    {"type": "response.done", "response": {"id": resp_id, "status": "completed", "output_text": ""}}
                )
                return

            ev_q: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

            def _gen_worker() -> None:
                try:
                    next_meta: Optional[str] = None
                    all_spoken: List[str] = []
                    last_stats: Dict[str, Any] = {"text": "", "ttft_ms": 0.0, "decode_tok_per_sec": 0.0}

                    for hop in range(3):
                        if cancel_ev.is_set():
                            break
                        parser = ToolAwareClauseParser()
                        hop_meta: List[Tuple[str, Dict[str, Any]]] = []
                        if hop == 0 and audio_pcm is not None:
                            gen = session.stream_audio_turn(audio_pcm, cancel_event=cancel_ev)
                        else:
                            msg = next_meta if hop > 0 else str(txt_in or "")
                            gen = session.stream_text_turn(
                                msg,
                                tool_temperature=None if forbid_tool_tags else 0.15,
                                forbid_tool_tags=forbid_tool_tags,
                                cancel_event=cancel_ev,
                            )

                        try:
                            while True:
                                step = next(gen)
                                clauses, cmds = parser.feed(step.text_piece)
                                if cmds and not forbid_tool_tags:
                                    calls_out: List[Dict[str, Any]] = []
                                    m_res, _did_a = _dispatch_cmds_cloud(
                                        cmds,
                                        task_mgr,
                                        world_model=wm,
                                        session_state=session_state,
                                        applied_rules_by_tool=applied_rules_by_tool,
                                        dispatched_calls=calls_out,
                                    )
                                    hop_meta.extend(m_res)
                                    loop.call_soon_threadsafe(ev_q.put_nowait, ("tool_calls", calls_out or cmds))
                                for c in clauses:
                                    all_spoken.append(c)
                                    loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", c))
                        except StopIteration as stop:
                            last_stats = stop.value or last_stats

                        if cancel_ev.is_set():
                            break
                        rem_clauses, rem_cmds = parser.flush()
                        if rem_cmds and not forbid_tool_tags:
                            calls_out_f: List[Dict[str, Any]] = []
                            m_res, _did_a = _dispatch_cmds_cloud(
                                rem_cmds,
                                task_mgr,
                                world_model=wm,
                                session_state=session_state,
                                applied_rules_by_tool=applied_rules_by_tool,
                                dispatched_calls=calls_out_f,
                            )
                            hop_meta.extend(m_res)
                            loop.call_soon_threadsafe(ev_q.put_nowait, ("tool_calls", calls_out_f or rem_cmds))
                        for c in rem_clauses:
                            all_spoken.append(c)
                            loop.call_soon_threadsafe(ev_q.put_nowait, ("clause", c))

                        if not hop_meta or forbid_tool_tags:
                            break
                        lines = [
                            f"[TOOL_RESULT source={n}] {json.dumps(format_tool_payload_for_voice_llm(n, p), ensure_ascii=False)}"
                            for n, p in hop_meta
                        ]
                        next_meta = "\n".join(lines)

                    final_txt = " ".join(all_spoken).strip() or str(last_stats.get("text") or "").strip()
                    loop.call_soon_threadsafe(
                        ev_q.put_nowait,
                        ("done", {"text": final_txt, "stats": last_stats, "cancelled": cancel_ev.is_set()}),
                    )
                except Exception as exc:
                    loop.call_soon_threadsafe(ev_q.put_nowait, ("error", str(exc)))

            threading.Thread(target=_gen_worker, daemon=True).start()
            while True:
                kind, payload = await ev_q.get()
                if kind == "tool_calls":
                    for cmd in payload:
                        await _send_json(
                            {
                                "type": "response.function_call_arguments.done",
                                "response_id": resp_id,
                                "name": cmd.get("name", ""),
                                "arguments": json.dumps(cmd.get("args") or {}, ensure_ascii=False),
                            }
                        )
                elif kind == "clause":
                    if not cancel_ev.is_set():
                        await _send_json({"type": "response.text.delta", "response_id": resp_id, "delta": payload})
                        await _stream_tts_clause(resp_id, payload)
                elif kind == "done":
                    status = "cancelled" if payload.get("cancelled") else "completed"
                    await _send_json(
                        {
                            "type": "response.done",
                            "response": {
                                "id": resp_id,
                                "status": status,
                                "output_text": payload.get("text", ""),
                                "ttft_ms": float((payload.get("stats") or {}).get("ttft_ms", 0.0)),
                                "tok_s": float((payload.get("stats") or {}).get("decode_tok_per_sec", 0.0)),
                            },
                        }
                    )
                    break
                elif kind == "error":
                    await _send_json({"type": "error", "error": {"message": payload}})
                    break

    async def _realtime_result_pump() -> None:
        """Deliver async background tool completions over `/v1/realtime` as proactive responses."""
        try:
            while True:
                tid, tname, payload = await result_q.get()
                notes = [(tid, tname, payload)]
                await asyncio.sleep(0.08)
                while not result_q.empty():
                    notes.append(result_q.get_nowait())
                lines = []
                for n_id, n_name, n_pay in notes:
                    p_obj = format_tool_payload_for_voice_llm(n_name, n_pay)
                    lines.append(f"[TOOL_RESULT id={n_id} source={n_name}] {json.dumps(p_obj, ensure_ascii=False)}")
                directive = rt_vt.build_proactive_style_cue(forced_lang="auto")
                res_msg = "\n".join(lines) + ("\n" + directive if directive else "")
                rid = f"resp_tool_{uuid.uuid4().hex[:8]}"
                await _run_streaming_response(rid, txt_in=res_msg, forbid_tool_tags=True)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            print(f"[CloudServer] Realtime pump error: {exc}", flush=True)
            return

    rt_pump_task = asyncio.create_task(_realtime_result_pump())

    async def _cancel_active_resp() -> None:
        nonlocal active_resp_task
        cancel_ev.set()
        if active_resp_task is not None and not active_resp_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(active_resp_task), timeout=0.6)
            except Exception:
                active_resp_task.cancel()
        active_resp_task = None

    async def _spawn_response(*, audio_pcm: Optional[np.ndarray] = None, txt_in: Optional[str] = None) -> None:
        nonlocal active_resp_task
        await _cancel_active_resp()
        rid = f"resp_{uuid.uuid4().hex[:8]}"
        active_resp_task = asyncio.create_task(_run_streaming_response(rid, audio_pcm=audio_pcm, txt_in=txt_in))

    await _send_json(
        {
            "type": "session.created",
            "session": {
                "id": session_id,
                "model": "gemma4-e4b-duplex-v14",
                "engine_backend": STATE.engine_backend,
                "profile": bundle.profile,
                "modalities": ["audio", "text"] if tts_enabled else ["text"],
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": None,
                "tools": t_info["active_tools"],
            },
        }
    )

    try:
        while True:
            raw = await ws.receive_text()
            ev = json.loads(raw)
            etype = str(ev.get("type", ""))

            if etype == "session.update":
                sess_cfg = ev.get("session") or {}
                if "modalities" in sess_cfg:
                    tts_enabled = ("audio" in (sess_cfg.get("modalities") or [])) and (
                        getattr(STATE.tts, "backend", "none") != "none"
                    )
                if "turn_detection" in sess_cfg:
                    td = sess_cfg.get("turn_detection")
                    if isinstance(td, dict) and td.get("type") == "server_vad":
                        server_vad_enabled = True
                        vad_threshold = float(td.get("threshold", 0.50))
                        vad_silence_ms = max(160, int(td.get("silence_duration_ms", 480)))
                        if vad_inst is None:
                            vad_inst = FastSileroVAD()
                        vad_inst.reset()
                        vad_buf = np.zeros(0, dtype=np.float32)
                        vad_in_speech = False
                        vad_speech_frames = 0
                        vad_silence_frames = 0
                    else:
                        server_vad_enabled = False
                if sess_cfg.get("instructions"):
                    await _cancel_active_resp()
                    session.reset(system_prompt=str(sess_cfg["instructions"]))
                await _send_json(
                    {
                        "type": "session.updated",
                        "session": {
                            "id": session_id,
                            "modalities": ["audio", "text"] if tts_enabled else ["text"],
                            "turn_detection": (
                                {"type": "server_vad", "threshold": vad_threshold, "silence_duration_ms": vad_silence_ms}
                                if server_vad_enabled
                                else None
                            ),
                        },
                    }
                )
            elif etype == "input_audio_buffer.append":
                b64 = ev.get("audio") or ""
                if b64:
                    pcm_i16 = np.frombuffer(base64.b64decode(b64), dtype=np.int16)
                    if pcm_i16.size > 0:
                        f32 = pcm_i16.astype(np.float32) / 32768.0
                        pcm_chunks.append(f32)
                        if server_vad_enabled and vad_inst is not None:
                            vad_buf = np.concatenate([vad_buf, f32]) if vad_buf.size > 0 else f32
                            sil_frames_target = max(5, int(round(vad_silence_ms / 32.0)))
                            while vad_buf.size >= 512:
                                frame = vad_buf[:512]
                                vad_buf = vad_buf[512:]
                                prob = float(vad_inst.speech_prob(frame))
                                if prob >= vad_threshold:
                                    if not vad_in_speech:
                                        vad_in_speech = True
                                        vad_speech_frames = 1
                                        vad_silence_frames = 0
                                        # Instant barge-in cancellation on speech start
                                        if active_resp_task is not None and not active_resp_task.done():
                                            cancel_ev.set()
                                        await _send_json({"type": "input_audio_buffer.speech_started"})
                                    else:
                                        vad_speech_frames += 1
                                        vad_silence_frames = 0
                                elif vad_in_speech:
                                    vad_silence_frames += 1
                                    if vad_silence_frames >= sil_frames_target:
                                        vad_in_speech = False
                                        had_enough = vad_speech_frames >= 4
                                        vad_speech_frames = 0
                                        vad_silence_frames = 0
                                        await _send_json({"type": "input_audio_buffer.speech_stopped"})
                                        if had_enough and pcm_chunks:
                                            full_audio = np.concatenate(pcm_chunks)
                                            pcm_chunks.clear()
                                            await _send_json(
                                                {
                                                    "type": "input_audio_buffer.committed",
                                                    "item_id": f"item_{uuid.uuid4().hex[:8]}",
                                                }
                                            )
                                            await _spawn_response(audio_pcm=full_audio)
            elif etype == "input_audio_buffer.clear":
                pcm_chunks.clear()
                vad_buf = np.zeros(0, dtype=np.float32)
                vad_in_speech = False
                vad_speech_frames = 0
                vad_silence_frames = 0
                await _send_json({"type": "input_audio_buffer.cleared"})
            elif etype == "input_audio_buffer.commit":
                await _send_json({"type": "input_audio_buffer.committed", "item_id": f"item_{uuid.uuid4().hex[:8]}"})
            elif etype == "conversation.item.create":
                item = ev.get("item") or {}
                parts = item.get("content") or []
                texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
                if texts:
                    pending_text = " ".join(texts).strip()
                    if pending_text and wm is not None:
                        wm.learn_from_user_utterance(pending_text, session_state=session_state)
                await _send_json({"type": "conversation.item.created", "item": item})
            elif etype == "response.cancel":
                await _cancel_active_resp()
            elif etype == "response.create":
                audio_pcm = np.concatenate(pcm_chunks) if pcm_chunks else None
                pcm_chunks.clear()
                txt_in = pending_text
                pending_text = None
                await _spawn_response(audio_pcm=audio_pcm, txt_in=txt_in)
    except WebSocketDisconnect:
        pass
    finally:
        cancel_ev.set()
        if active_resp_task is not None and not active_resp_task.done():
            active_resp_task.cancel()
        rt_pump_task.cancel()
        STATE.active_sessions = max(0, STATE.active_sessions - 1)
