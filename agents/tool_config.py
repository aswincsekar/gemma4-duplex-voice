"""Declarative Production Tool Configuration Engine for Gemma 4 Voice Agents (`agents/tool_config.py`).

Lets you configure, enable/disable, secure, cache, and hot-reload voice agent tools via YAML/JSON
without editing Python code:
  1. Built-in tool pack toggles & security denylist (e.g. disable local bash/files on Cloud Run!)
  2. Declarative HTTP/REST webhook tools with `${ENV_VAR}` secret expansion, `{param}` URL/body
     interpolation, timeouts, retries, TTL caching, and dotted-path voice response projection
     (turns bloated 10 KB REST payloads into crisp 40-byte voice-ready JSON!)
  3. Safety confirmation gates (`confirm_before_run: true`) for mutating actions (bookings, orders)
  4. Compact fast-path prompt catalog generator (keeps v10 system prompt ~480 tokens even with 100+ tools,
     while all non-fast-path tools remain <1 ms discoverable via `tool_search`!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse

import httpx
import yaml

from agents.async_escalation import EscalationConfig, parse_escalation_config
from agents.background_worker import AsyncTaskManager
from agents.symbolic_world_model import WorldModelConfig, parse_world_model_config

# Maps friendly pack names in YAML to built-in tool names registered by `build_default_task_manager` + `register_v3_v4_tools`
BUILTIN_PACK_TOOLS: Dict[str, List[str]] = {
    "world_facts": ["world_fact", "web_search"],
    "weather": ["check_weather"],
    "news": ["latest_news"],
    "time_and_math": ["get_time", "calculate", "convert_units"],
    "timers_and_notes": ["set_timer", "save_note", "read_notes"],
    "memory": ["remember_fact", "recall_memory"],
    "research": ["deep_research"],
    "freight": ["find_loads", "estimate_route", "book_load"],
    "workspace": ["system_status", "search_files", "grep_code", "read_file", "run_bash"],
    "voice_control": ["adjust_voice"],
    "orchestrator": ["spawn_agent", "compare_topics", "set_reminder", "agent_status", "cancel_agent", "agent_pipeline"],
    "escalation": ["escalate", "escalate_human", "escalation_status"],
    "world_model": ["world_model_status", "teach_rule", "approve_rule"],
}

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-(.*?))?\}")


def expand_env_vars(value: Any) -> Any:
    """Recursively expand `${VAR}` or `${VAR:-default}` placeholders from environment variables."""
    if isinstance(value, str):
        def _rep(m: re.Match[str]) -> str:
            var, default = m.group(1), m.group(2)
            return os.environ.get(var, default if default is not None else "")
        return _ENV_RE.sub(_rep, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v) for v in value]
    return value


def extract_dotted_path(obj: Any, path: str) -> Any:
    """Resolve dotted/indexed JSON paths like `data.items.0.status` safely."""
    cur = obj
    for part in str(path or "").split("."):
        if not part:
            continue
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
        if cur is None:
            return None
    return cur


def _interpolate_template(tmpl: Any, params: Dict[str, Any]) -> Any:
    """Safely interpolate `{param_name}` placeholders inside strings/dicts/lists."""
    if isinstance(tmpl, str):
        def _sub(m: re.Match[str]) -> str:
            key = m.group(1)
            val = params.get(key)
            return "" if val is None else str(val)
        return re.sub(r"\{([a-zA-Z0-9_]+)\}", _sub, tmpl)
    if isinstance(tmpl, dict):
        return {k: _interpolate_template(v, params) for k, v in tmpl.items()}
    if isinstance(tmpl, list):
        return [_interpolate_template(v, params) for v in tmpl]
    return tmpl


@dataclass
class HttpToolConfig:
    name: str
    description: str
    url: str
    method: str = "GET"
    category: str = "custom_api"
    tags: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    example_params: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    query_params: Dict[str, Any] = field(default_factory=dict)
    body_template: Optional[Dict[str, Any]] = None
    timeout_s: float = 4.0
    retries: int = 1
    cache_ttl_s: float = 0.0
    response_fields: Dict[str, str] = field(default_factory=dict)
    confirm_before_run: bool = False
    confirmation_prompt: str = ""
    fallback_message: str = "That service is temporarily unreachable right now."
    mode: str = "async_bg"  # fast_sync | async_bg | silent_ack
    priority: str = "normal"  # urgent | normal


@dataclass
class ToolConfigBundle:
    profile: str = "default"
    persona_hint: str = ""
    default_tts: bool = True
    enabled_builtin_packs: List[str] = field(
        default_factory=lambda: [
            "world_facts",
            "weather",
            "news",
            "time_and_math",
            "timers_and_notes",
            "memory",
            "research",
            "voice_control",
            "orchestrator",
            "escalation",
            "world_model",
        ]
    )
    disabled_tools: List[str] = field(default_factory=list)
    fast_path_tools: List[str] = field(
        default_factory=lambda: [
            "world_fact",
            "check_weather",
            "latest_news",
            "get_time",
            "web_search",
            "set_reminder",
            "adjust_voice",
            "escalate",
            "escalate_human",
        ]
    )
    http_tools: List[HttpToolConfig] = field(default_factory=list)
    python_tools: List[Dict[str, Any]] = field(default_factory=list)
    execution_policy: Dict[str, Dict[str, str]] = field(default_factory=dict)
    escalation: EscalationConfig = field(default_factory=EscalationConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    source_path: Optional[str] = None


def load_tool_config(path: str | Path) -> ToolConfigBundle:
    """Load and validate a YAML or JSON declarative tool configuration bundle."""
    p = Path(path)
    raw_txt = p.read_text(encoding="utf-8")
    data = json.loads(raw_txt) if p.suffix.lower() == ".json" else (yaml.safe_load(raw_txt) or {})
    if not isinstance(data, dict):
        raise ValueError(f"Tool config must be a mapping, got {type(data).__name__}")

    http_tools: List[HttpToolConfig] = []
    for item in data.get("http_tools") or []:
        if not isinstance(item, dict) or not item.get("name") or not item.get("url"):
            continue
        http_tools.append(
            HttpToolConfig(
                name=str(item["name"]).strip(),
                description=str(item.get("description", "")).strip() or f"Call {item['name']} API",
                url=str(item["url"]).strip(),
                method=str(item.get("method", "GET")).upper(),
                category=str(item.get("category", "custom_api")),
                tags=[str(t) for t in (item.get("tags") or [])],
                parameters=dict(item.get("parameters") or {"type": "object", "properties": {}}),
                example_params=dict(item.get("example_params") or {}),
                headers={str(k): str(v) for k, v in (item.get("headers") or {}).items()},
                query_params=dict(item.get("query_params") or {}),
                body_template=item.get("body_template"),
                timeout_s=float(item.get("timeout_s", 4.0)),
                retries=int(item.get("retries", 1)),
                cache_ttl_s=float(item.get("cache_ttl_s", 0.0)),
                response_fields={str(k): str(v) for k, v in (item.get("response_fields") or {}).items()},
                confirm_before_run=bool(item.get("confirm_before_run", False)),
                confirmation_prompt=str(item.get("confirmation_prompt", "")),
                fallback_message=str(item.get("fallback_message", "That service is temporarily unreachable right now.")),
                mode=str(item.get("mode", "async_bg")),
                priority=str(item.get("priority", "normal")),
            )
        )

    esc_raw = expand_env_vars(data.get("escalation")) if isinstance(data.get("escalation"), dict) else None
    esc_cfg = parse_escalation_config(esc_raw)
    wm_raw = expand_env_vars(data.get("world_model")) if isinstance(data.get("world_model"), dict) else None
    wm_cfg = parse_world_model_config(wm_raw)

    return ToolConfigBundle(
        profile=str(data.get("profile", p.stem)),
        persona_hint=str(data.get("persona_hint", "")).strip(),
        default_tts=bool(data.get("default_tts", True)),
        enabled_builtin_packs=[str(x) for x in data.get("enabled_builtin_packs", ToolConfigBundle().enabled_builtin_packs)],
        disabled_tools=[str(x) for x in (data.get("disabled_tools") or [])],
        fast_path_tools=[str(x) for x in data.get("fast_path_tools", ToolConfigBundle().fast_path_tools)],
        http_tools=http_tools,
        python_tools=[dict(x) for x in (data.get("python_tools") or []) if isinstance(x, dict)],
        execution_policy={str(k): dict(v) for k, v in (data.get("execution_policy") or {}).items() if isinstance(v, dict)},
        escalation=esc_cfg,
        world_model=wm_cfg,
        source_path=str(p.resolve()),
    )


def make_http_tool_handler(
    cfg: HttpToolConfig,
    *,
    client: Optional[httpx.Client] = None,
) -> Callable[[Dict[str, Any], threading.Event, Optional[Callable[[str], None]]], Dict[str, Any]]:
    """Build a resilient, cancellable, TTL-cached REST tool handler with voice field projection."""
    cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    cache_lock = threading.Lock()
    shared_client = client

    def _handler(
        args: Dict[str, Any],
        cancel_event: threading.Event,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        if cancel_event.is_set():
            return {"cancelled": True}

        params = dict(args or {})
        if cfg.confirm_before_run and not bool(params.get("confirmed", False)):
            prompt_msg = _interpolate_template(cfg.confirmation_prompt, params) if cfg.confirmation_prompt else f"Confirm running {cfg.name} with {params}?"
            return {
                "needs_confirmation": True,
                "tool": cfg.name,
                "params": params,
                "ask_user": prompt_msg,
            }

        # TTL cache lookup for GET / idempotent lookups
        cache_key = ""
        if cfg.cache_ttl_s > 0.0:
            raw_k = json.dumps({"n": cfg.name, "p": params}, sort_keys=True, ensure_ascii=False)
            cache_key = hashlib.md5(raw_k.encode("utf-8")).hexdigest()
            now = time.monotonic()
            with cache_lock:
                hit = cache.get(cache_key)
                if hit and (now - hit[0]) < cfg.cache_ttl_s:
                    out = dict(hit[1])
                    out["cached"] = True
                    return out

        # Expand secrets from env vars at call time (never hardcode keys in YAML)
        url_base = str(expand_env_vars(cfg.url))
        # URL-encode interpolated path params safely
        safe_url_params = {k: urllib.parse.quote(str(v), safe="") for k, v in params.items() if v is not None}
        url = _interpolate_template(url_base, safe_url_params)
        headers = expand_env_vars(cfg.headers)
        q_params = _interpolate_template(expand_env_vars(cfg.query_params), params) if cfg.query_params else None
        body = _interpolate_template(expand_env_vars(cfg.body_template), params) if cfg.body_template is not None else None
        if cfg.method in ("POST", "PUT", "PATCH") and body is None:
            body = {k: v for k, v in params.items() if k != "confirmed"}

        last_err = ""
        attempts = max(1, int(cfg.retries) + 1)
        for attempt in range(attempts):
            if cancel_event.is_set():
                return {"cancelled": True}
            if progress_cb:
                progress_cb(f"calling {cfg.name} (attempt {attempt + 1}/{attempts})")
            try:
                if shared_client is not None:
                    resp = shared_client.request(
                        cfg.method,
                        url,
                        headers=headers,
                        params=q_params,
                        json=body,
                        timeout=cfg.timeout_s,
                    )
                else:
                    with httpx.Client(timeout=cfg.timeout_s, follow_redirects=True) as cli:
                        resp = cli.request(cfg.method, url, headers=headers, params=q_params, json=body)
                resp.raise_for_status()
                try:
                    data = resp.json()
                except Exception:
                    data = {"text": resp.text[:400]}

                # Project verbose API JSON down to compact voice-friendly fields!
                if cfg.response_fields and isinstance(data, (dict, list)):
                    projected = {
                        out_k: extract_dotted_path(data, json_path)
                        for out_k, json_path in cfg.response_fields.items()
                    }
                    result = {k: v for k, v in projected.items() if v is not None}
                    if not result:
                        result = {"raw": str(data)[:320]}
                elif isinstance(data, dict):
                    result = data
                else:
                    result = {"result": data}

                if cfg.cache_ttl_s > 0.0 and cache_key:
                    with cache_lock:
                        if len(cache) > 256:
                            cache.clear()
                        cache[cache_key] = (time.monotonic(), dict(result))
                return result
            except Exception as exc:
                last_err = str(exc)
                if attempt + 1 < attempts and not cancel_event.is_set():
                    time.sleep(0.15 * (attempt + 1))

        return {"error": cfg.fallback_message, "detail": last_err[:160], "live": False}

    return _handler


def apply_tool_config_to_manager(
    mgr: AsyncTaskManager,
    bundle: ToolConfigBundle,
    *,
    http_client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Apply a `ToolConfigBundle` onto an `AsyncTaskManager` (prune packs/denylist + register HTTP/Python tools)."""
    allowed_builtin = set()
    for pack in bundle.enabled_builtin_packs:
        allowed_builtin.update(BUILTIN_PACK_TOOLS.get(pack, []))
    denied = set(bundle.disabled_tools)

    # Prune built-in tools not in enabled packs or explicitly denied
    removed: List[str] = []
    for tname in list(mgr._specs.keys()):
        if (allowed_builtin and tname not in allowed_builtin) or (tname in denied):
            del mgr._specs[tname]
            removed.append(tname)

    # Register declarative HTTP/REST tools
    added_http: List[str] = []
    for hcfg in bundle.http_tools:
        if hcfg.name in denied:
            continue
        params = dict(hcfg.parameters)
        if hcfg.confirm_before_run:
            props = dict(params.get("properties") or {})
            props["confirmed"] = {"type": "boolean", "description": "Set true ONLY after user explicitly confirms."}
            params["properties"] = props
        mgr.register_tool(
            name=hcfg.name,
            fn=make_http_tool_handler(hcfg, client=http_client),
            category=hcfg.category,
            tags=hcfg.tags or [hcfg.name, hcfg.category],
            description=hcfg.description,
            parameters=params,
            example_params=hcfg.example_params,
        )
        added_http.append(hcfg.name)

    # Register optional Python plugin tools (`module.path:func_name`)
    added_py: List[str] = []
    for pcfg in bundle.python_tools:
        tname = str(pcfg.get("name", "")).strip()
        target = str(pcfg.get("handler", "")).strip()
        if not tname or ":" not in target or tname in denied:
            continue
        mod_name, fn_name = target.rsplit(":", 1)
        fn = getattr(importlib.import_module(mod_name), fn_name)
        mgr.register_tool(
            name=tname,
            fn=fn,
            category=str(pcfg.get("category", "plugin")),
            tags=[str(t) for t in (pcfg.get("tags") or [tname])],
            description=str(pcfg.get("description", f"Plugin tool {tname}")),
            parameters=dict(pcfg.get("parameters") or {"type": "object", "properties": {}}),
            example_params=dict(pcfg.get("example_params") or {}),
        )
        added_py.append(tname)

    return {
        "profile": bundle.profile,
        "active_tools": sorted(mgr._specs.keys()),
        "removed_tools": sorted(removed),
        "added_http_tools": added_http,
        "added_python_tools": added_py,
    }


def render_fast_path_prompt_section(mgr: AsyncTaskManager, bundle: ToolConfigBundle) -> str:
    """Render an ultra-compact fast-path tool catalog matching v10 LoRA format (<140 tokens)."""
    lines: List[str] = []
    for tname in bundle.fast_path_tools:
        spec = mgr._specs.get(tname)
        if spec is None:
            continue
        ex = json.dumps(spec.example_params, ensure_ascii=False) if spec.example_params else "{}"
        short_desc = spec.description.split(".", 1)[0][:72]
        lines.append(f"- {tname}({ex}) — {short_desc}")
    overflow_count = max(0, len(mgr._specs) - len(lines))
    if overflow_count > 0:
        lines.append(
            f"- {overflow_count} extra tools (e.g. currency_rate, voice, compare): search by tool capability ONLY via tool_search (never search people/facts in tool_search — use web_search or escalate!)."
        )
    return "\n".join(lines)
