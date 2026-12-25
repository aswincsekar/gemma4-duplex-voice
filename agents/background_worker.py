"""Generic Meta-Tool Registry & Async Background Worker for Full-Duplex Voice Agents.

Instead of hardcoding domain-specific tools into the voice model's prompt/LoRA weights,
exposes a tiny, universal 3-tool (+ cancel) meta-protocol that generalizes to any tool set:

  Instant metadata tools (< 1 ms, synchronous):
    - <TOOL name="get_tools" args='{"query": "load"}' />
    - <TOOL name="get_tool_detail" args='{"name": "find_loads"}' />
    - <TOOL name="cancel" args='{"task_id": "all"}' />

  Async background execution (non-blocking, interruptible):
    - <TOOL name="execute" args='{"name": "find_loads", "params": {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"}, "replace_active": false}' />

Full-duplex model-driven control tags (parsed & stripped from TTS):
    - <WAIT />      : silence, noise, echo, or incomplete user utterance -> keep listening
    - <CONTINUE />  : user backchannel ("uh-huh", "yeah") while speaking -> do not stop TTS
    - <STOP />      : genuine user barge-in -> fade out TTS immediately & pivot
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.multiturn_state import UserMemoryStore
from agents.real_tools import (
    tool_calculate,
    tool_check_weather_live,
    tool_convert_units,
    tool_estimate_route,
    tool_get_time,
    tool_grep_files,
    tool_latest_news,
    tool_read_file,
    tool_read_notes,
    tool_run_bash,
    tool_save_note,
    tool_search_files,
    tool_set_timer,
    tool_system_status,
    tool_web_search,
    tool_wiki_summary,
    tool_world_fact,
)


# Sample freight load-board catalog for realistic local testing (swap with live DAT/Truckstop/REST API)
SAMPLE_LOAD_BOARD: List[Dict[str, Any]] = [
    {
        "load_id": "LD-4821",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "flatbed",
        "rate_usd": 2450,
        "miles": 781,
        "weight_lbs": 42000,
        "pickup": "tomorrow at 8 AM",
        "broker": "LoneStar Freight",
    },
    {
        "load_id": "LD-4829",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "reefer",
        "rate_usd": 2890,
        "miles": 781,
        "weight_lbs": 38500,
        "pickup": "tomorrow at 6 AM",
        "broker": "ColdChain Express",
    },
    {
        "load_id": "LD-4834",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "dry van",
        "rate_usd": 2150,
        "miles": 781,
        "weight_lbs": 40000,
        "pickup": "today at 5 PM",
        "broker": "Sunbelt Logistics",
    },
    {
        "load_id": "LD-5102",
        "origin": "Chicago, IL",
        "destination": "Dallas, TX",
        "equipment": "dry van",
        "rate_usd": 2600,
        "miles": 925,
        "weight_lbs": 43000,
        "pickup": "tomorrow at 9 AM",
        "broker": "Midwest Direct",
    },
    {
        "load_id": "LD-5118",
        "origin": "Chicago, IL",
        "destination": "Miami, FL",
        "equipment": "reefer",
        "rate_usd": 3950,
        "miles": 1380,
        "weight_lbs": 39000,
        "pickup": "tomorrow at 7 AM",
        "broker": "FreshLine Freight",
    },
    {
        "load_id": "LD-5204",
        "origin": "Los Angeles, CA",
        "destination": "Phoenix, AZ",
        "equipment": "flatbed",
        "rate_usd": 1450,
        "miles": 373,
        "weight_lbs": 44000,
        "pickup": "today at 4 PM",
        "broker": "Desert Haul Co",
    },
    {
        "load_id": "LD-5310",
        "origin": "Denver, CO",
        "destination": "Atlanta, GA",
        "equipment": "flatbed",
        "rate_usd": 3350,
        "miles": 1402,
        "weight_lbs": 41000,
        "pickup": "tomorrow at 7 AM",
        "broker": "Rocky Mountain Haul",
    },
    {
        "load_id": "LD-5314",
        "origin": "Denver, CO",
        "destination": "Atlanta, GA",
        "equipment": "reefer",
        "rate_usd": 3820,
        "miles": 1402,
        "weight_lbs": 39500,
        "pickup": "tomorrow at 6 AM",
        "broker": "FrontRange Cold",
    },
]


def _interruptible_sleep(seconds: float, cancel_event: threading.Event) -> bool:
    """Sleep up to `seconds`, returning True immediately if cancelled."""
    return cancel_event.wait(timeout=seconds)


def _format_load(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return human-readable formatted strings so small LLMs never misread raw integers."""
    return {
        "load_id": row["load_id"],
        "origin": row["origin"],
        "destination": row["destination"],
        "equipment": row["equipment"],
        "rate": f"${row['rate_usd']:,}",
        "miles": f"{row['miles']:,} miles",
        "weight": f"{row['weight_lbs']:,} lbs",
        "pickup": row["pickup"],
        "broker": row["broker"],
    }


def tool_find_loads(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async freight load-board search (~4.5s, 2-stage progress, interruptible)."""
    if progress_cb:
        progress_cb("scanning load boards")
    if _interruptible_sleep(2.2, cancel_event):
        return {"cancelled": True}
    if progress_cb:
        progress_cb("checking broker availability")
    if _interruptible_sleep(2.3, cancel_event):
        return {"cancelled": True}

    origin = str(args.get("origin", "")).strip().lower()
    dest = str(args.get("destination", "")).strip().lower()
    equip = str(args.get("equipment", "")).strip().lower()

    matches = []
    for row in SAMPLE_LOAD_BOARD:
        if origin and origin not in row["origin"].lower():
            continue
        if dest and dest not in row["destination"].lower():
            continue
        if equip and equip not in row["equipment"].lower():
            continue
        matches.append(row)

    exact = bool(matches)
    if not matches and equip:
        matches = [r for r in SAMPLE_LOAD_BOARD if equip in r["equipment"].lower()][:2]
    if not matches:
        matches = SAMPLE_LOAD_BOARD[:2]

    matches = sorted(matches, key=lambda r: r["rate_usd"], reverse=True)[:3]
    out: Dict[str, Any] = {
        "query": {"origin": origin or "any", "destination": dest or "any", "equipment": equip or "any (all trailer types)"},
        "exact_match": exact,
        "count": len(matches),
        "loads": [_format_load(r) for r in matches],
    }
    if not equip:
        out["note"] = "Showing all trailer types because the user did not specify an equipment type."
    elif not exact:
        out["note"] = "No exact lane match found; returning closest available loads."
    return out


def tool_book_load(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async broker hold/booking confirmation (~2.5s latency)."""
    if progress_cb:
        progress_cb("contacting broker desk")
    if _interruptible_sleep(2.5, cancel_event):
        return {"cancelled": True}
    load_id = str(args.get("load_id", "LD-4821"))
    return {
        "load_id": load_id,
        "status": "hold_confirmed",
        "hold_expires_minutes": 15,
        "confirmation_code": f"CONF-{load_id[-4:]}",
    }


def tool_check_weather(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async route/city weather check (~4.0s latency, ideal for parallel testing)."""
    location = str(args.get("route", args.get("location", args.get("city", "requested route")))).strip()
    if progress_cb:
        progress_cb(f"fetching forecast for {location}")
    if _interruptible_sleep(4.0, cancel_event):
        return {"cancelled": True}
    loc_l = location.lower()
    if "denver" in loc_l or "i-70" in loc_l:
        summary = "Clear and crisp around Denver at 48 degrees, light crosswinds through Kansas, and dry roads into Atlanta."
    elif "dallas" in loc_l or "i-20" in loc_l or "atlanta" in loc_l:
        summary = "Clear skies from Dallas through Louisiana around 66 degrees, with scattered light rain near Birmingham tomorrow morning."
    elif "chicago" in loc_l or "miami" in loc_l:
        summary = "Chilly and overcast leaving Chicago at 39 degrees, warming up to 74 and sunny approaching Miami."
    else:
        summary = f"Mostly clear skies and normal highway driving conditions reported for {location}."
    return {"location": location, "forecast": summary}


def tool_deep_research(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Live parallel multi-source background researcher (Wikipedia infobox + Wikidata + live news + web search)."""
    from concurrent.futures import ThreadPoolExecutor

    topic = str(args.get("topic", args.get("query", ""))).strip()
    if not topic:
        return {"error": "No research topic provided."}

    if progress_cb:
        progress_cb(f"researching {topic} across encyclopedia, news, and web")
    if cancel_event.is_set():
        return {"cancelled": True}

    findings: List[str] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_fact = pool.submit(tool_world_fact, {"query": topic}, cancel_event)
        f_news = pool.submit(tool_latest_news, {"topic": topic}, cancel_event)
        f_web = pool.submit(tool_web_search, {"query": topic}, cancel_event)

        fact_res = None
        news_res = None
        web_res = None
        try:
            fact_res = f_fact.result(timeout=4.0)
        except Exception:
            pass
        try:
            news_res = f_news.result(timeout=4.0)
        except Exception:
            pass
        try:
            web_res = f_web.result(timeout=5.0)
        except Exception:
            pass

    if cancel_event.is_set():
        return {"cancelled": True}

    if isinstance(fact_res, dict) and fact_res.get("fact"):
        findings.append(f"Background ({fact_res.get('source', 'wiki')}): {str(fact_res['fact'])[:420]}")
    if isinstance(news_res, dict) and news_res.get("headlines"):
        findings.append("Recent news: " + " | ".join(str(h) for h in news_res["headlines"][:3]))
    if isinstance(web_res, dict):
        if web_res.get("summary") and not web_res.get("error"):
            findings.append(f"Web: {str(web_res['summary'])[:280]}")
        for item in (web_res.get("results") or [])[:3]:
            s = str(item).strip()
            if s:
                findings.append(s[:220])

    if not findings:
        return {
            "topic": topic,
            "live": True,
            "summary": f"I searched live web, news, and encyclopedia sources for '{topic}' but found no directly matching reports.",
        }
    return {
        "topic": topic,
        "live": True,
        "sources_count": len(findings),
        "findings": findings[:5],
        "summary": " | ".join(findings[:4])[:800],
    }


def tool_remember_fact(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Save a persistent user preference or personal fact to `artifacts/user_memory.json`."""
    if cancel_event.is_set():
        return {"cancelled": True}
    store = UserMemoryStore()
    key = str(args.get("key", "")).strip()
    value = str(args.get("value", "")).strip()
    fact = str(args.get("fact", args.get("text", ""))).strip()
    saved = False
    if key and value:
        saved = store.set_profile(key, value) or True
    if fact:
        saved = store.add_fact(fact) or True
    if not saved:
        return {"error": "Provide either `fact` or both `key` and `value`."}
    store.save()
    return {"saved": True, "profile": store.profile, "facts": store.facts[-5:]}


def tool_recall_memory(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Read saved persistent user profile & personal facts from `artifacts/user_memory.json`."""
    if cancel_event.is_set():
        return {"cancelled": True}
    store = UserMemoryStore()
    return {"profile": store.profile, "facts": store.facts}


def tool_background_lookup(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Generic slow background agent hook (replace with live web/DB/frontier-LLM agent)."""
    topic = str(args.get("query", args.get("topic", "general request")))
    if progress_cb:
        progress_cb(f"looking up {topic}")
    if _interruptible_sleep(3.5, cancel_event):
        return {"cancelled": True}
    return {
        "query": topic,
        "summary": f"Finished checking {topic}. Everything looks clear and ready whenever you want to proceed.",
    }


ToolFn = Callable[..., Dict[str, Any]]
ResultCallback = Callable[[str, str, Dict[str, Any]], None]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    example_params: Dict[str, Any]
    fn: ToolFn
    category: str = "general"
    tags: List[str] = field(default_factory=list)
    signature: str = ""


@dataclass
class ActiveTask:
    task_id: str
    tool_name: str
    params: Dict[str, Any]
    cancel_event: threading.Event
    started_at: float
    progress: str = "starting"


def _compact_params(params: Dict[str, Any]) -> str:
    if not params:
        return ""
    parts = [f"{k}={v}" for k, v in list(params.items())[:4]]
    return ", ".join(parts)


_TOOL_SYNONYMS: Dict[str, List[str]] = {
    "weather": ["forecast", "temperature", "rain", "climate", "wind", "temp"],
    "forecast": ["weather", "temperature", "rain"],
    "truck": ["load", "freight", "flatbed", "reefer", "van", "shipment", "hauling"],
    "loads": ["load", "freight", "shipment", "truck", "lane"],
    "load": ["loads", "freight", "shipment", "truck", "lane"],
    "clock": ["time", "timezone", "date", "hour"],
    "time": ["clock", "timezone", "date"],
    "math": ["calculate", "compute", "multiply", "divide", "percent", "margin"],
    "convert": ["unit", "miles", "kilometers", "celsius", "fahrenheit", "pounds", "kg"],
    "alarm": ["timer", "countdown", "remind"],
    "timer": ["alarm", "countdown", "minutes", "seconds"],
    "reminder": ["note", "todo", "save", "remember"],
    "note": ["notes", "todo", "reminder", "save", "read"],
    "google": ["web", "search", "internet", "lookup", "wiki"],
    "search": ["web", "find", "lookup", "files"],
    "leader": ["web", "search", "news", "minister", "president"],
    "minister": ["web", "search", "news", "facts"],
    "president": ["web", "search", "news", "facts"],
    "ceo": ["web", "search", "news", "facts"],
    "news": ["web", "search", "latest", "current"],
    "flight": ["web", "internet"],
    "flights": ["web", "internet"],
    "distance": ["route", "miles", "drive", "hours", "hos"],
    "battery": ["system", "mac", "cpu", "disk", "status"],
    "cpu": ["system", "mac", "status", "disk", "battery"],
    "file": ["files", "workspace", "code", "search", "read", "grep"],
    "bash": ["shell", "command", "terminal", "cli", "script", "git", "python", "code"],
    "shell": ["bash", "command", "terminal", "cli", "script", "code"],
    "grep": ["ripgrep", "rg", "pattern", "search", "code", "regex", "text"],
    "code": ["grep", "bash", "read", "files", "workspace", "git", "python"],
    "git": ["bash", "shell", "code", "commit", "status", "diff"],
    "python": ["bash", "shell", "code", "script", "run"],
}

_QUERY_STOPWORDS = {
    "a", "an", "the", "in", "for", "of", "to", "me", "my", "is", "are", "can", "you", "do",
    "please", "on", "at", "with", "from", "book", "booking", "reserve", "reservation", "order",
    "ordering", "get", "tell", "show", "make", "run", "open", "give", "help", "check", "want",
    "need", "about", "what", "how",
}

_CONSUMER_BOOKING_WORDS = {
    "book", "booking", "reserve", "reservation", "order", "ordering", "buy", "purchase",
    "ticket", "tickets", "hotel", "cab", "taxi", "uber", "ola",
}
_FREIGHT_CONTEXT_WORDS = {
    "load", "loads", "freight", "truck", "trailer", "flatbed", "reefer", "van",
    "broker", "shipment", "carrier", "dispatch", "ld",
}

_TOOL_ALIASES: Dict[str, str] = {
    "get_notes": "read_notes",
    "list_notes": "read_notes",
    "show_notes": "read_notes",
    "fetch_notes": "read_notes",
    "view_notes": "read_notes",
    "notes": "read_notes",
    "add_note": "save_note",
    "create_note": "save_note",
    "write_note": "save_note",
    "take_note": "save_note",
    "new_note": "save_note",
    "get_weather": "check_weather",
    "weather": "check_weather",
    "forecast": "check_weather",
    "weather_forecast": "check_weather",
    "search_web": "web_search",
    "google_search": "web_search",
    "internet_search": "web_search",
    "flight_search": "web_search",
    "search_flights": "web_search",
    "find_flights": "web_search",
    "web_lookup": "web_search",
    "news_search": "web_search",
    "web": "web_search",
    "wikipedia": "wiki_summary",
    "wiki": "wiki_summary",
    "search_wiki": "wiki_summary",
    "wikipedia_summary": "wiki_summary",
    "current_time": "get_time",
    "get_current_time": "get_time",
    "get_world_time": "get_time",
    "world_time": "get_time",
    "check_time": "get_time",
    "time": "get_time",
    "create_timer": "set_timer",
    "start_timer": "set_timer",
    "add_timer": "set_timer",
    "timer": "set_timer",
    "calc": "calculate",
    "calculator": "calculate",
    "math": "calculate",
    "compute": "calculate",
    "convert": "convert_units",
    "unit_convert": "convert_units",
    "unit_conversion": "convert_units",
    "mac_status": "system_status",
    "get_system_status": "system_status",
    "check_battery": "system_status",
    "battery_status": "system_status",
    "find_files": "search_files",
    "list_files": "search_files",
    "bash": "run_bash",
    "shell": "run_bash",
    "sh": "run_bash",
    "run_command": "run_bash",
    "run_shell": "run_bash",
    "exec_bash": "run_bash",
    "terminal": "run_bash",
    "git_status": "run_bash",
    "git.status": "run_bash",
    "git_log": "run_bash",
    "git.log": "run_bash",
    "git_diff": "run_bash",
    "git.diff": "run_bash",
    "git_branch": "run_bash",
    "git.branch": "run_bash",
    "grep": "grep_files",
    "grep_tool": "grep_files",
    "grep_code": "grep_files",
    "rg": "grep_files",
    "ripgrep": "grep_files",
    "search_code": "grep_files",
    "code_search": "grep_files",
    "read": "read_file",
    "view_file": "read_file",
    "open_file": "read_file",
    "cat_file": "read_file",
}

_UNSUPPORTED_TOOL_PREFIXES = (
    "book_", "order_", "reserve_", "buy_", "purchase_",
    "send_", "email_", "call_", "text_", "play_", "delete_", "remove_",
)
_GENERIC_TOOL_TOKENS = {"get", "check", "find", "list", "show", "fetch", "run", "do", "my", "the", "a", "for"}


def _compact_args_schema(parameters: Dict[str, Any]) -> Dict[str, str]:
    props = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    req = set(parameters.get("required", []) or []) if isinstance(parameters, dict) else set()
    return {
        k: f"{meta.get('type', 'any')}{'*' if k in req else ''}: {str(meta.get('description', ''))[:60]}"
        for k, meta in props.items()
        if isinstance(meta, dict)
    }


def _build_signature(name: str, parameters: Dict[str, Any]) -> str:
    props = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    req = set(parameters.get("required", []) or []) if isinstance(parameters, dict) else set()
    parts: List[str] = []
    for k, meta in props.items():
        mark = "*" if k in req else "?"
        enum = meta.get("enum") if isinstance(meta, dict) else None
        if enum:
            parts.append(f"{k}{mark}[{'|'.join(str(x) for x in enum)}]")
        else:
            parts.append(f"{k}{mark}")
    return f"{name}({', '.join(parts)})"


class AsyncTaskManager:
    """Generic meta-tool registry (`get_tools`, `get_tool_detail`, `execute`, `cancel`) + parallel async runner."""

    def __init__(self, on_result: Optional[ResultCallback] = None) -> None:
        self._specs: Dict[str, ToolSpec] = {}
        self._on_result = on_result
        self._lock = threading.Lock()
        self._active_tasks: Dict[str, ActiveTask] = {}
        self._counter = 0
        self._last_search_tools: List[str] = []

    def register_tool(
        self,
        name: str,
        fn: ToolFn,
        description: str = "",
        parameters: Optional[Dict[str, Any]] = None,
        example_params: Optional[Dict[str, Any]] = None,
        category: str = "general",
        tags: Optional[List[str]] = None,
    ) -> None:
        params = parameters or {"type": "object", "properties": {}}
        self._specs[name] = ToolSpec(
            name=name,
            description=description or f"Execute {name}.",
            parameters=params,
            example_params=example_params or {},
            fn=fn,
            category=category,
            tags=list(tags or []),
            signature=_build_signature(name, params),
        )

    def set_result_callback(self, callback: ResultCallback) -> None:
        self._on_result = callback

    def list_tools(self) -> List[str]:
        return sorted(self._specs.keys())

    def resolve_tool_name(self, name: str) -> str:
        clean = str(name or "").strip()
        if clean in self._specs:
            return clean
        low = clean.lower()
        aliased = _TOOL_ALIASES.get(low)
        if aliased and aliased in self._specs:
            return aliased
        # Never fuzzy-resolve unsupported consumer booking/ordering/messaging verbs
        if low.startswith(_UNSUPPORTED_TOOL_PREFIXES):
            return clean
        raw_toks = [t for t in re.findall(r"[a-z0-9]+", low) if t not in _GENERIC_TOOL_TOKENS]
        if not raw_toks:
            return clean
        raw_set = set(raw_toks)
        # Prioritize tools returned by the most recent get_tools() call, then all registered tools
        candidate_names = [n for n in self._last_search_tools if n in self._specs]
        for n in self._specs:
            if n not in candidate_names:
                candidate_names.append(n)
        best_name = ""
        best_score = 0.0
        for cand in candidate_names:
            cand_toks = {t for t in re.findall(r"[a-z0-9]+", cand.lower()) if t not in _GENERIC_TOOL_TOKENS}
            overlap = raw_set & cand_toks
            if not overlap:
                continue
            bonus = 0.5 if cand in self._last_search_tools else 0.0
            sc = float(len(overlap)) + bonus
            if sc > best_score:
                best_score = sc
                best_name = cand
        return best_name if best_name else clean

    # --- Generic Meta-Tool 1: get_tools (instant BM25 retrieval, scales to 100+ tools!) ---
    def get_tools(self, query: str = "", top_k: int = 3) -> Dict[str, Any]:
        """Return top-K matching tools with compact inline signatures (`*`=required, `?`=optional)."""
        q = query.strip().lower()
        # Overview query (e.g. user asked "What can you do?") — keep compact so prompt stays lean!
        if not q or q in {"all", "list", "help", "capabilities", "short keywords", "tools", "everything"}:
            cats: Dict[str, List[str]] = {}
            for s in self._specs.values():
                cats.setdefault(s.category, []).append(s.name)
            return {
                "total_tools": len(self._specs),
                "categories": cats,
            }

        all_raw_terms = [t for t in re.split(r"\W+", q) if t]
        term_set = set(all_raw_terms)
        if (term_set & _CONSUMER_BOOKING_WORDS) and not (term_set & _FREIGHT_CONTEXT_WORDS):
            self._last_search_tools = []
            return {
                "total_tools": len(self._specs),
                "tools": [],
                "note": "No booking, reservation, or ordering tool is available. Do NOT call execute — reply concisely that you cannot perform that booking.",
            }
        raw_terms = [t for t in all_raw_terms if t not in _QUERY_STOPWORDS] or all_raw_terms
        expanded: List[Tuple[str, float]] = [(t, 1.0) for t in raw_terms]
        for t in raw_terms:
            for syn in _TOOL_SYNONYMS.get(t, []):
                expanded.append((syn, 0.55))

        # BM25-style IDF + field-weighted scoring across name, tags, category, description
        docs: List[Tuple[ToolSpec, List[str], str]] = []
        df: Dict[str, int] = {}
        for spec in self._specs.values():
            doc_str = f"{spec.name.replace('_', ' ')} {spec.name.replace('_', ' ')} {' '.join(spec.tags)} {spec.description}".lower()
            toks = re.findall(r"[a-z0-9]+", doc_str)
            docs.append((spec, toks, doc_str))
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1

        N = max(len(docs), 1)
        avg_dl = sum(len(t) for _, t, _ in docs) / float(N)
        k1, b = 1.2, 0.75

        scored: List[Tuple[float, ToolSpec]] = []
        for spec, toks, doc_str in docs:
            dl = max(len(toks), 1)
            tf_map: Dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            name_toks = set(re.findall(r"[a-z0-9]+", spec.name.lower()))
            score = 0.0
            for term, w in expanded:
                tf = tf_map.get(term, 0)
                if tf == 0 and len(term) >= 4 and any(tok.startswith(term) for tok in toks):
                    tf = 1  # prefix stem match (avoids 'search' matching 'research')
                if tf > 0:
                    idf = math.log(1.0 + (N - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
                    score += w * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0)))
                if term in name_toks or (len(term) >= 4 and any(nt.startswith(term) for nt in name_toks)):
                    score += 1.5 * w
            if score > 0.0:
                scored.append((score, spec))

        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            self._last_search_tools = []
            return {
                "total_tools": len(self._specs),
                "tools": [],
                "note": "No matching tool available for this request. Reply directly to the user without calling execute.",
            }
        top_score = scored[0][0]
        filtered = [s for sc, s in scored if sc >= top_score * 0.35]
        chosen = filtered[:top_k]
        self._last_search_tools = [s.name for s in chosen]
        return {
            "total_tools": len(self._specs),
            "tools": [
                {
                    "name": s.name,
                    "sig": s.signature,
                    "description": s.description,
                    "args": _compact_args_schema(s.parameters),
                }
                for s in chosen
            ],
        }

    # --- Generic Meta-Tool 2: get_tool_detail (instant, synchronous) ---
    def get_tool_detail(self, name: str) -> Dict[str, Any]:
        """Return full parameter schema and usage example for a specific tool."""
        spec = self._specs.get(name)
        if spec is None:
            return {
                "error": f"Unknown tool '{name}'",
                "available_tools": self.list_tools(),
            }
        return {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
            "example_params": spec.example_params,
        }

    @property
    def has_active_tasks(self) -> bool:
        with self._lock:
            return len(self._active_tasks) > 0

    def list_active(self) -> List[ActiveTask]:
        with self._lock:
            return list(self._active_tasks.values())

    def active_tasks_summary(self) -> str:
        now = time.monotonic()
        with self._lock:
            if not self._active_tasks:
                return ""
            parts = []
            for t in self._active_tasks.values():
                elapsed = int(round(now - t.started_at))
                p_str = _compact_params(t.params)
                desc = f"{t.task_id}:{t.tool_name}({p_str} | {elapsed}s | {t.progress})"
                parts.append(desc)
            return "; ".join(parts)

    def cancel_task(self, task_id: str = "all", reason: str = "user_cancelled") -> int:
        if task_id == "all" or not task_id:
            return self.cancel_all(reason=reason)
        cancelled: List[ActiveTask] = []
        with self._lock:
            exact = self._active_tasks.pop(task_id, None)
            if exact is not None:
                cancelled.append(exact)
            else:
                # Also allow cancelling selectively by tool name (e.g. task_id="check_weather")
                target_l = task_id.strip().lower()
                match_ids = [
                    tid for tid, t in self._active_tasks.items()
                    if target_l in t.tool_name.lower()
                ]
                for tid in match_ids:
                    cancelled.append(self._active_tasks.pop(tid))
        for t in cancelled:
            t.cancel_event.set()
            print(f"  [BG-Agent] Cancelled {t.task_id} ({t.tool_name}) ({reason})", flush=True)
        return len(cancelled)

    def cancel_tool(self, tool_name: str, reason: str = "replaced") -> int:
        cancelled: List[ActiveTask] = []
        with self._lock:
            match_ids = [
                tid for tid, t in self._active_tasks.items()
                if t.tool_name == tool_name
            ]
            for tid in match_ids:
                cancelled.append(self._active_tasks.pop(tid))
        for t in cancelled:
            t.cancel_event.set()
            print(f"  [BG-Agent] Cancelled {t.task_id} ({t.tool_name}) ({reason})", flush=True)
        return len(cancelled)

    def cancel_all(self, reason: str = "user_cancelled") -> int:
        with self._lock:
            tasks = list(self._active_tasks.values())
            for t in tasks:
                t.cancel_event.set()
            self._active_tasks.clear()
        if tasks:
            print(f"  [BG-Agent] Cancelled {len(tasks)} in-flight task(s) ({reason})", flush=True)
        return len(tasks)

    # --- Generic Meta-Tool 3: execute (async background execution) ---
    def execute(
        self,
        tool_name: str,
        params: Dict[str, Any],
        replace_active: bool = False,
    ) -> str:
        return self.dispatch(tool_name=tool_name, args=params, replace_active=replace_active)

    def dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        replace_active: bool = False,
    ) -> str:
        # When replace_active=True, cancel in-flight tasks of the SAME tool first (preserving
        # unrelated parallel tasks like weather/deep_research!).
        if replace_active:
            n_same = self.cancel_tool(tool_name, reason=f"replaced_by_{tool_name}")
            if n_same == 0:
                self.cancel_all(reason=f"replaced_by_{tool_name}")

        spec = self._specs.get(tool_name)
        if spec is None:
            spec = self._specs.get("background_lookup")
            args = {"query": f"{tool_name}: {args}"}

        with self._lock:
            self._counter += 1
            task_id = f"task_{self._counter}"
            cancel_ev = threading.Event()
            task_obj = ActiveTask(
                task_id=task_id,
                tool_name=tool_name,
                params=dict(args),
                cancel_event=cancel_ev,
                started_at=time.monotonic(),
                progress="running",
            )
            self._active_tasks[task_id] = task_obj

        print(f"  [BG-Agent] Dispatched {task_id}: execute({tool_name}, {json.dumps(args)})", flush=True)

        def _update_progress(msg: str) -> None:
            with self._lock:
                if task_id in self._active_tasks:
                    self._active_tasks[task_id].progress = msg

        def _runner() -> None:
            t0 = time.monotonic()
            try:
                assert spec is not None
                try:
                    result = spec.fn(args, cancel_ev, _update_progress)
                except TypeError:
                    result = spec.fn(args, cancel_ev)
            except Exception as exc:
                result = {"error": str(exc)}
            elapsed = time.monotonic() - t0

            with self._lock:
                self._active_tasks.pop(task_id, None)

            if cancel_ev.is_set() or result.get("cancelled"):
                print(f"  [BG-Agent] {task_id} ({tool_name}) aborted after {elapsed:.2f}s", flush=True)
                return

            print(f"  [BG-Agent] Completed {task_id} ({tool_name}) in {elapsed:.2f}s", flush=True)
            if self._on_result is not None:
                self._on_result(task_id, tool_name, result)

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        return task_id

    def handle_meta_command(self, cmd: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Execute a parsed command dict.

        Returns:
            (sync_result_or_None, is_async_dispatched)
            - For `get_tools` and `get_tool_detail`, returns `(result_dict, False)` synchronously (<1 ms)
              so the model can immediately inspect the schema and call `execute` in the same turn!
            - For `execute` / `DISPATCH` / `UPDATE_TASK`, spawns async background worker and returns `(None, True)`.
            - For `cancel` / `CANCEL_TASK`, cancels in-flight tasks immediately and returns `(status_dict, False)`.
        """
        action = cmd.get("action", "").upper()
        name = cmd.get("name", "")
        args = cmd.get("args", {}) or {}

        if action == "CANCEL_TASK" or (action == "TOOL" and name == "cancel"):
            n = self.cancel_task(str(args.get("task_id", "all")))
            return {"cancelled_count": n}, False

        if action == "TOOL" and name in ("get_tools", "tool_search"):
            res = self.get_tools(str(args.get("query", "")))
            names = [t["name"] for t in res.get("tools", [])] or list((res.get("categories") or {}).keys())
            print(f"  [Meta-Tool] {name}({args.get('query', '')!r}) -> {names}", flush=True)
            return res, False

        if action == "TOOL" and name == "get_tool_detail":
            target = str(args.get("name", args.get("tool", "")))
            res = self.get_tool_detail(target)
            print(f"  [Meta-Tool] get_tool_detail({target!r}) -> keys={list(res.keys())}", flush=True)
            return res, False

        if action == "TOOL" and name in ("execute", "tool_execute"):
            target = str(args.get("name", args.get("tool", ""))).strip()
            params = args.get("params", args.get("arguments", {}))
            if not isinstance(params, dict):
                params = {"value": params}
            # Gracefully unwrap if an LLM accidentally nests get_tools / tool_search / get_tool_detail inside execute
            if target in ("get_tools", "tool_search"):
                res = self.get_tools(str(params.get("query", "")))
                names = [t["name"] for t in res.get("tools", [])] or list((res.get("categories") or {}).keys())
                print(f"  [Meta-Tool] {target}({params.get('query', '')!r}) -> {names}", flush=True)
                return res, False
            if target == "get_tool_detail":
                detail_t = str(params.get("name", params.get("tool", "")))
                res = self.get_tool_detail(detail_t)
                print(f"  [Meta-Tool] get_tool_detail({detail_t!r}) -> keys={list(res.keys())}", flush=True)
                return res, False
            orig_target = target
            resolved = self.resolve_tool_name(target)
            if resolved != target and resolved in self._specs:
                print(f"  [Meta-Tool] Alias {target!r} -> {resolved!r}", flush=True)
                target = resolved
                if target == "web_search" and not str(params.get("query", "")).strip():
                    origin = str(params.get("origin", params.get("from", params.get("departure", "")))).strip()
                    dest = str(params.get("destination", params.get("to", params.get("arrival", "")))).strip()
                    if origin and dest:
                        prefix = orig_target.replace("_", " ").replace("search", "").strip()
                        params = {"query": f"{prefix + ' ' if prefix else ''}from {origin} to {dest}".strip()}
                    else:
                        vals = [str(v).strip() for v in params.values() if str(v).strip()]
                        if vals:
                            params = {"query": " ".join(vals)}
            if target not in self._specs:
                action_phrase = target.replace("_", " ").strip() or "that action"
                err = {
                    "error": (
                        f"Tool '{target}' is not available. Do NOT call execute again — "
                        f"tell the user briefly that you don't have a tool to {action_phrase}."
                    ),
                }
                print(f"  [Meta-Tool] Rejected unknown tool {target!r}", flush=True)
                return err, False
            params = normalize_tool_args(target, params)
            replace = bool(args.get("replace_active", False))
            self.execute(target, params, replace_active=replace)
            return None, True

        # Gracefully dispatch direct `<TOOL name="check_weather" args='{"location": "Pune"}' />` calls too!
        if action == "TOOL":
            orig_name = str(name).strip()
            direct_target = self.resolve_tool_name(orig_name)
            if direct_target and direct_target in self._specs:
                if direct_target != orig_name:
                    print(f"  [Meta-Tool] Alias {orig_name!r} -> {direct_target!r}", flush=True)
                call_args = dict(args) if isinstance(args, dict) else {"value": args}
                replace = bool(call_args.pop("replace_active", False))
                params = call_args.get("params", call_args)
                if not isinstance(params, dict):
                    params = {"value": params}
                if direct_target == "web_search" and not str(params.get("query", "")).strip():
                    origin = str(params.get("origin", params.get("from", params.get("departure", "")))).strip()
                    dest = str(params.get("destination", params.get("to", params.get("arrival", "")))).strip()
                    if origin and dest:
                        prefix = orig_name.replace("_", " ").replace("search", "").strip()
                        params = {"query": f"{prefix + ' ' if prefix else ''}from {origin} to {dest}".strip()}
                    else:
                        vals = [str(v).strip() for v in params.values() if str(v).strip()]
                        if vals:
                            params = {"query": " ".join(vals)}
                if direct_target == "run_bash" and not str(params.get("command", params.get("cmd", ""))).strip():
                    sub = orig_name.replace(".", " ").replace("_", " ").strip()
                    if sub.lower().startswith("git "):
                        params = {"command": sub}
                params = normalize_tool_args(direct_target, params)
                self.execute(direct_target, params, replace_active=replace)
                return None, True
            action_phrase = orig_name.replace("_", " ").strip() or "that action"
            err = {
                "error": (
                    f"Tool '{orig_name}' is not available. Do NOT call another tool — "
                    f"tell the user briefly that you don't have a tool to {action_phrase}."
                ),
            }
            print(f"  [Meta-Tool] Rejected unknown tool {orig_name!r}", flush=True)
            return err, False

        # Backward compatibility with legacy <DISPATCH> / <UPDATE_TASK> tags
        if action == "DISPATCH":
            self.dispatch(name, args, replace_active=False)
            return None, True
        if action == "UPDATE_TASK":
            self.dispatch(name, args, replace_active=True)
            return None, True

        return None, False


def build_default_task_manager(on_result: Optional[ResultCallback] = None) -> AsyncTaskManager:
    mgr = AsyncTaskManager(on_result=on_result)

    # 1. Live Weather (real Open-Meteo worldwide!)
    mgr.register_tool(
        name="check_weather",
        fn=tool_check_weather_live,
        category="weather",
        tags=["weather", "forecast", "temperature", "rain", "wind", "climate", "city"],
        description="Get live current weather, temperature, wind, and today's forecast for any city worldwide.",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. Pune, Mumbai, Seattle"},
            },
            "required": ["location"],
        },
        example_params={"location": "Pune"},
    )

    # 2. Live Web Search
    mgr.register_tool(
        name="web_search",
        fn=tool_web_search,
        category="web_and_knowledge",
        tags=[
            "web", "search", "internet", "google", "facts", "news", "answer",
            "leader", "prime", "minister", "president", "ceo", "current", "latest",
            "who", "flights", "flight", "price", "score",
        ],
        description="Search the live web for current leaders, recent news, factual answers, or quick summaries.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concise search query"},
            },
            "required": ["query"],
        },
        example_params={"query": "capital of Maharashtra"},
    )

    # 3. Live Wikipedia Summary
    mgr.register_tool(
        name="world_fact",
        fn=tool_world_fact,
        category="web_and_knowledge",
        tags=[
            "world", "fact", "facts", "wiki", "wikipedia", "wikidata", "leader", "leaders",
            "prime", "minister", "president", "monarch", "king", "queen", "ceo", "incumbent",
            "current", "who", "history", "biography", "geography", "science", "capital",
            "population", "country", "encyclopedia", "lookup", "verify",
        ],
        description="Ultra-fast live world-fact & encyclopedia lookup (Wikidata live current leaders/officeholders/CEOs + Wikipedia instant facts on history, geography, science, people, capitals, populations).",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise world-fact or officeholder question, e.g. 'current Prime Minister of the United Kingdom', 'Mount Everest height', 'President of France'",
                },
            },
            "required": ["query"],
        },
        example_params={"query": "current Prime Minister of the United Kingdom"},
    )

    mgr.register_tool(
        name="wiki_summary",
        fn=tool_wiki_summary,
        category="web_and_knowledge",
        tags=["wikipedia", "wiki", "encyclopedia", "biography", "history", "explain", "topic"],
        description="Fetch a concise Wikipedia summary for any topic, person, place, or concept.",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic or entity name"},
            },
            "required": ["topic"],
        },
        example_params={"topic": "Pune"},
    )

    # 4. World Clock / Timezones
    mgr.register_tool(
        name="get_time",
        fn=tool_get_time,
        category="time_and_math",
        tags=["time", "clock", "timezone", "date", "today", "hour"],
        description="Get the exact current local time and date for any city or timezone.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Optional city or timezone (omit for local time)"},
            },
        },
        example_params={"city": "New York"},
    )

    # 5. Safe Math Calculator
    mgr.register_tool(
        name="calculate",
        fn=tool_calculate,
        category="time_and_math",
        tags=["math", "calculate", "calculator", "arithmetic", "percent", "margin", "rate", "multiply", "divide"],
        description="Evaluate math expressions accurately (arithmetic, percentages, margins, rate per mile).",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '2890 / 781'"},
            },
            "required": ["expression"],
        },
        example_params={"expression": "2890 / 781"},
    )

    # 6. Unit Converter
    mgr.register_tool(
        name="convert_units",
        fn=tool_convert_units,
        category="time_and_math",
        tags=["convert", "units", "miles", "kilometers", "km", "celsius", "fahrenheit", "pounds", "kg", "gallons", "liters"],
        description="Convert between miles/km, lbs/kg, Fahrenheit/Celsius, gallons/liters, feet/meters, or mph/kph.",
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Numeric amount to convert"},
                "from_unit": {"type": "string", "description": "Source unit, e.g. miles, F, lbs"},
                "to_unit": {"type": "string", "description": "Target unit, e.g. km, C, kg"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        example_params={"value": 781, "from_unit": "miles", "to_unit": "km"},
    )

    # 7. Background Countdown Timer
    mgr.register_tool(
        name="set_timer",
        fn=tool_set_timer,
        category="timers_and_notes",
        tags=["timer", "alarm", "countdown", "minutes", "seconds", "remind"],
        description="Start a real non-blocking countdown timer in the background and announce when it finishes.",
        parameters={
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "description": "Duration in seconds"},
                "minutes": {"type": "number", "description": "Optional duration in minutes"},
                "label": {"type": "string", "description": "Optional short timer label"},
            },
        },
        example_params={"seconds": 30, "label": "tea"},
    )

    # 8 & 9. Persistent Voice Notes
    mgr.register_tool(
        name="save_note",
        fn=tool_save_note,
        category="timers_and_notes",
        tags=["note", "notes", "reminder", "todo", "save", "remember", "jot"],
        description="Save a quick note or reminder to local persistent storage.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Note or reminder text"},
            },
            "required": ["text"],
        },
        example_params={"text": "Call broker back at 3 PM"},
    )
    mgr.register_tool(
        name="read_notes",
        fn=tool_read_notes,
        category="timers_and_notes",
        tags=["note", "notes", "reminder", "todo", "read", "list", "saved"],
        description="Read recently saved local notes and reminders.",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Optional max notes to return (default 5)"},
            },
        },
        example_params={},
    )

    # 10 & 11. Local Mac & Workspace Tools
    mgr.register_tool(
        name="system_status",
        fn=tool_system_status,
        category="mac_system",
        tags=["system", "mac", "battery", "cpu", "disk", "storage", "status"],
        description="Check this Mac's live battery percentage, CPU load, and free disk space.",
        parameters={"type": "object", "properties": {}},
        example_params={},
    )
    mgr.register_tool(
        name="search_files",
        fn=tool_search_files,
        category="mac_system",
        tags=["file", "files", "workspace", "find", "code", "project"],
        description="Search for files in the current local workspace by filename or keyword.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Filename or keyword to match"},
            },
            "required": ["query"],
        },
        example_params={"query": "duplex"},
    )
    mgr.register_tool(
        name="run_bash",
        fn=tool_run_bash,
        category="code_and_shell",
        tags=["bash", "shell", "command", "terminal", "cli", "git", "python", "code", "script", "workspace", "nova-tool"],
        description=(
            "Run a safe workspace bash command (timeout-bounded; supports rg, git, python3, wc, ls, jq, "
            "and `nova-tool <tool_name> ...` for composing any registered tool via CLI)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run in the workspace"},
                "timeout": {"type": "number", "description": "Optional timeout in seconds (1-20, default 10)"},
            },
            "required": ["command"],
        },
        example_params={"command": "git status -sb"},
    )
    mgr.register_tool(
        name="grep_files",
        fn=tool_grep_files,
        category="code_and_shell",
        tags=["grep", "ripgrep", "rg", "search", "code", "pattern", "regex", "workspace", "text"],
        description="Search workspace files for a regex or text pattern using ripgrep (returns file, line, snippet).",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Text or regex pattern to search for"},
                "path": {"type": "string", "description": "Optional relative file or directory path (default '.')"},
                "glob": {"type": "string", "description": "Optional filename glob filter, e.g. '*.py'"},
                "case_insensitive": {"type": "boolean", "description": "Case-insensitive search"},
            },
            "required": ["pattern"],
        },
        example_params={"pattern": "compute_tool_ack_delay", "path": "agents"},
    )
    mgr.register_tool(
        name="read_file",
        fn=tool_read_file,
        category="code_and_shell",
        tags=["read", "file", "code", "view", "inspect", "lines", "workspace"],
        description="Read a line-bounded snippet of a file inside the current workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to workspace file"},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                "end_line": {"type": "integer", "description": "1-based end line (max 200 lines per call)"},
            },
            "required": ["path"],
        },
        example_params={"path": "agents/multiturn_state.py", "start_line": 230, "end_line": 270},
    )

    # 12–16. Freight & Logistics + Deep Research
    mgr.register_tool(
        name="find_loads",
        fn=tool_find_loads,
        category="freight_and_logistics",
        tags=["freight", "load", "loads", "truck", "trailer", "flatbed", "reefer", "dry van", "lane", "dispatch"],
        description=(
            "Search freight load boards by origin and destination. "
            "IMPORTANT: `equipment` is OPTIONAL — NEVER guess flatbed/reefer/dry van if the user did not specify one; "
            "either ask what trailer type they want OR omit `equipment` to see all options."
        ),
        parameters={
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Pickup city/state, e.g. Dallas"},
                "destination": {"type": "string", "description": "Dropoff city/state, e.g. Atlanta"},
                "equipment": {
                    "type": "string",
                    "enum": ["flatbed", "reefer", "dry van"],
                    "description": "Optional trailer type; omit unless explicitly stated by the user",
                },
            },
            "required": ["origin", "destination"],
        },
        example_params={"origin": "Dallas", "destination": "Atlanta"},
    )
    mgr.register_tool(
        name="book_load",
        fn=tool_book_load,
        category="freight_and_logistics",
        tags=["freight", "load", "broker", "hold", "dispatch"],
        description="Place a 15-minute broker hold on a specific freight load ID.",
        parameters={
            "type": "object",
            "properties": {
                "load_id": {"type": "string", "description": "Load identifier such as LD-4821"},
            },
            "required": ["load_id"],
        },
        example_params={"load_id": "LD-4821"},
    )
    mgr.register_tool(
        name="estimate_route",
        fn=tool_estimate_route,
        category="freight_and_logistics",
        tags=["route", "distance", "miles", "drive", "hours", "hos", "trip"],
        description="Estimate highway distance, drive time, and commercial HOS driving days between two cities.",
        parameters={
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Starting city"},
                "destination": {"type": "string", "description": "Destination city"},
            },
            "required": ["origin", "destination"],
        },
        example_params={"origin": "Dallas", "destination": "Atlanta"},
    )
    mgr.register_tool(
        name="latest_news",
        fn=tool_latest_news,
        category="web_and_knowledge",
        tags=["news", "headlines", "breaking", "today", "latest", "current", "events", "sports", "tech", "world"],
        description="Get live breaking news and recent headlines on any topic or today's top world news.",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "News topic or empty for top headlines, e.g. 'AI', 'India', 'cricket'"},
            },
            "required": [],
        },
        example_params={"topic": "technology"},
    )

    mgr.register_tool(
        name="remember_fact",
        fn=tool_remember_fact,
        category="memory_and_notes",
        tags=["remember", "memory", "preference", "save", "profile", "fact", "name", "city", "user"],
        description="Persistently remember a personal fact or user preference across voice sessions (e.g. user's name, city, favorite team).",
        parameters={
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "Short personal fact to remember"},
                "key": {"type": "string", "description": "Optional profile key (e.g. name, city, language)"},
                "value": {"type": "string", "description": "Optional profile value"},
            },
            "required": [],
        },
        example_params={"fact": "User prefers temperatures in Celsius"},
    )

    mgr.register_tool(
        name="recall_memory",
        fn=tool_recall_memory,
        category="memory_and_notes",
        tags=["recall", "memory", "remember", "profile", "saved", "facts", "about me"],
        description="Recall saved personal facts and preferences remembered from previous conversations.",
        parameters={"type": "object", "properties": {}, "required": []},
        example_params={},
    )

    mgr.register_tool(
        name="deep_research",
        fn=tool_deep_research,
        category="research",
        tags=["deep", "research", "investigate", "briefing", "report", "compare", "analysis", "background", "study"],
        description="Run an async multi-source background research briefing (Wikipedia + Wikidata + live news + web) on ANY topic while continuing to chat.",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Any topic to research deeply in the background"},
            },
            "required": ["topic"],
        },
        example_params={"topic": "solid state battery breakthroughs 2026"},
    )
    mgr.register_tool(
        name="background_lookup",
        fn=tool_background_lookup,
        category="research",
        tags=["broker", "credit"],
        description="Run a general asynchronous lookup in the background.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query or task description"},
            },
            "required": ["query"],
        },
        example_params={"query": "broker credit score for ColdChain Express"},
    )
    return mgr


_TAG_RE = re.compile(
    r"(?:"
    r"<\s*(?P<tag>TOOL|DISPATCH|UPDATE_TASK|CANCEL_TASK|WAIT|CONTINUE|STOP)(?P<attrs>[^>]*?)/?\s*>(?:\s*</(?:TOOL|DISPATCH|UPDATE_TASK|CANCEL_TASK)>)?"
    r"|"
    r"\[\s*(?P<tag2>TOOL|DISPATCH|UPDATE_TASK|CANCEL_TASK|WAIT|CONTINUE|STOP)(?P<attrs2>[^\]]*?)/?\s*\]"
    r"|"
    r"(?:<\|tool_call>)?\s*call\s*:\s*(?:default_api:)?(?P<native_name>[a-zA-Z_][a-zA-Z0-9_.-]*)\s*(?P<native_args>\{[^{}]*\})\s*(?:<tool_call\|>)?"
    r")",
    re.IGNORECASE,
)
_NATIVE_TOOL_NAME_ALIASES: Dict[str, str] = {
    "websearch": "web_search",
    "worldfact": "world_fact",
    "checkweather": "check_weather",
    "latestnews": "latest_news",
    "gettime": "get_time",
    "setreminder": "set_reminder",
    "settimer": "set_timer",
    "deepresearch": "deep_research",
    "wikisummary": "wiki_summary",
    "currencyrate": "currency_rate",
    "escalatehuman": "escalate_human",
    "findloads": "find_loads",
    "bookload": "book_load",
}
_NATIVE_CALL_PREFIX_RE = re.compile(r"(?:<\|tool_call>|\bcall\s*:|\bcall\s*$)", re.IGNORECASE)
_THOUGHT_RE = re.compile(
    r"(?:<\|channel>?thought[\s\S]*?<channel\|>|<think>[\s\S]*?</think>)",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r'name\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_ARGS_RE = re.compile(r"args\s*=\s*(?:'([^']*)'|\"([^\"]*)\")", re.IGNORECASE)
_EXTRA_ATTR_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")")

_CANONICAL_TOOL_ARG_KEY: Dict[str, str] = {
    "web_search": "query",
    "world_fact": "query",
    "tool_search": "query",
    "get_tools": "query",
    "search_files": "query",
    "background_lookup": "query",
    "wiki_summary": "topic",
    "latest_news": "topic",
    "deep_research": "topic",
    "check_weather": "location",
    "get_time": "city",
    "calculate": "expression",
    "escalate": "question",
    "escalate_human": "summary",
    "save_note": "note",
    "remember_fact": "fact",
    "run_bash": "command",
}
_GENERIC_SINGLE_ARG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "query": ("raw", "value", "q", "search_query", "topic", "question", "text", "term", "entity"),
    "topic": ("raw", "value", "query", "q", "subject", "text"),
    "location": ("raw", "value", "city", "route", "place", "query"),
    "city": ("raw", "value", "timezone", "location", "place", "query"),
    "expression": ("raw", "value", "expr", "math", "query"),
    "question": ("raw", "value", "query", "topic", "text"),
    "summary": ("raw", "value", "reason", "message", "text"),
    "note": ("raw", "value", "text", "content", "message"),
    "fact": ("raw", "value", "text", "content"),
    "command": ("raw", "value", "cmd"),
}


def normalize_tool_args(tool_name: str, args: Any) -> Dict[str, Any]:
    """Normalize malformed/bare-string tool arguments into each tool's canonical parameter key.

    Handles cases where the LLM emits `<TOOL name="web_search" args="capital of Maharashtra" />`
    (parsed as `{"raw": "..."}`), uses synonym keys (`q`, `search_query`, `value`), or wraps
    arguments in `{"params": {...}}`.
    """
    tname = str(tool_name or "").strip().lower()
    if isinstance(args, dict):
        out = dict(args)
    elif args is None:
        out = {}
    else:
        out = {"raw": str(args).strip()}

    # Unwrap accidental single-level {"params": {...}} on direct tool calls
    if tname not in ("execute", "tool_execute") and isinstance(out.get("params"), dict) and len(out) <= 2:
        inner = dict(out["params"])
        for k, v in out.items():
            if k != "params" and k not in inner:
                inner[k] = v
        out = inner

    canon = _CANONICAL_TOOL_ARG_KEY.get(tname)
    if canon and not str(out.get(canon, "")).strip():
        aliases = _GENERIC_SINGLE_ARG_ALIASES.get(canon, ("raw", "value"))
        for alias in aliases:
            val = out.get(alias)
            if val is not None and str(val).strip():
                out[canon] = str(val).strip()
                if alias in ("raw", "value"):
                    out.pop(alias, None)
                break
        else:
            # Last resort for search/fact tools: join non-empty string values if only unknown keys exist
            if canon in ("query", "topic", "question"):
                vals = [
                    str(v).strip()
                    for k, v in out.items()
                    if k not in ("replace_active", "force_refresh") and isinstance(v, str) and v.strip()
                ]
                if vals:
                    out[canon] = " ".join(vals)
    return out


class ToolAwareClauseParser:
    """Incrementally parses streamed LLM text into clean spoken clauses + control/meta-tool commands.

    Strips:
      - Gemma 4 `<|channel>thought ... <channel|>` internal reasoning blocks
      - Full-duplex control tags (`<WAIT />`, `<CONTINUE />`, `<STOP />`)
      - Generic meta-tool tags (`<TOOL name="get_tools|get_tool_detail|execute|cancel" args='...' />`)
      - Legacy tags (`<DISPATCH>`, `<UPDATE_TASK>`, `<CANCEL_TASK>`)
    so none of them ever leak into Kokoro TTS!
    """

    def __init__(self, early_first_clause: bool = True) -> None:
        self._buf = ""
        self._in_thought = False
        self._early_first_clause = bool(early_first_clause)
        self._emitted_any = False

    @staticmethod
    def _clean_spoken(text: str) -> str:
        text = _THOUGHT_RE.sub(" ", text)
        text = re.sub(r"\[(?:interrupted by user|ACTIVE_TASKS[^\]]*|TOOL_(?:META_)?RESULT[^\]]*)\]", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"</?think>|<\|?channel\|?>|thought\b\s*:", " ", text, flags=re.IGNORECASE)
        # Strip emojis / pictographs so TTS never chokes on them
        text = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]+", "", text)
        # Strip 1-2 digit numbered list bullets (e.g. "1. Item") without eating 4-digit years like "2026."!
        text = re.sub(r"(?:^|\n)\s*\d{1,2}\.\s+", " ", text)
        text = re.sub(r"[*_`#>\[\]]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _parse_lenient_json(raw_args: str) -> Dict[str, Any]:
        s = str(raw_args or "").strip()
        if not s:
            return {}
        # Try strict JSON first
        candidates = [s]
        # Strip stray quote before trailing brace (e.g. `..."}'}` -> `..."}`)
        s_unq = re.sub(r"""['"]\s*(\}+)$""", r"\1", s)
        if s_unq != s:
            candidates.append(s_unq)
        # Auto-balance missing OR extra closing braces/brackets
        for base in list(candidates):
            open_curly = base.count("{") - base.count("}")
            open_sq = base.count("[") - base.count("]")
            if open_curly > 0 or open_sq > 0:
                candidates.append(base + ("]" * max(0, open_sq)) + ("}" * max(0, open_curly)))
            elif open_curly < 0:
                trimmed = base
                for _ in range(-open_curly):
                    if trimmed.endswith("}"):
                        trimmed = trimmed[:-1].rstrip(" '\"")
                candidates.append(trimmed)
        # Also try stripping trailing commas before } or ]
        for c in list(candidates):
            cleaned = re.sub(r",\s*([}\]])", r"\1", c)
            if cleaned not in candidates:
                candidates.append(cleaned)
        # Also handle unquoted JSON keys from Gemma 4 native calls e.g. {query:"Maharashtra"}
        for c in list(candidates):
            quoted_k = re.sub(r'([{\[,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', c)
            if quoted_k not in candidates:
                candidates.append(quoted_k)
        for cand in candidates:
            try:
                parsed = json.loads(cand)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception:
                pass
        # Fallback: Python dict literal (handles single-quoted JSON)
        import ast

        # Also handle unquoted JSON keys from Gemma 4 native calls e.g. {query:"Maharashtra"}
        for c in list(candidates):
            quoted_k = re.sub(r'([{\[,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', c)
            if quoted_k not in candidates:
                candidates.append(quoted_k)
        for cand in candidates:
            try:
                parsed = ast.literal_eval(cand)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception:
                pass
        return {"raw": s}

    @staticmethod
    def _parse_tag(match: re.Match) -> Dict[str, Any]:
        native_name = match.group("native_name")
        if native_name:
            tname_clean = str(native_name).strip()
            tname_norm = _NATIVE_TOOL_NAME_ALIASES.get(tname_clean.lower(), tname_clean)
            raw_native = str(match.group("native_args") or "").strip()
            parsed_native = ToolAwareClauseParser._parse_lenient_json(raw_native) if raw_native else {}
            parsed_native = normalize_tool_args(tname_norm, parsed_native)
            return {"action": "TOOL", "name": tname_norm, "args": parsed_native}

        tag = (match.group("tag") or match.group("tag2") or "").upper()
        attrs = (match.group("attrs") if match.group("tag") else match.group("attrs2")) or ""
        if tag in ("WAIT", "CONTINUE", "STOP", "CANCEL_TASK"):
            return {"action": tag, "name": "", "args": {}}

        name_m = _NAME_RE.search(attrs)
        tool_name = name_m.group(1).strip() if name_m else "background_lookup"

        # Robustly extract JSON object after args=/params= even if outer quotes collide with inner JSON quotes!
        raw_args = ""
        brace_start = attrs.find("{")
        if brace_start != -1:
            brace_end = attrs.rfind("}")
            if brace_end > brace_start:
                raw_args = attrs[brace_start : brace_end + 1]
            else:
                raw_args = attrs[brace_start:].rstrip(" '\"/")
        else:
            args_m = _ARGS_RE.search(attrs)
            if args_m:
                raw_args = (args_m.group(1) or args_m.group(2) or "").strip()

        parsed_args = ToolAwareClauseParser._parse_lenient_json(raw_args) if raw_args else {}
        if not parsed_args:
            # Also support XML-attribute style e.g. <TOOL name="web_search" query="..." />
            for m_attr in _EXTRA_ATTR_RE.finditer(attrs):
                ak = str(m_attr.group(1) or "").strip()
                av = (m_attr.group(2) if m_attr.group(2) is not None else m_attr.group(3) or "").strip()
                if ak.lower() not in ("name", "args", "params") and av:
                    parsed_args[ak] = av
        if tool_name not in ("execute", "tool_execute"):
            parsed_args = normalize_tool_args(tool_name, parsed_args)
        elif isinstance(parsed_args.get("params"), dict) and parsed_args.get("name"):
            parsed_args["params"] = normalize_tool_args(str(parsed_args["name"]), parsed_args["params"])
        return {"action": tag, "name": tool_name, "args": parsed_args}

    def feed(self, piece: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Feed newly streamed text; returns (ready_spoken_clauses, ready_commands)."""
        self._buf += piece
        clauses: List[str] = []
        commands: List[Dict[str, Any]] = []

        # 0. Suppress Gemma 4 <|channel>thought ... <channel|> internal reasoning blocks
        while True:
            if self._in_thought:
                end_idx = self._buf.find("<channel|>")
                if end_idx == -1:
                    if len(self._buf) > 16:
                        self._buf = self._buf[-16:]
                    return clauses, commands
                self._buf = self._buf[end_idx + len("<channel|>") :]
                self._in_thought = False
            else:
                start_idx = self._buf.find("<|channel")
                if start_idx == -1:
                    break
                before = self._clean_spoken(self._buf[:start_idx])
                if before:
                    clauses.append(before)
                self._buf = self._buf[start_idx:]
                end_idx = self._buf.find("<channel|>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("<channel|>") :]
                else:
                    self._in_thought = True
                    return clauses, commands

        # 1. Extract complete inline control & meta-tool tags
        while True:
            m = _TAG_RE.search(self._buf)
            if not m:
                break
            before = self._clean_spoken(self._buf[: m.start()])
            if before:
                clauses.append(before)
            commands.append(self._parse_tag(m))
            self._buf = self._buf[m.end() :]

        # 2. Hold back any incomplete '<', '[', or Gemma 4 native `call:` prefix so partial tool calls NEVER leak to TTS
        open_indices = [i for i in (self._buf.find("<"), self._buf.find("[")) if i != -1]
        m_nat = _NATIVE_CALL_PREFIX_RE.search(self._buf)
        if m_nat is not None:
            open_indices.append(m_nat.start())
        lt_idx = min(open_indices) if open_indices else -1
        safe_prefix = self._buf[:lt_idx] if lt_idx != -1 else self._buf
        remainder = self._buf[lt_idx:] if lt_idx != -1 else ""

        # 3. Emit complete spoken clauses from safe_prefix (never split decimals like 2.75, initials/titles like
        # "M.K.", "Dr.", "Mr.", "U.S.", commas like 2,450, times like 4:32, or dates like "July 20th, 2026"!)
        comma_min_words = 4 if (self._early_first_clause and not self._emitted_any) else 7
        is_date_comma = bool(
            re.search(
                r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
                r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
                r"\s+\d{1,2}(?:st|nd|rd|th)?,\s+$",
                safe_prefix,
                re.IGNORECASE,
            )
        )
        is_abbrev_dot = bool(
            re.search(
                r"(?:^|[\s.])(?:[A-Z]|Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|No|vs)\.\s*$",
                safe_prefix,
            )
        )
        if (
            not is_abbrev_dot
            and re.search(r"(?:(?<!\d)\.|\.\s+|[!?;।。！？]|(?<!\d):|:\s+)\s*$", safe_prefix)
        ) or (
            re.search(r",\s+$", safe_prefix) and not is_date_comma and len(safe_prefix.split()) >= comma_min_words
        ):
            cleaned = self._clean_spoken(safe_prefix)
            if cleaned:
                clauses.append(cleaned)
                self._emitted_any = True
            self._buf = remainder
        elif self._early_first_clause and not self._emitted_any and len(safe_prefix) >= 28:
            # First-clause low-latency phrase flush: split cleanly BEFORE a trailing conjunction
            # ('and ', 'but ', 'with ', 'while ') once >=5 words are ready -> ~180ms faster TTFA with natural prosody!
            m_conj = re.search(r"\s+((?:and|but|with|while)\s+)$", safe_prefix, re.IGNORECASE)
            if m_conj is not None:
                head = safe_prefix[: m_conj.start()]
                if len(head.split()) >= 5:
                    cleaned = self._clean_spoken(head)
                    if cleaned:
                        clauses.append(cleaned)
                        self._emitted_any = True
                    self._buf = m_conj.group(1) + remainder

        if clauses:
            self._emitted_any = True

        return clauses, commands

    def flush(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        clauses: List[str] = []
        commands: List[Dict[str, Any]] = []
        if self._in_thought:
            self._buf = ""
            self._in_thought = False
            return clauses, commands

        while True:
            m = _TAG_RE.search(self._buf)
            if not m:
                break
            before = self._clean_spoken(self._buf[: m.start()])
            if before:
                clauses.append(before)
            commands.append(self._parse_tag(m))
            self._buf = self._buf[m.end() :]

        leftover = re.sub(r"<[^>]*$", "", self._buf)
        cleaned = self._clean_spoken(leftover)
        if cleaned:
            clauses.append(cleaned)
        self._buf = ""
        return clauses, commands
