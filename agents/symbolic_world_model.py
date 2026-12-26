"""Continual Symbolic World Model (SWM) Engine for Gemma 4 E4B Full-Duplex Voice Agents (v12.0).

Inspired by NeoCognition's thesis ("Continual learning is world modeling"), this module replaces
unbounded failure logs with an explicit, inspectable, compressive symbolic model of the agent's
operating domain:

  1. Symbolic World Model Store (`SymbolicWorldModel`):
     - Persists per-profile typed `SymbolicRule`s (`policy`, `tool_redirect`, `param_transform`,
       `precondition`, `workflow_tip`) and explicit `StateTransition`s to
       `artifacts/world_models/<profile>.json` via atomic writes.
     - Enforces compressive deduplication & merging so repeated failures strengthen and refine
       a compact rule set instead of growing linearly into a noisy log.
  2. Fast Live Execution Layer (`<1 ms` overhead, `<= 130` token prompt budget):
     - `verify_and_transform_tool_call()`: Deterministic pre-tool verifier that executes active
       `param_transform`, `tool_redirect`, and `precondition` rules BEFORE tool dispatch.
     - `render_prompt_context()`: Projects ONLY top-K active rules within a strict character/token
       budget so Gemma 4 E4B's ~90 ms TTFT and v10 LoRA dialogue fluency stay untouched.
     - `SessionWorldState`: Explicit per-call symbolic state machine (`current_state`,
       `verified_slots`, `applied_rule_ids`) updated deterministically on tool completions.
  3. Async Compressive Experience Compiler (`compile_experience_async` / `compile_experience_sync`):
     - Runs in the background after `v11` LLM escalations, human specialist resolutions, or failed
       tool recoveries.
     - Uses `gemini-3.5-flash-lite` (Gemini Interactions API `POST /v1/interactions`) with an
       offline deterministic heuristic fallback to compress an episode into 0 or 1 structured
       symbolic rules.
     - Voice-safe promotion policy: single noisy LLM-inferred rules enter as `candidate` and
       auto-promote to `active` after corroboration (`corroboration_threshold`, default 2) or
       explicit approval; verified human-specialist resolutions auto-promote directly (configurable).
     - Automatic feedback & self-healing: tracks per-rule `hits`, `successes`, and `failures` and
       demotes rules whose failure rate degrades real-world outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import uuid

import httpx

from agents.async_escalation import (
    GEMINI_API_REVISION,
    GEMINI_INTERACTIONS_URL,
    extract_interactions_text,
    normalize_escalation_model,
)
from agents.background_worker import AsyncTaskManager

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORLD_MODELS_DIR = REPO_ROOT / "artifacts" / "world_models"

VALID_RULE_KINDS = ("tool_redirect", "param_transform", "precondition", "policy", "workflow_tip")
VALID_RULE_STATUSES = ("candidate", "active", "demoted")

_CANONICAL_TOOL_PRIMARY_PARAM: Dict[str, str] = {
    "web_search": "query",
    "world_fact": "query",
    "escalate": "question",
    "escalate_human": "summary",
    "deep_research": "topic",
    "latest_news": "topic",
    "check_weather": "location",
}


def _norm_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", str(text or "").lower()) if len(t) >= 2]


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _canonical_signature(
    kind: str,
    applies_to_tools: Sequence[str],
    action: Dict[str, Any],
    instruction: str,
    trigger_patterns: Sequence[str] = (),
) -> str:
    """Compute a stable compressive deduplication fingerprint for a symbolic rule."""
    tools_key = ",".join(sorted(str(t).strip().lower() for t in applies_to_tools if str(t).strip()))
    op = str(action.get("op") or "").strip().lower()
    if op == "redirect_tool":
        trig_toks = sorted(set(_norm_tokens(" ".join(trigger_patterns))))[:8]
        trig_part = " ".join(trig_toks) if trig_toks else " ".join(sorted(set(_norm_tokens(instruction)))[:6])
        core = f"{kind}|{tools_key}|redirect->{str(action.get('to_tool') or '').strip().lower()}|{trig_part}"
    elif op == "param_transform":
        core = (
            f"{kind}|{tools_key}|xform:{str(action.get('field') or '').lower()}:"
            f"{str(action.get('transform') or '').lower()}:{str(action.get('prefix') or action.get('value') or '').lower()}"
        )
    elif op in ("require_slot", "require_param_truthy"):
        core = f"{kind}|{tools_key}|{op}:{str(action.get('slot') or action.get('param') or '').lower()}"
    else:
        toks = sorted(set(_norm_tokens(instruction)))[:10]
        core = f"{kind}|{tools_key}|{' '.join(toks)}"
    return hashlib.sha1(core.encode("utf-8")).hexdigest()[:12]


def _safe_regex_search(pattern: str, text: str) -> bool:
    pat = str(pattern or "").strip()
    if not pat or not text:
        return False
    try:
        return re.search(pat, text, re.IGNORECASE) is not None
    except re.error:
        return pat.lower() in text.lower()


@dataclass
class SymbolicRule:
    rule_id: str
    profile: str
    kind: str  # tool_redirect | param_transform | precondition | policy | workflow_tip
    instruction: str
    applies_to_tools: List[str] = field(default_factory=list)
    trigger_patterns: List[str] = field(default_factory=list)
    action: Dict[str, Any] = field(default_factory=dict)
    status: str = "candidate"  # candidate | active | demoted
    confidence: float = 0.65
    corroborations: int = 1
    hits: int = 0
    successes: int = 0
    failures: int = 0
    source: str = "llm_escalation"  # seed | human_resolution | llm_escalation | tool_recovery | user_taught
    signature: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.kind not in VALID_RULE_KINDS:
            self.kind = "policy"
        if self.status not in VALID_RULE_STATUSES:
            self.status = "candidate"
        self.instruction = " ".join(str(self.instruction or "").strip().split())[:200]
        self.applies_to_tools = [str(t).strip() for t in (self.applies_to_tools or []) if str(t).strip()]
        self.trigger_patterns = [str(p).strip() for p in (self.trigger_patterns or []) if str(p).strip()]
        if not self.signature:
            self.signature = _canonical_signature(
                self.kind, self.applies_to_tools, self.action, self.instruction, self.trigger_patterns
            )

    @property
    def success_rate(self) -> float:
        total = self.successes + self.failures
        if total <= 0:
            return self.confidence
        return self.successes / float(total)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["success_rate"] = round(self.success_rate, 3)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_profile: str = "default") -> "SymbolicRule":
        return cls(
            rule_id=str(data.get("rule_id") or f"SWM-{uuid.uuid4().hex[:6].upper()}"),
            profile=str(data.get("profile") or default_profile),
            kind=str(data.get("kind") or "policy"),
            instruction=str(data.get("instruction") or ""),
            applies_to_tools=list(data.get("applies_to_tools") or []),
            trigger_patterns=list(data.get("trigger_patterns") or []),
            action=dict(data.get("action") or {}),
            status=str(data.get("status") or "candidate"),
            confidence=float(data.get("confidence", 0.65)),
            corroborations=int(data.get("corroborations", 1)),
            hits=int(data.get("hits", 0)),
            successes=int(data.get("successes", 0)),
            failures=int(data.get("failures", 0)),
            source=str(data.get("source") or "seed"),
            signature=str(data.get("signature") or ""),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class StateTransition:
    from_state: str  # "*" matches any state
    event: str  # e.g. "tool:find_loads:ok", "tool:book_load:ok", "escalation:human"
    to_state: str
    sets_slots: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StateTransition":
        return cls(
            from_state=str(data.get("from_state") or "*"),
            event=str(data.get("event") or ""),
            to_state=str(data.get("to_state") or "idle"),
            sets_slots=[str(s) for s in (data.get("sets_slots") or []) if str(s).strip()],
            note=str(data.get("note") or ""),
        )


@dataclass
class SessionWorldState:
    """Explicit lightweight symbolic state for a single live voice session."""

    session_id: str = "local"
    current_state: str = "idle"
    verified_slots: Dict[str, Any] = field(default_factory=dict)
    applied_rule_ids: List[str] = field(default_factory=list)
    recent_tools: List[Dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0

    def set_slot(self, name: str, value: Any = True) -> None:
        if name:
            self.verified_slots[str(name)] = value

    def has_slot(self, name: str) -> bool:
        val = self.verified_slots.get(name)
        return bool(val)

    def record_tool_event(self, tool_name: str, ok: bool, rule_ids: Sequence[str] = ()) -> None:
        self.recent_tools.append({"tool": tool_name, "ok": ok, "rules": list(rule_ids), "ts": round(time.time(), 2)})
        if len(self.recent_tools) > 12:
            self.recent_tools = self.recent_tools[-12:]
        for rid in rule_ids:
            if rid and rid not in self.applied_rule_ids:
                self.applied_rule_ids.append(rid)
        if len(self.applied_rule_ids) > 16:
            self.applied_rule_ids = self.applied_rule_ids[-16:]

    def render_compact(self, max_chars: int = 160) -> str:
        """Render a crisp 1-line symbolic state tag suitable for turn_prefix injection.

        Excludes persistent user-preference/alias slots (`home_city`, `office_city`, `unit_pref`,
        `pending_confirm_slot`) so deictic references like "there" bind unambiguously to the active
        conversational focus (`last_location` / `last_region`) while aliases remain handled
        deterministically by pre-tool `param_transform` rules.
        """
        _EXCLUDED_PROMPT_SLOTS = frozenset({"home_city", "office_city", "unit_pref", "pending_confirm_slot"})
        visible_slots = [
            (k, v)
            for k, v in self.verified_slots.items()
            if v and k not in _EXCLUDED_PROMPT_SLOTS
        ]
        if self.current_state == "idle" and not visible_slots:
            return ""
        parts = [f"state={self.current_state}"]
        if visible_slots:
            slot_items = [
                f"{k}={v}" if not isinstance(v, bool) else k
                for k, v in visible_slots[:5]
            ]
            if slot_items:
                parts.append("slots=" + ",".join(slot_items))
        out = f"[WORLD_STATE: {' | '.join(parts)}]"
        return out[:max_chars]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "current_state": self.current_state,
            "verified_slots": dict(self.verified_slots),
            "applied_rule_ids": list(self.applied_rule_ids),
            "recent_tools": list(self.recent_tools[-6:]),
            "turn_count": self.turn_count,
        }


@dataclass
class ToolVerificationDecision:
    decision: str  # "allow" | "rewrite" | "redirect" | "block"
    original_tool: str
    tool_name: str
    params: Dict[str, Any]
    block_payload: Optional[Dict[str, Any]] = None
    matched_rule_ids: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorldModelConfig:
    enabled: bool = True
    store_path: str = ""
    max_prompt_rules: int = 4
    max_prompt_chars: int = 520
    max_total_rules: int = 64
    auto_compress_escalations: bool = True
    auto_promote_human_rules: bool = True
    auto_promote_llm_rules: bool = False
    corroboration_threshold: int = 2
    demote_min_hits: int = 4
    demote_max_failure_rate: float = 0.60
    compiler_model: str = "gemini-3.5-flash-lite"
    compiler_api_key_env: str = "GEMINI_API_KEY"
    compiler_timeout_s: float = 15.0
    seed_rules: List[Dict[str, Any]] = field(default_factory=list)
    transitions: List[Dict[str, Any]] = field(default_factory=list)


# Built-in domain seed rules (applied ONLY if not explicitly supplied and not already in store)
DEFAULT_PROFILE_SEEDS: Dict[str, Dict[str, Any]] = {
    "cloud_voice_assistant": {
        "seed_rules": [
            {
                "rule_id": "SWM-SEED-FUTURE-SEARCH",
                "kind": "tool_redirect",
                "status": "active",
                "confidence": 0.92,
                "source": "seed",
                "applies_to_tools": ["world_fact"],
                "trigger_patterns": [
                    r"\b(next election|upcoming election|future|schedule|when is the next|family|wife|husband|children|parents|son|daughter|net worth|salary|biography|personal life)\b",
                ],
                "instruction": "Use web_search instead of world_fact for upcoming/future schedules, elections, or personal family details.",
                "action": {
                    "op": "redirect_tool",
                    "to_tool": "web_search",
                    "param_map": {"query": "query"},
                },
            },
            {
                "rule_id": "SWM-SEED-DETAILED-ESCALATE",
                "kind": "tool_redirect",
                "status": "active",
                "confidence": 0.93,
                "source": "seed",
                "applies_to_tools": ["world_fact", "web_search"],
                "trigger_patterns": [
                    r"\b(before\s+[a-z]+|after\s+[a-z]+|preceded|predecessor of|succeeded|successor of|in\s+(?:19|20)\d{2}|between\s+(?:19|20)\d{2}|timeline|why did|how many|difference between)\b",
                ],
                "instruction": "Route historical, relational ('before/after <Name>'), and multi-hop factual queries to escalate for Google-Search-grounded reasoning.",
                "action": {
                    "op": "redirect_tool",
                    "to_tool": "escalate",
                    "param_map": {"query": "question"},
                    "extra_params": {"reason": "detailed_historical_query"},
                },
            },
            {
                "rule_id": "SWM-SEED-INCUMBENT-FASTPATH",
                "kind": "tool_redirect",
                "status": "active",
                "confidence": 0.91,
                "source": "seed",
                "applies_to_tools": ["web_search"],
                "trigger_patterns": [
                    r"\b(current|present|incumbent)\s+(prime minister|chief minister|president|governor|chancellor|ceo|mayor|monarch)\b",
                ],
                "instruction": "Use fast structured world_fact instead of web_search for current officeholders and CEOs.",
                "action": {
                    "op": "redirect_tool",
                    "to_tool": "world_fact",
                    "param_map": {"query": "query"},
                },
            },
            {
                "rule_id": "SWM-SEED-NO-FACT-TOOLSEARCH",
                "kind": "policy",
                "status": "active",
                "confidence": 0.90,
                "source": "seed",
                "applies_to_tools": ["world_fact", "tool_search"],
                "trigger_patterns": [],
                "instruction": "Preserve exact names, years, and qualifiers like 'before <Name>' in queries—never rewrite them to 'current ...'; use escalate for detailed historical questions.",
                "action": {},
            },
        ],
        "transitions": [
            {"from_state": "*", "event": "tool:world_fact:ok", "to_state": "fact_grounded", "sets_slots": ["last_fact_grounded"]},
            {"from_state": "*", "event": "tool:web_search:ok", "to_state": "web_grounded", "sets_slots": ["last_web_grounded"]},
            {"from_state": "*", "event": "tool:escalate:ok", "to_state": "escalated_resolved", "sets_slots": ["last_escalated_ok"]},
            {"from_state": "*", "event": "tool:escalate_human:ok", "to_state": "awaiting_human", "sets_slots": ["human_ticket_open"]},
        ],
    },
    "freight_dispatch": {
        "seed_rules": [
            {
                "rule_id": "SWM-SEED-FREIGHT-WEBSEARCH-LOADS",
                "kind": "tool_redirect",
                "status": "active",
                "confidence": 0.96,
                "source": "seed",
                "applies_to_tools": ["web_search", "world_fact"],
                "trigger_patterns": [
                    r"\b(?:loads?|freight|reefer|flatbed|dry\s+van|truck(?:ing)?|lane|haul(?:ing)?|broker)\b",
                ],
                "instruction": "In freight dispatch mode, redirect load/freight lookup queries from web_search/world_fact to find_loads.",
                "action": {"op": "redirect_tool", "to_tool": "find_loads"},
            },
            {
                "rule_id": "SWM-SEED-FREIGHT-WEBSEARCH-ESCALATE",
                "kind": "tool_redirect",
                "status": "active",
                "confidence": 0.88,
                "source": "seed",
                "applies_to_tools": ["web_search", "world_fact"],
                "trigger_patterns": [],
                "instruction": "When web_search/world_fact is unavailable in freight dispatch mode, redirect non-freight knowledge queries to escalate.",
                "action": {"op": "redirect_tool", "to_tool": "escalate", "param_map": {"query": "question"}},
            },
            {
                "rule_id": "SWM-SEED-BOOK-CONFIRM",
                "kind": "precondition",
                "status": "active",
                "confidence": 0.98,
                "source": "seed",
                "applies_to_tools": ["book_load"],
                "trigger_patterns": [],
                "instruction": "Before booking a load, require an explicit server-verified driver confirmation turn (cannot be bypassed by model-generated args).",
                "action": {
                    "op": "require_slot",
                    "slot": "driver_confirmed",
                    "ask_user": "Just to be sure, should I go ahead and book load {load_id} for you?",
                },
            },
            {
                "rule_id": "SWM-SEED-SHIPMENT-ID-NORM",
                "kind": "param_transform",
                "status": "active",
                "confidence": 0.90,
                "source": "seed",
                "applies_to_tools": ["check_order_status"],
                "trigger_patterns": [],
                "instruction": "Normalize shipment IDs by stripping spaces and uppercasing before calling check_order_status.",
                "action": {
                    "op": "param_transform",
                    "field": "shipment_id",
                    "transform": "uppercase_compact",
                },
            },
        ],
        "transitions": [
            {"from_state": "*", "event": "tool:find_loads:ok", "to_state": "loads_quoted", "sets_slots": ["load_searched"]},
            {"from_state": "*", "event": "tool:estimate_route:ok", "to_state": "route_checked", "sets_slots": ["route_checked"]},
            {"from_state": "*", "event": "tool:book_load:ok", "to_state": "load_booked", "sets_slots": ["load_booked"]},
        ],
    },
    "instore_edge_screen": {
        "seed_rules": [
            {
                "rule_id": "SWM-SEED-SKU-NORM",
                "kind": "param_transform",
                "status": "active",
                "confidence": 0.92,
                "source": "seed",
                "applies_to_tools": ["check_store_inventory"],
                "trigger_patterns": [],
                "instruction": "Normalize SKU codes to uppercase without spaces before calling check_store_inventory.",
                "action": {
                    "op": "param_transform",
                    "field": "sku",
                    "transform": "uppercase_compact",
                },
            },
        ],
        "transitions": [
            {"from_state": "*", "event": "tool:search_catalog:ok", "to_state": "catalog_shown", "sets_slots": ["catalog_searched"]},
            {"from_state": "*", "event": "tool:check_store_inventory:ok", "to_state": "inventory_checked", "sets_slots": ["sku_checked"]},
            {"from_state": "*", "event": "tool:navigate_screen:ok", "to_state": "screen_navigated", "sets_slots": ["screen_active"]},
        ],
    },
}


def parse_world_model_config(data: Optional[Dict[str, Any]]) -> WorldModelConfig:
    """Parse an optional `world_model:` YAML/JSON dict into a typed `WorldModelConfig`."""
    if not isinstance(data, dict):
        return WorldModelConfig()
    return WorldModelConfig(
        enabled=bool(data.get("enabled", True)),
        store_path=str(data.get("store_path", "")).strip(),
        max_prompt_rules=max(1, int(data.get("max_prompt_rules", 4))),
        max_prompt_chars=max(120, int(data.get("max_prompt_chars", 520))),
        max_total_rules=max(8, int(data.get("max_total_rules", 64))),
        auto_compress_escalations=bool(data.get("auto_compress_escalations", True)),
        auto_promote_human_rules=bool(data.get("auto_promote_human_rules", True)),
        auto_promote_llm_rules=bool(data.get("auto_promote_llm_rules", False)),
        corroboration_threshold=max(1, int(data.get("corroboration_threshold", 2))),
        demote_min_hits=max(2, int(data.get("demote_min_hits", 4))),
        demote_max_failure_rate=float(data.get("demote_max_failure_rate", 0.60)),
        compiler_model=str(data.get("compiler_model", "gemini-3.5-flash-lite")).strip() or "gemini-3.5-flash-lite",
        compiler_api_key_env=str(data.get("compiler_api_key_env", "GEMINI_API_KEY")).strip() or "GEMINI_API_KEY",
        compiler_timeout_s=float(data.get("compiler_timeout_s", 15.0)),
        seed_rules=[dict(r) for r in (data.get("seed_rules") or []) if isinstance(r, dict)],
        transitions=[dict(t) for t in (data.get("transitions") or []) if isinstance(t, dict)],
    )


def _interpolate_msg(template: str, params: Dict[str, Any]) -> str:
    def _rep(m: re.Match[str]) -> str:
        k = m.group(1)
        v = params.get(k)
        return str(v) if v is not None and str(v).strip() else k

    return re.sub(r"\{([a-zA-Z0-9_]+)\}", _rep, str(template or ""))


def _apply_param_transform(val: Any, action: Dict[str, Any]) -> Any:
    if val is None:
        if action.get("transform") == "set_default":
            return action.get("value")
        return val
    s = str(val)
    op = str(action.get("transform") or "").strip().lower()
    if op == "strip_prefix":
        pref = str(action.get("prefix") or "")
        if pref and s.lower().startswith(pref.lower()):
            return s[len(pref) :].strip()
        return s
    if op == "add_prefix":
        pref = str(action.get("prefix") or "")
        if pref and not s.lower().startswith(pref.lower()):
            return f"{pref}{s}"
        return s
    if op == "uppercase":
        return s.upper()
    if op == "lowercase":
        return s.lower()
    if op == "uppercase_compact":
        return re.sub(r"\s+", "", s).upper()
    if op == "strip_chars":
        chars = str(action.get("chars") or "# ")
        return s.strip(chars)
    if op == "regex_sub":
        pat = str(action.get("pattern") or "")
        repl = str(action.get("replacement") or "")
        if pat:
            try:
                return re.sub(pat, repl, s)
            except re.error:
                return s
    if op == "set_default":
        return s if s.strip() else action.get("value", s)
    if op == "replace_alias":
        aliases = action.get("aliases")
        if isinstance(aliases, str):
            aliases = [aliases]
        alias_list = [str(a).strip() for a in (aliases or []) if str(a).strip()]
        if not alias_list and action.get("alias"):
            alias_list = [str(action.get("alias")).strip()]
        target = str(action.get("value") or "").strip()
        if not alias_list or not target:
            return val
        s_clean = s.strip()
        for al in alias_list:
            if s_clean.lower() == al.lower():
                return target
        # Also substitute whole-word alias phrases inside natural queries (e.g. "weather at home")
        out_s = s
        for al in alias_list:
            out_s = re.sub(rf"\b{re.escape(al)}\b", target, out_s, flags=re.IGNORECASE)
        return out_s
    return val


_DEICTIC_LOC_RE = re.compile(
    r"^\s*(?:there|here|that\s+(?:city|place|town|location|country|state)|same\s+(?:city|place|location)|current\s+city)\s*$",
    re.IGNORECASE,
)
_DEICTIC_QUERY_RE = re.compile(
    r"\b(?:there|that\s+(?:city|state|country|place)|same\s+(?:city|state|country))\b",
    re.IGNORECASE,
)
_HOME_ALIAS_RE = re.compile(
    r"\b(?:my\s+home(?:\s+city|\s+town|\s+location)?\s+is|i\s+live\s+in|i'?m\s+(?:based\s+)?in|when\s+i\s+say\s+home(?:[\s,]+(?:check|use|i\s+mean))?)\s+([A-Z][A-Za-z.\s]{1,28}?)(?=\s*(?:[.,!?]|$|\b(?:please|now|always|and|so)\b))",
    re.IGNORECASE,
)
_OFFICE_ALIAS_RE = re.compile(
    r"\b(?:my\s+(?:office|work(?:place)?)\s+(?:is\s+in|city\s+is|is)|i\s+work\s+in|when\s+i\s+say\s+(?:office|work)(?:[\s,]+(?:check|use|i\s+mean))?)\s+([A-Z][A-Za-z.\s]{1,28}?)(?=\s*(?:[.,!?]|$|\b(?:please|now|always|and|so)\b))",
    re.IGNORECASE,
)
_CUSTOM_ALIAS_RE = re.compile(
    r"\b(?:when\s+i\s+say|remember(?:\s+that)?)\s+[\"']?([A-Za-z][A-Za-z0-9\s]{1,20}?)[\"']?\s+(?:i\s+mean|means|is|check)\s+[\"']?([A-Za-z][A-Za-z0-9.\s]{1,28}?)[\"']?(?=\s*(?:[.,!?]|$))",
    re.IGNORECASE,
)
_UNIT_PREF_RE = re.compile(
    r"\b(?:always\s+(?:use|give|report|show)|prefer|switch\s+to|in)\s+(?:temperatures?\s+in\s+)?(celsius|fahrenheit)\b",
    re.IGNORECASE,
)
_BREVITY_PREF_RE = re.compile(
    r"\b(?:always\s+(?:keep|make)\s+(?:answers|replies|responses)\s+(?:short|brief|concise|under\s+one\s+sentence)|be\s+(?:more\s+)?concise)\b",
    re.IGNORECASE,
)


def _sanitize_scope_id(scope_id: Optional[str]) -> str:
    raw = str(scope_id or "").strip()
    if not raw:
        return ""
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("._-")
    return safe[:64]


class SymbolicWorldModel:
    """Persistent, compressive, inspectable Symbolic World Model for a voice agent profile."""

    def __init__(
        self,
        profile: str = "cloud_voice_assistant",
        config: Optional[WorldModelConfig] = None,
        *,
        scope_id: Optional[str] = None,
        store_path: Optional[str | Path] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.profile = str(profile or "default").strip() or "default"
        self.scope_id = _sanitize_scope_id(scope_id)
        self.config = config or WorldModelConfig()
        norm_model, _ = normalize_escalation_model(self.config.compiler_model)
        self.config.compiler_model = norm_model
        self.on_event = on_event

        resolved_path = store_path or self.config.store_path
        if resolved_path:
            p = Path(resolved_path)
            base_p = p if p.is_absolute() else (REPO_ROOT / p)
            if self.scope_id and not store_path:
                self.store_path = base_p.parent / "sessions" / f"{base_p.stem}__{self.scope_id}.json"
            else:
                self.store_path = base_p
        else:
            safe_prof = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.profile)
            if self.scope_id:
                self.store_path = DEFAULT_WORLD_MODELS_DIR / "sessions" / f"{safe_prof}__{self.scope_id}.json"
            else:
                self.store_path = DEFAULT_WORLD_MODELS_DIR / f"{safe_prof}.json"

        self._lock = threading.RLock()
        self._rules: Dict[str, SymbolicRule] = {}
        self._transitions: List[StateTransition] = []
        self._compiled_episodes: int = 0
        self._last_compiled_at: Optional[float] = None
        self._http = http_client or httpx.Client(
            timeout=self.config.compiler_timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "Gemma4-VoiceAgent-v12/1.0"},
        )

        self._load_or_bootstrap()

    # ── Persistence & Bootstrapping ──────────────────────────────────────────

    def _emit_event(self, kind: str, payload: Dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(kind, payload)
            except Exception:
                pass

    def _load_or_bootstrap(self) -> None:
        loaded_from_disk = False
        if self.store_path.exists():
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for rdict in raw.get("rules") or []:
                        if isinstance(rdict, dict):
                            r = SymbolicRule.from_dict(rdict, default_profile=self.profile)
                            self._rules[r.rule_id] = r
                    for tdict in raw.get("transitions") or []:
                        if isinstance(tdict, dict):
                            self._transitions.append(StateTransition.from_dict(tdict))
                    self._compiled_episodes = int(raw.get("compiled_episodes", 0))
                    self._last_compiled_at = raw.get("last_compiled_at")
                    loaded_from_disk = True
            except Exception as exc:
                print(f"[WorldModel] Failed to load {self.store_path} ({exc}); bootstrapping seeds.", flush=True)

        # Ensure configured YAML seed_rules (or built-in profile defaults) exist without duplicating
        default_seeds = DEFAULT_PROFILE_SEEDS.get(self.profile) or DEFAULT_PROFILE_SEEDS.get("cloud_voice_assistant", {})
        seed_rules = self.config.seed_rules if self.config.seed_rules else list(default_seeds.get("seed_rules") or [])
        seed_trans = self.config.transitions if self.config.transitions else list(default_seeds.get("transitions") or [])

        changed = False
        existing_sigs = {r.signature for r in self._rules.values()}
        for sd in seed_rules:
            r = SymbolicRule.from_dict({**sd, "profile": self.profile, "source": sd.get("source", "seed")}, default_profile=self.profile)
            if r.rule_id not in self._rules and r.signature not in existing_sigs:
                self._rules[r.rule_id] = r
                existing_sigs.add(r.signature)
                changed = True

        existing_tr = {(t.from_state, t.event, t.to_state) for t in self._transitions}
        for td in seed_trans:
            tr = StateTransition.from_dict(td)
            key = (tr.from_state, tr.event, tr.to_state)
            if key not in existing_tr:
                self._transitions.append(tr)
                existing_tr.add(key)
                changed = True

        if changed or not loaded_from_disk:
            self.save()

    def save(self) -> None:
        with self._lock:
            payload = {
                "schema_version": 1,
                "profile": self.profile,
                "scope_id": self.scope_id or None,
                "compiled_episodes": self._compiled_episodes,
                "last_compiled_at": self._last_compiled_at,
                "updated_at": time.time(),
                "rules": [r.to_dict() for r in self._rules.values()],
                "transitions": [t.to_dict() for t in self._transitions],
            }
            try:
                self.store_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.store_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_path, self.store_path)
            except Exception as exc:
                print(f"[WorldModel] Save warning ({self.store_path}): {exc}", flush=True)

    # ── Fast Live Execution Layer (<1 ms Deterministic Pre-Tool Verifier) ────

    def verify_and_transform_tool_call(
        self,
        tool_name: str,
        params: Optional[Dict[str, Any]],
        *,
        session_state: Optional[SessionWorldState] = None,
        available_tools: Optional[Iterable[str]] = None,
    ) -> ToolVerificationDecision:
        """Deterministically evaluate active symbolic rules BEFORE executing a tool (<1 ms).

        Execution order:
          1. `param_transform`: normalize/rewrite arguments (e.g. strip prefix, uppercase SKU/ID).
          2. `tool_redirect`: redirect misrouted tool calls (e.g. future election query on `world_fact` -> `web_search`).
          3. `precondition`: enforce required slots or confirmation gates before mutating tools.
        """
        cur_tool = str(tool_name or "").strip()
        cur_params: Dict[str, Any] = dict(params or {})
        avail_set = set(available_tools) if available_tools is not None else None
        matched_ids: List[str] = []
        notes: List[str] = []
        decision = "allow"

        if not self.config.enabled or not cur_tool:
            return ToolVerificationDecision(
                decision="allow",
                original_tool=cur_tool,
                tool_name=cur_tool,
                params=cur_params,
            )

        # 0. High-ROI <0.1 ms deterministic cross-turn slot carryover ("there" / "here" / "that city" -> last_location)
        if session_state is not None and session_state.verified_slots:
            last_loc = str(session_state.verified_slots.get("last_location") or "").strip()
            last_reg = str(session_state.verified_slots.get("last_region") or "").strip()
            if cur_tool == "check_weather" and last_loc:
                loc_val = str(cur_params.get("location") or "").strip()
                if not loc_val or _DEICTIC_LOC_RE.match(loc_val):
                    cur_params["location"] = last_loc
                    matched_ids.append("SWM-SLOT-CARRYOVER")
                    notes.append(f"slot carryover: location {loc_val or '(empty)'!r} -> {last_loc!r}")
                    decision = "rewrite"
            elif cur_tool == "get_time" and last_loc:
                tz_val = str(cur_params.get("timezone") or "").strip()
                if _DEICTIC_LOC_RE.match(tz_val):
                    cur_params["timezone"] = last_loc
                    matched_ids.append("SWM-SLOT-CARRYOVER")
                    notes.append(f"slot carryover: timezone {tz_val!r} -> {last_loc!r}")
                    decision = "rewrite"
            elif cur_tool in ("world_fact", "web_search") and (last_reg or last_loc):
                q_val = str(cur_params.get("query") or "").strip()
                if q_val and _DEICTIC_QUERY_RE.search(q_val):
                    # "Chief Minister there" -> prefer state/region if available, else last_location
                    prefer_reg = bool(re.search(r"\b(?:chief\s+minister|governor|state|capital)\b", q_val, re.IGNORECASE))
                    target_place = (last_reg if (prefer_reg and last_reg) else (last_loc or last_reg))
                    new_q = _DEICTIC_QUERY_RE.sub(f"of {target_place}", q_val)
                    new_q = re.sub(r"\bof\s+of\b", "of", new_q, flags=re.IGNORECASE)
                    if new_q != q_val:
                        cur_params["query"] = new_q
                        matched_ids.append("SWM-SLOT-CARRYOVER")
                        notes.append(f"slot carryover: query -> {new_q!r}")
                        decision = "rewrite"

        with self._lock:
            active_rules = [r for r in self._rules.values() if r.status == "active"]

        # Sort deterministically: transforms first, redirects second, preconditions third
        order_rank = {"param_transform": 0, "tool_redirect": 1, "precondition": 2}
        exec_rules = [r for r in active_rules if r.kind in order_rank]
        exec_rules.sort(key=lambda r: (order_rank[r.kind], -r.confidence, r.rule_id))

        def _matches_rule(rule: SymbolicRule, tname: str, pdict: Dict[str, Any]) -> bool:
            if rule.applies_to_tools and tname not in rule.applies_to_tools:
                return False
            if not rule.trigger_patterns:
                return True
            haystack = " ".join(f"{k}:{v}" for k, v in pdict.items() if v is not None)
            return any(_safe_regex_search(pat, haystack) for pat in rule.trigger_patterns)

        redirected_once = False
        for rule in exec_rules:
            if not _matches_rule(rule, cur_tool, cur_params):
                continue
            act = rule.action or {}
            op = str(act.get("op") or "").strip().lower()

            if rule.kind == "param_transform" and op == "param_transform":
                fld = str(act.get("field") or "").strip()
                xform = str(act.get("transform") or "").strip().lower()
                target_fields: List[str] = []
                if xform == "replace_alias" and (fld in ("*", "") or fld not in cur_params):
                    for cand_f in ("location", "timezone", "query", "topic"):
                        if cand_f in cur_params:
                            target_fields.append(cand_f)
                elif fld and (fld in cur_params or xform == "set_default"):
                    target_fields.append(fld)
                for tf in target_fields:
                    old_val = cur_params.get(tf)
                    new_val = _apply_param_transform(old_val, act)
                    if new_val != old_val:
                        cur_params[tf] = new_val
                        matched_ids.append(rule.rule_id)
                        notes.append(f"{rule.rule_id}: {old_val!r} -> {new_val!r}")
                        if decision == "allow":
                            decision = "rewrite"

            elif rule.kind == "tool_redirect" and op == "redirect_tool" and not redirected_once:
                target_tool = str(act.get("to_tool") or "").strip()
                if target_tool and target_tool != cur_tool and (avail_set is None or target_tool in avail_set):
                    pmap = act.get("param_map")
                    if isinstance(pmap, dict) and pmap:
                        new_p: Dict[str, Any] = {}
                        for src_k, dst_k in pmap.items():
                            if src_k in cur_params:
                                new_p[str(dst_k)] = cur_params[src_k]
                        for k, v in cur_params.items():
                            if k not in pmap and k not in new_p:
                                new_p[k] = v
                    else:
                        new_p = dict(cur_params)
                    for ek, ev in (act.get("extra_params") or {}).items():
                        new_p.setdefault(str(ek), ev)
                    # Safety guard: ensure known built-in target tools always receive their canonical primary param!
                    if target_tool == "find_loads" and not (new_p.get("origin") or new_p.get("destination")):
                        q_str = str(
                            cur_params.get("query")
                            or cur_params.get("question")
                            or cur_params.get("topic")
                            or ""
                        ).strip()
                        parsed_fl: Dict[str, Any] = {}
                        if q_str:
                            m_lane = re.search(
                                r"\bfrom\s+([A-Za-z][A-Za-z\s]{1,24}?)\s+to\s+([A-Za-z][A-Za-z\s]{1,24}?)(?:\s+(?:flatbed|reefer|dry\s+van|loads?|freight)\b|[.,!?]|$)",
                                q_str,
                                re.IGNORECASE,
                            )
                            if m_lane:
                                parsed_fl["origin"] = m_lane.group(1).strip()
                                parsed_fl["destination"] = m_lane.group(2).strip()
                            else:
                                m_to = re.search(
                                    r"\bto\s+([A-Za-z][A-Za-z\s]{1,24}?)(?:\s+(?:flatbed|reefer|dry\s+van|loads?|freight)\b|[.,!?]|$)",
                                    q_str,
                                    re.IGNORECASE,
                                )
                                if m_to:
                                    parsed_fl["destination"] = m_to.group(1).strip()
                                m_from = re.search(
                                    r"\bfrom\s+([A-Za-z][A-Za-z\s]{1,24}?)(?:\s+(?:flatbed|reefer|dry\s+van|loads?|freight)\b|[.,!?]|$)",
                                    q_str,
                                    re.IGNORECASE,
                                )
                                if m_from:
                                    parsed_fl["origin"] = m_from.group(1).strip()
                            m_eq = re.search(r"\b(flatbed|reefer|dry\s+van)\b", q_str, re.IGNORECASE)
                            if m_eq:
                                parsed_fl["equipment"] = m_eq.group(1).lower()
                        new_p = parsed_fl
                    else:
                        canon_k = _CANONICAL_TOOL_PRIMARY_PARAM.get(target_tool)
                        if canon_k and canon_k not in new_p:
                            fallback_val = (
                                cur_params.get(canon_k)
                                or cur_params.get("query")
                                or cur_params.get("question")
                                or cur_params.get("topic")
                                or next((v for v in new_p.values() if isinstance(v, str) and v.strip()), None)
                            )
                            if fallback_val is not None:
                                new_p = {canon_k: fallback_val, **{k: v for k, v in new_p.items() if k not in ("user_query", "original_query")}}
                    old_t = cur_tool
                    cur_tool = target_tool
                    cur_params = new_p
                    matched_ids.append(rule.rule_id)
                    notes.append(f"{rule.rule_id}: redirected {old_t} -> {target_tool}")
                    decision = "redirect"
                    redirected_once = True

            elif rule.kind == "precondition":
                if op == "require_slot":
                    req_slot = str(act.get("slot") or "").strip()
                    if req_slot and (session_state is None or not session_state.has_slot(req_slot)):
                        ask_msg = _interpolate_msg(
                            act.get("ask_user") or f"Please complete {req_slot} before running {cur_tool}.",
                            cur_params,
                        )
                        if session_state is not None:
                            session_state.set_slot("pending_confirm_slot", req_slot)
                        matched_ids.append(rule.rule_id)
                        notes.append(f"{rule.rule_id}: blocked {cur_tool} (missing slot '{req_slot}')")
                        self._bump_rule_hits(matched_ids)
                        return ToolVerificationDecision(
                            decision="block",
                            original_tool=tool_name,
                            tool_name=cur_tool,
                            params=cur_params,
                            block_payload={
                                "needs_confirmation": True,
                                "blocked_by_world_model": True,
                                "rule_id": rule.rule_id,
                                "missing_slot": req_slot,
                                "tool": cur_tool,
                                "ask_user": ask_msg,
                            },
                            matched_rule_ids=matched_ids,
                            notes=notes,
                        )
                elif op == "require_param_truthy":
                    req_p = str(act.get("param") or "confirmed").strip()
                    if not bool(cur_params.get(req_p, False)):
                        ask_msg = _interpolate_msg(
                            act.get("ask_user") or f"Please confirm before I run {cur_tool}.",
                            cur_params,
                        )
                        matched_ids.append(rule.rule_id)
                        notes.append(f"{rule.rule_id}: blocked {cur_tool} (requires '{req_p}=true')")
                        self._bump_rule_hits(matched_ids)
                        return ToolVerificationDecision(
                            decision="block",
                            original_tool=tool_name,
                            tool_name=cur_tool,
                            params=cur_params,
                            block_payload={
                                "needs_confirmation": True,
                                "blocked_by_world_model": True,
                                "rule_id": rule.rule_id,
                                "required_param": req_p,
                                "tool": cur_tool,
                                "params": cur_params,
                                "ask_user": ask_msg,
                            },
                            matched_rule_ids=matched_ids,
                            notes=notes,
                        )

        if matched_ids:
            self._bump_rule_hits(matched_ids)
        return ToolVerificationDecision(
            decision=decision,
            original_tool=tool_name,
            tool_name=cur_tool,
            params=cur_params,
            matched_rule_ids=matched_ids,
            notes=notes,
        )

    def _bump_rule_hits(self, rule_ids: Sequence[str]) -> None:
        if not rule_ids:
            return
        now = time.time()
        with self._lock:
            for rid in rule_ids:
                r = self._rules.get(rid)
                if r is not None:
                    r.hits += 1
                    r.updated_at = now

    # ── Explicit Session State Machine & Outcome Feedback ────────────────────

    def observe_tool_result(
        self,
        tool_name: str,
        payload: Any,
        *,
        session_state: Optional[SessionWorldState] = None,
        applied_rule_ids: Sequence[str] = (),
    ) -> None:
        """Update session symbolic state via transitions + record hit/success/fail on applied rules."""
        ok = True
        if isinstance(payload, dict):
            if payload.get("error") or payload.get("found") is False or payload.get("status") == "failed":
                ok = False

        event_name = f"tool:{tool_name}:{'ok' if ok else 'fail'}"
        if session_state is not None:
            session_state.record_tool_event(tool_name, ok, applied_rule_ids)
            # Extract live cross-turn entity & location slots for <0.1 ms deictic carryover
            if ok and isinstance(payload, dict):
                if tool_name == "check_weather":
                    loc_full = str(payload.get("location") or "").strip()
                    if loc_full:
                        parts = [p.strip() for p in loc_full.split(",") if p.strip()]
                        session_state.set_slot("last_location", parts[0])
                        if len(parts) >= 2:
                            session_state.set_slot("last_region", parts[1])
                elif tool_name == "get_time":
                    loc_t = str(payload.get("location") or payload.get("timezone") or "").strip()
                    if loc_t and loc_t.lower() not in ("local", "utc"):
                        session_state.set_slot("last_location", loc_t.split("/")[-1].replace("_", " "))
                elif tool_name == "world_fact":
                    q_f = str(payload.get("query") or "").strip()
                    if q_f:
                        session_state.set_slot("last_fact_query", q_f[:80])
                        m_of = re.search(r"\bof\s+(?:the\s+)?([A-Za-z][A-Za-z.\s]{1,30})$", q_f, re.IGNORECASE)
                        if m_of:
                            session_state.set_slot("last_region", m_of.group(1).strip())
                elif tool_name in ("find_loads", "book_load"):
                    if payload.get("origin"):
                        session_state.set_slot("last_origin", str(payload["origin"]))
                    if payload.get("destination"):
                        session_state.set_slot("last_destination", str(payload["destination"]))
                    if payload.get("load_id"):
                        session_state.set_slot("last_load_id", str(payload["load_id"]))
                    if tool_name == "book_load":
                        # One-shot confirmation: consume `driver_confirmed` so subsequent bookings re-confirm
                        session_state.verified_slots.pop("driver_confirmed", None)
                        session_state.verified_slots.pop("pending_confirm_slot", None)
            with self._lock:
                for tr in self._transitions:
                    if tr.event == event_name and (tr.from_state == "*" or tr.from_state == session_state.current_state):
                        session_state.current_state = tr.to_state
                        for sl in tr.sets_slots:
                            session_state.set_slot(sl, True)
                        break

        if applied_rule_ids:
            self.record_outcome(applied_rule_ids, success=ok)

    # ── High-ROI Local Zero-API Learning (Voice-Taught Rules & Corrections) ──

    def learn_from_user_utterance(
        self,
        utterance: str,
        *,
        session_state: Optional[SessionWorldState] = None,
    ) -> List[Dict[str, Any]]:
        """Extract & persist high-ROI personal alias/preference rules locally (<1 ms, zero cloud API).

        Supports spoken directives like:
          - "Remember my home city is Chennai" / "I live in Chennai" / "When I say home check Chennai"
          - "My office is in Bengaluru" / "When I say work check Bengaluru"
          - "When I say Madras I mean Chennai"
          - "Always use Fahrenheit" / "Always give temperatures in Celsius"
          - "Always keep answers short"
        """
        if not self.config.enabled:
            return []
        txt = " ".join(str(utterance or "").strip().split())
        if not txt:
            return []

        # 0. Server-owned explicit confirmation check (fulfills pending `require_slot` preconditions)
        if session_state is not None:
            pending_slot = str(session_state.verified_slots.get("pending_confirm_slot") or "").strip()
            if pending_slot:
                _CONFIRM_YES_RE = re.compile(
                    r"\b(?:yes|yeah|yep|yup|sure|confirm(?:ed)?|go\s+ahead|proceed|book\s+it|lock\s+it\s+in|do\s+it|approved?)\b|हाँ|हां|ஆமா|சரி",
                    re.IGNORECASE,
                )
                _CONFIRM_NO_RE = re.compile(
                    r"\b(?:no|nope|cancel|don'?t|stop|never\s*mind|wait|hold\s+on)\b|नहीं|मत|வேணாம்|வேண்டாம்",
                    re.IGNORECASE,
                )
                if _CONFIRM_NO_RE.search(txt):
                    session_state.verified_slots.pop("pending_confirm_slot", None)
                elif _CONFIRM_YES_RE.search(txt):
                    session_state.set_slot(pending_slot, True)
                    session_state.verified_slots.pop("pending_confirm_slot", None)

        if len(txt) < 8:
            return []

        learned: List[Dict[str, Any]] = []

        # 1. Home city alias -> deterministic pre-tool param_transform
        m_home = _HOME_ALIAS_RE.search(txt)
        if m_home:
            city = m_home.group(1).strip(" .,?!")
            if city and len(city) <= 32 and city.lower() not in ("here", "there", "home", "a", "the", "my"):
                rule, op = self.upsert_rule(
                    kind="param_transform",
                    instruction=f"When the user says 'home', resolve location to {city}.",
                    applies_to_tools=["check_weather", "get_time", "latest_news", "world_fact"],
                    trigger_patterns=[r"\b(home|my\s+home|my\s+city|my\s+hometown)\b"],
                    action={
                        "op": "param_transform",
                        "field": "location",
                        "transform": "replace_alias",
                        "aliases": ["my hometown", "my home", "my city", "home"],
                        "value": city,
                    },
                    source="user_taught",
                    status="active",
                    confidence=0.96,
                )
                if session_state is not None:
                    session_state.set_slot("home_city", city)
                learned.append({"op": op, "rule": rule.to_dict(), "summary": f"home → {city}"})

        # 2. Office / work city alias
        m_off = _OFFICE_ALIAS_RE.search(txt)
        if m_off:
            city = m_off.group(1).strip(" .,?!")
            if city and len(city) <= 32 and city.lower() not in ("here", "there", "office", "work", "a", "the"):
                rule, op = self.upsert_rule(
                    kind="param_transform",
                    instruction=f"When the user says 'office' or 'work', resolve location to {city}.",
                    applies_to_tools=["check_weather", "get_time", "latest_news"],
                    trigger_patterns=[r"\b(office|my\s+office|work|workplace)\b"],
                    action={
                        "op": "param_transform",
                        "field": "location",
                        "transform": "replace_alias",
                        "aliases": ["my office", "workplace", "office", "work"],
                        "value": city,
                    },
                    source="user_taught",
                    status="active",
                    confidence=0.96,
                )
                if session_state is not None:
                    session_state.set_slot("office_city", city)
                learned.append({"op": op, "rule": rule.to_dict(), "summary": f"office → {city}"})

        # 3. Generic spoken alias ("When I say Madras I mean Chennai")
        if not m_home and not m_off:
            m_cus = _CUSTOM_ALIAS_RE.search(txt)
            if m_cus:
                src_a = m_cus.group(1).strip(" .,?!")
                dst_a = m_cus.group(2).strip(" .,?!")
                if (
                    src_a
                    and dst_a
                    and src_a.lower() != dst_a.lower()
                    and len(src_a.split()) <= 3
                    and len(dst_a.split()) <= 4
                    and src_a.lower() not in ("it", "that", "this", "what", "who")
                ):
                    rule, op = self.upsert_rule(
                        kind="param_transform",
                        instruction=f"Resolve spoken alias '{src_a}' to '{dst_a}' before tool execution.",
                        applies_to_tools=["check_weather", "get_time", "world_fact", "web_search"],
                        trigger_patterns=[rf"\b{re.escape(src_a)}\b"],
                        action={
                            "op": "param_transform",
                            "field": "location",
                            "transform": "replace_alias",
                            "aliases": [src_a],
                            "value": dst_a,
                        },
                        source="user_taught",
                        status="active",
                        confidence=0.95,
                    )
                    learned.append({"op": op, "rule": rule.to_dict(), "summary": f"{src_a} → {dst_a}"})

        # 4. Temperature unit preference ("Always use Fahrenheit" / "Prefer Celsius")
        m_unit = _UNIT_PREF_RE.search(txt)
        if m_unit and re.search(r"\b(?:always|prefer|switch|remember)\b", txt, re.IGNORECASE):
            unit = m_unit.group(1).capitalize()
            rule, op = self.upsert_rule(
                kind="policy",
                instruction=f"Always report temperatures in {unit}.",
                applies_to_tools=["check_weather"],
                trigger_patterns=[],
                action={},
                source="user_taught",
                status="active",
                confidence=0.95,
            )
            if session_state is not None:
                session_state.set_slot("unit_pref", unit)
            learned.append({"op": op, "rule": rule.to_dict(), "summary": f"units → {unit}"})

        # 5. Concise style preference
        if _BREVITY_PREF_RE.search(txt):
            rule, op = self.upsert_rule(
                kind="policy",
                instruction="Keep spoken replies ultra-brief (at most one concise sentence).",
                applies_to_tools=[],
                trigger_patterns=[],
                action={},
                source="user_taught",
                status="active",
                confidence=0.94,
            )
            learned.append({"op": op, "rule": rule.to_dict(), "summary": "style → ultra-brief"})

        if learned:
            with self._lock:
                self._compiled_episodes += len(learned)
                self._last_compiled_at = time.time()
                self.save()
            self._emit_event(
                "world_model_rule_learned",
                {
                    "profile": self.profile,
                    "scope_id": self.scope_id or None,
                    "learned": learned,
                },
            )
        return learned

    def learn_from_tool_correction(
        self,
        *,
        old_tool: str,
        old_args: Dict[str, Any],
        new_tool: str,
        new_args: Dict[str, Any],
        heard_text: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Compile a local candidate rule from a mid-flight REPLACE_TOOL correction (zero API key!).

        For example, if the user repeatedly corrects a misheard location (`Cochi` -> `Kochi`) or
        redirects one tool to another, stores a `candidate` rule that auto-promotes on corroboration.
        """
        if not self.config.enabled:
            return None
        old_t = str(old_tool or "").strip()
        new_t = str(new_tool or "").strip()
        if not old_t or not new_t:
            return None

        # Case A: Same tool, corrected primary string param (e.g. phonetic/acoustic mishear)
        if old_t == new_t:
            for fld in ("location", "timezone", "query"):
                v_old = str((old_args or {}).get(fld) or "").strip()
                v_new = str((new_args or {}).get(fld) or "").strip()
                if (
                    v_old
                    and v_new
                    and v_old.lower() != v_new.lower()
                    and len(v_old) <= 28
                    and len(v_new) <= 28
                ):
                    # Only compile phonetic/near-spelling alias corrections (prevents mapping unrelated cities
                    # like "Chennai" -> "Kochi" when the user simply changed their mind!)
                    a_l, b_l = v_old.lower(), v_new.lower()
                    shared = sum(1 for ch in set(a_l) if ch in b_l)
                    sim = (2.0 * shared) / float(len(set(a_l)) + len(set(b_l)) + 1e-9)
                    if sim >= 0.65 and abs(len(a_l) - len(b_l)) <= 3:
                        rule, op = self.upsert_rule(
                            kind="param_transform",
                            instruction=f"Auto-correct '{v_old}' to '{v_new}' on {new_t}.{fld}.",
                            applies_to_tools=[new_t],
                            trigger_patterns=[rf"\b{re.escape(v_old)}\b"],
                            action={
                                "op": "param_transform",
                                "field": fld,
                                "transform": "replace_alias",
                                "aliases": [v_old],
                                "value": v_new,
                            },
                            source="tool_recovery",
                            status=None,  # enters as candidate -> promotes on 2nd corroboration!
                            confidence=0.72,
                        )
                        with self._lock:
                            self._compiled_episodes += 1
                            self._last_compiled_at = time.time()
                            self.save()
                        return {"op": op, "rule": rule.to_dict()}
            return None

        # Case B: User switched tools for the same query -> candidate tool_redirect
        q_hint = str((old_args or {}).get("query") or heard_text or "").strip()
        stop = {"what", "who", "when", "where", "which", "current", "the", "is", "of", "in", "for", "and", "instead", "meant", "wait"}
        kw = [w for w in _norm_tokens(q_hint) if w not in stop and len(w) >= 4][:3]
        if kw:
            pat = r"\b(" + "|".join(re.escape(w) for w in kw) + r")\b"
            rule, op = self.upsert_rule(
                kind="tool_redirect",
                instruction=f"Redirect {old_t} queries matching ({', '.join(kw)}) to {new_t}.",
                applies_to_tools=[old_t],
                trigger_patterns=[pat],
                action={"op": "redirect_tool", "to_tool": new_t},
                source="tool_recovery",
                status=None,
                confidence=0.70,
            )
            with self._lock:
                self._compiled_episodes += 1
                self._last_compiled_at = time.time()
                self.save()
            return {"op": op, "rule": rule.to_dict()}
        return None

    def record_outcome(self, rule_ids: Sequence[str], *, success: bool) -> List[str]:
        """Record success/failure feedback for applied rules and auto-demote harmful rules."""
        demoted: List[str] = []
        now = time.time()
        with self._lock:
            changed = False
            for rid in rule_ids:
                r = self._rules.get(rid)
                if r is None:
                    continue
                if success:
                    r.successes += 1
                    r.confidence = min(0.99, round(r.confidence + 0.02, 3))
                else:
                    r.failures += 1
                    r.confidence = max(0.10, round(r.confidence - 0.08, 3))
                    total = r.successes + r.failures
                    if (
                        r.status == "active"
                        and r.source != "seed"
                        and total >= self.config.demote_min_hits
                        and (r.failures / float(total)) >= self.config.demote_max_failure_rate
                    ):
                        r.status = "demoted"
                        demoted.append(r.rule_id)
                r.updated_at = now
                changed = True
            if changed:
                self.save()
        if demoted:
            self._emit_event("world_model_rules_demoted", {"profile": self.profile, "rule_ids": demoted})
        return demoted

    # ── Compact Prompt Projector (<= 130 tokens!) ────────────────────────────

    def render_prompt_context(
        self,
        *,
        query_hint: str = "",
        session_state: Optional[SessionWorldState] = None,
        max_rules: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> str:
        """Project ONLY top-K active policy/workflow/precondition rules into a lean prompt slice (budget-capped).

        Deterministic `tool_redirect` and `param_transform` rules execute silently in `<1 ms` inside
        `verify_and_transform_tool_call()`, so omitting them from the LLM prompt prevents biasing
        Gemma 4 E4B's v10 LoRA tool selection (e.g. away from `world_fact` toward `web_search`)!
        """
        if not self.config.enabled:
            return ""
        limit_n = max_rules if max_rules is not None else self.config.max_prompt_rules
        limit_c = max_chars if max_chars is not None else self.config.max_prompt_chars
        q_toks = _norm_tokens(query_hint)

        prompt_kinds = ("policy", "workflow_tip", "precondition")
        with self._lock:
            active = [
                r
                for r in self._rules.values()
                if r.status == "active" and r.instruction and r.kind in prompt_kinds
            ]

        if not active:
            return ""

        def _score(r: SymbolicRule) -> Tuple[float, float, int]:
            rel = 0.0
            if q_toks:
                rel = _jaccard(q_toks, _norm_tokens(r.instruction + " " + " ".join(r.applies_to_tools)))
            # Prefer explicit learned/human rules and higher confidence/success rate
            src_bonus = 0.15 if r.source in ("human_resolution", "user_taught") else (0.08 if r.source == "llm_escalation" else 0.0)
            return (round(rel + r.confidence + src_bonus, 4), r.success_rate, r.corroborations)

        ranked = sorted(active, key=_score, reverse=True)[:limit_n]
        lines: List[str] = ["Domain Rules (follow strictly):"]
        used = len(lines[0])
        for r in ranked:
            bullet = f"- {r.instruction}"
            if used + 1 + len(bullet) > limit_c:
                remaining = limit_c - used - 5
                if remaining >= 28:
                    lines.append(bullet[:remaining].rstrip() + "...")
                break
            lines.append(bullet)
            used += 1 + len(bullet)

        if len(lines) <= 1:
            return ""
        return "\n".join(lines)

    # ── Compressive Rule Upsert, Merge, Promote, Demote ──────────────────────

    def upsert_rule(
        self,
        *,
        kind: str,
        instruction: str,
        applies_to_tools: Optional[List[str]] = None,
        trigger_patterns: Optional[List[str]] = None,
        action: Optional[Dict[str, Any]] = None,
        source: str = "llm_escalation",
        status: Optional[str] = None,
        confidence: float = 0.72,
    ) -> Tuple[SymbolicRule, str]:
        """Insert or compressively merge a symbolic rule. Returns `(rule, op)` where op is 'created'|'merged'|'promoted'."""
        norm_kind = kind if kind in VALID_RULE_KINDS else "policy"
        tools_list = [str(t).strip() for t in (applies_to_tools or []) if str(t).strip()]
        pats_list = [str(p).strip() for p in (trigger_patterns or []) if str(p).strip()]
        act_dict = dict(action or {})
        clean_instr = " ".join(str(instruction or "").strip().split())[:200]
        if not clean_instr:
            raise ValueError("Rule instruction cannot be empty")

        sig = _canonical_signature(norm_kind, tools_list, act_dict, clean_instr, pats_list)
        now = time.time()

        with self._lock:
            # 1. Exact signature match OR high semantic token overlap on same kind+tools -> COMPRESS/MERGE!
            existing: Optional[SymbolicRule] = None
            for r in self._rules.values():
                if r.signature == sig:
                    existing = r
                    break
                if r.kind == norm_kind and set(r.applies_to_tools) == set(tools_list):
                    if _jaccard(_norm_tokens(r.instruction), _norm_tokens(clean_instr)) >= 0.62:
                        existing = r
                        break

            if existing is not None:
                op_result = "merged"
                existing.corroborations += 1
                existing.confidence = min(0.98, round(max(existing.confidence, confidence) + 0.08, 3))
                existing.updated_at = now
                for p in pats_list:
                    if p not in existing.trigger_patterns and len(existing.trigger_patterns) < 8:
                        existing.trigger_patterns.append(p)
                if not existing.action and act_dict:
                    existing.action = act_dict
                # Promote if corroborated enough OR explicitly active/human-verified
                should_promote = (
                    status == "active"
                    or (source == "human_resolution" and self.config.auto_promote_human_rules)
                    or (source == "user_taught")
                    or (existing.status == "candidate" and existing.corroborations >= self.config.corroboration_threshold)
                )
                if should_promote and existing.status != "active":
                    existing.status = "active"
                    op_result = "promoted"
                self.save()
                self._emit_event("world_model_updated", {"op": op_result, "profile": self.profile, "rule": existing.to_dict()})
                return existing, op_result

            # 2. Create new rule with voice-safe status policy
            if status in VALID_RULE_STATUSES:
                eff_status = str(status)
            elif source in ("user_taught", "seed"):
                eff_status = "active"
            elif source == "human_resolution":
                eff_status = "active" if self.config.auto_promote_human_rules else "candidate"
            else:
                eff_status = "active" if (self.config.auto_promote_llm_rules or self.config.corroboration_threshold <= 1) else "candidate"

            prefix = "SWM-HUM" if source == "human_resolution" else ("SWM-USR" if source == "user_taught" else "SWM-LRN")
            rid = f"{prefix}-{uuid.uuid4().hex[:6].upper()}"
            rule = SymbolicRule(
                rule_id=rid,
                profile=self.profile,
                kind=norm_kind,
                instruction=clean_instr,
                applies_to_tools=tools_list,
                trigger_patterns=pats_list,
                action=act_dict,
                status=eff_status,
                confidence=round(confidence, 3),
                corroborations=1,
                source=source,
                signature=sig,
                created_at=now,
                updated_at=now,
            )
            self._rules[rid] = rule
            self._enforce_compressive_cap_locked()
            self.save()

        self._emit_event("world_model_updated", {"op": "created", "profile": self.profile, "rule": rule.to_dict()})
        return rule, "created"

    def _enforce_compressive_cap_locked(self) -> None:
        """Keep the world model strictly compressive: never exceed `max_total_rules`."""
        cap = self.config.max_total_rules
        if len(self._rules) <= cap:
            return
        # Prune lowest-value demoted or uncorroborated candidate rules first (never prune seeds)
        victims = sorted(
            [r for r in self._rules.values() if r.source != "seed"],
            key=lambda r: (
                0 if r.status == "demoted" else (1 if r.status == "candidate" else 2),
                r.corroborations,
                r.confidence,
                r.updated_at,
            ),
        )
        while len(self._rules) > cap and victims:
            v = victims.pop(0)
            self._rules.pop(v.rule_id, None)

    def promote_rule(self, rule_id: str = "") -> Optional[SymbolicRule]:
        """Promote a candidate/demoted rule to `active`. If `rule_id` is empty, promotes most recent candidate."""
        with self._lock:
            target: Optional[SymbolicRule] = None
            if rule_id:
                target = self._rules.get(rule_id)
            else:
                cands = sorted(
                    [r for r in self._rules.values() if r.status == "candidate"],
                    key=lambda r: r.updated_at,
                    reverse=True,
                )
                target = cands[0] if cands else None
            if target is None:
                return None
            target.status = "active"
            target.confidence = max(target.confidence, 0.85)
            target.updated_at = time.time()
            self.save()
        self._emit_event("world_model_updated", {"op": "promoted", "profile": self.profile, "rule": target.to_dict()})
        return target

    def demote_or_delete_rule(self, rule_id: str, *, delete: bool = False) -> Optional[Dict[str, Any]]:
        with self._lock:
            rule = self._rules.get(rule_id)
            if rule is None:
                return None
            if delete:
                removed = self._rules.pop(rule_id)
                self.save()
                self._emit_event("world_model_updated", {"op": "deleted", "profile": self.profile, "rule_id": rule_id})
                return removed.to_dict()
            rule.status = "demoted"
            rule.updated_at = time.time()
            self.save()
            self._emit_event("world_model_updated", {"op": "demoted", "profile": self.profile, "rule": rule.to_dict()})
            return rule.to_dict()

    def list_rules(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._rules.values())
            if status:
                items = [r for r in items if r.status == status]
            items.sort(key=lambda r: (0 if r.status == "active" else (1 if r.status == "candidate" else 2), -r.confidence, -r.updated_at))
            return [r.to_dict() for r in items]

    def summary(self, session_state: Optional[SessionWorldState] = None) -> Dict[str, Any]:
        with self._lock:
            all_r = list(self._rules.values())
            active = [r for r in all_r if r.status == "active"]
            cands = [r for r in all_r if r.status == "candidate"]
            demoted = [r for r in all_r if r.status == "demoted"]
            total_hits = sum(r.hits for r in all_r)
        return {
            "enabled": self.config.enabled,
            "profile": self.profile,
            "scope_id": self.scope_id or None,
            "store_path": str(self.store_path),
            "compiler_model": self.config.compiler_model,
            "active_count": len(active),
            "learned_count": sum(1 for r in active if r.source != "seed"),
            "candidate_count": len(cands),
            "demoted_count": len(demoted),
            "total_rules": len(all_r),
            "total_rule_hits": total_hits,
            "compiled_episodes": self._compiled_episodes,
            "transitions_count": len(self._transitions),
            "session_state": session_state.to_dict() if session_state is not None else None,
            "active_rules": [r.to_dict() for r in active],
            "candidate_rules": [r.to_dict() for r in cands],
        }

    # ── Async Experience Compiler (Continual Learning -> Symbolic Rules) ─────

    def _resolve_compiler_api_key(self) -> str:
        env_name = self.config.compiler_api_key_env or "GEMINI_API_KEY"
        return os.environ.get(env_name, "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()

    def _heuristic_compile_episode(self, episode: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Deterministic offline fallback compiler when no API key is configured or API fails."""
        failed_tool = str(episode.get("failed_tool") or "").strip()
        user_query = str(episode.get("user_query") or episode.get("question") or "").strip()
        resolution = str(episode.get("resolution") or episode.get("answer") or "").strip()
        source = str(episode.get("source") or "llm_escalation").strip()
        reason = str(episode.get("reason") or "").strip()

        if not resolution:
            return None

        # Case 1: Human specialist explicitly gave an operational policy or workflow rule!
        if source == "human_resolution":
            low = resolution.lower()
            if any(k in low for k in ("always ", "never ", "must ", "confirm ", "policy", "require", "only ", "instead of", "use ", "strip ", "prefix")):
                tools = [failed_tool] if failed_tool else []
                return {
                    "op": "add_rule",
                    "kind": "policy",
                    "applies_to_tools": tools,
                    "trigger_patterns": [],
                    "instruction": resolution[:180],
                    "action": {},
                    "confidence": 0.90,
                }
            # Otherwise distill a concise domain guidance rule from the Q&A pair
            topic_words = _norm_tokens(user_query)[:6]
            pat = r"\b(" + "|".join(re.escape(w) for w in topic_words[:3]) + r")\b" if topic_words else ""
            return {
                "op": "add_rule",
                "kind": "policy",
                "applies_to_tools": [failed_tool] if failed_tool else [],
                "trigger_patterns": [pat] if pat else [],
                "instruction": f"When asked about {user_query[:65].strip('?.')}: {resolution[:115]}",
                "action": {},
                "confidence": 0.85,
            }

        # Case 2: `world_fact` failed/returned empty on a query that escalation solved -> redirect pattern to `web_search`!
        if failed_tool == "world_fact" or "empty_tool_result:world_fact" in reason:
            q_low = user_query.lower()
            stop = {"what", "who", "when", "where", "which", "current", "the", "is", "of", "in", "for", "and", "to", "a", "an", "about", "tell", "me"}
            kw = [w for w in _norm_tokens(q_low) if w not in stop and len(w) >= 4][:3]
            if kw:
                pat = r"\b(" + "|".join(re.escape(w) for w in kw) + r")\b"
                return {
                    "op": "add_rule",
                    "kind": "tool_redirect",
                    "applies_to_tools": ["world_fact"],
                    "trigger_patterns": [pat],
                    "instruction": f"Redirect world_fact queries matching ({', '.join(kw)}) to web_search for fresher answers.",
                    "action": {
                        "op": "redirect_tool",
                        "to_tool": "web_search",
                        "param_map": {"query": "query"},
                    },
                    "confidence": 0.70,
                }

        # Case 3: Misrouted `tool_search` dead-end (searched a fact/person instead of tool capability)
        if failed_tool == "tool_search" or "low_confidence_hedge" in reason:
            return {
                "op": "add_rule",
                "kind": "policy",
                "applies_to_tools": ["tool_search"],
                "trigger_patterns": [],
                "instruction": "Do not use tool_search for people or factual questions; call web_search or escalate directly.",
                "action": {},
                "confidence": 0.72,
            }

        return None

    def _llm_compile_episode(self, episode: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Use `gemini-3.5-flash-lite` (Interactions API) to compress an episode into 0 or 1 symbolic rule."""
        api_key = self._resolve_compiler_api_key()
        if not api_key:
            return None

        existing_summary = [
            {"id": r.rule_id, "kind": r.kind, "tools": r.applies_to_tools, "instruction": r.instruction, "status": r.status}
            for r in list(self._rules.values())[:15]
        ]

        sys_instr = (
            "You are a Symbolic World Model Experience Compiler for a real-time voice agent.\n"
            "Given one solved failure/escalation episode, decide whether there is a GENERALIZABLE, REUSABLE "
            "domain rule (tool redirect, parameter transform, precondition, or concise 1-sentence policy).\n"
            "Do NOT create rules for one-off ephemeral facts (like today's temperature or a single person's name). "
            "DO create rules for: tool routing mistakes, missing preconditions/confirmations, ID formatting quirks, "
            "or human supervisor policies that apply to future calls.\n"
            "Return STRICT JSON ONLY (no markdown fences) matching one of:\n"
            '  {"op": "noop", "reason": "one-off fact"}\n'
            "OR:\n"
            '  {"op": "add_rule", "kind": "tool_redirect|param_transform|precondition|policy|workflow_tip", '
            '"applies_to_tools": ["tool_name"], "trigger_patterns": ["regex_keyword"], '
            '"instruction": "One crisp rule under 130 chars.", '
            '"action": {}, "confidence": 0.75}\n'
            "Valid deterministic `action` objects (optional):\n"
            '  - {"op": "redirect_tool", "to_tool": "web_search", "param_map": {"query": "query"}}  (web_search uses param "query"; escalate uses param "question")\n'
            '  - {"op": "param_transform", "field": "id", "transform": "strip_prefix|uppercase_compact", "prefix": "LD-"}\n'
            '  - {"op": "require_param_truthy", "param": "confirmed", "ask_user": "Short confirmation question"}'
        )

        user_prompt = json.dumps(
            {
                "profile": self.profile,
                "episode": {
                    "user_query": str(episode.get("user_query") or episode.get("question") or "")[:300],
                    "failed_tool": str(episode.get("failed_tool") or ""),
                    "failed_params": episode.get("failed_params") or {},
                    "reason": str(episode.get("reason") or ""),
                    "source": str(episode.get("source") or "llm_escalation"),
                    "resolution": str(episode.get("resolution") or episode.get("answer") or "")[:400],
                },
                "existing_rules": existing_summary,
            },
            ensure_ascii=False,
        )

        body: Dict[str, Any] = {
            "model": self.config.compiler_model,
            "input": user_prompt,
            "system_instruction": sys_instr,
            "generation_config": {
                "temperature": 0.1,
                "max_output_tokens": 1024,
                "thinking_level": "minimal",
            },
        }
        headers = {
            "x-goog-api-key": api_key,
            "Api-Revision": GEMINI_API_REVISION,
            "Content-Type": "application/json",
        }
        resp = self._http.post(GEMINI_INTERACTIONS_URL, headers=headers, json=body, timeout=self.config.compiler_timeout_s)
        resp.raise_for_status()
        txt = extract_interactions_text(resp.json()).strip()
        if not txt:
            return None
        # Strip accidental markdown code fences if present
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
        # Extract outermost JSON object
        start = txt.find("{")
        end = txt.rfind("}")
        if start == -1 or end <= start:
            return None
        parsed = json.loads(txt[start : end + 1])
        return parsed if isinstance(parsed, dict) else None

    def compile_experience_sync(
        self,
        episode: Dict[str, Any],
        *,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Compress a single escalation/failure episode into a deduplicated symbolic rule (or noop)."""
        if not self.config.enabled:
            return {"compiled": False, "op": "disabled"}

        source = str(episode.get("source") or "llm_escalation").strip()
        proposal: Optional[Dict[str, Any]] = None
        compiler_used = "heuristic"

        if use_llm and self._resolve_compiler_api_key():
            try:
                proposal = self._llm_compile_episode(episode)
                if proposal is not None:
                    compiler_used = f"gemini:{self.config.compiler_model}"
            except Exception as exc:
                print(f"  [WorldModel] LLM compiler fallback ({exc}) -> heuristic", flush=True)

        if proposal is None:
            proposal = self._heuristic_compile_episode(episode)

        with self._lock:
            self._compiled_episodes += 1
            self._last_compiled_at = time.time()

        if not proposal or str(proposal.get("op") or "").lower() == "noop":
            self.save()
            return {
                "compiled": False,
                "op": "noop",
                "compiler": compiler_used,
                "reason": str((proposal or {}).get("reason") or "no_generalizable_rule"),
            }

        instr = str(proposal.get("instruction") or "").strip()
        if not instr:
            self.save()
            return {"compiled": False, "op": "noop", "compiler": compiler_used}

        rule, op = self.upsert_rule(
            kind=str(proposal.get("kind") or "policy"),
            instruction=instr,
            applies_to_tools=list(proposal.get("applies_to_tools") or []),
            trigger_patterns=list(proposal.get("trigger_patterns") or []),
            action=dict(proposal.get("action") or {}),
            source=source,
            confidence=float(proposal.get("confidence", 0.75)),
        )
        print(
            f"  [WorldModel] Compiled episode via {compiler_used} -> {op} {rule.rule_id} "
            f"[{rule.status} | {rule.kind}]: {rule.instruction}",
            flush=True,
        )
        return {
            "compiled": True,
            "op": op,
            "compiler": compiler_used,
            "rule": rule.to_dict(),
        }

    def compile_experience_async(
        self,
        episode: Dict[str, Any],
        *,
        on_done: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Run the compressive experience compiler in a non-blocking daemon thread."""
        if not self.config.enabled or not self.config.auto_compress_escalations:
            return

        def _worker() -> None:
            try:
                res = self.compile_experience_sync(episode, use_llm=True)
                if on_done is not None:
                    on_done(res)
            except Exception as exc:
                print(f"  [WorldModel] Async compile error: {exc}", flush=True)

        threading.Thread(target=_worker, daemon=True, name="swm-compiler").start()


def register_world_model_tools(
    task_mgr: AsyncTaskManager,
    world_model: SymbolicWorldModel,
    *,
    session_state: Optional[SessionWorldState] = None,
) -> None:
    """Register inspectable `world_model_status`, `teach_rule`, and `approve_rule` tools."""
    if not world_model.config.enabled:
        return

    task_mgr.register_tool(
        name="world_model_status",
        fn=lambda params, ce: world_model.summary(session_state=session_state),
        description="Inspect the active Symbolic World Model rules, pending candidate rules, and current call workflow state.",
        category="world_model",
        tags=["world_model", "rules", "status", "learned", "memory", "symbolic", "policy"],
        parameters={"type": "object", "properties": {}},
    )

    def _teach_rule(params: Dict[str, Any], ce: threading.Event) -> Dict[str, Any]:
        instr = str(params.get("instruction") or params.get("rule") or "").strip()
        if not instr:
            return {"error": "Missing rule instruction"}
        kind = str(params.get("kind") or "policy").strip()
        tools = params.get("applies_to_tools") or []
        if isinstance(tools, str):
            tools = [t.strip() for t in tools.split(",") if t.strip()]
        pats = params.get("trigger_patterns") or []
        if isinstance(pats, str):
            pats = [p.strip() for p in pats.split(",") if p.strip()]
        act = params.get("action") if isinstance(params.get("action"), dict) else {}
        rule, op = world_model.upsert_rule(
            kind=kind,
            instruction=instr,
            applies_to_tools=list(tools),
            trigger_patterns=list(pats),
            action=act,
            source="user_taught",
            status="active",
            confidence=0.95,
        )
        return {"saved": True, "op": op, "rule_id": rule.rule_id, "status": rule.status, "instruction": rule.instruction}

    task_mgr.register_tool(
        name="teach_rule",
        fn=_teach_rule,
        description="Teach the voice agent a new permanent domain rule or tool-routing policy in its Symbolic World Model.",
        category="world_model",
        tags=["teach", "rule", "learn", "policy", "always", "never", "world_model", "remember"],
        parameters={
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Concise 1-sentence operational rule to follow on future calls"},
                "kind": {"type": "string", "description": "policy | tool_redirect | param_transform | precondition | workflow_tip"},
                "applies_to_tools": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["instruction"],
        },
        example_params={"instruction": "Always confirm the delivery city before booking a freight load", "kind": "policy"},
    )

    def _approve_rule(params: Dict[str, Any], ce: threading.Event) -> Dict[str, Any]:
        rid = str(params.get("rule_id") or "").strip()
        promoted = world_model.promote_rule(rid)
        if promoted is None:
            return {"approved": False, "note": "No matching candidate rule found to promote."}
        return {
            "approved": True,
            "rule_id": promoted.rule_id,
            "status": promoted.status,
            "instruction": promoted.instruction,
        }

    task_mgr.register_tool(
        name="approve_rule",
        fn=_approve_rule,
        description="Approve and activate a pending candidate rule learned by the Symbolic World Model.",
        category="world_model",
        tags=["approve", "promote", "rule", "candidate", "world_model"],
        parameters={
            "type": "object",
            "properties": {
                "rule_id": {"type": "string", "description": "Optional rule ID (omit to approve the most recent candidate)"},
            },
        },
    )
