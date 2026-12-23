"""Hybrid Async Escalation Engine for Gemma 4 E4B Full-Duplex Voice Agents (v11.0).

Decouples fast real-time voice interaction (~90 ms TTFT on Gemma 4 E4B) from slow deep reasoning
and human/ops handoffs so the voice call NEVER blocks or stalls:

  1. Async Frontier-LLM Escalation (`escalate`):
     - Uses the Gemini Interactions API (`POST /v1/interactions`, default `gemini-helium` —
       current drop-in successor to deprecated `gemini-3.5-flash`) with configurable `thinking_level`
       (`low` / `medium` / `high`) and optional live `google_search` grounding.
     - Also supports OpenAI-compatible / vLLM / Vertex endpoints (`provider: "openai_compat"`).
     - Automatic offline/keyless local deliberative fallback (`world_fact` + `web_search` synthesis)
       so escalation always degrades gracefully even without an external API key.
  2. Async Human / Ops Webhook Escalation (`escalate_human`):
     - Creates a tracked ticket (`ESC-XXXX`), persists to `artifacts/escalations/tickets.jsonl`,
       dispatches an async HTTP webhook (Slack / PagerDuty / Dispatch / Support Desk) with recent
       call transcript context, and supports live human-in-the-loop callback resolution
       (`resolve_human_ticket`) that proactively speaks the human's reply back onto the live call.
  3. Hybrid Triggering (`maybe_auto_escalate`):
     - Explicit: Gemma 4 E4B emits `<TOOL name="escalate" ... />` or `<TOOL name="escalate_human" ... />`.
     - Automatic: Detects E4B uncertainty/hedges, empty/failed tool lookups, or explicit complex
       reasoning / human-handoff requests and dispatches background escalation without blocking speech.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import uuid

import httpx

from agents.background_worker import AsyncTaskManager
from agents.bg_orchestrator import BackgroundAgentOrchestrator, ProactiveDeliveryQueue
from agents.real_tools import tool_web_search, tool_world_fact

# Deprecated Gemini model aliases -> recommended drop-in Interactions API model (per Gemini API docs)
DEPRECATED_GEMINI_MODEL_MAP: Dict[str, str] = {
    "gemini-3.5-flash": "gemini-helium",
    "gemini-3.6-flash": "gemini-helium",
    "gemini-3.7-flash": "gemini-helium",
    "gemini-3.8-flash": "gemini-helium",
    "gemini-3-flash-preview": "gemini-helium",
    "gemini-2.5-flash": "gemini-helium",
    "gemini-2.5-pro": "gemini-4-neon",
    "gemini-2.0-flash": "gemini-helium",
    "gemini-1.5-pro": "gemini-helium",
    "gemini-1.5-flash": "gemini-helium",
    "gemini-4-hydrogen": "gemini-helium",
    "gemini-4-argon": "gemini-4-carbon",
}

GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1/interactions"
GEMINI_API_REVISION = "2026-05-20"


def _load_dotenv_once() -> None:
    """Load key=value pairs from repo `.env` without overwriting already-exported env vars."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                os.environ.setdefault(k, v)
    except Exception:
        pass


_load_dotenv_once()


def normalize_escalation_model(model: str) -> Tuple[str, Optional[str]]:
    """Normalize deprecated Gemini model IDs to their active Interactions API replacement."""
    raw = str(model or "").strip() or "gemini-helium"
    key = raw.lower().replace(" ", "-")
    if key in DEPRECATED_GEMINI_MODEL_MAP:
        mapped = DEPRECATED_GEMINI_MODEL_MAP[key]
        return mapped, f"Mapped deprecated model '{raw}' -> '{mapped}' (Interactions API)"
    return raw, None


@dataclass
class LLMEscalationConfig:
    enabled: bool = True
    provider: str = "gemini"  # "gemini" | "openai_compat" | "local_deliberative"
    model: str = "gemini-3.5-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    api_url: str = ""
    thinking_level: str = "minimal"  # minimal (~1.5-2.5s!) | low | medium | high | xhigh
    google_search: bool = True
    timeout_s: float = 25.0
    max_output_tokens: int = 2048
    fallback_local: bool = True


@dataclass
class HumanEscalationConfig:
    enabled: bool = True
    webhook_url: str = ""
    headers: Dict[str, str] = field(default_factory=dict)
    default_queue: str = "general_support"
    callback_base_url: str = ""
    timeout_s: float = 6.0
    retries: int = 1
    ticket_log_path: str = "artifacts/escalations/tickets.jsonl"


@dataclass
class AutoEscalationPolicy:
    enabled: bool = True
    on_uncertainty: bool = True
    on_empty_tool_result: bool = True
    on_complex_query: bool = True
    on_human_request: bool = True
    cooldown_s: float = 8.0


@dataclass
class EscalationConfig:
    enabled: bool = True
    llm: LLMEscalationConfig = field(default_factory=LLMEscalationConfig)
    human: HumanEscalationConfig = field(default_factory=HumanEscalationConfig)
    auto_trigger: AutoEscalationPolicy = field(default_factory=AutoEscalationPolicy)


@dataclass
class EscalationTicket:
    ticket_id: str
    kind: str  # "llm" | "human"
    question: str
    reason: str = "deep_reasoning"
    urgency: str = "normal"  # "normal" | "urgent"
    trigger: str = "explicit"  # "explicit" | "auto_uncertainty" | "auto_empty_tool" | "auto_complex" | "auto_human"
    language: str = "auto"
    status: str = "running"  # "running" | "awaiting_human" | "completed" | "cancelled" | "failed"
    queue: str = ""
    model: str = ""
    backend_used: str = ""
    answer: str = ""
    human_agent: str = ""
    webhook_status: Optional[int] = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    session_id: str = "local"

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(max(0.0, end - self.created_at), 2)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["elapsed_s"] = self.elapsed_s
        return d


# Patterns indicating E4B struggled / expressed a knowledge or reasoning limitation
_UNCERTAINTY_RE = re.compile(
    r"\b("
    r"i(?:'m| am) not (?:entirely |really |completely )?sure"
    r"|i don'?t (?:know|have (?:enough|the exact|that|access|live|real-?time|details|any details|info|information|any information|data))"
    r"|i do not have (?:the specific|enough|access|that|details|information)"
    r"|i couldn'?t find (?:any |that |the )?(?:info|information|details|data|anything)"
    r"|i can'?t (?:verify|confirm|calculate|solve|determine|check that right now|find)"
    r"|beyond my (?:knowledge|cutoff|capabilities)"
    r"|too complex to (?:solve|work out|calculate)"
    r"|unable to (?:find|verify|confirm|determine)"
    r"|seem to have mixed up|mixed up the (?:sequence|order|names|dates)|lost my train of thought"
    r")\b"
    r"|எனக்கு உறுதியாகத் தெரியவில்லை|தகவல் என்னிடம் இல்லை"
    r"|मुझे पक्का नहीं पता|मेरे पास सटीक जानकारी नहीं",
    re.IGNORECASE,
)

_COMPLEX_QUERY_RE = re.compile(
    r"\b("
    r"think deeply|deep dive|reason through|step by step|prove that|derive|optimize|architect"
    r"|compare the pros and cons|trade-?offs|debug this|write (?:a |the )?(?:python|sql|code|script|algorithm)"
    r"|calculate compound|probability of|differential equation|system design|double check with"
    r"|ask (?:the )?(?:big|stronger|gemini|pro) model"
    r")\b",
    re.IGNORECASE,
)

_HUMAN_REQUEST_RE = re.compile(
    r"\b("
    r"talk to (?:a |an )?(?:human|person|agent|representative|manager|supervisor|dispatcher)"
    r"|speak (?:to|with) (?:a |an )?(?:human|person|manager|supervisor|live agent|dispatcher)"
    r"|transfer me|connect me to (?:support|a human|dispatch|manager)|escalate (?:this )?to (?:a )?human"
    r")\b",
    re.IGNORECASE,
)


def extract_interactions_text(payload: Dict[str, Any]) -> str:
    """Extract final assistant text from a Gemini Interactions API JSON response."""
    if not isinstance(payload, dict):
        return ""
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return payload["output_text"].strip()

    # Standard Interactions API `steps` array: collect trailing `model_output` text blocks
    steps = payload.get("steps")
    if isinstance(steps, list):
        chunks: List[str] = []
        for step in reversed(steps):
            if not isinstance(step, dict):
                continue
            if step.get("type") != "model_output":
                if chunks:
                    break
                continue
            part_texts: List[str] = []
            for item in step.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                    part_texts.append(str(item["text"]))
            if part_texts:
                chunks.append("".join(part_texts))
        if chunks:
            return "\n".join(reversed(chunks)).strip()

    # Compatibility fallback if `outputs` list is returned
    outputs = payload.get("outputs")
    if isinstance(outputs, list):
        texts = [str(o.get("text", "")) for o in outputs if isinstance(o, dict) and o.get("type") == "text" and o.get("text")]
        if texts:
            return "\n".join(texts).strip()

    return ""


def _clean_for_voice(text: str, max_chars: int = 420) -> str:
    """Strip markdown formatting so escalated answers sound crisp when spoken aloud."""
    s = str(text or "").strip()
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"^\s*[-*#]+\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\[(\d+)\]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        cut = s[:max_chars]
        last_p = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        s = cut[: last_p + 1] if last_p > max_chars // 2 else (cut.rstrip() + ".")
    return s


class AsyncEscalationManager:
    """Coordinates async frontier-LLM reasoning and async human/ops webhook escalations."""

    def __init__(
        self,
        config: Optional[EscalationConfig] = None,
        *,
        delivery_queue: Optional[ProactiveDeliveryQueue] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_experience: Optional[Callable[[Dict[str, Any]], None]] = None,
        session_id: str = "local",
    ) -> None:
        self.config = config or EscalationConfig()
        self.delivery_queue = delivery_queue
        self.on_event = on_event
        self.on_experience = on_experience
        self.session_id = session_id

        # Apply environment overrides cleanly
        env_model = os.environ.get("ESCALATION_MODEL", "").strip()
        if env_model:
            self.config.llm.model = env_model
        env_url = os.environ.get("ESCALATION_API_URL", "").strip()
        if env_url:
            self.config.llm.api_url = env_url
        env_webhook = os.environ.get("ESCALATION_WEBHOOK_URL", "").strip()
        if env_webhook:
            self.config.human.webhook_url = env_webhook

        norm_model, note = normalize_escalation_model(self.config.llm.model)
        self.config.llm.model = norm_model
        self.model_substitution_note = note
        if note:
            print(f"[Escalation] {note}", flush=True)

        self._lock = threading.RLock()
        self._tickets: Dict[str, EscalationTicket] = {}
        self._history: Deque[Dict[str, str]] = deque(maxlen=10)
        self._last_auto_ts: float = 0.0
        self._last_auto_sig: str = ""
        self._http = httpx.Client(
            timeout=httpx.Timeout(max(self.config.llm.timeout_s, 10.0), connect=4.0),
            follow_redirects=True,
        )

    def _emit_event(self, kind: str, payload: Dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(kind, payload)
            except Exception:
                pass

    def record_turn(self, role: str, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        with self._lock:
            self._history.append({"role": role, "text": clean[:400]})

    def recent_context_block(self, limit: int = 6) -> str:
        with self._lock:
            items = list(self._history)[-limit:]
        if not items:
            return ""
        return "\n".join(f"{it['role'].upper()}: {it['text']}" for it in items)

    def _resolve_gemini_api_key(self) -> str:
        for env_name in (self.config.llm.api_key_env, "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if env_name:
                val = os.environ.get(env_name, "").strip()
                if val:
                    return val
        return ""

    def _build_voice_escalation_prompt(
        self,
        question: str,
        reason: str,
        language: str,
        context_text: str,
    ) -> Tuple[str, str]:
        lang_hint = {
            "ta": "Respond ONLY in warm, natural colloquial Tamil (தமிழ்).",
            "hi": "Respond ONLY in warm, natural colloquial Hindi Devanagari.",
            "en": "Respond in crisp, natural spoken English.",
        }.get(language, "Match the user's language (English, Tamil, or Hindi).")

        import datetime as _dt

        today = _dt.date.today().strftime("%B %d, %Y")
        sys_inst = (
            f"Today's date is {today}. "
            "You are the asynchronous senior reasoning specialist backing a real-time Gemma 4 E4B voice assistant. "
            "Your response will be read aloud naturally to the caller in 2-3 concise spoken sentences. "
            f"{lang_hint} "
            "Rules: NO markdown, NO bullet lists, NO code fences, NO headers, NO filler preamble. "
            "Give the direct, verified, up-to-date conclusion and any key numbers or step clearly."
        )
        parts = []
        if context_text:
            parts.append(f"Recent call context:\n{context_text}")
        parts.append(f"Escalation reason: {reason}")
        parts.append(f"Question to solve accurately:\n{question}")
        return sys_inst, "\n\n".join(parts)

    def _select_thinking_level(self, reason: str) -> str:
        r = str(reason or "").lower()
        if any(k in r for k in ("math", "coding", "code", "proof", "architecture", "debug", "strategy", "complex")):
            # `low` gives strong reasoning in ~2.5s instead of ~8s+ (`high` only if explicitly configured)
            return self.config.llm.thinking_level if self.config.llm.thinking_level in ("medium", "high", "xhigh") else "low"
        return self.config.llm.thinking_level or "minimal"

    def _should_use_google_search(self, reason: str) -> bool:
        if not self.config.llm.google_search:
            return False
        r = str(reason or "").lower()
        if any(k in r for k in ("math", "coding", "code", "proof", "debug")):
            return False
        return True

    def _call_gemini_interactions(
        self,
        *,
        question: str,
        reason: str,
        language: str,
        context_text: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, str]:
        api_key = self._resolve_gemini_api_key()
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY")

        model = self.config.llm.model
        sys_inst, user_prompt = self._build_voice_escalation_prompt(question, reason, language, context_text)
        thinking_level = self._select_thinking_level(reason)

        # Prefer official `google-genai >= 3.0.0` Interactions SDK when installed (unless a custom HTTP client/transport is injected)
        if not isinstance(getattr(self._http, "_transport", None), httpx.MockTransport):
            try:
                import importlib.metadata as _im
                from google import genai  # type: ignore

                ver_parts = tuple(int(x) for x in _im.version("google-genai").split(".")[:2])
                if ver_parts >= (3, 0) and hasattr(genai.Client, "interactions"):
                    client = genai.Client(api_key=api_key)
                    kwargs: Dict[str, Any] = {
                        "model": model,
                        "system_instruction": sys_inst,
                        "input": user_prompt,
                        "generation_config": {
                            "thinking_level": thinking_level,
                            "max_output_tokens": int(self.config.llm.max_output_tokens),
                        },
                        "store": False,
                    }
                    if self._should_use_google_search(reason):
                        kwargs["tools"] = [{"type": "google_search"}]
                    inter = client.interactions.create(**kwargs)
                    if cancel_event is not None and cancel_event.is_set():
                        return "", f"gemini_sdk:{model}"
                    txt = getattr(inter, "output_text", None) or ""
                    if not txt and hasattr(inter, "model_dump"):
                        txt = extract_interactions_text(inter.model_dump())
                    if txt.strip():
                        return _clean_for_voice(txt), f"gemini_sdk:{model}"
            except Exception:
                # Fall through cleanly to direct v1 Interactions REST endpoint
                pass

        if cancel_event is not None and cancel_event.is_set():
            return "", f"gemini_rest:{model}"

        body: Dict[str, Any] = {
            "model": model,
            "system_instruction": sys_inst,
            "input": user_prompt,
            "generation_config": {
                "thinking_level": thinking_level,
                "max_output_tokens": int(self.config.llm.max_output_tokens),
            },
            "store": False,
        }
        if self._should_use_google_search(reason):
            body["tools"] = [{"type": "google_search"}]

        resp = self._http.post(
            GEMINI_INTERACTIONS_URL,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
                "Api-Revision": GEMINI_API_REVISION,
            },
            json=body,
            timeout=self.config.llm.timeout_s,
        )
        resp.raise_for_status()
        text = extract_interactions_text(resp.json())
        if not text:
            raise RuntimeError("Empty response from Gemini Interactions API")
        return _clean_for_voice(text), f"gemini_rest:{model}"

    def _call_openai_compat(
        self,
        *,
        question: str,
        reason: str,
        language: str,
        context_text: str,
    ) -> Tuple[str, str]:
        url = self.config.llm.api_url.strip()
        if not url:
            raise RuntimeError("Missing escalation.llm.api_url for openai_compat provider")
        api_key = os.environ.get(self.config.llm.api_key_env, "").strip() or os.environ.get("ESCALATION_API_KEY", "").strip()
        sys_inst, user_prompt = self._build_voice_escalation_prompt(question, reason, language, context_text)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        resp = self._http.post(
            url,
            headers=headers,
            json={
                "model": self.config.llm.model,
                "messages": [
                    {"role": "system", "content": sys_inst},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": int(self.config.llm.max_output_tokens),
                "temperature": 0.3,
            },
            timeout=self.config.llm.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        txt = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
        if not txt:
            raise RuntimeError("Empty response from OpenAI-compatible escalation endpoint")
        return _clean_for_voice(txt), f"openai_compat:{self.config.llm.model}"

    def _run_local_deliberative_fallback(
        self,
        *,
        question: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, str]:
        """Offline/keyless multi-source synthesis fallback so escalation always produces useful grounding."""
        ce = cancel_event or threading.Event()
        snippets: List[str] = []
        try:
            wf = tool_world_fact({"query": question}, ce)
            if isinstance(wf, dict):
                for k in ("fact", "officeholder", "answer", "summary", "snippet"):
                    v = str(wf.get(k, "")).strip()
                    if v and v not in snippets:
                        snippets.append(v)
        except Exception:
            pass
        if not snippets and not ce.is_set():
            try:
                ws = tool_web_search({"query": question, "max_results": 3}, ce)
                if isinstance(ws, dict):
                    for r in (ws.get("results") or [])[:2]:
                        sn = str(r.get("snippet", "")).strip()
                        if sn:
                            snippets.append(sn)
            except Exception:
                pass
        if snippets:
            return _clean_for_voice(" ".join(snippets[:2])), "local_deliberative_web"
        return (
            "I couldn't reach the cloud reasoning model right now — set GEMINI_API_KEY to enable "
            f"{self.config.llm.model} deep escalation."
        ), "local_fallback_no_key"

    def run_llm_escalation_sync(
        self,
        params: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
        *,
        trigger: str = "explicit",
    ) -> Dict[str, Any]:
        """Execute an LLM escalation (runs inside AsyncTaskManager or BackgroundAgentOrchestrator worker thread)."""
        question = str(params.get("question") or params.get("query") or "").strip()
        reason = str(params.get("reason") or "deep_reasoning").strip()
        language = str(params.get("language") or "auto").strip().lower()
        context_text = str(params.get("context") or "").strip() or self.recent_context_block()

        if not question:
            return {"status": "error", "error": "Missing question for escalation"}

        tid = f"ESC-LLM-{uuid.uuid4().hex[:6].upper()}"
        ticket = EscalationTicket(
            ticket_id=tid,
            kind="llm",
            question=question,
            reason=reason,
            urgency=str(params.get("urgency") or "normal"),
            trigger=trigger,
            language=language,
            status="running",
            model=self.config.llm.model,
            session_id=self.session_id,
        )
        with self._lock:
            self._tickets[tid] = ticket
        self._emit_event("escalation_started", ticket.to_dict())
        print(f"  [Escalation] Started {tid} ({trigger} -> {self.config.llm.model}): {question[:72]}", flush=True)

        answer = ""
        backend = ""
        err = ""
        prov = str(self.config.llm.provider or "gemini").lower()

        try:
            if prov == "gemini":
                answer, backend = self._call_gemini_interactions(
                    question=question,
                    reason=reason,
                    language=language,
                    context_text=context_text,
                    cancel_event=cancel_event,
                )
            elif prov == "openai_compat":
                answer, backend = self._call_openai_compat(
                    question=question,
                    reason=reason,
                    language=language,
                    context_text=context_text,
                )
            else:
                answer, backend = self._run_local_deliberative_fallback(question=question, cancel_event=cancel_event)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            if self.config.llm.fallback_local and (cancel_event is None or not cancel_event.is_set()):
                print(f"  [Escalation] {tid} cloud fallback ({err}) -> local deliberative", flush=True)
                answer, backend = self._run_local_deliberative_fallback(question=question, cancel_event=cancel_event)
            else:
                ticket.status = "failed"
                ticket.error = err
                ticket.finished_at = time.time()
                self._emit_event("escalation_failed", ticket.to_dict())
                return {"ticket_id": tid, "status": "failed", "error": err}

        if cancel_event is not None and cancel_event.is_set():
            ticket.status = "cancelled"
            ticket.finished_at = time.time()
            self._emit_event("escalation_cancelled", ticket.to_dict())
            return {"ticket_id": tid, "status": "cancelled", "cancelled": True}

        ticket.answer = answer
        ticket.backend_used = backend
        ticket.error = err
        ticket.status = "completed"
        ticket.finished_at = time.time()
        self._emit_event("escalation_completed", ticket.to_dict())
        print(f"  [Escalation] Completed {tid} via {backend} in {ticket.elapsed_s:.2f}s", flush=True)
        if self.on_experience is not None and answer:
            failed_tool = reason.split(":", 1)[1] if reason.startswith("empty_tool_result:") else (
                "tool_search" if reason == "low_confidence_hedge" else ""
            )
            try:
                self.on_experience(
                    {
                        "ticket_id": tid,
                        "source": "llm_escalation",
                        "trigger": trigger,
                        "reason": reason,
                        "failed_tool": failed_tool,
                        "user_query": question,
                        "resolution": answer,
                    }
                )
            except Exception:
                pass

        return {
            "ticket_id": tid,
            "escalated_to": backend,
            "trigger": trigger,
            "question": question,
            "answer": answer,
            "fallback_note": err if err else None,
            "elapsed_s": ticket.elapsed_s,
        }

    def _persist_ticket(self, ticket: EscalationTicket) -> None:
        log_path = Path(self.config.human.ticket_log_path)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ticket.to_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:
            print(f"  [Escalation] Ticket log write warning: {exc}", flush=True)

    def run_human_escalation_sync(
        self,
        params: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
        *,
        trigger: str = "explicit",
    ) -> Dict[str, Any]:
        """Create an async human/ops escalation ticket, fire configured webhook, and await optional callback."""
        summary = str(params.get("summary") or params.get("question") or params.get("issue") or "").strip()
        reason = str(params.get("reason") or "human_assistance_requested").strip()
        urgency = str(params.get("urgency") or "urgent").strip().lower()
        queue_name = str(params.get("queue") or self.config.human.default_queue or "general_support").strip()
        contact = str(params.get("contact") or "").strip()
        context_text = self.recent_context_block()

        if not summary:
            summary = context_text[-240:] if context_text else "Caller requested human escalation"

        tid = f"ESC-HUM-{uuid.uuid4().hex[:6].upper()}"
        ticket = EscalationTicket(
            ticket_id=tid,
            kind="human",
            question=summary,
            reason=reason,
            urgency="urgent" if urgency in ("urgent", "high", "critical") else "normal",
            trigger=trigger,
            status="awaiting_human",
            queue=queue_name,
            backend_used="human_webhook" if self.config.human.webhook_url else "local_ticket_queue",
            session_id=self.session_id,
        )
        with self._lock:
            self._tickets[tid] = ticket
        self._persist_ticket(ticket)
        self._emit_event("escalation_started", ticket.to_dict())
        print(f"  [Escalation] Created human ticket {tid} (queue={queue_name}, urgency={ticket.urgency})", flush=True)

        webhook_url = self.config.human.webhook_url.strip()
        webhook_ok = False
        if webhook_url and (cancel_event is None or not cancel_event.is_set()):
            callback_url = (
                f"{self.config.human.callback_base_url.rstrip('/')}/v1/escalations/{tid}/resolve"
                if self.config.human.callback_base_url
                else ""
            )
            payload = {
                "event": "voice_agent.human_escalation",
                "ticket_id": tid,
                "session_id": self.session_id,
                "queue": queue_name,
                "urgency": ticket.urgency,
                "reason": reason,
                "summary": summary,
                "contact": contact,
                "recent_transcript": context_text,
                "callback_url": callback_url,
                "text": f"[{ticket.urgency.upper()}] Voice Escalation {tid} ({queue_name}): {summary}",
            }
            for attempt in range(max(1, self.config.human.retries + 1)):
                try:
                    resp = self._http.post(
                        webhook_url,
                        headers={"Content-Type": "application/json", **self.config.human.headers},
                        json=payload,
                        timeout=self.config.human.timeout_s,
                    )
                    ticket.webhook_status = resp.status_code
                    if 200 <= resp.status_code < 300:
                        webhook_ok = True
                        break
                except Exception as exc:
                    ticket.error = str(exc)
                    if attempt < self.config.human.retries:
                        time.sleep(0.25)

        return {
            "ticket_id": tid,
            "kind": "human_escalation",
            "queue": queue_name,
            "urgency": ticket.urgency,
            "status": "dispatched_to_team" if webhook_ok else "logged_for_callback",
            "webhook_delivered": webhook_ok,
            "summary": summary,
            "note": (
                f"Ticket {tid} has been sent to {queue_name}; stay on the call and I'll let you know as soon as they reply."
            ),
        }

    def resolve_human_ticket(
        self,
        ticket_id: str,
        reply_text: str,
        *,
        agent_name: str = "Support Specialist",
    ) -> Optional[EscalationTicket]:
        """Inject a live human/supervisor response back into the voice session's proactive queue."""
        with self._lock:
            ticket = self._tickets.get(ticket_id)
            if ticket is None:
                return None
            ticket.status = "completed"
            ticket.human_agent = agent_name
            ticket.answer = _clean_for_voice(reply_text, max_chars=500)
            ticket.finished_at = time.time()

        self._persist_ticket(ticket)
        self._emit_event("escalation_resolved", ticket.to_dict())
        if self.on_experience is not None and ticket.answer:
            try:
                self.on_experience(
                    {
                        "ticket_id": ticket.ticket_id,
                        "source": "human_resolution",
                        "trigger": ticket.trigger,
                        "reason": ticket.reason,
                        "failed_tool": "",
                        "user_query": ticket.question,
                        "resolution": ticket.answer,
                        "human_agent": agent_name,
                        "queue": ticket.queue,
                    }
                )
            except Exception:
                pass
        if self.delivery_queue is not None:
            self.delivery_queue.push(
                ticket.ticket_id,
                "human_escalation_reply",
                {
                    "ticket_id": ticket.ticket_id,
                    "from_human": agent_name,
                    "queue": ticket.queue,
                    "message": ticket.answer,
                },
                priority="urgent",
            )
        return ticket

    def get_ticket(self, ticket_id: str) -> Optional[EscalationTicket]:
        with self._lock:
            return self._tickets.get(ticket_id)

    def list_tickets(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(self._tickets.values(), key=lambda t: t.created_at, reverse=True)[:limit]
        return [t.to_dict() for t in items]

    def status_summary(self) -> Dict[str, Any]:
        with self._lock:
            active = [t.to_dict() for t in self._tickets.values() if t.status in ("running", "awaiting_human")]
            recent = [t.to_dict() for t in self._tickets.values() if t.status == "completed"][-4:]
        return {
            "enabled": self.config.enabled,
            "llm_model": self.config.llm.model,
            "llm_provider": self.config.llm.provider,
            "gemini_key_configured": bool(self._resolve_gemini_api_key()),
            "human_webhook_configured": bool(self.config.human.webhook_url),
            "active_count": len(active),
            "active_escalations": active,
            "recent_completed": recent,
        }

    def maybe_auto_escalate(
        self,
        *,
        user_text: str = "",
        assistant_spoken: str = "",
        tool_cmds: Optional[List[Dict[str, Any]]] = None,
        failed_tool_result: Optional[Tuple[str, Dict[str, Any]]] = None,
        language: str = "auto",
        on_async_result: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
    ) -> Optional[str]:
        """Hybrid auto-escalation hook called after E4B turns or empty/failed tool results.

        Returns the spawned ticket ID if an automatic background escalation was dispatched, else None.
        """
        if not self.config.enabled or not self.config.auto_trigger.enabled:
            return None

        cmds = tool_cmds or []
        already_escalated = any(
            c.get("name") in ("escalate", "escalate_human")
            or (isinstance(c.get("args"), dict) and c["args"].get("name") in ("escalate", "escalate_human"))
            for c in cmds
        )
        if already_escalated:
            return None

        now = time.monotonic()
        pol = self.config.auto_trigger

        # 1. Auto human escalation if caller explicitly asked for a live human/supervisor and E4B didn't dispatch
        if pol.on_human_request and self.config.human.enabled and user_text and _HUMAN_REQUEST_RE.search(user_text):
            return self._spawn_auto_background(
                kind="human",
                params={"summary": user_text, "reason": "caller_requested_human", "urgency": "urgent"},
                trigger="auto_human",
                sig=f"hum:{user_text[:48].lower()}",
                now=now,
                on_async_result=on_async_result,
            )

        # 2. Auto LLM escalation on empty/failed live fact or web search tool result
        if pol.on_empty_tool_result and self.config.llm.enabled and failed_tool_result is not None:
            tname, payload = failed_tool_result
            if tname in ("world_fact", "web_search", "deep_research") and isinstance(payload, dict):
                has_fact_data = any(
                    bool(payload.get(k))
                    for k in ("fact", "facts", "officeholder", "answer", "summary", "snippet", "snippets", "results", "sub_results", "report", "findings")
                )
                has_web_data = any(
                    bool(payload.get(k))
                    for k in ("results", "sub_results", "snippets", "fact", "answer", "summary")
                ) and payload.get("live") is not False
                is_empty = (
                    payload.get("found") is False
                    or bool(payload.get("error"))
                    or (tname == "web_search" and not has_web_data)
                    or (tname == "world_fact" and not has_fact_data)
                )
                q = str(payload.get("query") or user_text or "").strip()
                if is_empty and q:
                    return self._spawn_auto_background(
                        kind="llm",
                        params={"question": q, "reason": f"empty_tool_result:{tname}", "language": language},
                        trigger="auto_empty_tool",
                        sig=f"tool:{q[:48].lower()}",
                        now=now,
                        on_async_result=on_async_result,
                    )

        # 3. Auto LLM escalation when E4B expressed uncertainty/couldn't-find (even if it only ran a failed `tool_search`!)
        only_meta_search = bool(cmds) and all(c.get("name") in ("tool_search", "get_tools") for c in cmds)
        if pol.on_uncertainty and self.config.llm.enabled and (not cmds or only_meta_search) and assistant_spoken:
            if _UNCERTAINTY_RE.search(assistant_spoken):
                # Prefer explicit user_text; else grab query from misrouted tool_search; else infer from assistant's admission!
                ts_q = ""
                for c in cmds:
                    if c.get("name") == "tool_search" and isinstance(c.get("args"), dict):
                        ts_q = str(c["args"].get("query") or "").strip()
                        if ts_q:
                            break
                if user_text.strip():
                    q = user_text.strip()
                elif ts_q:
                    q = ts_q
                else:
                    q = (
                        f"The caller asked a question and the local assistant replied: \"{assistant_spoken}\". "
                        "Use Google Search to find and answer what the caller was asking concisely."
                    )
                return self._spawn_auto_background(
                    kind="llm",
                    params={"question": q, "reason": "low_confidence_hedge", "language": language},
                    trigger="auto_uncertainty",
                    sig=f"unc:{(ts_q or user_text or assistant_spoken)[:48].lower()}",
                    now=now,
                    on_async_result=on_async_result,
                )

        # 4. Auto LLM escalation when text query explicitly requests deep reasoning/coding/math
        if pol.on_complex_query and self.config.llm.enabled and not cmds and user_text:
            if _COMPLEX_QUERY_RE.search(user_text):
                return self._spawn_auto_background(
                    kind="llm",
                    params={"question": user_text.strip(), "reason": "complex_reasoning_query", "language": language},
                    trigger="auto_complex",
                    sig=f"cmp:{user_text[:48].lower()}",
                    now=now,
                    on_async_result=on_async_result,
                )

        return None

    def _spawn_auto_background(
        self,
        *,
        kind: str,
        params: Dict[str, Any],
        trigger: str,
        sig: str,
        now: float,
        on_async_result: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
    ) -> Optional[str]:
        with self._lock:
            if sig == self._last_auto_sig and (now - self._last_auto_ts) < self.config.auto_trigger.cooldown_s:
                return None
            self._last_auto_sig = sig
            self._last_auto_ts = now

        tag = f"auto_{kind}_{uuid.uuid4().hex[:5]}"
        self._emit_event("escalation_auto_triggered", {"id": tag, "kind": kind, "trigger": trigger, "params": params})

        def _worker() -> None:
            if kind == "human":
                res = self.run_human_escalation_sync(params, trigger=trigger)
                tool_name = "escalate_human"
                prio = "urgent"
            else:
                res = self.run_llm_escalation_sync(params, trigger=trigger)
                tool_name = "escalate"
                prio = "normal"

            if res.get("cancelled") or res.get("status") == "failed":
                return
            if on_async_result is not None:
                on_async_result(str(res.get("ticket_id", tag)), tool_name, res)
            elif self.delivery_queue is not None:
                self.delivery_queue.push(str(res.get("ticket_id", tag)), tool_name, res, priority=prio)

        threading.Thread(target=_worker, daemon=True, name=f"esc-{tag}").start()
        return tag


def parse_escalation_config(data: Optional[Dict[str, Any]]) -> EscalationConfig:
    """Parse an optional `escalation:` YAML/JSON dict into a typed `EscalationConfig`."""
    if not isinstance(data, dict):
        return EscalationConfig()
    llm_d = data.get("llm") if isinstance(data.get("llm"), dict) else {}
    hum_d = data.get("human") if isinstance(data.get("human"), dict) else {}
    auto_d = data.get("auto_trigger") if isinstance(data.get("auto_trigger"), dict) else {}

    return EscalationConfig(
        enabled=bool(data.get("enabled", True)),
        llm=LLMEscalationConfig(
            enabled=bool(llm_d.get("enabled", True)),
            provider=str(llm_d.get("provider", "gemini")),
            model=str(llm_d.get("model", "gemini-3.5-flash-lite")),
            api_key_env=str(llm_d.get("api_key_env", "GEMINI_API_KEY")),
            api_url=str(llm_d.get("api_url", "")),
            thinking_level=str(llm_d.get("thinking_level", "minimal")),
            google_search=bool(llm_d.get("google_search", True)),
            timeout_s=float(llm_d.get("timeout_s", 25.0)),
            max_output_tokens=int(llm_d.get("max_output_tokens", 2048)),
            fallback_local=bool(llm_d.get("fallback_local", True)),
        ),
        human=HumanEscalationConfig(
            enabled=bool(hum_d.get("enabled", True)),
            webhook_url=str(hum_d.get("webhook_url", "")),
            headers={str(k): str(v) for k, v in (hum_d.get("headers") or {}).items()},
            default_queue=str(hum_d.get("default_queue", "general_support")),
            callback_base_url=str(hum_d.get("callback_base_url", "")),
            timeout_s=float(hum_d.get("timeout_s", 6.0)),
            retries=int(hum_d.get("retries", 1)),
            ticket_log_path=str(hum_d.get("ticket_log_path", "artifacts/escalations/tickets.jsonl")),
        ),
        auto_trigger=AutoEscalationPolicy(
            enabled=bool(auto_d.get("enabled", True)),
            on_uncertainty=bool(auto_d.get("on_uncertainty", True)),
            on_empty_tool_result=bool(auto_d.get("on_empty_tool_result", True)),
            on_complex_query=bool(auto_d.get("on_complex_query", True)),
            on_human_request=bool(auto_d.get("on_human_request", True)),
            cooldown_s=float(auto_d.get("cooldown_s", 8.0)),
        ),
    )


def register_escalation_tools(
    task_mgr: AsyncTaskManager,
    escalation_mgr: AsyncEscalationManager,
    *,
    orchestrator: Optional[BackgroundAgentOrchestrator] = None,
) -> None:
    """Register `escalate`, `escalate_human`, and `escalation_status` tools into `AsyncTaskManager`."""
    if not escalation_mgr.config.enabled:
        return

    if escalation_mgr.config.llm.enabled:
        task_mgr.register_tool(
            name="escalate",
            fn=lambda params, ce: escalation_mgr.run_llm_escalation_sync(params, ce, trigger="explicit"),
            description=(
                f"Asynchronously escalate complex reasoning, math, coding, strategy, or deep analysis questions "
                f"to the stronger background cloud model ({escalation_mgr.config.llm.model}) while staying live on the call."
            ),
            category="escalation",
            tags=["escalate", "deep_think", "reasoning", "math", "coding", "analyze", "complex", "gemini", "second_opinion"],
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Complete self-contained question for the senior reasoning model"},
                    "reason": {
                        "type": "string",
                        "description": "Why escalating: deep_reasoning | math | coding | strategy | verification",
                    },
                    "language": {"type": "string", "description": "Reply language code: auto | en | ta | hi"},
                },
                "required": ["question"],
            },
            example_params={"question": "Compare the trade-offs of SQLite vs Postgres for edge kiosks", "reason": "architecture"},
        )

    if escalation_mgr.config.human.enabled:
        task_mgr.register_tool(
            name="escalate_human",
            fn=lambda params, ce: escalation_mgr.run_human_escalation_sync(params, ce, trigger="explicit"),
            description=(
                "Asynchronously escalate the call to a human specialist, manager, or ops/dispatch desk via webhook "
                "ticket while keeping the caller updated."
            ),
            category="escalation",
            tags=["human", "supervisor", "manager", "support", "dispatch", "handoff", "ticket", "escalate_human"],
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Short summary of the user's issue and context"},
                    "queue": {"type": "string", "description": "Target team queue (e.g. general_support, dispatch_supervisor, store_manager)"},
                    "urgency": {"type": "string", "description": "normal | urgent"},
                    "reason": {"type": "string", "description": "Reason for human handoff"},
                },
                "required": ["summary"],
            },
            example_params={"summary": "Customer needs manager approval for damaged order refund", "queue": "general_support", "urgency": "urgent"},
        )

    task_mgr.register_tool(
        name="escalation_status",
        fn=lambda params, ce: escalation_mgr.status_summary(),
        description="Check the live status of any running background model or human escalations.",
        category="escalation",
        tags=["escalation", "status", "ticket", "progress"],
        parameters={"type": "object", "properties": {}},
    )
