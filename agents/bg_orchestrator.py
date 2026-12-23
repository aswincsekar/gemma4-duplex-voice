"""Multi-Agent Background Orchestrator & Proactive Delivery Queue (v4.0).

Upgrades single-shot async tools into a full voice-native background agent runtime:
  - Named concurrent background agents (`research`, `compare`, `workspace`, `news_watch`, `reminder`)
    with live stage progress, elapsed time, and targeted keyword/ID cancellation.
  - Parallel sub-agent fan-out (`compare_topics`) comparing 2-4 cities/entities/topics concurrently.
  - Priority-aware `ProactiveDeliveryQueue`:
      * `urgent` (timers/reminders): delivers as soon as the user finishes speaking (`>= 0.15s` idle).
      * `normal` (research/comparisons): waits `>= 0.70s` of idle silence so it never cuts into a
        follow-up thought, batching simultaneous completions into one crisp spoken briefing.
  - Clean registration helper `register_v3_v4_tools(task_mgr, voice_engine, orchestrator)` that plugs
    directly into `AsyncTaskManager` and `tool_search` / `tool_execute`!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.background_worker import AsyncTaskManager, tool_deep_research
from agents.real_tools import (
    tool_check_weather_live,
    tool_get_time,
    tool_grep_files,
    tool_latest_news,
    tool_search_files,
    tool_web_search,
    tool_world_fact,
)


@dataclass
class BackgroundAgentRecord:
    agent_id: str
    label: str
    kind: str
    goal: str
    priority: str = "normal"  # "normal" | "urgent"
    status: str = "running"   # "running" | "completed" | "cancelled" | "failed"
    stage: str = "starting"
    started_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)

    def compact_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "label": self.label,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "elapsed_s": round(self.elapsed_s, 1),
        }


@dataclass
class ProactiveNotification:
    source_id: str
    name: str
    payload: Dict[str, Any]
    priority: str = "normal"  # "urgent" | "normal"
    created_at: float = field(default_factory=time.monotonic)


class ProactiveDeliveryQueue:
    """Non-intrusive delivery queue ensuring background agents never rudely interrupt user speech."""

    def __init__(self, normal_idle_s: float = 0.65, urgent_idle_s: float = 0.15) -> None:
        self.normal_idle_s = float(normal_idle_s)
        self.urgent_idle_s = float(urgent_idle_s)
        self._lock = threading.Lock()
        self._items: List[ProactiveNotification] = []

    def push(
        self,
        source_id: str,
        name: str,
        payload: Dict[str, Any],
        *,
        priority: str = "normal",
    ) -> None:
        with self._lock:
            self._items.append(
                ProactiveNotification(
                    source_id=source_id,
                    name=name,
                    payload=payload,
                    priority="urgent" if priority == "urgent" else "normal",
                )
            )

    def pending_count(self) -> int:
        with self._lock:
            return len(self._items)

    def pop_ready(self, *, user_idle_s: float, assistant_speaking: bool = False) -> List[ProactiveNotification]:
        """Return all ready notifications if the conversation is at a natural idle boundary."""
        if assistant_speaking:
            return []
        with self._lock:
            if not self._items:
                return []
            has_urgent = any(x.priority == "urgent" for x in self._items)
            needed_idle = self.urgent_idle_s if has_urgent else self.normal_idle_s
            if user_idle_s < needed_idle:
                return []
            ready = list(self._items)
            self._items.clear()
            # Urgent items first so reminders lead the spoken briefing
            ready.sort(key=lambda x: (0 if x.priority == "urgent" else 1, x.created_at))
            return ready


class BackgroundAgentOrchestrator:
    """Coordinates named concurrent background agents with progress tracking, parallel fan-out, and cancellation."""

    def __init__(self, delivery_queue: ProactiveDeliveryQueue) -> None:
        self.delivery_queue = delivery_queue
        self._lock = threading.Lock()
        self._counter = 0
        self._agents: Dict[str, BackgroundAgentRecord] = {}
        self._recent_completed: List[BackgroundAgentRecord] = []

    def _next_id(self) -> str:
        self._counter += 1
        return f"agent_{self._counter}"

    def active_summary(self) -> str:
        with self._lock:
            running = [a for a in self._agents.values() if a.status == "running"]
        if not running:
            return ""
        parts = [f"{a.agent_id}:{a.kind}({a.label[:28]}, {a.stage}, {a.elapsed_s:.0f}s)" for a in running]
        return "; ".join(parts)

    def has_running(self) -> bool:
        with self._lock:
            return any(a.status == "running" for a in self._agents.values())

    def status_report(self) -> Dict[str, Any]:
        with self._lock:
            running = [a.compact_dict() for a in self._agents.values() if a.status == "running"]
            recent = [a.compact_dict() for a in self._recent_completed[-4:]]
        return {
            "running_count": len(running),
            "running_agents": running,
            "recently_completed": recent,
        }

    def cancel(self, target: str = "all") -> Dict[str, Any]:
        t = str(target or "all").strip().lower()
        cancelled_ids: List[str] = []
        with self._lock:
            for aid, rec in list(self._agents.items()):
                if rec.status != "running":
                    continue
                match = (
                    t in ("", "all", "*")
                    or t == aid.lower()
                    or t in rec.label.lower()
                    or t in rec.kind.lower()
                    or t in rec.goal.lower()
                )
                if match:
                    rec.cancel_event.set()
                    rec.status = "cancelled"
                    rec.stage = "cancelled by user"
                    rec.finished_at = time.monotonic()
                    cancelled_ids.append(aid)
        if cancelled_ids:
            print(f"  [BG-Orchestrator] Cancelled agents: {cancelled_ids}", flush=True)
        return {"cancelled_count": len(cancelled_ids), "cancelled_ids": cancelled_ids}

    def spawn(
        self,
        *,
        kind: str,
        goal: str,
        label: str = "",
        priority: str = "normal",
        worker_fn: Optional[Callable[[BackgroundAgentRecord], Dict[str, Any]]] = None,
    ) -> BackgroundAgentRecord:
        with self._lock:
            aid = self._next_id()
            rec = BackgroundAgentRecord(
                agent_id=aid,
                label=(label or goal)[:48],
                kind=kind,
                goal=goal,
                priority=priority,
            )
            self._agents[aid] = rec

        print(f"  [BG-Orchestrator] Spawned {aid} ({kind}): {rec.label}", flush=True)

        def _runner() -> None:
            try:
                if worker_fn is not None:
                    out = worker_fn(rec)
                else:
                    out = self._run_builtin_kind(rec)
                if rec.cancel_event.is_set() or (isinstance(out, dict) and out.get("cancelled")):
                    rec.status = "cancelled"
                    rec.stage = "cancelled"
                    rec.finished_at = time.monotonic()
                    return
                rec.result = out
                rec.status = "completed"
                rec.stage = "done"
                rec.finished_at = time.monotonic()
                with self._lock:
                    self._recent_completed.append(rec)
                    if len(self._recent_completed) > 12:
                        self._recent_completed = self._recent_completed[-12:]
                print(
                    f"  [BG-Orchestrator] Completed {aid} ({kind}) in {rec.elapsed_s:.2f}s",
                    flush=True,
                )
                self.delivery_queue.push(
                    aid,
                    f"agent:{kind}",
                    {"agent_id": aid, "label": rec.label, "result": out},
                    priority=rec.priority,
                )
            except Exception as exc:
                rec.status = "failed"
                rec.stage = f"error: {exc}"
                rec.finished_at = time.monotonic()
                print(f"  [BG-Orchestrator] Failed {aid} ({kind}): {exc}", flush=True)

        t = threading.Thread(target=_runner, daemon=True, name=f"bg-{aid}-{kind}")
        t.start()
        return rec

    def _run_builtin_kind(self, rec: BackgroundAgentRecord) -> Dict[str, Any]:
        k = rec.kind.lower().strip()
        if k in ("news", "news_watch", "headlines"):
            rec.stage = "fetching live headlines"
            return tool_latest_news({"topic": rec.goal}, rec.cancel_event)
        if k in ("workspace", "code", "files"):
            rec.stage = "searching workspace files"
            files = tool_search_files({"pattern": rec.goal}, rec.cancel_event)
            if rec.cancel_event.is_set():
                return {"cancelled": True}
            rec.stage = "grepping workspace"
            grep = tool_grep_files({"pattern": rec.goal}, rec.cancel_event)
            return {"goal": rec.goal, "files": files, "grep": grep}
        # Default: deep multi-source research
        rec.stage = "researching encyclopedia, news & web"
        return tool_deep_research({"topic": rec.goal}, rec.cancel_event)

    def spawn_comparison(self, items: List[str], aspect: str = "overview") -> BackgroundAgentRecord:
        """Parallel fan-out sub-agent comparing 2-4 items/cities/entities simultaneously."""
        clean_items = [str(x).strip() for x in items if str(x).strip()][:4]
        label = " vs ".join(clean_items)

        def _worker(rec: BackgroundAgentRecord) -> Dict[str, Any]:
            rec.stage = f"comparing {len(clean_items)} items in parallel"
            asp = aspect.lower()
            results: Dict[str, Any] = {}

            def _one(item: str) -> Tuple[str, Dict[str, Any]]:
                if rec.cancel_event.is_set():
                    return item, {"cancelled": True}
                if "weather" in asp:
                    return item, tool_check_weather_live({"location": item}, rec.cancel_event)
                if "time" in asp or "clock" in asp:
                    return item, tool_get_time({"timezone": item}, rec.cancel_event)
                if "news" in asp:
                    return item, tool_latest_news({"topic": item}, rec.cancel_event)
                q = f"{item} {aspect}".strip() if aspect and asp != "overview" else item
                return item, tool_world_fact({"query": q}, rec.cancel_event)

            with ThreadPoolExecutor(max_workers=max(1, len(clean_items))) as pool:
                for name, res in pool.map(_one, clean_items):
                    results[name] = res
            return {"comparison": label, "aspect": aspect, "items": results}

        return self.spawn(kind="compare", goal=f"Compare {label} ({aspect})", label=label, worker_fn=_worker)

    def spawn_reminder(self, seconds: float, message: str) -> BackgroundAgentRecord:
        """Spawn an urgent proactive reminder agent that chimes in when the countdown ends."""
        secs = max(0.05, min(86400.0, float(seconds)))
        msg = str(message or "Timer finished").strip()

        def _worker(rec: BackgroundAgentRecord) -> Dict[str, Any]:
            end_t = time.monotonic() + secs
            while not rec.cancel_event.is_set():
                rem = end_t - time.monotonic()
                if rem <= 0:
                    break
                rec.stage = f"{int(rem)}s left"
                rec.cancel_event.wait(timeout=min(0.5, rem))
            if rec.cancel_event.is_set():
                return {"cancelled": True}
            return {"reminder_fired": True, "seconds": secs, "message": msg}

        return self.spawn(
            kind="reminder",
            goal=msg,
            label=f"in {int(secs)}s: {msg[:30]}",
            priority="urgent",
            worker_fn=_worker,
        )

    def spawn_pipeline(
        self,
        goal: str,
        steps: Optional[List[str]] = None,
    ) -> BackgroundAgentRecord:
        """v5.0 Multi-step dependent background workflow with live stage & percentage progress."""
        clean_goal = str(goal or "").strip()
        step_list = [str(s).strip().lower() for s in (steps or ["world_fact", "latest_news"]) if str(s).strip()][:4]
        if not step_list:
            step_list = ["world_fact", "latest_news"]

        def _worker(rec: BackgroundAgentRecord) -> Dict[str, Any]:
            outputs: List[Dict[str, Any]] = []
            total = len(step_list)
            for idx, st_name in enumerate(step_list):
                if rec.cancel_event.is_set():
                    return {"cancelled": True}
                pct = int(round((idx / float(total)) * 100.0))
                rec.stage = f"step {idx + 1}/{total} ({pct}%): {st_name}"
                if st_name in ("fact", "world_fact", "wiki", "verify"):
                    res = tool_world_fact({"query": clean_goal}, rec.cancel_event)
                elif st_name in ("news", "latest_news", "headlines"):
                    res = tool_latest_news({"topic": clean_goal}, rec.cancel_event)
                elif st_name in ("weather", "check_weather"):
                    res = tool_check_weather_live({"location": clean_goal}, rec.cancel_event)
                elif st_name in ("workspace", "code", "files"):
                    res = {
                        "files": tool_search_files({"pattern": clean_goal}, rec.cancel_event),
                        "grep": tool_grep_files({"pattern": clean_goal}, rec.cancel_event),
                    }
                else:
                    res = tool_deep_research({"topic": clean_goal}, rec.cancel_event)
                outputs.append({"step": st_name, "result": res})
            rec.stage = f"completed {total}/{total} steps (100%)"
            return {"pipeline_goal": clean_goal, "steps_completed": step_list, "outputs": outputs}

        return self.spawn(
            kind="pipeline",
            goal=clean_goal,
            label=f"pipeline: {clean_goal[:32]}",
            priority="normal",
            worker_fn=_worker,
        )


def register_v3_v4_tools(
    task_mgr: AsyncTaskManager,
    *,
    voice_engine: Optional[Any] = None,
    orchestrator: Optional[BackgroundAgentOrchestrator] = None,
    enable_v5_pipeline: bool = False,
) -> None:
    """Register v3 (`adjust_voice`), v4 (`spawn_agent`, `compare_topics`, `set_reminder`, `agent_status`, `cancel_agent`), and v5 (`agent_pipeline`) tools."""

    if voice_engine is not None:
        def _tool_adjust_voice(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            return voice_engine.update_controls(**args)

        task_mgr.register_tool(
            name="adjust_voice",
            fn=_tool_adjust_voice,
            category="voice_control",
            tags=[
                "voice", "pitch", "deeper", "higher", "faster", "slower", "speed", "pace",
                "expressive", "warm", "preset", "timbre", "blend", "phase", "tone", "speak",
            ],
            description=(
                "Live-adjust the assistant's own output voice quality: neural pitch_semitones (-6..+6) or pitch_delta, "
                "pitch_variance (0.65..1.55 expressiveness), speed (0.75..1.40) or speed_delta, "
                "preset ('studio_warm'|'crisp_pro'|'deep_calm'|'expressive'|'default'), or voice blend."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "preset": {"type": "string", "description": "studio_warm | crisp_pro | deep_calm | expressive | default"},
                    "pitch_semitones": {"type": "number", "description": "Absolute pitch shift in semitones (-6 to +6)"},
                    "pitch_delta": {"type": "number", "description": "Relative pitch change (e.g. -1.5 for deeper, +1.5 for higher)"},
                    "pitch_variance": {"type": "number", "description": "Expressiveness / intonation range (0.7 calm .. 1.4 expressive)"},
                    "speed": {"type": "number", "description": "Speaking rate (0.75 slow .. 1.35 fast)"},
                    "speed_delta": {"type": "number", "description": "Relative speed change (e.g. +0.15 faster, -0.15 slower)"},
                    "voice": {"type": "string", "description": "Voice ID or blend like 'am_echo:0.55+am_michael:0.45' or 'af_heart'"},
                    "reset": {"type": "boolean", "description": "Reset voice to default"},
                },
                "required": [],
            },
            example_params={"pitch_delta": -1.5, "speed_delta": -0.1},
        )

    if orchestrator is not None:
        def _tool_spawn_agent(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            kind = str(args.get("kind", "research")).strip()
            goal = str(args.get("goal", args.get("topic", args.get("query", "")))).strip()
            label = str(args.get("label", "")).strip()
            if not goal:
                return {"error": "Provide a `goal` for the background agent."}
            rec = orchestrator.spawn(kind=kind, goal=goal, label=label)
            return {"spawned": True, "agent_id": rec.agent_id, "kind": rec.kind, "label": rec.label}

        def _tool_compare(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            raw_items = args.get("items", args.get("topics", []))
            if isinstance(raw_items, str):
                items = [x.strip() for x in re.split(r"\s*(?:,|vs\.?|and)\s*", raw_items) if x.strip()]
            else:
                items = [str(x).strip() for x in (raw_items or []) if str(x).strip()]
            if len(items) < 2:
                return {"error": "Provide at least 2 items to compare."}
            aspect = str(args.get("aspect", "overview")).strip()
            rec = orchestrator.spawn_comparison(items=items, aspect=aspect)
            return {"spawned": True, "agent_id": rec.agent_id, "comparing": items, "aspect": aspect}

        def _tool_set_reminder(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            secs = float(args.get("seconds", 0) or 0)
            mins = float(args.get("minutes", 0) or 0)
            total_s = secs + mins * 60.0
            if total_s <= 0:
                total_s = 60.0
            msg = str(args.get("message", args.get("label", "Your reminder is up"))).strip()
            rec = orchestrator.spawn_reminder(seconds=total_s, message=msg)
            return {"scheduled": True, "agent_id": rec.agent_id, "seconds": int(total_s), "message": msg}

        def _tool_agent_status(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            return orchestrator.status_report()

        def _tool_cancel_agent(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
            target = str(args.get("target", args.get("agent_id", "all"))).strip()
            return orchestrator.cancel(target)

        task_mgr.register_tool(
            name="spawn_agent",
            fn=_tool_spawn_agent,
            category="background_agents",
            tags=["agent", "background", "spawn", "research", "worker", "delegate", "parallel", "async", "watch"],
            description="Spawn a named non-blocking background agent ('research', 'news_watch', or 'workspace') that works in parallel while we keep talking and reports back when done.",
            parameters={
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "description": "research | news_watch | workspace"},
                    "goal": {"type": "string", "description": "What the background agent should investigate"},
                    "label": {"type": "string", "description": "Short 2-4 word display label"},
                },
                "required": ["goal"],
            },
            example_params={"kind": "research", "goal": "solid state battery breakthroughs 2026"},
        )

        task_mgr.register_tool(
            name="compare_topics",
            fn=_tool_compare,
            category="background_agents",
            tags=["compare", "comparison", "versus", "vs", "side", "parallel", "weather", "cities", "topics", "agent"],
            description="Fan out parallel background sub-agents to compare 2-4 cities, topics, or entities side-by-side (e.g. weather, time, news, or world facts).",
            parameters={
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "string"}, "description": "2-4 items to compare"},
                    "aspect": {"type": "string", "description": "weather | time | news | overview"},
                },
                "required": ["items"],
            },
            example_params={"items": ["Tokyo", "Paris", "Pune"], "aspect": "weather"},
        )

        task_mgr.register_tool(
            name="set_reminder",
            fn=_tool_set_reminder,
            category="background_agents",
            tags=["remind", "reminder", "alarm", "countdown", "timer", "alert", "notify", "minutes", "seconds"],
            description="Schedule a proactive background reminder that chimes in naturally when the time is up.",
            parameters={
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "description": "Countdown in seconds"},
                    "minutes": {"type": "number", "description": "Countdown in minutes"},
                    "message": {"type": "string", "description": "What to remind the user about"},
                },
                "required": ["message"],
            },
            example_params={"minutes": 2, "message": "check the oven"},
        )

        task_mgr.register_tool(
            name="agent_status",
            fn=_tool_agent_status,
            category="background_agents",
            tags=["status", "agents", "running", "background", "progress", "tasks", "doing", "active"],
            description="Check the live status, stage, and elapsed time of all running and recently completed background agents.",
            parameters={"type": "object", "properties": {}, "required": []},
            example_params={},
        )

        task_mgr.register_tool(
            name="cancel_agent",
            fn=_tool_cancel_agent,
            category="background_agents",
            tags=["cancel", "stop", "abort", "kill", "agent", "background", "never", "mind"],
            description="Cancel a specific running background agent by ID/keyword or cancel 'all' background agents.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "'all', agent ID like 'agent_1', or keyword like 'battery'"},
                },
                "required": [],
            },
            example_params={"target": "all"},
        )

        if enable_v5_pipeline:
            def _tool_agent_pipeline(args: Dict[str, Any], cancel_event: threading.Event, progress_cb=None) -> Dict[str, Any]:
                goal = str(args.get("goal", args.get("topic", ""))).strip()
                if not goal:
                    return {"error": "Provide a `goal` for the background pipeline."}
                raw_steps = args.get("steps", ["world_fact", "latest_news"])
                if isinstance(raw_steps, str):
                    steps = [x.strip() for x in re.split(r"[,>->\s]+", raw_steps) if x.strip()]
                else:
                    steps = [str(x).strip() for x in (raw_steps or []) if str(x).strip()]
                rec = orchestrator.spawn_pipeline(goal=goal, steps=steps)
                return {"spawned": True, "agent_id": rec.agent_id, "kind": "pipeline", "goal": goal, "steps": steps}

            task_mgr.register_tool(
                name="agent_pipeline",
                fn=_tool_agent_pipeline,
                category="background_agents",
                tags=["pipeline", "workflow", "multistep", "chain", "briefing", "report", "facts", "news", "agent"],
                description=(
                    "Run a multi-step background agent pipeline (e.g. steps=['world_fact', 'latest_news'] or "
                    "['workspace', 'deep_research']) with live progress tracking and non-intrusive briefing delivery."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "Topic or goal for the multi-step briefing"},
                        "steps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Ordered steps: world_fact, latest_news, weather, workspace, deep_research",
                        },
                    },
                    "required": ["goal"],
                },
                example_params={"goal": "SpaceX Starship", "steps": ["world_fact", "latest_news"]},
            )
