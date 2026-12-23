"""Phase 1 Multi-Turn In-Flight Task State Injection & L=3 Audio-Slot Memory.

Pure Python + NumPy (shared by Mac MLX live runtime, GCP PyTorch GPU eval, and CPU unit tests).
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


_ROLE_LEAK_RE = re.compile(r"(?:^|\n|\s)(?:User|Assistant|System)\s*:\s*$", re.IGNORECASE)
_ROLE_LEAK_MID_RE = re.compile(r"(?:^|\n)\s*(?:User|Assistant|System)\s*:", re.IGNORECASE)


def strip_role_leak(text: str) -> Tuple[str, bool]:
    """Trim hallucinated chat-transcript role markers (`User:`, `Assistant:`, `System:`).

    Returns `(cleaned_text, had_leak)`.
    """
    if not text:
        return "", False
    m = _ROLE_LEAK_MID_RE.search(text)
    if m:
        return text[: m.start()].rstrip(), True
    m2 = _ROLE_LEAK_RE.search(text)
    if m2:
        return text[: m2.start()].rstrip(), True
    return text, False


_IGNORE_TAG_TARGETS = ("<ignore/>", "<ignore />", "<ignore>")


def classify_ignore_stream(text: str) -> str:
    """Classify incremental post-`</think>` output for v7 `<ignore/>` silent suppression.

    Returns:
      - `"ignore"`: Confirmed `<ignore/>` tag — suppress TTS and skip dialogue memory.
      - `"pending"`: Leading prefix could still complete into `<ignore/>` — buffer 1-2 tokens.
      - `"speak"`: Normal spoken text or `<tool_call>` — stream immediately with zero latency.
    """
    s = str(text or "").lstrip().lower()
    if not s:
        return "pending"
    if not s.startswith("<"):
        return "speak"
    for tag in _IGNORE_TAG_TARGETS:
        if s.startswith(tag):
            return "ignore"
    for tag in _IGNORE_TAG_TARGETS:
        if tag.startswith(s):
            return "pending"
    return "speak"


_LEAKED_TOOL_PREFIX_RE = re.compile(r"^\s*called\s+tools?\s*[:(\s]", re.IGNORECASE)
_LEAKED_TOOL_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*(\{[\s\S]*?\})\s*\)")
_INTERNAL_TAG_RE = re.compile(r"</?(?:think|say|ignore|tool_call|tool_response)\s*/?>", re.IGNORECASE)


def classify_leaked_tool_stream(text: str) -> str:
    """Detect leaked internal tool-history phrasing (`Called tools: ...`) before TTS.

    Returns:
      - `"leaked"`: Confirmed leaked tool monologue (`Called tools: ...`) — suppress TTS & recover tool call.
      - `"pending"`: Short leading prefix of `"called tool"` — hold 1 token before emitting.
      - `"speak"`: Normal speech — stream immediately with zero added latency.
    """
    s = str(text or "").lstrip().lower()
    if not s:
        return "pending"
    if _LEAKED_TOOL_PREFIX_RE.match(s):
        return "leaked"
    if len(s) < 12 and ("called tool".startswith(s) or "called tools:".startswith(s)):
        return "pending"
    return "speak"


_NATIVE_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)


def _parse_python_tool_call(body: str) -> Optional[Dict[str, Any]]:
    """Safely parse `fn(k="v", ...)` or `ns.fn(k="v")` inside `<tool_call>` via AST literal_eval."""
    clean = re.sub(r"</?think>", "", body or "", flags=re.IGNORECASE).strip()
    if not clean:
        return None
    for line in [clean] + [ln.strip() for ln in clean.splitlines() if ln.strip()]:
        if "(" not in line or ")" not in line:
            continue
        try:
            tree = ast.parse(line, mode="eval")
        except SyntaxError:
            continue
        call = tree.body
        if not isinstance(call, ast.Call):
            continue
        # Resolve fn or ns.fn name
        parts: List[str] = []
        fn_node: Any = call.func
        while isinstance(fn_node, ast.Attribute):
            parts.append(fn_node.attr)
            fn_node = fn_node.value
        if isinstance(fn_node, ast.Name):
            parts.append(fn_node.id)
        else:
            continue
        name = ".".join(reversed(parts)).strip()
        if not name:
            continue
        args: Dict[str, Any] = {}
        ok = True
        for kw in call.keywords:
            if kw.arg is None:
                ok = False
                break
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                ok = False
                break
        if not ok:
            continue
        if call.args and not args:
            try:
                pos = [ast.literal_eval(a) for a in call.args]
                if len(pos) == 1 and isinstance(pos[0], dict):
                    args = pos[0]
                elif len(pos) == 1:
                    args = {"query": pos[0]} if name == "web_search" else {"value": pos[0]}
            except Exception:
                continue
        return {"action": "TOOL", "name": name, "args": args}
    return None


def parse_native_tool_call_blocks(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract `<tool_call>...</tool_call>` blocks supporting JSON and Python-call syntax, deduplicated."""
    cmds: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for m in _NATIVE_TOOL_BLOCK_RE.finditer(raw_text or ""):
        body = m.group(1).strip()
        parsed: Optional[Dict[str, Any]] = None
        # 1. Try JSON object (with or without stray </think> around it)
        jm = re.search(r"\{[\s\S]*\}", body)
        if jm:
            try:
                obj = json.loads(jm.group(0))
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", obj.get("args", {}))
                    if not isinstance(args, dict):
                        args = {"value": args}
                    parsed = {"action": "TOOL", "name": str(obj["name"]).strip(), "args": args}
            except Exception:
                parsed = None
        # 2. Fallback: safe Python-call syntax e.g. web_search(query="...")
        if parsed is None:
            parsed = _parse_python_tool_call(body)
        if parsed is not None:
            sig = (parsed["name"], json.dumps(parsed["args"], sort_keys=True, default=str))
            if sig not in seen:
                seen.add(sig)
                cmds.append(parsed)
    cleaned = _NATIVE_TOOL_BLOCK_RE.sub("", raw_text or "").strip()
    return cleaned, cmds


def extract_leaked_tool_calls(
    text: str,
    valid_tool_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Recover structured tool calls from leaked `Called tools: fn({...})` output."""
    if not text or not _LEAKED_TOOL_PREFIX_RE.match(text):
        return []
    norm_map: Dict[str, str] = {}
    if valid_tool_names:
        for nm in valid_tool_names:
            norm_map[re.sub(r"[^a-z0-9]", "", str(nm).lower())] = str(nm)
    out: List[Dict[str, Any]] = []
    for m in _LEAKED_TOOL_CALL_RE.finditer(text):
        raw_name = m.group(1).strip()
        raw_json = m.group(2).strip()
        try:
            args = json.loads(raw_json)
            if not isinstance(args, dict):
                continue
        except Exception:
            continue
        key = re.sub(r"[^a-z0-9]", "", raw_name.lower())
        resolved = norm_map.get(key, raw_name) if norm_map else raw_name
        out.append({"name": resolved, "args": args})
    return out


_TOOL_BLOCK_RE = re.compile(
    r"<(?:tool_call|tool_response)\b[^>]*>.*?</(?:tool_call|tool_response)>",
    re.IGNORECASE | re.DOTALL,
)


def strip_internal_tags(text: str) -> str:
    """Strip internal XML blocks (`<tool_call>...</tool_call>`) and stray tags (`<think>`, `<say>`, `<ignore/>`) before TTS."""
    if not text:
        return ""
    cleaned = _TOOL_BLOCK_RE.sub(" ", text)
    return re.sub(r"\s+", " ", _INTERNAL_TAG_RE.sub(" ", cleaned)).strip()


def unwrap_execute_cmd(cmd: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Unwrap meta-tool `execute(name, params)` into `(target_tool_name, target_params)`."""
    cname = str(cmd.get("name", "")).strip()
    cargs = dict(cmd.get("args", {}) or {})
    if cname == "execute":
        inner_name = str(cargs.get("name", cargs.get("tool", ""))).strip()
        inner_params = cargs.get("params", cargs.get("arguments", {}))
        if not isinstance(inner_params, dict):
            inner_params = {"value": inner_params}
        if inner_name:
            return inner_name, dict(inner_params)
    return cname, cargs


_IMMEDIATE_CONFIRM_TOOLS = {"set_timer", "cancel"}
_INSTANT_LOCAL_TOOLS = {
    "get_time",
    "calculate",
    "convert_units",
    "save_note",
    "read_notes",
    "system_status",
    "search_files",
    "grep_files",
    "read_file",
    "estimate_route",
}
_KNOWN_SLOW_TOOLS = {"deep_research", "find_loads", "book_load", "background_lookup"}


def compute_tool_ack_delay(
    cmds: Sequence[Dict[str, Any]],
    *,
    base_delay: float = 7.0,
    slow_tool_delay: Optional[float] = None,
) -> Optional[float]:
    """Return how long (in seconds) to wait silently before speaking a slow-task bridge.

    - `None`: instant local tool (`get_time`, `calculate`, `grep_files`, `read_file`, etc. -> zero filler!)
    - `0.0`: immediate action confirmation (`set_timer`, silent `cancel`)
    - `slow_tool_delay` (default `min(base_delay, 5.0)`): known long-running tasks (`deep_research`, `find_loads`)
    - `base_delay` (default `7.0s`, configurable 5.0–10.0s via `--slow_ack_delay`): normal live lookups
      (`web_search`, `check_weather`, `run_bash`) — silent if they finish within the window, calm heads-up
      ONLY if still running past `due_t` while the user is waiting quietly!
    """
    unwrapped = [unwrap_execute_cmd(c) for c in cmds]
    names = [n for n, _ in unwrapped if n and n not in ("get_tools", "tool_search", "get_tool_detail")]
    if not names:
        return None
    if any(n in _IMMEDIATE_CONFIRM_TOOLS for n in names):
        return 0.0
    base = max(0.5, float(base_delay))
    if any(n in _KNOWN_SLOW_TOOLS for n in names):
        return float(slow_tool_delay) if slow_tool_delay is not None else min(base, 5.0)
    if all(n in _INSTANT_LOCAL_TOOLS for n in names):
        return None
    if len(names) >= 2:
        return round(max(5.0, base - 1.0), 2) if base >= 5.0 else round(max(0.5, base - 0.4), 2)
    return round(base, 2)


def format_inflight_tasks_block(
    active_tasks: Sequence[Any],
    superseded_ids: Optional[Set[str]] = None,
    recent_completed: Optional[Sequence[Dict[str, Any]]] = None,
    now_monotonic: Optional[float] = None,
) -> str:
    """Format live in-flight (and optional very recent) background tasks for prompt injection.

    Returns an empty string when there are no active/recent tasks so idle turns incur zero extra tokens.
    """
    sup = superseded_ids or set()
    now_t = time.monotonic() if now_monotonic is None else float(now_monotonic)
    lines: List[str] = []

    for t in active_tasks:
        tid = str(getattr(t, "task_id", "") or (t.get("task_id", "") if isinstance(t, dict) else ""))
        if not tid or tid in sup:
            continue
        tname = str(getattr(t, "tool_name", "") or (t.get("tool_name", "") if isinstance(t, dict) else ""))
        if isinstance(t, dict):
            targs = t.get("params") if isinstance(t.get("params"), dict) else t.get("args", {})
        else:
            targs = getattr(t, "params", None)
            if not isinstance(targs, dict):
                targs = getattr(t, "args", None)
        if not isinstance(targs, dict):
            targs = {}
        started_at = getattr(t, "started_at", None) if not isinstance(t, dict) else t.get("started_at")
        progress = str(getattr(t, "progress", "") or (t.get("progress", "") if isinstance(t, dict) else "")).strip()
        elapsed_str = ""
        if isinstance(started_at, (int, float)) and started_at > 0:
            elapsed_s = max(0.0, now_t - float(started_at))
            elapsed_str = f" {elapsed_s:.1f}s"
        args_str = json.dumps(targs, ensure_ascii=False)
        if len(args_str) > 100:
            args_str = args_str[:97] + "..."
        status_note = f"running{elapsed_str}" + (f", {progress[:50]}" if progress else "")
        lines.append(f"- {tid}: {tname}({args_str}) [{status_note}]")

    if recent_completed:
        for item in recent_completed[-3:]:
            age = now_t - float(item.get("finished_at", 0.0))
            if age <= 20.0:
                tid = str(item.get("task_id", ""))
                tname = str(item.get("tool_name", ""))
                summary = " ".join(str(item.get("summary", "")).split())[:100]
                if tid and tname:
                    lines.append(f"- {tid}: {tname} [completed {age:.0f}s ago: {summary}]")

    if not lines:
        return ""
    return (
        "[IN_FLIGHT_TASKS] (already running in background — do not duplicate; "
        "on 'also add X' only call X; on 'is it done?' report status without a tool; "
        "on 'cancel'/'never mind'/'change X to Y' call cancel(task_id) first):\n"
        + "\n".join(lines)
    )


def format_recent_tool_results_block(
    recent_completed: Optional[Sequence[Dict[str, Any]]],
    now_monotonic: Optional[float] = None,
    max_age_sec: float = 300.0,
    max_items: int = 2,
    max_chars_per_item: int = 520,
) -> str:
    """Format recently completed structured tool results so follow-up questions answer directly from exact data."""
    if not recent_completed:
        return ""
    now_t = time.monotonic() if now_monotonic is None else float(now_monotonic)
    lines: List[str] = []
    for item in list(recent_completed)[-max(1, int(max_items)) :]:
        age = now_t - float(item.get("finished_at", 0.0))
        if age < 0.0 or age > float(max_age_sec):
            continue
        tid = str(item.get("task_id", "")).strip()
        tname = str(item.get("tool_name", "")).strip()
        if not tname:
            continue
        raw_data = item.get("data")
        if raw_data is not None:
            if isinstance(raw_data, str):
                payload = " ".join(raw_data.split())
            else:
                payload = json.dumps(raw_data, ensure_ascii=False, separators=(",", ":"))
        else:
            payload = " ".join(str(item.get("summary", "")).split())
        if not payload:
            continue
        if len(payload) > max_chars_per_item:
            payload = payload[: max_chars_per_item - 3] + "..."
        tag = f"{tid} {tname}" if tid else tname
        lines.append(f"- {tag} ({age:.0f}s ago): {payload}")
    if not lines:
        return ""
    return (
        "[RECENT_TOOL_RESULTS] (exact data already fetched — answer directly in 1-2 natural spoken sentences "
        "ONLY if the exact detail asked is explicitly written below. "
        "CRITICAL: if the user asks for ANY date, timeline, fact, or entity NOT explicitly written below, "
        "pushes back ('but when...', 'are you sure?'), repeats a factual question, or says your answer was wrong, "
        "NEVER guess from memory or repeat prior assistant text — immediately emit a new <tool_call> such as web_search! "
        "NEVER say you are checking, double-checking, or loading unless you actually emit a <tool_call>):\n"
        + "\n".join(lines)
    )


_DIAG_REFUSAL_PATTERNS = (
    "don't have access to your spoken",
    "do not have access to your spoken",
    "don't have access to audio",
    "do not have access to audio",
    "only see and process the text",
    "only process text",
    "cannot hear",
    "can't hear",
    "unable to hear",
    "unable to listen",
    "no audio input",
    "as an ai",
    "as a text-based",
    "cannot transcribe",
    "can't transcribe",
    "please type your",
    "text you type here",
)


def is_diagnostic_refusal(text: str) -> bool:
    """Detect Qwen meta-refusals from `decode_repeat_diagnostic` so they never poison multi-turn dialogue history."""
    low = " ".join(str(text or "").strip().lower().split())
    if not low:
        return True
    return any(pat in low for pat in _DIAG_REFUSAL_PATTERNS)


@dataclass
class AudioDialogueTurn:
    """One historical turn storing raw L=3 audio slots (y_hat) alongside optional text + assistant reply."""

    y_hat: Optional[np.ndarray] = None
    user_text: str = ""
    assistant_text: str = ""


class MultiTurnAudioMemory:
    """Rolling multi-turn memory supporting BOTH raw L=3 audio-slot splicing and text fallback."""

    def __init__(self, max_turns: int = 4) -> None:
        self.max_turns = max(1, int(max_turns))
        self.turns: Deque[AudioDialogueTurn] = deque(maxlen=self.max_turns)

    def clear(self) -> None:
        self.turns.clear()

    def add_turn(
        self,
        y_hat: Optional[np.ndarray] = None,
        user_text: str = "",
        assistant_text: str = "",
    ) -> None:
        """Record a completed or barged-in turn (never drops a turn even if user_text is empty!)."""
        u_clean = " ".join(str(user_text or "").strip().split())[:220]
        a_clean = " ".join(str(assistant_text or "").strip().split())[:280]
        y_store = np.asarray(y_hat, dtype=np.float16).copy() if y_hat is not None else None
        if y_store is None and not u_clean and not a_clean:
            return
        self.turns.append(AudioDialogueTurn(y_hat=y_store, user_text=u_clean, assistant_text=a_clean))

    def update_last_assistant(self, assistant_text: str, append_if_answered: bool = True) -> None:
        """Attach completed background tool answer onto the latest turn (or append if side-chat happened)."""
        clean = " ".join(str(assistant_text or "").strip().split())[:280]
        if not clean:
            return
        if self.turns:
            prev = self.turns[-1].assistant_text
            if not prev or prev.startswith("Called tool") or prev.startswith("<tool_call>"):
                self.turns[-1].assistant_text = clean
            elif append_if_answered:
                self.turns[-1].assistant_text = (prev + " " + clean)[:340]
            else:
                self.turns[-1].assistant_text = clean
        else:
            self.turns.append(AudioDialogueTurn(y_hat=None, user_text="", assistant_text=clean))

    def truncate_last_assistant(self, heard_prefix: str) -> Optional[str]:
        """Replace the latest non-tool assistant turn with the exact heard prefix after a barge-in interrupt."""
        if not self.turns:
            return None
        prev = self.turns[-1].assistant_text
        if not prev or prev.startswith("<tool_call>") or prev.startswith("Called tool"):
            return None
        truncated = reconcile_interrupted_assistant_text(prev, heard_prefix)
        if not truncated:
            return None
        self.turns[-1].assistant_text = truncated[:280]
        return self.turns[-1].assistant_text

    def last_user_text(self) -> str:
        for turn in reversed(self.turns):
            if turn.user_text:
                return turn.user_text
        return ""

    def update_turn_user_text(self, turn_obj: Optional[AudioDialogueTurn], user_text: str) -> bool:
        """Backfill deferred `[L=3 Heard]` text onto a previously recorded turn."""
        clean = " ".join(str(user_text or "").strip().split())[:220]
        if not clean or turn_obj is None:
            return False
        if any(t is turn_obj for t in self.turns):
            turn_obj.user_text = clean
            return True
        return False

    def build_prompt_with_spans(
        self,
        tokenizer: Any,
        sys_prompt: str,
        current_y_hat: np.ndarray,
        slot_tok: int,
        mode: str = "audio_slots",
        inflight_block: str = "",
        enable_thinking: bool = True,
        use_history: bool = True,
    ) -> Tuple[List[int], List[Tuple[int, int, np.ndarray]]]:
        """Build token IDs + exact (start, end, y_hat) spans for multi-turn L=3 injection.

        - `mode="audio_slots"`: splices raw `y_hat` embeddings at L=3 for EVERY historical turn that has
          audio (eliminating barge-in amnesia and `L=3 Heard` transcription drift!) plus the current turn.
        - `mode="text_history"`: injects historical turns as text (`user_text`) and splices only `current_y_hat`.
        """
        full_sys = sys_prompt.rstrip()
        if inflight_block and inflight_block.strip():
            full_sys = f"{full_sys}\n\n{inflight_block.strip()}"

        msgs: List[Dict[str, str]] = [{"role": "system", "content": full_sys}]
        sentinel_to_yhat: Dict[str, np.ndarray] = {}

        if use_history and self.turns:
            for idx, turn in enumerate(self.turns):
                if mode == "audio_slots" and turn.y_hat is not None:
                    sent = f"__L3_AUDIO_HIST_{idx}__"
                    sentinel_to_yhat[sent] = turn.y_hat
                    msgs.append({"role": "user", "content": sent})
                elif turn.user_text:
                    msgs.append({"role": "user", "content": turn.user_text})
                elif turn.assistant_text:
                    # Keep valid alternating user/assistant roles even if a rapid barge-in left user_text empty
                    msgs.append({"role": "user", "content": "(spoken request)"})
                else:
                    continue

                if turn.assistant_text:
                    msgs.append({"role": "assistant", "content": turn.assistant_text})

        cur_sent = "__L3_AUDIO_CURRENT__"
        sentinel_to_yhat[cur_sent] = np.asarray(current_y_hat)
        msgs.append({"role": "user", "content": cur_sent})

        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

        # Split rendered prompt sequentially around each sentinel in order and expand into [slot_tok] * K
        prompt_ids: List[int] = []
        audio_spans: List[Tuple[int, int, np.ndarray]] = []
        ordered_sentinels = [s for s in sentinel_to_yhat.keys() if s in rendered]
        # Preserve exact appearance order in rendered string
        ordered_sentinels.sort(key=lambda s: rendered.index(s))

        cursor = 0
        for sent in ordered_sentinels:
            pos = rendered.index(sent, cursor)
            seg_text = rendered[cursor:pos]
            if seg_text:
                prompt_ids.extend(tokenizer.encode(seg_text, add_special_tokens=False))
            y_arr = sentinel_to_yhat[sent]
            k = int(y_arr.shape[0])
            span_start = len(prompt_ids)
            prompt_ids.extend([int(slot_tok)] * k)
            span_end = len(prompt_ids)
            audio_spans.append((span_start, span_end, y_arr))
            cursor = pos + len(sent)

        tail_text = rendered[cursor:]
        if tail_text:
            prompt_ids.extend(tokenizer.encode(tail_text, add_special_tokens=False))

        return prompt_ids, audio_spans


def _clone_state_containers(obj: Any) -> Any:
    """Recursively copy Python containers while leaving immutable array/scalar leaves intact."""
    if isinstance(obj, list):
        return [_clone_state_containers(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_containers(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _clone_state_containers(v) for k, v in obj.items()}
    return obj


def clone_prompt_cache(snapshot_cache: List[Any]) -> List[Any]:
    """Safely clone a pre-evaluated MLX hybrid prompt cache (KVCache + ArraysCache) per turn.

    - Creates brand-new per-layer cache instances (`cls.from_state(...)`) with fresh Python containers
      so GatedDeltaNet `ArraysCache.cache[i] = ...` and `KVCache.offset += ...` NEVER mutate the snapshot.
    - Leaves pre-evaluated immutable array buffers shared copy-on-write until updated (~0.1 ms clone cost).
    """
    cloned: List[Any] = []
    for layer_cache in snapshot_cache:
        cls = type(layer_cache)
        if hasattr(cls, "from_state") and hasattr(layer_cache, "state"):
            cloned.append(cls.from_state(_clone_state_containers(layer_cache.state)))
        else:
            import copy

            cloned.append(copy.deepcopy(layer_cache))
    return cloned


def trim_snapshot_kv_caches(snapshot_cache: List[Any]) -> None:
    """Trim any KVCache padding to exact `offset` so subsequent updates allocate fresh concatenated buffers."""
    for layer_cache in snapshot_cache:
        if (
            hasattr(layer_cache, "keys")
            and hasattr(layer_cache, "values")
            and hasattr(layer_cache, "offset")
            and layer_cache.keys is not None
            and layer_cache.values is not None
            and not isinstance(layer_cache.keys, (tuple, list))
        ):
            off = int(layer_cache.offset)
            if off > 0 and len(layer_cache.keys.shape) >= 3 and int(layer_cache.keys.shape[2]) > off:
                layer_cache.keys = layer_cache.keys[..., :off, :]
                layer_cache.values = layer_cache.values[..., :off, :]


def collect_cache_arrays(cache_list: List[Any]) -> List[Any]:
    """Collect all non-None tensor leaves from a cache list for one-shot `mx.eval(...)`."""
    leaves: List[Any] = []

    def _walk(obj: Any) -> None:
        if obj is None or isinstance(obj, (int, float, bool, str)):
            return
        if isinstance(obj, (list, tuple)):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                _walk(x)
        else:
            leaves.append(obj)

    for c in cache_list:
        if hasattr(c, "state"):
            _walk(c.state)
    return leaves


class IncrementalTokenDecoder:
    """O(1)-per-token UTF-8-safe incremental tokenizer decoder (avoids O(N^2) full-sequence decode)."""

    def __init__(self, tokenizer: Any, skip_special_tokens: bool = False, window: int = 24) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.window = max(8, int(window))
        self._ids: List[int] = []
        self._ckpt: int = 0
        self._emitted_in_tail: int = 0
        self._chunks: List[str] = []

    def append(self, tok_id: int) -> Tuple[str, str]:
        """Append one token ID and return `(new_delta, full_text_so_far)`."""
        self._ids.append(int(tok_id))
        tail_ids = self._ids[self._ckpt :]
        tail_str = self.tokenizer.decode(tail_ids, skip_special_tokens=self.skip_special_tokens)
        # Hold back incomplete multi-byte UTF-8 replacement chars at the very end until next token arrives
        safe_len = len(tail_str)
        if tail_str.endswith("\ufffd"):
            safe_len = len(tail_str.rstrip("\ufffd"))
        delta = tail_str[self._emitted_in_tail : safe_len] if safe_len > self._emitted_in_tail else ""
        if delta:
            self._emitted_in_tail = safe_len
            self._chunks.append(delta)
        # Advance checkpoint on safe ASCII word/punctuation boundaries to keep decode strictly O(1)
        if (
            len(tail_ids) >= self.window
            and safe_len == len(tail_str)
            and tail_str
            and tail_str[-1] in (" ", "\n", ".", ",", "!", "?", ";", ":", ">", "}", "]")
        ):
            self._ckpt = len(self._ids)
            self._emitted_in_tail = 0
        return delta, "".join(self._chunks)

    @property
    def full_text(self) -> str:
        return "".join(self._chunks)


def compute_trailing_silence_sec(
    wav: np.ndarray,
    floor_thr: float,
    sr: int = 16000,
    blk_ms: int = 40,
) -> float:
    """Measure exact continuous trailing silence duration (seconds) at the end of `wav`."""
    blk = max(1, int(sr * blk_ms / 1000))
    n_blk = len(wav) // blk
    if n_blk == 0:
        return 0.0
    blks = wav[len(wav) - n_blk * blk :].reshape(n_blk, blk)
    rms = np.sqrt(np.mean(blks * blks, axis=1) + 1e-12)
    silent = 0
    for r in rms[::-1]:
        if float(r) <= floor_thr:
            silent += 1
        else:
            break
    return silent * (blk / float(sr))


def decide_endpoint_action(
    turn_info: Optional[Dict[str, Any]],
    active_sec: float,
    silence_sec: float,
) -> str:
    """Adaptive Turn-Head endpointing policy.

    Returns:
      - `"TRIGGER"`: user finished their turn -> respond immediately.
      - `"WAIT"`: user paused mid-sentence (`KEEP_LISTENING`) or hasn't paused long enough yet.
    """
    if active_sec >= 12.0:
        return "TRIGGER"
    if turn_info is None:
        return "TRIGGER" if silence_sec >= 0.48 else "WAIT"

    label = str(turn_info.get("label", "")).upper()
    conf = float(turn_info.get("conf", 0.0))
    probs = turn_info.get("probs") or {}
    p_keep = float(probs.get("KEEP_LISTENING", 0.0))

    if label in ("TAKE_TURN", "YIELD_BARGE_IN"):
        if conf >= 0.65 and p_keep < 0.25:
            return "TRIGGER" if silence_sec >= 0.20 else "WAIT"
        if conf >= 0.55 and p_keep < 0.30:
            return "TRIGGER" if silence_sec >= 0.30 else "WAIT"
        # Low-confidence (<55%) or split with KEEP_LISTENING (e.g. "what is the weather in...")
        # -> wait patiently so mid-sentence pauses aren't chopped early!
        return "TRIGGER" if silence_sec >= 0.75 else "WAIT"

    if label == "KEEP_LISTENING":
        # User paused mid-thought ("what's the weather in... um...") -> wait patiently!
        patience = 0.85 if conf >= 0.60 else 0.70
        return "TRIGGER" if silence_sec >= patience else "WAIT"

    if label in ("BACKCHANNEL", "SILENCE"):
        if conf < 0.55 or p_keep >= 0.25:
            return "TRIGGER" if silence_sec >= 0.75 else "WAIT"
        thr = 0.40 if active_sec <= 0.75 else 0.48
        return "TRIGGER" if silence_sec >= thr else "WAIT"

    return "TRIGGER" if silence_sec >= 0.50 else "WAIT"


def decide_semantic_bargein(
    turn_info: Optional[Dict[str, Any]],
    active_sec: float,
    peak_db: float,
    wake_db: float,
    still_speaking: bool = False,
) -> str:
    """Semantic barge-in classifier during active TTS playback (while volume is briefly ducked).

    Returns:
      - `"INTERRUPT"`: genuine user interruption -> smooth 25 ms fade-out & capture full turn.
      - `"IGNORE_BACKCHANNEL"`: brief finished backchannel ("uh-huh", "yeah") or stray click -> restore volume!
      - `"NEED_MORE"`: ambiguous short ongoing speech -> stay ducked briefly to confirm.

    Core invariant: while `still_speaking=True`, NEVER return `"IGNORE_BACKCHANNEL"` — you cannot
    declare ongoing speech a passive backchannel while the user is still talking over the assistant!
    """
    if turn_info is None:
        if still_speaking:
            return "INTERRUPT" if active_sec >= 0.28 else "NEED_MORE"
        return "INTERRUPT" if active_sec >= 0.45 else "IGNORE_BACKCHANNEL"

    label = str(turn_info.get("label", "")).upper()
    conf = float(turn_info.get("conf", 0.0))
    probs = turn_info.get("probs") or {}
    p_bc = float(probs.get("BACKCHANNEL", 0.0))
    p_take = float(probs.get("TAKE_TURN", 0.0)) + float(probs.get("YIELD_BARGE_IN", 0.0))

    if still_speaking:
        # User is STILL actively speaking over TTS: NEVER ignore/wipe buffer while they are talking!
        if label in ("YIELD_BARGE_IN", "TAKE_TURN") and conf >= 0.45:
            return "INTERRUPT"
        if label == "KEEP_LISTENING" and active_sec >= 0.30:
            return "INTERRUPT"
        if peak_db >= wake_db + 16.0 and active_sec >= 0.32 and label != "BACKCHANNEL":
            return "INTERRUPT"
        # Hard ceiling on continuous overlapping speech: nobody talks >=0.48s continuously as a backchannel!
        if active_sec >= 0.48:
            return "INTERRUPT"
        return "NEED_MORE"

    # User spoke briefly and STOPPED (`still_speaking=False`): distinguish short "uh-huh" vs short "Stop!"
    if active_sec > 0.65:
        return "INTERRUPT"
    if label in ("YIELD_BARGE_IN", "TAKE_TURN") and conf >= 0.45:
        return "INTERRUPT"
    if label == "BACKCHANNEL" and conf >= 0.42:
        return "IGNORE_BACKCHANNEL"
    if label == "SILENCE" and conf >= 0.55:
        return "IGNORE_BACKCHANNEL"
    if p_bc >= 0.45 and p_take < 0.35 and label != "KEEP_LISTENING" and active_sec <= 0.60:
        return "IGNORE_BACKCHANNEL"
    if label == "KEEP_LISTENING":
        return "INTERRUPT" if active_sec >= 0.42 else "NEED_MORE"
    return "INTERRUPT" if active_sec >= 0.42 else "IGNORE_BACKCHANNEL"


class SemanticBargeInController:
    """Stateful semantic barge-in controller for active TTS playback.

    Enforces two critical invariants:
      1. Continuous user speech over TTS ALWAYS interrupts within `max_duck_sec` (default 0.50s),
         even if the Turn Head initially scores `BACKCHANNEL` on the first 0.20-0.36s of speech.
      2. A brief finished backchannel ("uh-huh" <= 0.60s followed by silence) cleanly restores
         volume without interrupting TTS or locking out a follow-up interruption.
    """

    def __init__(
        self,
        *,
        probe_interval_sec: float = 0.10,
        max_duck_sec: float = 0.50,
        idle_duck_timeout_sec: float = 0.45,
        backchannel_cooldown_sec: float = 0.20,
    ) -> None:
        self.probe_interval_sec = float(probe_interval_sec)
        self.max_duck_sec = float(max_duck_sec)
        self.idle_duck_timeout_sec = float(idle_duck_timeout_sec)
        self.backchannel_cooldown_sec = float(backchannel_cooldown_sec)
        self.ducked: bool = False
        self.duck_start_t: float = 0.0
        self.last_probe_t: float = 0.0
        self.cooldown_until: float = 0.0

    def reset(self) -> bool:
        """Reset ducking state. Returns True if caller should restore player gain to 1.0."""
        was_ducked = self.ducked
        self.ducked = False
        self.duck_start_t = 0.0
        return was_ducked

    def step(
        self,
        *,
        now: float,
        hit: Optional[Tuple[float, int]],
        player_speaking: bool,
        use_semantic_turn: bool,
        wake_db: float,
        probe_fn: Callable[[float], Tuple[Optional[Dict[str, Any]], float, float]],
    ) -> Dict[str, Any]:
        """Advance one active-playback tick.

        `probe_fn(window_sec)` returns `(turn_info, active_sec, peak_db)`.
        Returns a dict with `"action"` in `{"NONE", "DUCK", "RESTORE", "IGNORE_BACKCHANNEL", "INTERRUPT"}`.
        """
        if now < self.cooldown_until:
            if self.ducked:
                self.reset()
                return {"action": "RESTORE"}
            return {"action": "NONE"}

        if hit is None:
            if self.ducked and use_semantic_turn and player_speaking:
                # User stopped speaking after ducking (either short "Stop!" OR short "uh-huh").
                if (now - self.last_probe_t) >= self.probe_interval_sec:
                    self.last_probe_t = now
                    ti, b_act, b_pk = probe_fn(1.0)
                    if b_act >= 0.20 and b_pk >= wake_db - 2.0:
                        dec = decide_semantic_bargein(
                            ti,
                            active_sec=b_act,
                            peak_db=b_pk,
                            wake_db=wake_db,
                            still_speaking=False,
                        )
                        if dec == "INTERRUPT":
                            self.reset()
                            ti_d = ti or {}
                            return {
                                "action": "INTERRUPT",
                                "peak_db": b_pk,
                                "n_hot": 4,
                                "reason": f"{ti_d.get('label', '?')} {ti_d.get('conf', 0.0):.0%}",
                            }
                        if dec == "IGNORE_BACKCHANNEL":
                            self.reset()
                            self.cooldown_until = now + self.backchannel_cooldown_sec
                            ti_d = ti or {}
                            return {
                                "action": "IGNORE_BACKCHANNEL",
                                "label": str(ti_d.get("label", "?")),
                                "conf": float(ti_d.get("conf", 0.0)),
                                "active_sec": float(b_act),
                            }
                if (now - self.duck_start_t) >= self.idle_duck_timeout_sec:
                    self.reset()
                    return {"action": "RESTORE"}
            return {"action": "NONE"}

        if not player_speaking:
            if self.ducked:
                self.reset()
                return {"action": "RESTORE"}
            return {"action": "NONE"}

        if not use_semantic_turn:
            self.reset()
            return {"action": "INTERRUPT", "peak_db": hit[0], "n_hot": hit[1], "reason": ""}

        just_ducked = False
        if not self.ducked:
            self.ducked = True
            self.duck_start_t = now
            just_ducked = True

        duck_elapsed = now - self.duck_start_t
        if duck_elapsed >= self.max_duck_sec:
            self.reset()
            return {
                "action": "INTERRUPT",
                "peak_db": hit[0],
                "n_hot": hit[1],
                "reason": f"sustained {duck_elapsed:.2f}s",
            }

        if (now - self.last_probe_t) < self.probe_interval_sec:
            return {"action": "DUCK"} if just_ducked else {"action": "NONE"}

        self.last_probe_t = now
        ti, b_act, b_pk = probe_fn(1.1)
        dec = (
            decide_semantic_bargein(
                ti,
                active_sec=b_act,
                peak_db=b_pk,
                wake_db=wake_db,
                still_speaking=True,
            )
            if b_act >= 0.20
            else "NEED_MORE"
        )
        if dec == "INTERRUPT":
            self.reset()
            ti_d = ti or {}
            why = (
                f"{ti_d.get('label', '?')} {ti_d.get('conf', 0.0):.0%}"
                if ti_d.get("label")
                else f"sustained {duck_elapsed:.2f}s"
            )
            return {
                "action": "INTERRUPT",
                "peak_db": hit[0],
                "n_hot": hit[1],
                "reason": why,
            }
        return {"action": "DUCK"} if just_ducked else {"action": "NONE"}


_PASSIVE_FILLER_WORDS = {
    "uh", "um", "uhh", "umm", "hm", "hmm", "hmmm", "mhm", "mhmm", "mmhm",
    "mm", "mmm", "mmmm", "uh-huh", "uhhuh", "mm-hmm",
    "yeah", "yep", "yup", "ok", "okay", "right", "aha", "oh", "ohh", "ah", "ahh",
    "ha", "haha", "hahaha", "hehe",
}


def _is_passive_filler_token(word: str) -> bool:
    if word in _PASSIVE_FILLER_WORDS:
        return True
    collapsed = re.sub(r"(.)\1{2,}", r"\1\1", word)
    return collapsed in _PASSIVE_FILLER_WORDS


def should_check_ignore_override(
    dur_s: float,
    turn_label: str = "",
    *,
    from_bargein: bool = False,
) -> bool:
    """True when a model `<ignore/>` decision should be double-checked with fast L=3 repeat decode."""
    if from_bargein:
        return True
    lbl = str(turn_label or "").upper()
    if dur_s >= 0.65:
        return True
    if dur_s >= 0.45 and lbl in ("TAKE_TURN", "YIELD_BARGE_IN", "KEEP_LISTENING", ""):
        return True
    return False


def should_override_ignore(heard_text: str, *, from_bargein: bool = False) -> bool:
    """True when fast L=3 diagnostic decode heard real substantive speech (not silence/filler)."""
    clean_words = [
        re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", w).lower()
        for w in str(heard_text or "").strip().split()
    ]
    clean_words = [w for w in clean_words if w]
    non_filler = [w for w in clean_words if not _is_passive_filler_token(w)]
    if from_bargein:
        return len(non_filler) >= 1
    return len(non_filler) >= 2


def calibrate_vpio_noise_thresholds(
    quiet_dbs: Sequence[float],
    play_dbs: Sequence[float],
) -> Dict[str, float]:
    """Compute bounded startup thresholds from VPIO calibration blocks (immune to loud transients)."""
    valid_quiet = [float(d) for d in quiet_dbs if d > -100.0]
    valid_play = [float(d) for d in play_dbs if d > -100.0]
    raw_quiet_db = float(np.percentile(valid_quiet, 20)) if valid_quiet else -60.0
    play_med_db = float(np.median(valid_play)) if valid_play else raw_quiet_db
    play_peak_db = float(np.max(valid_play)) if valid_play else raw_quiet_db
    room_db = min(raw_quiet_db, play_med_db, -45.0) if valid_play else min(raw_quiet_db, -45.0)
    room_rms = float(10.0 ** (room_db / 20.0))
    floor_thr = min(max(room_rms * 4.5, 0.0055), 0.0125)
    bargein_wake_db = min(max(play_peak_db + 6.0, room_db + 15.0, -38.0), -31.0)
    speech_gate_db = min(max(room_db + 7.0, -39.5), -32.0)
    return {
        "room_db": room_db,
        "play_med_db": play_med_db,
        "play_peak_db": play_peak_db,
        "floor_thr": floor_thr,
        "bargein_wake_db": bargein_wake_db,
        "speech_gate_db": speech_gate_db,
    }


def compute_duplex_context_6d(
    user_wav: np.ndarray,
    asst_wav: Optional[np.ndarray] = None,
    *,
    asst_speaking: bool = False,
    asst_since_end_sec: float = 10.0,
    floor_thr: float = 0.008,
    sr: int = 16000,
) -> np.ndarray:
    """Compute compact 6-D dual-stream conversational context `[6]` in float32 (PyTorch + MLX shared)."""
    u = np.asarray(user_wav, dtype=np.float32).reshape(-1)
    blk = max(1, int(round(0.04 * sr)))
    n_u = len(u) // blk
    if n_u > 0:
        u_blks = u[: n_u * blk].reshape(n_u, blk)
        u_rms = np.sqrt(np.mean(u_blks * u_blks, axis=1) + 1e-12)
        u_active = u_rms > float(floor_thr)
        sil_blks = 0
        for is_act in u_active[::-1]:
            if not is_act:
                sil_blks += 1
            else:
                break
        trailing_sil_s = float(sil_blks) * (float(blk) / float(sr))
        user_rms_val = (
            float(np.sqrt(np.mean(u_blks[u_active] ** 2) + 1e-12))
            if np.any(u_active)
            else float(np.sqrt(np.mean(u * u) + 1e-12))
        )
    else:
        u_active = np.zeros(0, dtype=bool)
        trailing_sil_s = 0.0
        user_rms_val = float(np.sqrt(np.mean(u * u) + 1e-12)) if len(u) > 0 else 1e-6

    user_db = float(20.0 * math.log10(max(user_rms_val, 1e-6)))
    trailing_sil_norm = min(max(trailing_sil_s, 0.0), 1.0)

    asst_flag = 1.0 if asst_speaking else 0.0
    asst_tail_rms_norm = 0.0
    overlap_ratio = 0.0
    snr_norm = 1.0

    if asst_wav is not None and len(asst_wav) >= blk:
        a = np.asarray(asst_wav, dtype=np.float32).reshape(-1)
        a_tail = a[-min(len(a), blk * 8) :]
        a_tail_rms = float(np.sqrt(np.mean(a_tail * a_tail) + 1e-12))
        a_tail_db = float(20.0 * math.log10(max(a_tail_rms, 1e-6)))
        asst_tail_rms_norm = float(np.clip((a_tail_db + 60.0) / 45.0, 0.0, 1.0))
        if a_tail_rms > 0.005:
            asst_flag = 1.0
        n_common = min(n_u, len(a) // blk)
        if n_common > 0:
            a_aligned = a[-n_common * blk :].reshape(n_common, blk)
            a_rms = np.sqrt(np.mean(a_aligned * a_aligned, axis=1) + 1e-12)
            a_active = a_rms > 0.005
            u_tail_act = u_active[-n_common:]
            n_u_act = int(np.sum(u_tail_act))
            if n_u_act > 0:
                overlap_ratio = float(np.sum(u_tail_act & a_active)) / float(n_u_act)
                if np.any(a_active):
                    a_act_db = float(20.0 * math.log10(max(float(np.mean(a_rms[a_active])), 1e-6)))
                    snr_norm = float(np.clip((user_db - a_act_db + 20.0) / 40.0, 0.0, 1.0))
    elif asst_speaking:
        asst_tail_rms_norm = 0.65
        overlap_ratio = 0.85
        snr_norm = 0.50

    since_end = 0.0 if asst_flag > 0.5 else max(float(asst_since_end_sec), 0.0)
    asst_since_end_norm = min(math.log1p(since_end) / 3.0, 1.0)
    return np.array(
        [
            asst_flag,
            asst_tail_rms_norm,
            asst_since_end_norm,
            float(np.clip(overlap_ratio, 0.0, 1.0)),
            float(np.clip(snr_norm, 0.0, 1.0)),
            float(np.clip(trailing_sil_norm, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Persistent Cross-Session User Memory (Profile + Remembered Facts)
# ---------------------------------------------------------------------------
_MEM_NAME_RE = re.compile(
    r"\b(?:my name is|call me)\s+([A-Z][a-zA-Z]{1,24})(?:\b|[.,!?])",
    re.IGNORECASE,
)
_MEM_LOC_RE = re.compile(
    r"\b(?:i live in|i am in|i'm in|i am from|i'm from|my home city is|my city is)\s+"
    r"([A-Za-z][A-Za-z\s\-]{1,32}?)(?:[.,!?]|$|\s+(?:and|right now|currently)\b)",
    re.IGNORECASE,
)
_MEM_REMEMBER_RE = re.compile(
    r"\b(?:please\s+)?remember\s+(?:that\s+)?(.{4,140})$",
    re.IGNORECASE,
)
_MEM_INTERROGATIVE_REMEMBER_RE = re.compile(
    r"\b(?:do\s+you|did\s+you|can\s+you|could\s+you|will\s+you|would\s+you|if\s+you)\s+remember\b"
    r"|\bremember\s+(?:what|when|where|who|why|how|which|if|whether)\b",
    re.IGNORECASE,
)
_MEM_UNITS_RE = re.compile(
    r"\b(?:prefer|use|give me|in)\s+(celsius|fahrenheit|metric|imperial)\b",
    re.IGNORECASE,
)
_ASST_NAME_RE = re.compile(
    r"\b(?:your name is|i'?ll call you|i'?ll remember (?:that )?your name is)\s+([A-Z][a-zA-Z]{1,24})(?:\b|[.,!?])",
    re.IGNORECASE,
)
_ASST_LOC_RE = re.compile(
    r"\b(?:i'?ll remember (?:that )?you(?:'re| are)|got it,\s*you(?:'re| are)|noted,\s*you(?:'re| are))\s+"
    r"(?:from|in|based in|living in)\s+([A-Za-z][A-Za-z\s\-]{1,32}?)(?:[.,!?]|$|\s+(?:and|right now|currently)\b)",
    re.IGNORECASE,
)
_ASST_REMEMBER_RE = re.compile(
    r"\b(?:i'?ll remember that|got it,?\s*i'?ll remember that)\s+(.{4,140})$",
    re.IGNORECASE,
)


class UserMemoryStore:
    """Lightweight persistent user profile + facts stored in JSON (`artifacts/user_memory.json`)."""

    def __init__(self, path: Optional[Path] = None, max_facts: int = 12) -> None:
        self.path = Path(path) if path is not None else Path("artifacts/user_memory.json")
        self.max_facts = max(1, int(max_facts))
        self.profile: Dict[str, str] = {}
        self.facts: List[str] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                prof = data.get("profile", {})
                if isinstance(prof, dict):
                    self.profile = {
                        str(k).strip(): str(v).strip()
                        for k, v in prof.items()
                        if str(k).strip() and str(v).strip()
                    }
                facts = data.get("facts", [])
                if isinstance(facts, list):
                    self.facts = [str(f).strip()[:140] for f in facts if str(f).strip()][-self.max_facts :]
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"profile": self.profile, "facts": self.facts[-self.max_facts :]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    def set_profile(self, key: str, value: str) -> bool:
        k = str(key).strip().lower()
        v = " ".join(str(value).strip().split())[:60]
        if not k or not v:
            return False
        if self.profile.get(k) == v:
            return False
        self.profile[k] = v
        self.save()
        return True

    def add_fact(self, fact: str) -> bool:
        clean = " ".join(str(fact or "").strip().split()).rstrip(" .!?")[:140]
        if len(clean) < 4:
            return False
        low = clean.lower()
        if any(f.lower() == low for f in self.facts):
            return False
        self.facts.append(clean)
        if len(self.facts) > self.max_facts:
            self.facts = self.facts[-self.max_facts :]
        self.save()
        return True

    def maybe_extract_from_text(self, text: str) -> List[str]:
        """Passively extract explicit user profile facts ('my name is ...', 'I live in ...', 'remember that ...')."""
        txt = " ".join(str(text or "").strip().split())
        if len(txt) < 6:
            return []
        saved: List[str] = []
        m_name = _MEM_NAME_RE.search(txt)
        if m_name:
            cand = m_name.group(1).strip()
            if cand.lower() not in ("not", "nova", "here", "there", "fine", "good", "okay"):
                if self.set_profile("name", cand.title()):
                    saved.append(f"name={cand.title()}")
        m_loc = _MEM_LOC_RE.search(txt)
        if m_loc:
            loc = m_loc.group(1).strip(" .,!?")
            if loc and len(loc.split()) <= 3 and loc.lower() not in ("a", "the", "my", "this", "that", "here"):
                if self.set_profile("location", loc.title()):
                    saved.append(f"location={loc.title()}")
        m_units = _MEM_UNITS_RE.search(txt)
        if m_units:
            u = m_units.group(1).strip().capitalize()
            if self.set_profile("units", u):
                saved.append(f"units={u}")
        m_rem = _MEM_REMEMBER_RE.search(txt)
        if m_rem and not _MEM_INTERROGATIVE_REMEMBER_RE.search(txt) and not txt.endswith("?"):
            fact = m_rem.group(1).strip(" .,!?")
            if self.add_fact(fact):
                saved.append(f"fact={fact}")
        return saved

    def maybe_extract_from_assistant_reply(self, text: str) -> List[str]:
        """Extract persistent user profile facts ONLY from explicit second-person assistant confirmations.

        Unlike `maybe_extract_from_text()` (which parses first-person USER transcripts like
        "I'm from ..."), this NEVER treats first-person assistant text ("I'm from Madhya Pradesh",
        "My name is Nova") as a permanent user profile fact.
        """
        txt = " ".join(str(text or "").strip().split())
        if len(txt) < 8:
            return []
        saved: List[str] = []
        m_name = _ASST_NAME_RE.search(txt)
        if m_name:
            cand = m_name.group(1).strip()
            if cand.lower() not in ("not", "nova", "here", "there", "fine", "good", "okay", "both", "all"):
                if self.set_profile("name", cand.title()):
                    saved.append(f"name={cand.title()}")
        m_loc = _ASST_LOC_RE.search(txt)
        if m_loc:
            loc = m_loc.group(1).strip(" .,!?")
            if loc and len(loc.split()) <= 3 and loc.lower() not in ("a", "the", "my", "this", "that", "here"):
                if self.set_profile("location", loc.title()):
                    saved.append(f"location={loc.title()}")
        m_rem = _ASST_REMEMBER_RE.search(txt)
        if m_rem and not txt.endswith("?"):
            fact = m_rem.group(1).strip(" .,!?")
            if self.add_fact(fact):
                saved.append(f"fact={fact}")
        return saved

    def format_memory_block(self) -> str:
        """Compact `[USER_MEMORY]` block (empty string when unused -> zero extra tokens!)."""
        parts: List[str] = []
        if self.profile:
            prof_str = ", ".join(f"{k}: {v}" for k, v in self.profile.items())
            parts.append(f"- Profile: {prof_str}")
        for f in self.facts[-6:]:
            parts.append(f"- {f}")
        if not parts:
            return ""
        return (
            "[USER_MEMORY] (persistent user preferences/facts — use naturally if relevant, "
            "never fabricate beyond this):\n" + "\n".join(parts)
        )


# ---------------------------------------------------------------------------
# Interrupt-to-Amend (Smart Corrective Barge-In Tool Superseding)
# ---------------------------------------------------------------------------
_AMEND_CUE_RE = re.compile(
    r"\b(?:actually|instead|make that|no[,\s]+i meant|i meant|i asked for|sorry[,\s]+(?:for|in|make)|"
    r"not\s+[a-z]+\s*[,\s]+|change\s+(?:that|it)\s+to|switch\s+(?:that|it)\s+to|never\s*mind)\b",
    re.IGNORECASE,
)
_ADDITIVE_CUE_RE = re.compile(
    r"\b(?:also|and also|as well|too|plus|include|additionally|what about\s+\w+\s+too)\b",
    re.IGNORECASE,
)
_REPLACEABLE_TOOLS = {
    "check_weather",
    "web_search",
    "wiki_summary",
    "get_time",
    "find_loads",
    "estimate_route",
    "deep_research",
    "background_lookup",
}


def is_corrective_amend_text(text: str) -> bool:
    """True when an utterance explicitly corrects or amends a recent request (and is not additive)."""
    txt = str(text or "").strip()
    if not txt:
        return False
    if _ADDITIVE_CUE_RE.search(txt) and not _AMEND_CUE_RE.search(txt):
        return False
    return bool(_AMEND_CUE_RE.search(txt))


def find_supersedable_tasks(
    active_tasks: Sequence[Any],
    new_tool_name: str,
    new_params: Dict[str, Any],
    *,
    from_bargein: bool,
    same_turn_ids: Optional[Set[str]] = None,
    superseded_ids: Optional[Set[str]] = None,
    now_monotonic: Optional[float] = None,
    recent_user_text: str = "",
    max_age_sec: float = 8.0,
) -> List[str]:
    """Return active task IDs that should be superseded by a corrective barge-in / amendment.

    Rules:
      - Never supersedes `set_timer` (multiple timers coexist) or tasks dispatched in `same_turn_ids`
        (parallel multi-lookup turns like UK + Canada).
      - Never supersedes when `recent_user_text` has an additive cue ('also', 'and also', 'include').
      - Supersedes recent (`<= max_age_sec`) in-flight tasks of the SAME replaceable tool with different
        params when triggered by a barge-in (`from_bargein=True`) OR an explicit corrective cue.
    """
    if new_tool_name not in _REPLACEABLE_TOOLS:
        return []
    txt = str(recent_user_text or "").strip()
    if txt and _ADDITIVE_CUE_RE.search(txt) and not _AMEND_CUE_RE.search(txt):
        return []
    is_amend = bool(from_bargein) or is_corrective_amend_text(txt)
    if not is_amend:
        return []

    now_t = time.monotonic() if now_monotonic is None else float(now_monotonic)
    same_ids = same_turn_ids or set()
    already_sup = superseded_ids or set()
    to_supersede: List[str] = []

    for t in active_tasks:
        tid = str(getattr(t, "task_id", "") or (t.get("task_id", "") if isinstance(t, dict) else ""))
        if not tid or tid in same_ids or tid in already_sup:
            continue
        tname = str(getattr(t, "tool_name", "") or (t.get("tool_name", "") if isinstance(t, dict) else ""))
        if tname != new_tool_name:
            continue
        tparams = (
            (t.get("params") if isinstance(t.get("params"), dict) else t.get("args", {}))
            if isinstance(t, dict)
            else (getattr(t, "params", None) if isinstance(getattr(t, "params", None), dict) else getattr(t, "args", {}))
        )
        if tparams == new_params:
            continue
        started_at = t.get("started_at", 0.0) if isinstance(t, dict) else getattr(t, "started_at", 0.0)
        if isinstance(started_at, (int, float)) and started_at > 0:
            age = max(0.0, now_t - float(started_at))
            if age > max_age_sec:
                continue
        to_supersede.append(tid)
    return to_supersede


def truncate_spoken_segments(
    segments: Sequence[Tuple[str, float, float]],
    *,
    mark_interrupted: bool = True,
    min_audible_sec: float = 0.04,
) -> str:
    """Slice queued spoken clauses `(text, played_sec, total_sec)` at the exact heard word boundary.

    Handles both single-chunk clauses (Kokoro) and multi-chunk streamed clauses (v9 Pocket-TTS),
    returning ONLY the words that reached the speaker before barge-in, annotated with `... [interrupted]`
    whenever playback was cut short.
    """
    heard_parts: List[str] = []
    full_texts: List[str] = []
    was_cut_short = False

    for raw_text, played_sec, total_sec in segments:
        clean = " ".join(str(raw_text or "").strip().split())
        if not clean:
            continue
        full_texts.append(clean)
        p_sec = max(0.0, float(played_sec))
        t_sec = max(0.0, float(total_sec))

        if p_sec < min_audible_sec:
            was_cut_short = True
            break

        if t_sec <= 0.0 or p_sec >= t_sec * 0.94:
            heard_parts.append(clean)
            continue

        # Interrupted mid-clause: slice cleanly at the exact proportional word boundary
        words = clean.split()
        if not words:
            was_cut_short = True
            break
        frac = min(1.0, max(0.0, p_sec / t_sec))
        keep = max(1, min(len(words), int(round(len(words) * frac))))
        prefix = " ".join(words[:keep]).rstrip(",;:-—")
        if prefix:
            heard_parts.append(prefix)
        if keep < len(words):
            was_cut_short = True
        break

    # Check if any trailing non-empty segments were never played
    total_non_empty = sum(1 for raw_text, _, _ in segments if str(raw_text or "").strip())
    if len(full_texts) < total_non_empty:
        was_cut_short = True

    heard = " ".join(heard_parts).strip()
    if not heard:
        return ""
    if mark_interrupted and was_cut_short and not heard.endswith("[interrupted]"):
        heard = heard.rstrip(".") + "... [interrupted]"
    return heard


def split_spoken_segments(
    segments: Sequence[Tuple[str, float, float]],
    *,
    min_audible_sec: float = 0.04,
) -> Tuple[str, str]:
    """Split queued spoken clauses `(text, played_sec, total_sec)` into `(heard_prefix, unspoken_remainder)`.

    Used by v13 full-duplex overlap & floor control so that when playback pauses on "Wait" or
    a simultaneous-start collision, the model knows BOTH the exact words already heard by the user
    AND the exact unspoken remainder it was about to say.
    """
    heard_parts: List[str] = []
    remaining_parts: List[str] = []
    cut_reached = False

    for raw_text, played_sec, total_sec in segments:
        clean = " ".join(str(raw_text or "").strip().split())
        if not clean:
            continue
        if cut_reached:
            remaining_parts.append(clean)
            continue

        p_sec = max(0.0, float(played_sec))
        t_sec = max(0.0, float(total_sec))

        if p_sec < min_audible_sec:
            remaining_parts.append(clean)
            cut_reached = True
            continue

        if t_sec <= 0.0 or p_sec >= t_sec * 0.94:
            heard_parts.append(clean)
            continue

        words = clean.split()
        if not words:
            cut_reached = True
            continue
        frac = min(1.0, max(0.0, p_sec / t_sec))
        keep = max(1, min(len(words), int(round(len(words) * frac))))
        prefix = " ".join(words[:keep]).rstrip(",;:-—")
        tail = " ".join(words[keep:]).strip()
        if prefix:
            heard_parts.append(prefix)
        if tail:
            remaining_parts.append(tail)
        cut_reached = True

    return " ".join(heard_parts).strip(), " ".join(remaining_parts).strip()


def reconcile_interrupted_assistant_text(full_generated: str, heard_prefix: str) -> str:
    """Reconcile full LLM-generated text against the exact audio prefix heard before barge-in."""
    full_clean = " ".join(str(full_generated or "").strip().split())
    heard_clean = " ".join(str(heard_prefix or "").strip().split())
    if not heard_clean:
        return ""
    if not full_clean:
        return heard_clean

    bare_heard = re.sub(r"\.\.\.\s*\[interrupted\]$", "", heard_clean).strip()
    bare_full = re.sub(r"\.\.\.\s*\[interrupted\]$", "", full_clean).strip()
    already_marked = heard_clean.endswith("[interrupted]")
    is_shorter = len(bare_heard) + 6 < len(bare_full)
    if already_marked:
        return heard_clean
    if is_shorter:
        return bare_heard.rstrip(".,;:-—") + "... [interrupted]"
    return bare_heard
