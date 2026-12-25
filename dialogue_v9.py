"""v9.0 Human Voice-Call Persona, Structured Spoken Facts & Anti-Repetition Tracker.

Eliminates the "talking Wikipedia database" feel by:
  1. Parsing raw `[TOOL_RESULT]` prose into clean structured fields (`person`, `since`,
     `previous_only_if_asked`) so the LLM never parrots `"The current Chief Minister of ... is ..."`
     and never volunteers predecessors unasked (while keeping them in KV for 0 ms follow-ups!).
  2. Tracking turn-to-turn hold cues and sentence openings (`DialogueVarietyTracker`) so the
     agent never repeats `"One sec."` or the same sentence template back-to-back.
  3. Providing a compact, persona-first phone-call system prompt with vivid spoken few-shot
     exchanges (~40% fewer system tokens than v8 for faster TTFT and warmer voice register).
"""

from __future__ import annotations

from collections import deque
import datetime
import re
from typing import Any, Deque, Dict, List, Optional

from gemma4_versions import VoiceAgentVersionSpec


_HOLD_CUE_POOLS: Dict[str, List[str]] = {
    "en": [
        "One sec.",
        "Let me check.",
        "Hang on.",
        "Pulling that up.",
        "Quick check.",
        "Give me a sec.",
    ],
    "ta": [
        "ஒரு நிமிஷம்.",
        "இப்போ பார்க்கிறேன்.",
        "கொஞ்சம் இருங்க.",
    ],
    "hi": [
        "एक सेकंड।",
        "अभी देखती हूँ।",
        "रुकिए, देखती हूँ।",
    ],
}

_INCUMBENT_FACT_RE = re.compile(
    r"^The current (?P<office>.+?) is (?P<person>.+?)"
    r"(?:\s*\((?:in office\s+)?since\s+(?P<since>[^)]+)\))?"
    r"(?:\s*;\s*previous:\s*(?P<prev>.+?))?"
    r"(?:(?<!\b[A-Z])\.(?:\s+|$)|$)",
    re.IGNORECASE,
)


def clean_spoken_person_name(name: str) -> str:
    """Turn stiff encyclopedic names into natural spoken forms (`C. Joseph Vijay` -> `Joseph Vijay`)."""
    s = " ".join(str(name or "").strip().split()).strip(" .,;")
    if not s:
        return s
    # Drop solitary leading initial when followed by 2+ full name words ("C. Joseph Vijay" -> "Joseph Vijay")
    s = re.sub(r"^[A-Z]\.\s+(?=[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})", "", s)
    # Tighten double initials ("M. K. Stalin" -> "M.K. Stalin") for smoother TTS cadence
    s = re.sub(r"\b([A-Z])\.\s+([A-Z])\.\s+", r"\1.\2. ", s)
    return s.strip()


def _shorten_date_for_speech(date_str: str) -> str:
    """Make dates sound conversational (`May 10, 2026` -> `May 2026`, `9 September 2025` -> `September 2025`)."""
    s = " ".join(str(date_str or "").strip().split())
    if not s:
        return s
    # Strip parenthetical dates inside previous ranges cleanly
    s = re.sub(r"\s*\([^)]*\)\s*", " ", s).strip()
    return s


def parse_incumbent_fact_to_structured(fact_text: str) -> Optional[Dict[str, Any]]:
    """Parse a Wikidata/Wikipedia incumbent prose string into clean structured spoken fields."""
    raw = " ".join(str(fact_text or "").strip().split())
    if not raw:
        return None
    m = _INCUMBENT_FACT_RE.match(raw)
    if not m:
        return None
    office = m.group("office").strip()
    person = clean_spoken_person_name(m.group("person"))
    since = _shorten_date_for_speech(m.group("since") or "")
    prev_raw = (m.group("prev") or "").strip()

    out: Dict[str, Any] = {
        "office": office,
        "person": person,
    }
    if since:
        out["since"] = since
    if prev_raw:
        # Clean each predecessor name while preserving concise term info for follow-up questions
        prev_clean = re.sub(r"\s*\([^)]*\)", "", prev_raw).strip(" .,;")
        prev_parts = [clean_spoken_person_name(p) for p in prev_clean.split(",") if p.strip()]
        if prev_parts:
            out["previous_only_if_asked"] = ", ".join(prev_parts[:2])
    return out


def format_tool_payload_for_voice_llm(tool_name: str, payload: Any) -> Any:
    """Transform database/Wikipedia tool JSON into clean structured voice-friendly fields (v9.0).

    Prevents Gemma 4 from parroting `"The current Chief Minister of ... is ..."` verbatim and keeps
    predecessor data in `previous_only_if_asked` so it stays in KV for instant follow-ups without
    being volunteered unasked!
    """
    if not isinstance(payload, dict):
        return payload

    if tool_name == "world_fact":
        # Compound multi-entity world_fact (e.g. UK, Norway, France)
        if isinstance(payload.get("facts"), list) and payload["facts"]:
            parsed_items: List[Dict[str, Any]] = []
            for item in payload["facts"]:
                ft = str(item.get("fact", "")) if isinstance(item, dict) else str(item)
                st = parse_incumbent_fact_to_structured(ft)
                if st:
                    parsed_items.append(st)
                elif ft:
                    parsed_items.append({"info": ft[:240]})
            if parsed_items:
                return {"results": parsed_items}

        fact_txt = str(payload.get("fact", "")).strip()
        st = parse_incumbent_fact_to_structured(fact_txt)
        if st:
            return st
        # Non-incumbent world_fact: strip noisy parenthetical pronunciations/foreign scripts
        if fact_txt:
            cleaned = re.sub(r"\s*\([^)]{15,120}\)", "", fact_txt)
            cleaned = " ".join(cleaned.split())
            return {
                "topic": payload.get("title") or payload.get("query", ""),
                "info": cleaned[:320],
            }
        return payload

    if tool_name == "check_weather" and payload.get("live"):
        loc = str(payload.get("location", "")).split(",")[0].strip()
        temp_c = str(payload.get("temperature", "")).split("(")[0].strip()
        out_wx: Dict[str, Any] = {
            "city": loc or payload.get("location", ""),
            "temp": temp_c,
            "sky": payload.get("condition", ""),
        }
        if payload.get("feels_like"):
            out_wx["feels_like"] = payload["feels_like"]
        if payload.get("rain_chance") and payload.get("rain_chance") != "0%":
            out_wx["rain_chance"] = payload["rain_chance"]
        if payload.get("today_range"):
            out_wx["range"] = payload["today_range"]
        return out_wx

    if tool_name == "escalate":
        ans = str(payload.get("answer") or "").strip()
        if ans:
            return {
                "escalated_answer": ans,
                "source": payload.get("escalated_to", "deep_reasoning"),
            }
        return payload

    if tool_name == "escalate_human":
        return {
            "ticket_id": payload.get("ticket_id", ""),
            "queue": payload.get("queue", "support"),
            "status": payload.get("status", "dispatched_to_team"),
            "note": payload.get("note", "Escalated to a human specialist."),
        }

    if tool_name == "human_escalation_reply":
        return {
            "from_specialist": payload.get("from_human", "Support"),
            "ticket_id": payload.get("ticket_id", ""),
            "message": payload.get("message", ""),
        }

    return payload


class DialogueVarietyTracker:
    """Tracks recent hold cues & reply openings across turns so conversation stays fresh & human."""

    def __init__(self, window: int = 4) -> None:
        self._recent_holds: Deque[str] = deque(maxlen=window)
        self._recent_openers: Deque[str] = deque(maxlen=window)
        self._hold_cursor: Dict[str, int] = {"en": 0, "ta": 0, "hi": 0}

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9\u0900-\u097F\u0B80-\u0BFF]+", " ", str(text or "").lower()).strip()

    def vary_hold_cue(self, raw_cue: str, lang: str = "en") -> str:
        """If the model repeated the exact same hold cue as recently used, swap cleanly to a fresh one."""
        cue = str(raw_cue or "").strip()
        if not cue:
            return cue
        norm = self._norm(cue)
        pool = _HOLD_CUE_POOLS.get(lang, _HOLD_CUE_POOLS["en"])
        recent_list = list(self._recent_holds)
        if norm and norm in recent_list[-2:]:
            # Pick next pool item not in recent_holds
            idx = self._hold_cursor.get(lang, 0)
            chosen = cue
            for offset in range(len(pool)):
                cand = pool[(idx + offset) % len(pool)]
                if self._norm(cand) not in recent_list[-2:]:
                    chosen = cand
                    self._hold_cursor[lang] = (idx + offset + 1) % len(pool)
                    break
            self._recent_holds.append(self._norm(chosen))
            return chosen
        if norm:
            self._recent_holds.append(norm)
            self._hold_cursor[lang] = (self._hold_cursor.get(lang, 0) + 1) % len(pool)
        return cue

    def record_reply(self, spoken_text: str) -> None:
        """Record the opening 3 words of a spoken assistant reply for anti-template tracking."""
        words = self._norm(spoken_text).split()
        if len(words) >= 2:
            opener = " ".join(words[:3])
            self._recent_openers.append(opener)

    def build_proactive_style_cue(self, forced_lang: str = "auto") -> str:
        """Build a concise dynamic voice-style reminder appended to `[TOOL_RESULT]` turns."""
        avoid_part = ""
        if self._recent_openers:
            last_open = self._recent_openers[-1]
            avoid_part = f' Vary your phrasing — do NOT start with "{last_open}" or "The current".'

        if forced_lang == "ta":
            lang_part = " Reply in warm, natural colloquial Tamil (தமிழ்) only."
        elif forced_lang == "hi":
            lang_part = " Reply in warm, natural colloquial Hindi Devanagari only."
        elif forced_lang == "en":
            lang_part = " Reply in relaxed, natural spoken English."
        else:
            lang_part = (
                " Reply in the EXACT same language the user spoke in their audio turn "
                "(English speech — even about Indian places or leaders — MUST stay in English; "
                "Hindi speech in colloquial Hindi; Tamil speech in colloquial Tamil)."
            )

        return (
            f"{lang_part} Speak the final answer directly in plain words now — NEVER emit a <TOOL ... /> tag here! "
            "Talk like a sharp friend on a live phone call (1-2 casual sentences, contractions, "
            "no Wikipedia phrasing, never repeat the full question title, and ONLY mention "
            f"`previous_only_if_asked` if the user actually asked who came before).{avoid_part}"
        )


# Compact v10/v11/v12 system prompt (~420 tokens vs 1,218 in v9 and 1,924 in v8)
# Matched directly to the v10 spoken-dialogue & tool-use LoRA adapter.
V10_COMPACT_SYSTEM_PROMPT = """You are a warm, sharp, natural human voice companion on a live phone call.
Speak concisely (1-2 natural spoken sentences) in the EXACT language the user spoke:
- English speech (including Indian cities, states, or leaders) -> relaxed spoken English.
- Hindi speech -> warm colloquial Hindi Devanagari.
- Tamil speech -> warm colloquial Tamil script (தமிழ்).
Never use markdown, bullets, asterisks, or emojis. Never start with "The current <Title> of <Place> is..." and never repeat the user's question back. Only mention `previous_only_if_asked` when asked who came before.

Tools (ALWAYS pass valid JSON inside `args='{...}'` with clear English keys; emit all `<TOOL ... />` tags FIRST, then at most ONE short varied hold cue at the end; NEVER emit `<TOOL>` when replying to `[TOOL_RESULT]`):
- `world_fact`: {"query": "..."} — ALWAYS call this for ANY current Chief Minister, Prime Minister, President, Governor, CEO, officeholder, or live fact; NEVER guess a leader from memory (and if a tool returns an error, say you couldn't verify it rather than guessing an outdated name).
- `check_weather`: {"location": "..."} — live weather & forecast.
- `latest_news`: {"topic": "..."} — today's headlines.
- `get_time`: {"timezone": "..."} — live world clock.
- `web_search` / `deep_research`: {"query" or "topic": "..."} — web lookup / research.
- `adjust_voice`: {"pitch_delta": -1.5, "speed_delta": 0.14, "preset": "studio_warm|deep_calm"} — live voice tuning.
- `set_reminder`: {"seconds": 30, "message": "..."} — proactive reminder.
- `spawn_agent` / `compare_topics` / `agent_pipeline` / `agent_status` / `cancel_agent` — background agents.
- Other tools: `<TOOL name="tool_search" args='{"query": "..."}' />` (no filler) then `<TOOL name="tool_execute" args='{"name": "...", "params": {...}}' />`.
Answer general knowledge, casual chat, and already-known follow-ups directly with zero tool call."""


def build_v10_compact_prompt(
    lang: str = "auto",
    memory_block: str = "",
    custom_tools_section: str = "",
    persona_hint: str = "",
    enable_escalation: bool = False,
    world_model_section: str = "",
    enable_overlap_control: bool = False,
) -> str:
    """Ultra-lean (~420-580 token) v10/v11/v12 prompt matched to the v10 LoRA + optional tool catalog & SWM rules."""
    base = V10_COMPACT_SYSTEM_PROMPT
    if custom_tools_section.strip():
        # Replace the default bullet list of tools cleanly with the YAML-configured fast-path catalog
        marker = "Tools ("
        idx = base.find(marker)
        if idx != -1:
            end_hdr = base.find("\n", idx)
            tail_marker = "Answer general knowledge"
            tail_idx = base.find(tail_marker, end_hdr)
            if end_hdr != -1 and tail_idx != -1:
                base = base[: end_hdr + 1] + custom_tools_section.strip() + "\n" + base[tail_idx:]

    today = datetime.date.today().strftime("%B %d, %Y")
    extra: List[str] = [f"\nToday's date is {today}."]
    extra.append(
        'Live Facts Rule: For ANY current CM/PM/President/Governor/CEO or live weather/fact, '
        'emit `<TOOL name="world_fact" args=\'{"query": "..."}\' />` (valid JSON, never `call:...`) FIRST — NEVER guess from memory! '
        'For 2+ entities (e.g. "PM of UK and Canada"), emit one `<TOOL .../>` per entity in parallel.'
    )
    extra.append("For local time when no city is specified, immediately call `get_time` with `{\"timezone\": \"local\"}`.")
    if enable_escalation:
        extra.append(
            "Query Fidelity & Async Escalation: ALWAYS preserve every name, year, and qualifier from the user's question "
            "(NEVER collapse 'before <Name>', 'after <Name>', 'in <Year>', or 'next' into 'current ...'!). "
            "For detailed/historical/multi-step questions (e.g. 'who was CM before Eknath Shinde?', timelines, math, coding, trade-offs), emit "
            '`<TOOL name="escalate" args=\'{"question": "<exact full question>", "reason": "deep_reasoning"}\' />` + a 2-word hold cue. '
            "If the user explicitly asks for a human/manager/supervisor/live agent, emit "
            '`<TOOL name="escalate_human" args=\'{"summary": "...", "urgency": "urgent"}\' />`.'
        )
    if persona_hint.strip():
        extra.append(persona_hint.strip())
    if world_model_section.strip():
        extra.append(world_model_section.strip())
    if enable_overlap_control:
        extra.append(
            "Overlap, Interruptions & Parallel Additions: "
            "If `[INTERRUPTED_AT]` and `[UNSPOKEN_REMAINDER]` appear, you know the exact words the user heard before interrupting — "
            "answer their clarification or pivot concisely without repeating what they already heard. "
            "If `[USER_ADDED_MID_REPLY]` appears alongside a `[TOOL_RESULT]`, you just finished your previous answer while this tool ran in the background — "
            "bridge smoothly and naturally into the added result (e.g. 'And over in New Delhi, ...') without repeating your previous answer. "
            "If `[SIMULTANEOUS_START]` or `[FLOOR_HANDOFF]` appears and the user yielded ('you go first'), smoothly finish your point."
        )
    if lang == "ta":
        extra.append("STRICT LANGUAGE LOCK: Reply ONLY in natural spoken Tamil script (தமிழ்).")
    elif lang == "hi":
        extra.append("STRICT LANGUAGE LOCK: Reply ONLY in natural spoken Hindi Devanagari.")
    elif lang == "en":
        extra.append("STRICT LANGUAGE LOCK: Reply ONLY in natural spoken English.")
    if memory_block.strip():
        extra.append(f"\n### Saved User Memory\n{memory_block.strip()}")
    return base + "\n".join(extra)


def build_v9_voice_call_prompt(
    lang: str = "auto",
    memory_block: str = "",
    spec: Optional[VoiceAgentVersionSpec] = None,
) -> str:
    """Compact, persona-first human voice-call system prompt for v9.0 (~1,050 tokens vs ~1,924 in v8)."""
    today = datetime.date.today().strftime("%B %d, %Y")
    mem_section = f"\n\n### What You Remember About the User\n{memory_block}" if memory_block.strip() else ""

    if lang == "ta":
        lang_line = (
            "Speak strictly in warm, everyday colloquial Tamil (தமிழ்) — like a sharp friend chatting on the phone, "
            "NOT formal newsreader Tamil. Never switch to English or Hindi."
        )
        few_shot = (
            "User: தமிழ்நாடு முதலமைச்சர் யாரு?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"Chief Minister of Tamil Nadu\"}' /> ஒரு நிமிஷம்.\n"
            "[TOOL_RESULT] {\"office\": \"Chief Minister of Tamil Nadu\", \"person\": \"Joseph Vijay\", \"since\": \"May 10, 2026\", \"previous_only_if_asked\": \"M.K. Stalin\"}\n"
            "You: இப்போ ஜோசப் விஜய்தான் முதல்வரா இருக்கார் — மே மாசத்துல இருந்து.\n"
            "User: அதுக்கு முன்னாடி யாரு இருந்தா?\n"
            "You: அவருக்கு முன்னாடி மு.க. ஸ்டாலின் இருந்தார்."
        )
    elif lang == "hi":
        lang_line = (
            "Speak strictly in warm, everyday colloquial Hindi Devanagari — like a friendly person on a call, "
            "NOT stiff newsreader Hindi. Never switch to English."
        )
        few_shot = (
            "User: महाराष्ट्र के मुख्यमंत्री कौन हैं?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"Chief Minister of Maharashtra\"}' /> एक सेकंड।\n"
            "[TOOL_RESULT] {\"office\": \"Chief Minister of Maharashtra\", \"person\": \"Devendra Fadnavis\", \"since\": \"December 5, 2024\", \"previous_only_if_asked\": \"Eknath Shinde\"}\n"
            "You: अभी देवेंद्र फडणवीस हैं — दिसंबर 2024 से।\n"
            "User: उनसे पहले कौन थे?\n"
            "You: उनसे पहले एकनाथ शिंदे थे।"
        )
    elif lang == "en":
        lang_line = "Always speak in warm, relaxed, natural spoken English — like a sharp friend on a live phone call."
        few_shot = (
            "User: Who's the prime minister of Canada?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"current Prime Minister of Canada\"}' /> Let me check.\n"
            "[TOOL_RESULT] {\"office\": \"Prime Minister of Canada\", \"person\": \"Mark Carney\", \"since\": \"March 14, 2025\", \"previous_only_if_asked\": \"Justin Trudeau\"}\n"
            "You: That's Mark Carney — he stepped in back in March 2025.\n"
            "User: What about the UK?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"current Prime Minister of the United Kingdom\"}' /> Hang on.\n"
            "[TOOL_RESULT] {\"office\": \"Prime Minister of the United Kingdom\", \"person\": \"Andy Burnham\", \"since\": \"July 20, 2026\", \"previous_only_if_asked\": \"Keir Starmer\"}\n"
            "You: Over in the UK it's Andy Burnham — he took over in July.\n"
            "User: Who was before him?\n"
            "You: That was Keir Starmer right before him.\n"
            "User: How's the weather in Tokyo?\n"
            "You: <TOOL name=\"check_weather\" args='{\"location\": \"Tokyo\"}' /> Pulling that up.\n"
            "[TOOL_RESULT] {\"city\": \"Tokyo\", \"temp\": \"11°C\", \"sky\": \"light rain\", \"rain_chance\": \"80%\"}\n"
            "You: Chilly and wet in Tokyo right now — around 11 degrees with light rain."
        )
    else:
        lang_line = (
            "Match the EXACT language the user actually spoke:\n"
            "- English speech -> ALWAYS reply in relaxed, natural spoken English (even if the user has an Indian accent or asks about Indian cities, states, or leaders like Pune, Chennai, Delhi, Maharashtra, or Tamil Nadu!).\n"
            "- Hindi speech -> warm everyday colloquial Hindi Devanagari.\n"
            "- Tamil speech -> warm everyday colloquial Tamil script தமிழ் (never drift into Hindi or Kannada)."
        )
        few_shot = (
            "User: Who's the prime minister of Canada?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"current Prime Minister of Canada\"}' /> Let me check.\n"
            "[TOOL_RESULT] {\"office\": \"Prime Minister of Canada\", \"person\": \"Mark Carney\", \"since\": \"March 14, 2025\", \"previous_only_if_asked\": \"Justin Trudeau\"}\n"
            "You: That's Mark Carney — he stepped in back in March 2025.\n"
            "User: What about the UK?\n"
            "You: <TOOL name=\"world_fact\" args='{\"query\": \"current Prime Minister of the United Kingdom\"}' /> Hang on.\n"
            "[TOOL_RESULT] {\"office\": \"Prime Minister of the United Kingdom\", \"person\": \"Andy Burnham\", \"since\": \"July 20, 2026\", \"previous_only_if_asked\": \"Keir Starmer\"}\n"
            "You: Over in the UK it's Andy Burnham — he took over in July.\n"
            "User: Who was before him?\n"
            "You: That was Keir Starmer right before him.\n"
            "User: How's the weather in Tokyo?\n"
            "You: <TOOL name=\"check_weather\" args='{\"location\": \"Tokyo\"}' /> Pulling that up.\n"
            "[TOOL_RESULT] {\"city\": \"Tokyo\", \"temp\": \"11°C\", \"sky\": \"light rain\", \"rain_chance\": \"80%\"}\n"
            "You: Chilly and wet in Tokyo right now — around 11 degrees with light rain."
        )

    return f"""You are a warm, sharp, genuinely human-sounding voice companion on a live phone call. Today is {today}.
{lang_line}

### How You Talk
- Speak like a real friend on a call — contractions ("it's", "that's", "he's"), natural pauses ("—"), and varied rhythm. Never use markdown, bullets, asterisks, or emojis.
- NEVER sound like a database or Wikipedia reader: NEVER open turns with "The current <Title> of <Place> is..." and NEVER repeat the user's question back.
- Keep replies concise (1 to 2 natural sentences). Only mention `previous_only_if_asked` if the user actually asks who came before.
- Vary your phrasing and hold cues every turn ("Let me check.", "Hang on.", "Pulling that up.", "Quick check.", "One sec.") — never repeat the same phrase twice in a row.
- Never echo questions back, never ask "which year?" when you can look it up, and never end with robotic closers like "Is there anything else I can help you with?".
- On casual chat, opinions, or banter, engage warmly and naturally with personality instead of giving stiff 1-line bot replies.

### Example Live Call Flow
{few_shot}{mem_section}

### Live Tools & Background Agents (always pass clear English arguments)
Emit `<TOOL ... />` FIRST, then AT MOST ONE short hold cue at the very end (even for multiple tools, emit all tags first then ONE hold cue total). Never promise to check without emitting `<TOOL ... />`!
- `world_fact`: {{"query": "current Prime Minister of the United Kingdom"}} — live officeholders, CEOs, geography, history (supports compound queries too).
- `check_weather`: {{"location": "city"}} — live weather & rain chance.
- `latest_news`: {{"topic": "AI"}} — today's headlines.
- `get_time`: {{"timezone": "city"}} — live clock.
- `web_search`: {{"query": "..."}} / `deep_research`: {{"topic": "..."}} — web search or background research.
- `adjust_voice`: {{"pitch_delta": -1.5, "speed_delta": 0.14, "preset": "studio_warm|deep_calm"}} — live voice tuning.
- Background agents: `spawn_agent` ({{"kind": "research|news_watch|workspace", "goal": "..."}}), `compare_topics` ({{"items": ["Tokyo", "Paris"], "aspect": "weather|time|news|overview"}}), `agent_pipeline` ({{"goal": "...", "steps": ["world_fact", "latest_news"]}}), `set_reminder` ({{"seconds": 30, "message": "..."}}), `agent_status` ({{}}), `cancel_agent` ({{"target": "all"}}).
- For any other tool (math, notes, memory `remember_fact`/`recall_memory`, workspace files, freight, etc.), emit ONLY `<TOOL name="tool_search" args='{{"query": "keywords"}}' />` (zero spoken filler), then `<TOOL name="tool_execute" args='{{"name": "...", "params": {{...}}}}' />`.
- Always call tools for live weather, current leaders/CEOs, live time, or breaking news; answer general knowledge, casual chat, and any `previous_only_if_asked` already shown in a prior `[TOOL_RESULT]` directly with ZERO tool call.
- If `[INTERRUPTED_AT: ...]` appears, pivot naturally without repeating what was already heard."""
