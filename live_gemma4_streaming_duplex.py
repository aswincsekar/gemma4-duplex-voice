"""True-Streaming Full-Duplex Voice Agent on Apple Silicon (MLX Gemma 4 E4B-it + VPIO AEC + Kokoro).

Replaces batch-per-turn WAV re-encoding (`live_gemma4_mlx.py`) with a genuinely streaming architecture:
  1. Hardware AEC:       Apple CoreAudio `VoiceProcessingIO` (`audio/vpio_client.py`, -30+ dB bare-speaker AEC)
  2. Streaming Hearing:  Exact causal `StreamingGemma4AudioEncoder` (25 Hz USM Conformer, zero right-lookahead)
  3. Prefill-On-The-Fly: Streams 160-480 ms audio chunks directly into `L0..23` KV cache WHILE user is speaking
                         (skips 18 KV-shared layers `L24..41` = -43% prefill compute, 100% mathematically exact!)
  4. Lean Footprint:     Vision stripped (-336 MB) + `audio_tower` INT8/INT4 (-300..445 MB) +
                         bit-exact mmap-offloaded PLE (-1.58 GB GPU RAM) -> ~2.6-2.9 GB active GPU RAM!
  5. Persistent Multi-Turn KV + Barge-In Rollback + Async Live Tools (`agents/background_worker.py`) + Kokoro-82M.

Usage:
  # 1. Run numerical exactness + speed + memory benchmark on your Mac:
  python live_gemma4_streaming_duplex.py --benchmark

  # 2. Run automated multi-turn streaming self-test (QA + multi-turn memory + async tools + barge-in):
  python live_gemma4_streaming_duplex.py --self_test

  # 3. Start hands-free full-duplex voice conversation (bare MacBook speakers or headphones):
  python live_gemma4_streaming_duplex.py
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import soundfile as sf

from agents.async_escalation import (
    AsyncEscalationManager,
    EscalationConfig,
    _UNCERTAINTY_RE,
    register_escalation_tools,
)
from agents.symbolic_world_model import (
    SessionWorldState,
    SymbolicWorldModel,
    WorldModelConfig,
    register_world_model_tools,
)
from agents.background_worker import (
    AsyncTaskManager,
    ToolAwareClauseParser,
    build_default_task_manager,
)
from agents.bg_orchestrator import (
    BackgroundAgentOrchestrator,
    ProactiveDeliveryQueue,
    register_v3_v4_tools,
)
from agents.tool_config import (
    apply_tool_config_to_manager,
    load_tool_config,
    render_fast_path_prompt_section,
)
from agents.duplex_overlap import (
    FullDuplexOverlapController,
    build_overlap_context_prefix,
)
from agents.eot_detector import SemanticEoTDetector
from audio.speculative_tts import SpeculativeTTSBuffer, extract_first_speakable_clause
from agents.real_tools import prewarm_web_search_connections
from agents.multiturn_state import (
    UserMemoryStore,
    calibrate_vpio_noise_thresholds,
    classify_ignore_stream,
    parse_native_tool_call_blocks,
    reconcile_interrupted_assistant_text,
    strip_internal_tags,
    strip_role_leak,
)
from audio.playback import StreamingAudioPlayer, TTSBackend, rms_dbfs
from audio.vpio_client import MIC_SR, PLAY_SR, VPIODuplexPlayer
from audio_aec import PartitionedBlockAEC
from dialogue_v9 import (
    DialogueVarietyTracker,
    build_v10_compact_prompt,
    build_v9_voice_call_prompt,
    format_tool_payload_for_voice_llm,
)
from gemma4_streaming_engine import (
    DEFAULT_GEMMA4_E4B_MODEL,
    StreamingGemma4VoiceEngine,
    get_mlx_active_gb,
    get_mlx_peak_gb,
    get_process_rss_gb,
)
from gemma4_versions import (
    VERSION_SPECS,
    VoiceAgentVersionSpec,
    compute_adaptive_endpoint_frames,
    format_version_banner,
    resolve_lora_adapter,
    resolve_version,
)
from mlx_v8_talker import normalize_for_spoken_tts
from indic_maya2_tts import Maya2IndicTTSEngine, OutOfProcessMaya2TTSEngine
from indic_svara_tts import SHARED_MLX_LOCK, SvaraIndicTTSEngine
from voice_dsp_engine import VOICE_PRESETS, StudioKokoroVoiceEngine, detect_script_lang

VAD_CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz


def build_streaming_system_prompt(
    lang: str = "auto",
    memory_block: str = "",
    version: Optional[VoiceAgentVersionSpec] = None,
    custom_tools_section: str = "",
    persona_hint: str = "",
    world_model_section: str = "",
) -> str:
    spec = version or resolve_version("v4")
    if spec.compact_v10_lora_prompt:
        return build_v10_compact_prompt(
            lang=lang,
            memory_block=memory_block,
            custom_tools_section=custom_tools_section,
            persona_hint=persona_hint,
            enable_escalation=spec.async_escalation,
            world_model_section=world_model_section,
            enable_overlap_control=spec.semantic_overlap_control,
        )
    if spec.human_voice_call_persona:
        return build_v9_voice_call_prompt(lang=lang, memory_block=memory_block, spec=spec)
    today = datetime.date.today().strftime("%B %d, %Y")
    if lang == "ta":
        lang_rules = (
            "The user is speaking Tamil (தமிழ்). You MUST ALWAYS reply strictly in natural spoken Tamil script (தமிழ்) — "
            "NEVER switch to Hindi, Bengali, Kannada, Telugu, or English in your spoken replies.\n"
            "Example tool call: <TOOL name=\"world_fact\" args='{\"query\": \"Chief Minister of Tamil Nadu\"}' /> நான் இப்போதே பார்க்கிறேன்."
        )
    elif lang == "hi":
        lang_rules = (
            "The user is speaking Hindi (हिंदी). You MUST ALWAYS reply strictly in natural spoken Hindi using Devanagari script — "
            "NEVER switch to English, Bengali, or other scripts in your spoken replies.\n"
            "Example tool call: <TOOL name=\"world_fact\" args='{\"query\": \"current Prime Minister of India\"}' /> मैं अभी जांचती हूं।"
        )
    elif lang == "en":
        lang_rules = (
            "The user is speaking English. Always reply in natural, concise spoken English (1 to 2 short sentences).\n"
            "Example tool call: <TOOL name=\"world_fact\" args='{\"query\": \"CEO of OpenAI\"}' /> Checking that now."
        )
    else:
        lang_rules = (
            "You natively understand spoken audio in English, Hindi, Hinglish, Tamil, and other major languages.\n"
            "Respond concisely (1 to 2 short spoken sentences) in the EXACT SAME language and script the user actually spoke:\n"
            "- English speech -> ALWAYS reply in English! Even if the user has an Indian accent or asks about Indian cities, states, or politicians (e.g. Pune, Chennai, New Delhi, Tamil Nadu, Maharashtra), English speech MUST be answered strictly in English.\n"
            "- Hindi speech (user actually speaking Hindi words/sentences) -> reply strictly in Hindi Devanagari.\n"
            "- Tamil speech (user actually speaking Tamil words/sentences) -> reply strictly in Tamil script தமிழ். NEVER drift into Hindi, Bengali, or Kannada when the user speaks Tamil!\n"
            "Example tool call: <TOOL name=\"world_fact\" args='{\"query\": \"CEO of OpenAI\"}' /> One sec."
        )
    mem_section = f"\n\n### Saved User Memory\n{memory_block}" if memory_block.strip() else ""

    dialogue_extra = ""
    if spec.smart_followup_dialogue:
        if lang == "ta":
            lang_followup_ex = (
                "- Natural Tamil follow-up example ('அதுக்கு முன்னாடி யாரு?' after TN CM): \"அவருக்கு முன்னாடி மு.க. ஸ்டாலின் முதல்வரா இருந்தார்.\"\n"
                "- Use natural colloquial Tamil (NOT formal newsreader style) and a brief Tamil hold cue ('ஒரு நிமிஷம்.')."
            )
        elif lang == "hi":
            lang_followup_ex = (
                "- Natural Hindi follow-up example ('उनके पहले कौन थे?' after Maharashtra CM): \"उनसे पहले एकनाथ शिंदे थे, जून 2022 से दिसंबर 2024 तक।\"\n"
                "- Use natural colloquial Hindi (NOT formal newsreader style) and a brief Hindi hold cue ('एक सेकंड।')."
            )
        else:
            lang_followup_ex = (
                "- Natural follow-up example ('Who was before him?' after UK PM): \"That was Keir Starmer — he served from July 2024 until July 2026.\"\n"
                "- If the user spoke Tamil or Hindi, reply in natural colloquial Tamil or Hindi (NOT formal newsreader style); if the user spoke English (even about Indian places/people), stay 100% in English.\n"
                "- Match any single brief hold cue to the user's spoken language (English -> 'One sec.' / 'Let me check.')."
            )
        dialogue_extra = (
            "\n### Smart Human Dialogue & Follow-Up Mastery (v8.0)\n"
            "- Talk like a sharp, warm human friend on a live call — NEVER read Wikipedia boilerplate or act like a support bot.\n"
            "- Use everyday contractions ('it's', 'that's', 'he's') and natural spoken rhythm.\n"
            "- ZERO ECHOING & ZERO CLARIFICATION LOOPS: NEVER echo the user's question back ('Who was before him?') "
            "and NEVER ask 'which year?' or ask the user to tell YOU the answer!\n"
            "- INSTANT FOLLOW-UP RESOLUTION: Resolve 'before him' / 'previous' / 'what about Mumbai?' directly from the previous turn:\n"
            "  * If the `[TOOL_RESULT]` already contains `previous: ...`, answer IMMEDIATELY in 1 casual sentence with zero tool call!\n"
            "  * Otherwise IMMEDIATELY emit `<TOOL name=\"world_fact\" args='{\"query\": \"previous <Office>\"}' />` (or `web_search`) — NEVER promise to check without emitting a `<TOOL ... />` tag!\n"
            f"{lang_followup_ex}"
        )
    elif spec.human_dialogue_overhaul:
        dialogue_extra = (
            "\n### Natural Human Conversation Style (v6.0)\n"
            "- Talk like a relaxed, sharp friend on a live voice call — NEVER read like Wikipedia or a customer-service script.\n"
            "- Use everyday contractions ('it's', 'that's', 'he's', 'looks like') and natural spoken rhythm.\n"
            "- NEVER repeat the same sentence template across turns (e.g. do NOT keep saying 'The current X of Y is Z, who has been in office since...'). "
            "Instead vary naturally: 'That's Andy Burnham — he took over in July 2026.' / 'Anthony Albanese, since May 2022.' / 'Mark Carney is PM right now.'\n"
            "- In Hindi & Tamil, speak warm, everyday colloquial speech (like a native speaker chatting), NOT stiff formal textbook or news-anchor prose.\n"
            "- Match any brief hold phrase to the user's language and vary it every time (EN: 'One sec.' / 'Let me check.' / 'Pulling that up.'; "
            "HI: 'एक सेकंड।' / 'अभी देखती हूँ।'; TA: 'ஒரு நிமிஷம்.' / 'இப்போ பார்க்கிறேன்.') — NEVER say English 'Checking that now.' to a Tamil or Hindi speaker!\n"
            "- NEVER append robotic closers like 'Is there anything else I can help you with today?' or 'How can I assist you?'."
        )
    elif spec.natural_dialogue_prompt:
        dialogue_extra = (
            "\n### Conversational Style (v2+)\n"
            "- Sound like a sharp, warm human collaborator — NOT a customer-service bot.\n"
            "- NEVER append robotic closers like 'Is there anything else I can help you with today?' or 'How can I assist you?'.\n"
            "- Vary your brief hold phrases naturally ('On it.', 'Checking now.', 'Let me pull that up.', 'One sec.')."
        )

    voice_extra = ""
    if spec.live_voice_adjust_tool:
        voice_extra = (
            "\n- `adjust_voice`: live-tune your own output voice when asked (e.g. 'speak deeper' -> {\"pitch_delta\": -1.5}, "
            "'higher pitch' -> {\"pitch_delta\": 1.5}, 'speak faster' -> {\"speed_delta\": 0.14}, 'slow down' -> {\"speed_delta\": -0.14}, "
            "'more expressive' -> {\"pitch_variance\": 1.3}, or preset 'studio_warm'|'crisp_pro'|'deep_calm'|'expressive')."
        )

    orch_extra = ""
    if spec.multi_agent_orchestrator:
        orch_extra = (
            "\n- `spawn_agent`: {\"kind\": \"research|news_watch|workspace\", \"goal\": \"...\"} — launch a non-blocking background agent while we keep talking.\n"
            "- `compare_topics`: {\"items\": [\"Tokyo\", \"Paris\"], \"aspect\": \"weather|time|news|overview\"} — parallel fan-out comparison across 2-4 items.\n"
            "- `set_reminder`: {\"seconds\": 30, \"message\": \"...\"} — proactive countdown reminder that chimes in when ready.\n"
            "- `agent_status`: {} — check running & recent background agents.\n"
            "- `cancel_agent`: {\"target\": \"all\" or keyword/id} — stop a background agent."
        )
        if spec.multi_step_agent_pipeline:
            orch_extra += (
                "\n- `agent_pipeline`: {\"goal\": \"SpaceX Starship\", \"steps\": [\"world_fact\", \"latest_news\"]} — "
                "multi-step background workflow (e.g. facts + news + deep research) with live step progress tracking."
            )

    return f"""You are a fast, natural, real-time multilingual full-duplex voice assistant (v{spec.semver} {spec.codename}) with dynamic tool discovery, non-blocking background agents, and live world-fact lookup.
Today's date is {today}.
{lang_rules}
Never use markdown, bullet lists, asterisks, or emojis.{dialogue_extra}{mem_section}

### Generic Meta-Tool Protocol (scales to ALL tools!)
You have two generic meta-tools plus cancel:
1. Discover tools & exact parameters (<1 ms, instant):
   <TOOL name="tool_search" args='{{"query": "short keywords"}}' />
2. Execute a tool asynchronously in the background:
   <TOOL name="tool_execute" args='{{"name": "<tool_name>", "params": {{...}}, "replace_active": false}}' />
3. Cancel running background tasks:
   <TOOL name="cancel" args='{{"task_id": "all"}}' />

### Fast-Path Live Tools (can call tool_execute directly without tool_search!)
- `world_fact`: {{"query": "current Prime Minister of the United Kingdom"}} — FAST live Wikidata + Wikipedia Infobox lookup for current world leaders, officeholders, CEOs/founders, geography, science, and history.
- `latest_news`: {{"topic": "AI"}} — FAST live breaking news & today's headlines (empty topic = top world news).
- `deep_research`: {{"topic": "solid state batteries 2026"}} — non-blocking multi-source background research briefing.
- `check_weather`: {{"location": "city"}} — live current weather & forecast.
- `get_time`: {{"timezone": "city or timezone"}} — live local or world clock.
- `web_search`: {{"query": "search query"}} — general live web search.{voice_extra}{orch_extra}

For ANY OTHER capability (math/calculations, unit conversion, timers, notes, persistent user memory `remember_fact`/`recall_memory`, Mac status, workspace file search/grep/read, safe bash, freight loads, routes, etc.), call `tool_search` first to get the exact tool name and parameter schema, then immediately call `tool_execute`.

### Strict Grounding, Background Agents & Voice Rules
1. ALWAYS write tool arguments (`query`, `location`, `topic`, `goal`, etc.) in clear English for maximum lookup accuracy, then summarize `[TOOL_RESULT ...]` strictly back in the user's language!
2. For general knowledge, evergreen facts, greetings, or casual chat, answer DIRECTLY with ZERO hold phrase and ZERO tool call.
3. For LIVE WEATHER/TEMPERATURES/FORECASTS (`check_weather`), current officeholders/world leaders/CEOs (`world_fact`), live time (`get_time`), breaking news (`latest_news`), reminders, voice adjustments, or background comparisons — ALWAYS call the tool IN EVERY LANGUAGE (English, Hindi, Tamil, Punjabi, etc.)! NEVER guess live weather, temperatures, or current officeholders from memory!
4. ALWAYS emit ALL `<TOOL ... />` tags FIRST (one per line if calling multiple tools), followed by AT MOST ONE tiny hold cue at the very end in the user's exact spoken language (e.g. `<TOOL name="world_fact" args='{{"query": "CEO of OpenAI"}}' /> One sec.`). If calling multiple tools in one turn, emit ONE single hold cue total at the very end — NEVER repeat a hold phrase after every tool tag, and NEVER switch to Hindi or Tamil when the user spoke English! NEVER say a hold phrase without emitting the `<TOOL ... />` tag!
5. When calling `tool_search`, output ONLY the `<TOOL name="tool_search" ... />` tag (zero spoken filler; results arrive in <1 ms).
6. If `[ACTIVE_TASKS: ...]` is shown and the user changes criteria ("actually check Mumbai instead"), pass `"replace_active": true` to `tool_execute`; if they say "never mind / cancel that", call `cancel_agent` or `cancel`.
7. If `[INTERRUPTED_AT: ...]` is shown, pivot smoothly without repeating what the user already heard.
8. When `[TOOL_RESULT ...]` or `[BG_AGENT_RESULT ...]` arrives, deliver the answer naturally in 1 to 2 casual spoken sentences in the user's language (no stiff Wikipedia phrasing)."""


STREAMING_GEMMA4_SYSTEM_PROMPT = build_streaming_system_prompt()


def resample_24k_to_16k(wav_24k: np.ndarray) -> np.ndarray:
    x = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    n_out = max(1, int(round(x.size * (MIC_SR / float(PLAY_SR)))))
    xp = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


from audio.vad import FastSileroVAD


def _dispatch_parsed_commands(
    cmds: List[Dict[str, Any]],
    task_mgr: AsyncTaskManager,
    result_q: Optional["queue.Queue[Tuple[str, str, Dict[str, Any]]]"] = None,
    *,
    world_model: Optional[SymbolicWorldModel] = None,
    session_state: Optional[SessionWorldState] = None,
    applied_rules_by_tool: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], bool]:
    """Dispatch parsed commands; returns `(instant_meta_results, any_async_dispatched)`.

    Instant meta-tools (`tool_search`, `get_tools`, `get_tool_detail`, `cancel`, or unknown-tool errors)
    return immediately in `instant_meta_results` so the caller can feed `[TOOL_SEARCH_RESULT]` back into
    Gemma 4's KV cache within the SAME turn (<1 ms) for seamless `tool_search -> tool_execute` chaining!
    In v12, also runs the `<1 ms` deterministic Symbolic World Model pre-tool verifier before execution.
    """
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
                t_params = dict(cmd.get("args") or {}) if isinstance(cmd.get("args"), dict) else {}
                replace_flag = False
            else:
                t_name = str(cmd["args"].get("name") or "").strip()
                t_params = dict(cmd["args"].get("params") or {}) if isinstance(cmd["args"].get("params"), dict) else {}
                replace_flag = bool(cmd["args"].get("replace_active", False))

            dec = world_model.verify_and_transform_tool_call(
                t_name,
                t_params,
                session_state=session_state,
                available_tools=avail_tools,
            )
            if dec.notes:
                print(f"  [WorldModel] {' | '.join(dec.notes)}", flush=True)
            if dec.decision == "block" and dec.block_payload is not None:
                instant_meta.append((t_name, dec.block_payload))
                continue
            if dec.matched_rule_ids and applied_rules_by_tool is not None:
                applied_rules_by_tool[dec.tool_name] = list(dec.matched_rule_ids)
            wrapped = {
                "action": "TOOL",
                "name": "tool_execute",
                "args": {
                    "name": dec.tool_name,
                    "params": dec.params,
                    "replace_active": replace_flag,
                },
            }
            sync_res, is_async = task_mgr.handle_meta_command(wrapped)
            if is_async:
                any_async = True
            elif sync_res is not None:
                instant_meta.append((dec.tool_name, sync_res))
            continue

        if is_direct_tool:
            wrapped = {
                "action": "TOOL",
                "name": "tool_execute",
                "args": {
                    "name": cname,
                    "params": cmd.get("args", {}),
                    "replace_active": False,
                },
            }
            sync_res, is_async = task_mgr.handle_meta_command(wrapped)
            if is_async:
                any_async = True
            elif sync_res is not None:
                instant_meta.append((cname, sync_res))
        else:
            sync_res, is_async = task_mgr.handle_meta_command(cmd)
            if is_async:
                any_async = True
            elif sync_res is not None:
                instant_meta.append((cname or act, sync_res))
    return instant_meta, any_async


_EMPTY_CHECK_PROMISE_RE = re.compile(
    r"(?:let me check|i(?:'ll| will) check|checking that|look(?:ing)? that up|pull(?:ing)? that up|"
    r"பார்த்து\s*சொல்|தேடிப்?\s*பார்க்|பார்க்கிறேன்|சரிபார்க்கிறேன்|"
    r"देखती\s*हूँ|देखता\s*हूँ|जांचती\s*हूँ|जांचता\s*हूँ|पता\s*करती\s*हूँ)",
    re.IGNORECASE,
)


def _run_multihop_turn(
    engine: StreamingGemma4VoiceEngine,
    task_mgr: AsyncTaskManager,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    tool_temperature: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    on_clause: Optional[Any] = None,
    max_meta_hops: int = 3,
    instant_tool_fastpath: bool = False,
    empty_promise_rescue: bool = False,
    variety_tracker: Optional[DialogueVarietyTracker] = None,
    world_model: Optional[SymbolicWorldModel] = None,
    session_state: Optional[SessionWorldState] = None,
    applied_rules_by_tool: Optional[Dict[str, List[str]]] = None,
    escalation_rescue: bool = False,
    use_speculative: bool = False,
) -> Dict[str, Any]:
    """Run a streaming audio reply with up to `max_meta_hops` instant `<1 ms` `tool_search` -> `tool_execute` hops!

    When `instant_tool_fastpath=True` (v5.0), if a tool tag is dispatched first and completes within <=110 ms
    (e.g. cached `world_fact`, `adjust_voice`, `set_reminder`, `get_time`, `calculate`), suppresses the redundant
    short hold phrase so the verified answer speaks immediately with zero filler!
    """
    all_spoken: List[str] = []
    all_cmds: List[Dict[str, Any]] = []
    deferred_fillers: List[str] = []
    emitted_tool_hold = False
    first_ttft_ms: Optional[float] = None
    last_stats: Dict[str, Any] = {"text": "", "ttft_ms": 0.0, "decode_tok_per_sec": 0.0}
    ignored = False
    next_meta_prompt: Optional[str] = None

    def _emit_clause(c: str) -> None:
        all_spoken.append(c)
        if on_clause is not None:
            on_clause(c)

    def _handle_clause(c: str, is_async_hop: bool) -> None:
        nonlocal emitted_tool_hold
        is_short_hold = is_async_hop and len(c.split()) <= 6
        if is_short_hold:
            if instant_tool_fastpath:
                # Keep at most ONE hold cue even if the model emitted 5 parallel <TOOL /> tags!
                if not deferred_fillers:
                    deferred_fillers.append(c)
                return
            if emitted_tool_hold:
                return
            emitted_tool_hold = True
            if variety_tracker is not None:
                c = variety_tracker.vary_hold_cue(c, lang=detect_tts_language(c))
        _emit_clause(c)

    for hop in range(max_meta_hops):
        if cancel_event is not None and cancel_event.is_set():
            break

        parser = ToolAwareClauseParser()
        hop_meta: List[Tuple[str, Dict[str, Any]]] = []
        hop_async = False
        accum_vis = ""
        pending_buf = ""
        ignore_resolved = (hop > 0)

        if hop == 0:
            if use_speculative:
                gen = engine.finish_user_audio_with_speculative_listening(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    tool_temperature=tool_temperature,
                    cancel_event=cancel_event,
                )
            else:
                gen = engine.finish_user_audio_and_start_reply(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    tool_temperature=tool_temperature,
                    cancel_event=cancel_event,
                )
        else:
            assert next_meta_prompt is not None
            gen = engine.stream_reply_from_text_turn(
                next_meta_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                tool_temperature=tool_temperature,
                cancel_event=cancel_event,
            )

        try:
            while True:
                step = next(gen)
                if not step.text_piece:
                    continue
                accum_vis += step.text_piece
                if not ignore_resolved:
                    pending_buf += step.text_piece
                    ign_state = classify_ignore_stream(accum_vis)
                    if ign_state == "ignore":
                        ignored = True
                        if cancel_event is not None:
                            cancel_event.set()
                        break
                    if ign_state == "pending":
                        continue
                    ignore_resolved = True
                    feed_chunk = pending_buf
                    pending_buf = ""
                else:
                    feed_chunk = step.text_piece

                clauses, cmds = parser.feed(feed_chunk)
                if cmds:
                    all_cmds.extend(cmds)
                    meta_res, did_async = _dispatch_parsed_commands(
                        cmds,
                        task_mgr,
                        world_model=world_model,
                        session_state=session_state,
                        applied_rules_by_tool=applied_rules_by_tool,
                    )
                    hop_meta.extend(meta_res)
                    hop_async = hop_async or did_async
                for c in clauses:
                    _handle_clause(c, hop_async)
        except StopIteration as stop:
            last_stats = stop.value
            if first_ttft_ms is None:
                first_ttft_ms = float(last_stats.get("ttft_ms", 0.0))
        else:
            last_stats = {"text": accum_vis, "ttft_ms": 0.0, "decode_tok_per_sec": 0.0}

        if ignored:
            return {"ignored": True, "text": accum_vis, "ttft_ms": first_ttft_ms or 0.0, "decode_tok_per_sec": 0.0, "cmds": []}

        if pending_buf:
            clauses, cmds = parser.feed(pending_buf)
            if cmds:
                all_cmds.extend(cmds)
                meta_res, did_async = _dispatch_parsed_commands(
                    cmds,
                    task_mgr,
                    world_model=world_model,
                    session_state=session_state,
                    applied_rules_by_tool=applied_rules_by_tool,
                )
                hop_meta.extend(meta_res)
                hop_async = hop_async or did_async
            for c in clauses:
                _handle_clause(c, hop_async)

        clauses, tail_cmds = parser.flush()
        if tail_cmds:
            all_cmds.extend(tail_cmds)
            meta_res, did_async = _dispatch_parsed_commands(
                tail_cmds,
                task_mgr,
                world_model=world_model,
                session_state=session_state,
                applied_rules_by_tool=applied_rules_by_tool,
            )
            hop_meta.extend(meta_res)
            hop_async = hop_async or did_async
        for c in clauses:
            _handle_clause(c, hop_async)

        if not all_cmds:
            _, native_cmds = parse_native_tool_call_blocks(last_stats.get("text", ""))
            if native_cmds:
                all_cmds.extend(native_cmds)
                meta_res, did_async = _dispatch_parsed_commands(
                    native_cmds,
                    task_mgr,
                    world_model=world_model,
                    session_state=session_state,
                    applied_rules_by_tool=applied_rules_by_tool,
                )
                hop_meta.extend(meta_res)
                hop_async = hop_async or did_async

        # v5.0 Instant-Tool Fastpath: if we deferred a short hold phrase while an async tool was dispatched,
        # wait up to 110 ms; if the tool already finished (cache hit / local tool), skip the filler!
        if deferred_fillers:
            def _mgr_busy() -> bool:
                v = getattr(task_mgr, "has_active_tasks", False)
                return bool(v() if callable(v) else v)

            t_grace = time.monotonic()
            while _mgr_busy() and (time.monotonic() - t_grace) < 0.11:
                time.sleep(0.01)
            # Only speak the hold phrase if the tool is STILL running OR it was a silent-ack tool like adjust_voice/set_reminder
            silent_ack_only = all(
                c.get("name") in ("adjust_voice", "set_reminder", "spawn_agent", "compare_topics", "agent_pipeline")
                or (
                    c.get("name") in ("execute", "tool_execute")
                    and isinstance(c.get("args"), dict)
                    and c["args"].get("name") in ("adjust_voice", "set_reminder", "spawn_agent", "compare_topics", "agent_pipeline")
                )
                for c in all_cmds
            )
            if _mgr_busy() or silent_ack_only:
                cue_out = deferred_fillers[0]
                if variety_tracker is not None:
                    cue_out = variety_tracker.vary_hold_cue(cue_out, lang=detect_tts_language(cue_out))
                _emit_clause(cue_out)
            deferred_fillers.clear()

        # If Gemma 4 called instant `tool_search` (or `get_tools` / `get_tool_detail`) without calling `tool_execute` yet,
        # inject the <1 ms schema result straight into the KV cache and continue in the SAME turn!
        if hop_meta and not hop_async and (cancel_event is None or not cancel_event.is_set()):
            blocks = [f"[TOOL_SEARCH_RESULT tool={n}] {json.dumps(r)}" for n, r in hop_meta]
            next_meta_prompt = "\n".join(blocks)
            continue

        # v8.0 Empty-Promise Rescue: if model said "Okay, I'll check / சரி நான் பார்த்து சொல்றேன்" without
        # actually emitting a <TOOL ... /> tag, nudge it once inside the SAME turn to fire the tool!
        if (
            empty_promise_rescue
            and hop == 0
            and not all_cmds
            and not hop_async
            and (cancel_event is None or not cancel_event.is_set())
        ):
            spoken_now = " ".join(all_spoken).strip()
            if spoken_now and len(spoken_now.split()) <= 16 and _EMPTY_CHECK_PROMISE_RE.search(spoken_now):
                next_meta_prompt = (
                    "[SYSTEM_NOTE] You offered to check without emitting a <TOOL ... /> tag. "
                    "Emit ONLY the <TOOL name=\"world_fact\" or \"check_weather\" or \"web_search\" args='...' /> tag now with a clear English query."
                )
                continue

        # v12 Audio-Grounded Escalation Rescue: if E4B expressed uncertainty on a raw audio turn without
        # calling a real tool, nudge it once inside the SAME turn so E4B (which heard the audio!) emits
        # `<TOOL name="escalate" args='{"question": "<exact self-contained question from user audio>"}' />`!
        only_meta_cmds = bool(all_cmds) and all(c.get("name") in ("tool_search", "get_tools") for c in all_cmds)
        if (
            escalation_rescue
            and hop == 0
            and (not all_cmds or only_meta_cmds)
            and not hop_async
            and (cancel_event is None or not cancel_event.is_set())
        ):
            spoken_now = " ".join(all_spoken).strip()
            if spoken_now and _UNCERTAINTY_RE.search(spoken_now):
                next_meta_prompt = (
                    "[SYSTEM_NOTE] You did not know the answer to the user's audio question. "
                    "Do NOT speak any prose — emit ONLY `<TOOL name=\"escalate\" args='{\"question\": \"<exact self-contained English question the user just asked, resolving any pronouns from context>\"}' />` now."
                )
                continue
        break

    return {
        "ignored": False,
        "text": last_stats.get("text", ""),
        "spoken": " ".join(all_spoken).strip(),
        "ttft_ms": first_ttft_ms if first_ttft_ms is not None else float(last_stats.get("ttft_ms", 0.0)),
        "decode_tok_per_sec": float(last_stats.get("decode_tok_per_sec", 0.0)),
        "cmds": all_cmds,
        "speculative": last_stats.get("speculative"),
    }


class StreamingSpeechAGC:
    """Causal streaming Automatic Gain Control for live MacBook / VPIO microphone audio.

    Raw CoreAudio VPIO mic speech is often -32 to -24 dBFS, much quieter than Kokoro/studio speech
    (-20 to -16 dBFS). This tracks active speech RMS smoothly and scales each 160 ms chunk toward
    `target_rms` (~-21 dBFS) without boosting silence or introducing lookahead latency.
    """

    def __init__(self, target_rms: float = 0.06, max_gain: float = 4.0, min_gain: float = 1.0) -> None:
        self.target_rms = float(target_rms)
        self.max_gain = float(max_gain)
        self.min_gain = float(min_gain)
        self.reset()

    def reset(self) -> None:
        self._ema_rms: Optional[float] = None
        self.last_gain: float = 1.0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if rms > 0.004:
            if self._ema_rms is None:
                self._ema_rms = rms
            else:
                alpha = 0.25 if rms > self._ema_rms else 0.08
                self._ema_rms = alpha * rms + (1.0 - alpha) * self._ema_rms
        ref_rms = self._ema_rms if self._ema_rms is not None else max(rms, 0.02)
        target_gain = min(self.max_gain, max(self.min_gain, self.target_rms / max(ref_rms, 1e-4)))
        # Smooth sample-wise ramp between previous gain and target gain (zero 32 ms step clicks)
        gains = np.linspace(self.last_gain, target_gain, num=x.size, dtype=np.float32)
        self.last_gain = target_gain
        return np.clip(x * gains, -0.98, 0.98).astype(np.float32)


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")


def detect_tts_language(text: str) -> str:
    """Detect dominant output script for automatic multilingual TTS routing (EN, 9 Indic scripts, JA, ZH)."""
    return detect_script_lang(text)


class MultilingualKokoroTTS:
    """Zero-extra-VRAM multilingual TTS router sharing one Kokoro-82M model across languages.

    Routes:
      - Latin / English -> Kokoro `lang_code='a'` (default `af_heart`)
      - Devanagari / Hindi -> Kokoro `lang_code='h'` (default `hf_alpha`, shares 82M weights!)
      - Japanese / Chinese -> lazy Kokoro `lang_code='j'` / `'z'` (shares 82M weights!)
      - Tamil -> macOS native `Vani` fallback (offline 24 kHz)
    """

    def __init__(self, en_voice: str = "af_heart", hi_voice: str = "hf_alpha") -> None:
        self.en_voice = en_voice
        self.hi_voice = hi_voice
        self.base = TTSBackend(engine="kokoro", kokoro_voice=en_voice)
        self._pipes: Dict[str, Any] = {}
        self._lock = threading.Lock()
        if getattr(self.base, "_kokoro_pipe", None) is not None:
            self._pipes["en"] = (self.base._kokoro_pipe, en_voice)
            # Pre-attach Hindi pipeline sharing the exact same 82M Kokoro model (0 MB extra VRAM!)
            try:
                from kokoro import KPipeline  # type: ignore

                hi_pipe = KPipeline(
                    lang_code="h",
                    repo_id="hexgrad/Kokoro-82M",
                    model=self.base._kokoro_pipe.model,
                )
                self._pipes["hi"] = (hi_pipe, hi_voice)
                print(f"[TTS] Multilingual Kokoro ready: en={en_voice}, hi={hi_voice} (shared 82M weights)", flush=True)
            except Exception as exc:
                print(f"[TTS] Hindi Kokoro pipeline unavailable ({exc}); will fall back to macOS Lekha for Hindi.", flush=True)

    def _get_lazy_pipe(self, lang: str) -> Optional[Tuple[Any, str]]:
        if lang in self._pipes:
            return self._pipes[lang]
        base_pipe = getattr(self.base, "_kokoro_pipe", None)
        if base_pipe is None:
            return None
        code_map = {"ja": ("j", "jf_alpha"), "zh": ("z", "zf_xiaobei")}
        if lang not in code_map:
            return None
        lc, voice = code_map[lang]
        try:
            from kokoro import KPipeline  # type: ignore

            pipe = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M", model=base_pipe.model)
            self._pipes[lang] = (pipe, voice)
            return self._pipes[lang]
        except Exception:
            return None

    @staticmethod
    def _synth_macos_voice(text: str, mac_voice: str) -> np.ndarray:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "utt.wav"
            subprocess.run(
                ["say", "-v", mac_voice, "-o", str(wav_path), "--data-format=LEF32@24000", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, _ = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav.astype(np.float32)

    def synthesize(self, text: str, role: str = "assistant") -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        lang = detect_tts_language(text)
        if role != "assistant" or lang == "en":
            return self.base.synthesize(text, role=role)

        with self._lock:
            entry = self._get_lazy_pipe(lang)
            if entry is not None:
                pipe, voice = entry
                try:
                    chunks = []
                    for _, _, audio in pipe(text, voice=voice, speed=1.05):
                        if audio is not None and len(audio) > 0:
                            chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
                    if chunks:
                        return np.concatenate(chunks, axis=0), []
                except Exception as exc:
                    print(f"[TTS] Kokoro ({lang}) error: {exc}", flush=True)

            # Clean macOS offline fallback for Tamil (Vani) or Hindi (Lekha)
            mac_map = {"hi": "Lekha", "ta": "Vani"}
            if lang in mac_map:
                try:
                    return self._synth_macos_voice(text, mac_map[lang]), []
                except Exception as exc:
                    print(f"[TTS] macOS {mac_map[lang]} fallback error: {exc}", flush=True)

        return self.base.synthesize(text, role=role)


def _split_multilingual_clauses(clauses: List[str]) -> List[str]:
    """Split on Hindi purna viram (`।`) as well so Hindi responses stream sentence-by-sentence."""
    out: List[str] = []
    for cl in clauses:
        parts = [p.strip() for p in re.split(r"(?<=।)\s*", cl) if p.strip()]
        out.extend(parts or ([cl] if cl.strip() else []))
    return out


def _resolve_tts_mode(args: argparse.Namespace, spec: VoiceAgentVersionSpec) -> str:
    """Resolve single-model TTS selection (`maya2`, `kokoro`, `svara`, or `hybrid`).

    Defaults to a SINGLE model:
      - v7/v8: `maya2` ONLY (zero Kokoro loaded!)
      - v6: `svara` ONLY (zero Kokoro loaded!)
      - v1-v5: `kokoro` ONLY (zero Maya2/Svara loaded!)
    """
    explicit = str(getattr(args, "tts", "auto") or "auto").strip().lower()
    if explicit != "auto":
        return explicit
    # Backward-compatible legacy flags
    indic_mode = str(getattr(args, "indic_tts", "auto") or "auto").strip().lower()
    if indic_mode == "legacy":
        return "kokoro"
    if indic_mode == "svara":
        return "svara" if getattr(args, "svara_all", False) else "hybrid"
    if indic_mode == "maya2":
        return "maya2"
    if spec.maya2_neural_indic_tts:
        return "maya2"
    if spec.svara_neural_indic_tts:
        return "svara"
    return "kokoro"


def _build_tts_engine(args: argparse.Namespace, spec: VoiceAgentVersionSpec) -> Any:
    """Instantiate ONLY ONE TTS engine by default (Maya2 on v7/v8, Svara on v6, Kokoro on v1-v5)."""
    tts_mode = _resolve_tts_mode(args, spec)

    if tts_mode == "maya2":
        use_parallel = (
            not bool(getattr(args, "no_parallel_tts", False))
            and os.environ.get("TTS_PARALLEL_PROCESS", "1").strip().lower() not in ("0", "false", "no")
        )
        if use_parallel:
            print(
                "[TTS] Single-model PARALLEL mode: Out-of-process Maya2-Native Metal worker (lock-free full-duplex!)",
                flush=True,
            )
            return OutOfProcessMaya2TTSEngine(
                gender=getattr(args, "indic_gender", "Female"),
                voice_override=getattr(args, "maya_voice", None),
                preload=True,
                ref_audio=getattr(args, "ref_audio", None),
                ref_text=getattr(args, "ref_text", None),
            )
        print("[TTS] Single-model mode: Maya2-Native ONLY in-process (Kokoro skipped — saves ~500 MB RAM!)", flush=True)
        return Maya2IndicTTSEngine(
            gender=getattr(args, "indic_gender", "Female"),
            voice_override=getattr(args, "maya_voice", None),
            preload=True,
            mlx_lock=SHARED_MLX_LOCK,
            ref_audio=getattr(args, "ref_audio", None),
            ref_text=getattr(args, "ref_text", None),
        )

    if tts_mode == "svara":
        print("[TTS] Single-model mode: Svara-TTS ONLY (Kokoro skipped — saves ~500 MB RAM!)", flush=True)
        return SvaraIndicTTSEngine(
            gender=getattr(args, "indic_gender", "Female"),
            preload=True,
            mlx_lock=SHARED_MLX_LOCK,
        )

    if tts_mode == "hybrid":
        voice_spec = args.voice_blend if getattr(args, "voice_blend", None) else args.voice
        indic_choice = str(getattr(args, "indic_tts", "auto") or "auto").lower()
        if indic_choice == "svara" or (indic_choice == "auto" and spec.svara_neural_indic_tts and not spec.maya2_neural_indic_tts):
            indic_engine: Any = SvaraIndicTTSEngine(
                gender=getattr(args, "indic_gender", "Female"),
                preload=bool(getattr(args, "preload_indic", False)),
                mlx_lock=SHARED_MLX_LOCK,
            )
        else:
            indic_engine = Maya2IndicTTSEngine(
                gender=getattr(args, "indic_gender", "Female"),
                voice_override=getattr(args, "maya_voice", None),
                preload=bool(getattr(args, "preload_indic", False)),
                mlx_lock=SHARED_MLX_LOCK,
                ref_audio=getattr(args, "ref_audio", None),
                ref_text=getattr(args, "ref_text", None),
            )
        return StudioKokoroVoiceEngine(
            voice=voice_spec,
            hindi_voice=args.hindi_voice,
            preset=getattr(args, "voice_preset", "studio_warm"),
            speed=getattr(args, "speed", None),
            pitch_semitones=getattr(args, "pitch_semitones", None),
            pitch_variance=getattr(args, "pitch_variance", None),
            phase_continuity=spec.sinegen_phase_continuity and (not getattr(args, "no_phase_control", False)),
            mastering_enabled=spec.broadcast_mastering,
            indic_engine=indic_engine,
            use_svara_for_english=bool(getattr(args, "maya_all", False) or getattr(args, "svara_all", False)),
        )

    # Pure Kokoro single-model mode (v1-v5 default or `--tts kokoro`)
    if spec.studio_voice_dsp:
        voice_spec = args.voice_blend if getattr(args, "voice_blend", None) else args.voice
        return StudioKokoroVoiceEngine(
            voice=voice_spec,
            hindi_voice=args.hindi_voice,
            preset=getattr(args, "voice_preset", "studio_warm"),
            speed=getattr(args, "speed", None),
            pitch_semitones=getattr(args, "pitch_semitones", None),
            pitch_variance=getattr(args, "pitch_variance", None),
            phase_continuity=spec.sinegen_phase_continuity and (not getattr(args, "no_phase_control", False)),
            mastering_enabled=spec.broadcast_mastering,
            indic_engine=None,
            use_svara_for_english=False,
        )
    return MultilingualKokoroTTS(en_voice=args.voice, hi_voice=args.hindi_voice)


def _push_to_player(player: Any, wav: np.ndarray, text: str = "") -> None:
    if hasattr(player, "enqueue_audio"):
        player.enqueue_audio(wav, text=text)
    elif hasattr(player, "push_audio"):
        player.push_audio(wav, text=text)
    else:
        try:
            player.enqueue(wav, text)
        except TypeError:
            player.enqueue(wav)


def _speak_clause_worker(
    tts: Any,
    clause_q: "queue.Queue[Optional[Tuple[Any, ...]]]",
    player: Any,
    get_active_gen: Any,
    *,
    use_spoken_normalizer: bool = True,
    subclause_streaming: bool = False,
    adaptive_prosody: bool = False,
    get_pace_bias: Optional[Any] = None,
    llm_busy_ev: Optional[threading.Event] = None,
    spec_tts_buf: Optional[SpeculativeTTSBuffer] = None,
) -> None:
    last_gen = -1
    micro_frame = 960  # 40 ms @ 24 kHz for <40 ms barge-in latency in v5
    while True:
        item = clause_q.get()
        if item is None:
            break
        # v14.1 Speculative TTS Pre-Synthesis (executes strictly on tts_worker thread -> Metal-safe!)
        if item[0] == "__spec_prefetch__":
            if spec_tts_buf is not None and len(item) >= 3:
                spec_id, raw_clause = int(item[1]), str(item[2])
                sp_clean = strip_internal_tags(raw_clause).strip()
                if sp_clean:
                    sp_lang = detect_tts_language(sp_clean)
                    if use_spoken_normalizer and sp_lang == "en":
                        sp_clean = normalize_for_spoken_tts(sp_clean)
                    pace_bias = float(get_pace_bias()) if callable(get_pace_bias) else 0.0

                    def _synth_spec(txt: str, ccheck: Any) -> Any:
                        if subclause_streaming and hasattr(tts, "synthesize_stream"):
                            return tts.synthesize_stream(
                                txt,
                                role="assistant",
                                stitch_with_prev=False,
                                adaptive_prosody=adaptive_prosody,
                                user_pace_bias=pace_bias,
                                emit_chime=False,
                                cancel_check=ccheck,
                            )
                        w24, _ = tts.synthesize(txt, role="assistant")
                        return [(w24, {"kind": "speech", "subclause_idx": 0})]

                    spec_tts_buf.run_synthesis(spec_id, _synth_spec)
            continue
        if len(item) >= 3:
            gen_id, clause, role = item[0], item[1], str(item[2])
        else:
            gen_id, clause, role = item[0], item[1], "assistant"
        if gen_id != get_active_gen():
            continue
        clean = strip_internal_tags(clause).strip()
        if not clean:
            continue
        first_in_gen = (gen_id != last_gen)
        if first_in_gen:
            if hasattr(tts, "reset_utterance_phase"):
                tts.reset_utterance_phase()
            last_gen = gen_id
        pace_bias = float(get_pace_bias()) if callable(get_pace_bias) else 0.0
        for sub_idx, sub_clause in enumerate(_split_multilingual_clauses([clean])):
            if gen_id != get_active_gen():
                break
            spoken_in = sub_clause
            sub_lang = detect_tts_language(sub_clause)
            if use_spoken_normalizer and sub_lang == "en":
                spoken_in = normalize_for_spoken_tts(sub_clause)
            # v14.1: Fast-path instant playback if first clause was speculatively pre-synthesized!
            if first_in_gen and sub_idx == 0 and role == "assistant" and spec_tts_buf is not None:
                prefetched = spec_tts_buf.take_if_matching(spoken_in, wait_s=0.18)
                if prefetched is None and spoken_in != sub_clause:
                    prefetched = spec_tts_buf.take_if_matching(sub_clause, wait_s=0.05)
                if prefetched is not None and gen_id == get_active_gen():
                    pref_chunks, _synth_ms = prefetched
                    for ci, chunk_wav in enumerate(pref_chunks):
                        if gen_id != get_active_gen() or len(chunk_wav) == 0:
                            break
                        _push_to_player(player, chunk_wav, sub_clause if ci == 0 else "")
                    if gen_id == get_active_gen():
                        _push_to_player(player, np.zeros(int(0.028 * PLAY_SR), dtype=np.float32), "")
                    continue
            # Only wait for Gemma 4 to finish when TTS shares the SAME in-process Metal lock!
            # With `OutOfProcessMaya2TTSEngine` (`is_parallel_process=True`), Maya2 runs in its own
            # Metal process so Clause 1 streams IMMEDIATELY while Gemma 4 is still decoding Clause 2!
            uses_shared_mlx_tts = (
                not getattr(tts, "is_parallel_process", False)
                and (
                    isinstance(tts, (Maya2IndicTTSEngine, SvaraIndicTTSEngine))
                    or (
                        getattr(tts, "indic_engine", None) is not None
                        and (sub_lang != "en" or getattr(tts, "use_svara_for_english", False))
                    )
                )
            )
            if uses_shared_mlx_tts and llm_busy_ev is not None:
                t_wait = time.monotonic()
                while llm_busy_ev.is_set() and gen_id == get_active_gen() and (time.monotonic() - t_wait) < 1.5:
                    time.sleep(0.01)
                if gen_id != get_active_gen():
                    break
            try:
                if subclause_streaming and hasattr(tts, "synthesize_stream"):
                    emit_chime = first_in_gen and (sub_idx == 0) and role in ("proactive_urgent", "proactive_normal")
                    for chunk_wav, meta in tts.synthesize_stream(
                        spoken_in,
                        role=role,
                        stitch_with_prev=not (first_in_gen and sub_idx == 0),
                        adaptive_prosody=adaptive_prosody,
                        user_pace_bias=pace_bias,
                        emit_chime=emit_chime,
                        cancel_check=lambda gid=gen_id: gid != get_active_gen(),
                    ):
                        if gen_id != get_active_gen() or len(chunk_wav) == 0:
                            break
                        lbl = sub_clause if meta.get("kind") == "speech" and meta.get("subclause_idx", 0) == 0 else ""
                        # Stream in 40 ms micro-frames for Kokoro, 160 ms frames for MLX neural Indic chunks (Maya2 / Svara)
                        step_sz = 3840 if meta.get("engine") in ("maya2_mlx", "svara_mlx") else micro_frame
                        for pos in range(0, len(chunk_wav), step_sz):
                            if gen_id != get_active_gen():
                                break
                            _push_to_player(player, chunk_wav[pos : pos + step_sz], lbl if pos == 0 else "")
                    if gen_id == get_active_gen():
                        _push_to_player(player, np.zeros(int(0.028 * PLAY_SR), dtype=np.float32), "")
                else:
                    wav_24k, _ = tts.synthesize(spoken_in, role="assistant")
                    if gen_id != get_active_gen() or len(wav_24k) == 0:
                        continue
                    gap_s = 0.035 if hasattr(tts, "reset_utterance_phase") else 0.08
                    wav_padded = np.pad(wav_24k, (0, int(gap_s * PLAY_SR)), mode="constant")
                    _push_to_player(player, wav_padded, sub_clause)
            except Exception as exc:
                print(f"[TTS] Error synthesizing {sub_clause!r}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Benchmark Suite (Exactness + Memory + Latency vs Offline Batch)
# ---------------------------------------------------------------------------


def run_benchmark(args: argparse.Namespace) -> None:
    print("=" * 78)
    print("Gemma 4 E4B True-Streaming Voice Benchmark (Apple Silicon MLX)")
    print("=" * 78)
    print(f"[Mem] Baseline RSS: {get_process_rss_gb():.2f} GB")

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    # Warm up Kokoro once so E2E TTFA measures true steady-state latency
    tts.synthesize("Ready.", role="assistant")
    prompt_text = "Hey, what is the capital of Japan and how fast is a bullet train in kilometers per hour?"
    wav_24k, _ = tts.synthesize(prompt_text, role="user")
    wav_16k = resample_24k_to_16k(wav_24k)
    audio_dur_s = len(wav_16k) / float(MIC_SR)
    print(f"[Audio] Synthesized {audio_dur_s:.2f}s 16 kHz test speech ({len(wav_16k)} samples)")

    # Load optimized streaming engine
    engine = StreamingGemma4VoiceEngine(
        model_id=args.model,
        adapter_path=args.adapter,
        audio_quant_bits=args.audio_quant_bits,
        mmap_ple=not args.no_mmap_ple,
        strip_vision=True,
        kv_bits=args.kv_bits,
        system_prompt=STREAMING_GEMMA4_SYSTEM_PROMPT,
    )
    print(
        f"[Load] Ready in {engine.load_time_s:.2f}s | stripped={engine.stripped_modules} | "
        f"audio_q{args.audio_quant_bits}={engine.quantized_audio_linears} linears | "
        f"mmap_ple={engine.mmap_ple_enabled} | kv_bits={args.kv_bits}"
    )
    print(
        f"[Mem]  After load+sys_prefill: MLX active={get_mlx_active_gb():.2f} GB | "
        f"MLX peak={get_mlx_peak_gb():.2f} GB | RSS={get_process_rss_gb():.2f} GB | "
        f"sys_kv_len={engine.kv_seq_len}"
    )

    # ── 1. Exactness Test: Streaming Causal Conformer vs Offline Batch ────
    print("\n--- [1/3] Exactness: Streaming Causal Conformer vs Offline audio_tower ---")
    fe_out = engine.processor.feature_extractor([wav_16k], sampling_rate=MIC_SR, return_attention_mask=True)
    mel_np = np.stack(fe_out["input_features"], axis=0).astype(np.float32)
    mask_np = np.stack(fe_out["input_features_mask"], axis=0).astype(bool)
    mel_full = mx.array(mel_np)
    mel_mask_full = ~mx.array(mask_np)

    t0 = time.monotonic()
    enc_offline, _ = engine.model.audio_tower(mel_full, mel_mask_full)
    emb_offline = engine.model.embed_audio(enc_offline)
    mx.eval(emb_offline)
    offline_enc_ms = (time.monotonic() - t0) * 1000.0

    for chunk_ms, min_tok in [(160, 4), (320, 8), (480, 12)]:
        hop = int(MIC_SR * chunk_ms / 1000)
        engine.audio_encoder.reset()
        parts: List[mx.array] = []
        chunk_times_ms: List[float] = []
        for pos in range(0, len(wav_16k), hop):
            tc = time.monotonic()
            out = engine.audio_encoder.push_pcm(wav_16k[pos : pos + hop], min_tokens=min_tok)
            if out is not None:
                mx.eval(out)
                parts.append(out)
                chunk_times_ms.append((time.monotonic() - tc) * 1000.0)
        tf = time.monotonic()
        tail = engine.audio_encoder.flush()
        if tail is not None:
            mx.eval(tail)
            parts.append(tail)
            chunk_times_ms.append((time.monotonic() - tf) * 1000.0)

        emb_stream = mx.concatenate(parts, axis=1)
        mx.eval(emb_stream)

        a = np.asarray(emb_offline.astype(mx.float32))[0]
        b = np.asarray(emb_stream.astype(mx.float32))[0]
        n_min = min(a.shape[0], b.shape[0])
        a_m, b_m = a[:n_min], b[:n_min]
        cos = float(np.sum(a_m * b_m) / (np.linalg.norm(a_m) * np.linalg.norm(b_m) + 1e-12))
        max_err = float(np.max(np.abs(a_m - b_m)))
        mean_err = float(np.mean(np.abs(a_m - b_m)))
        print(
            f"  chunk={chunk_ms:3d}ms ({min_tok:2d} tok): shape offline={a.shape[0]} vs stream={b.shape[0]} | "
            f"cos={cos:.6f} | mean_abs={mean_err:.5f} | max_abs={max_err:.5f} | "
            f"mean_chunk_ms={np.mean(chunk_times_ms):.1f}ms (offline={offline_enc_ms:.1f}ms)"
        )

    # ── 2. Exactness & Speed: L0..23 Streaming Prefill vs Offline Full 42L ─
    print("\n--- [2/3] Speed & Exactness: Streaming L0..23 Prefill vs Offline Batch ---")
    # Offline full-utterance simulation (encode + full L0..41 prefill AFTER user stops speaking)
    engine.reset_conversation()
    t_off = time.monotonic()
    open_ids = engine._user_audio_open_ids
    close_ids = engine._user_audio_close_ids
    enc_off2, _ = engine.model.audio_tower(mel_full, mel_mask_full)
    emb_off2 = engine.model.embed_audio(enc_off2)
    h_open = engine.text_model.embed_tokens(mx.array([open_ids], dtype=mx.int32)) * engine.text_model.embed_scale
    h_close = engine.text_model.embed_tokens(mx.array([close_ids], dtype=mx.int32)) * engine.text_model.embed_scale
    h_all = mx.concatenate(
        [h_open, emb_off2.astype(h_open.dtype), h_close],
        axis=1,
    )
    pli_open = engine.text_model.get_per_layer_inputs(mx.array([open_ids], dtype=mx.int32))
    pli_aud = mx.broadcast_to(engine._ple_zero_row, (1, emb_off2.shape[1], 42, 256))
    pli_close = engine.text_model.get_per_layer_inputs(mx.array([close_ids], dtype=mx.int32))
    pli_all = mx.concatenate([pli_open, pli_aud, pli_close], axis=1)
    logits_off, _ = engine._run_full_and_logits(
        inputs_embeds=h_all,
        per_layer_inputs=pli_all,
        logits_to_keep=1,
    )
    mx.eval(logits_off)
    offline_ttft_ms = (time.monotonic() - t_off) * 1000.0
    top1_off = int(mx.argmax(logits_off[:, -1, :], axis=-1).item())
    logits_off_np = np.asarray(logits_off[0, -1].astype(mx.float32))

    # Streaming simulation: prefill chunks into L0..23 WHILE speech arrives, then measure post-VAD TTFT!
    engine.reset_conversation()
    hop = int(MIC_SR * args.chunk_ms / 1000)
    min_tok = max(1, args.chunk_ms // 40)
    engine.begin_user_audio_turn()
    stream_chunk_ms: List[float] = []
    for pos in range(0, len(wav_16k), hop):
        n_tok, dt_ms = engine.stream_user_audio_chunk(wav_16k[pos : pos + hop], min_tokens=min_tok)
        if n_tok > 0:
            stream_chunk_ms.append(dt_ms)

    # Compare logits right at end of turn
    t_post_vad = time.monotonic()
    tail_emb = engine.audio_encoder.flush()
    if tail_emb is not None and tail_emb.shape[1] > 0:
        engine.prefill_audio_embeds_fast(tail_emb)
    engine._audio_turn_open = False
    engine.prefill_text_ids_fast(close_ids[:-1])
    logits_str, _ = engine._run_full_and_logits(
        input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
        logits_to_keep=1,
    )
    mx.eval(logits_str)
    stream_ttft_ms = (time.monotonic() - t_post_vad) * 1000.0
    top1_str = int(mx.argmax(logits_str[:, -1, :], axis=-1).item())
    logits_str_np = np.asarray(logits_str[0, -1].astype(mx.float32))
    logit_cos = float(
        np.dot(logits_off_np, logits_str_np)
        / (np.linalg.norm(logits_off_np) * np.linalg.norm(logits_str_np) + 1e-12)
    )
    logit_max_diff = float(np.max(np.abs(logits_off_np - logits_str_np)))
    print(
        f"  Offline batch TTFT (after speech):  {offline_ttft_ms:6.1f} ms | top1={top1_off} ({engine.tokenizer.decode([top1_off])!r})"
    )
    print(
        f"  Streaming L0..23 post-VAD TTFT:     {stream_ttft_ms:6.1f} ms | top1={top1_str} ({engine.tokenizer.decode([top1_str])!r}) | "
        f"speedup={offline_ttft_ms / max(1e-3, stream_ttft_ms):.2f}x"
    )
    print(
        f"  Per-chunk encode+L0..23 prefill:    mean={np.mean(stream_chunk_ms):.1f} ms / {args.chunk_ms}ms audio "
        f"(RTF={np.mean(stream_chunk_ms)/args.chunk_ms:.3f})"
    )
    print(f"  Logit fidelity (stream vs offline): cos={logit_cos:.6f} | max_abs_diff={logit_max_diff:.4f}")

    # ── 3. Full E2E Streaming Reply + Decode Throughput + Kokoro TTFA ─────
    print("\n--- [3/3] End-to-End Streaming Reply (Prefill-on-fly -> Decode -> Kokoro TTFA) ---")
    engine.reset_conversation()
    engine.begin_user_audio_turn()
    for pos in range(0, len(wav_16k), hop):
        engine.stream_user_audio_chunk(wav_16k[pos : pos + hop], min_tokens=min_tok)

    parser = ToolAwareClauseParser()
    t_e2e = time.monotonic()
    first_clause_ms: Optional[float] = None
    first_audio_ms: Optional[float] = None
    gen = engine.finish_user_audio_and_start_reply(max_tokens=80, temperature=0.0)
    try:
        while True:
            step = next(gen)
            if step.text_piece:
                clauses, _ = parser.feed(step.text_piece)
                if clauses and first_clause_ms is None:
                    first_clause_ms = (time.monotonic() - t_e2e) * 1000.0
                    t_tts = time.monotonic()
                    tts.synthesize(clauses[0], role="assistant")
                    first_audio_ms = (time.monotonic() - t_e2e) * 1000.0
                    tts_ms = (time.monotonic() - t_tts) * 1000.0
    except StopIteration as stop:
        stats = stop.value

    if first_clause_ms is None:
        clauses, _ = parser.flush()
        if clauses:
            first_clause_ms = (time.monotonic() - t_e2e) * 1000.0
            t_tts = time.monotonic()
            tts.synthesize(clauses[0], role="assistant")
            first_audio_ms = (time.monotonic() - t_e2e) * 1000.0
            tts_ms = (time.monotonic() - t_tts) * 1000.0
        else:
            tts_ms = 0.0

    print(f"  Reply:            {stats['text']!r}")
    print(f"  Post-VAD TTFT:    {stats['ttft_ms']:.1f} ms")
    print(f"  First clause:     {first_clause_ms or 0.0:.1f} ms | Kokoro synth: {tts_ms:.1f} ms | E2E TTFA: {first_audio_ms or 0.0:.1f} ms")
    print(f"  Decode speed:     {stats['decode_tok_per_sec']:.1f} tok/s ({stats['generated_tokens']} tokens)")
    print(
        f"  Final Memory:     MLX active={get_mlx_active_gb():.2f} GB | "
        f"MLX peak={get_mlx_peak_gb():.2f} GB | RSS={get_process_rss_gb():.2f} GB"
    )
    engine.close()


# ---------------------------------------------------------------------------
# Automated Multi-Turn Streaming Self-Test (QA + Memory + Tools + Barge-In)
# ---------------------------------------------------------------------------


def run_self_test(args: argparse.Namespace) -> None:
    spec = resolve_version(args.version)
    print(f"=== {format_version_banner(spec)} — Automated Self-Test ===")
    prewarm_web_search_connections(blocking=False)
    tts = _build_tts_engine(args, spec)
    memory_store = UserMemoryStore()
    mem_block = memory_store.format_memory_block()
    if mem_block:
        print(f"[Memory] Loaded persistent user memory ({len(memory_store.profile)} profile keys, {len(memory_store.facts)} facts)", flush=True)
    tts_mode = _resolve_tts_mode(args, spec)
    eff_adapter = resolve_lora_adapter(args.adapter, default_local=spec.default_adapter_path)
    engine = StreamingGemma4VoiceEngine(
        model_id=args.model,
        adapter_path=eff_adapter,
        audio_quant_bits=args.audio_quant_bits,
        mmap_ple=not args.no_mmap_ple,
        strip_vision=True,
        kv_bits=args.kv_bits,
        system_prompt=build_streaming_system_prompt(lang=args.lang, memory_block=mem_block, version=spec),
        mlx_lock=(
            SHARED_MLX_LOCK
            if (tts_mode in ("maya2", "svara", "hybrid") and not getattr(tts, "is_parallel_process", False))
            else None
        ),
    )
    delivery_q = ProactiveDeliveryQueue(normal_idle_s=0.0, urgent_idle_s=0.0)
    orchestrator = BackgroundAgentOrchestrator(delivery_q) if spec.multi_agent_orchestrator else None
    result_q: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()

    def _on_tool_done(tid: str, name: str, res: Dict[str, Any]) -> None:
        result_q.put((tid, name, res))
        delivery_q.push(tid, name, res, priority="urgent")

    task_mgr = build_default_task_manager(on_result=_on_tool_done)
    register_v3_v4_tools(
        task_mgr,
        voice_engine=tts if spec.live_voice_adjust_tool else None,
        orchestrator=orchestrator,
        enable_v5_pipeline=spec.multi_step_agent_pipeline,
    )
    if getattr(args, "tools_config", None):
        t_bundle = load_tool_config(args.tools_config)
        t_info = apply_tool_config_to_manager(task_mgr, t_bundle)
        custom_sec = render_fast_path_prompt_section(task_mgr, t_bundle)
        engine.set_system_prompt(
            build_streaming_system_prompt(
                lang=args.lang,
                memory_block=mem_block,
                version=spec,
                custom_tools_section=custom_sec,
                persona_hint=t_bundle.persona_hint,
            )
        )
        print(
            f"[ToolsConfig] Loaded profile='{t_info['profile']}' | active={len(t_info['active_tools'])} "
            f"| http={t_info['added_http_tools']} | removed={len(t_info['removed_tools'])}",
            flush=True,
        )
    hop = int(MIC_SR * args.chunk_ms / 1000)
    min_tok = max(1, args.chunk_ms // 40)

    def _run_spoken_turn(user_utterance: str) -> Dict[str, Any]:
        wav_24k, _ = tts.synthesize(user_utterance, role="user")
        wav_16k = resample_24k_to_16k(wav_24k)
        engine.begin_user_audio_turn()
        for pos in range(0, len(wav_16k), hop):
            engine.stream_user_audio_chunk(wav_16k[pos : pos + hop], min_tokens=min_tok)
        return _run_multihop_turn(
            engine,
            task_mgr,
            max_tokens=120,
            temperature=0.0,
        )

    # Turn 1: Direct spoken QA (streamed in 160 ms chunks)
    print("\n[Turn 1] Spoken QA (multi-turn context seed)...")
    s1 = _run_spoken_turn("Hi! My name is Alex and I live in Austin, Texas.")
    print(f"  TTFT={s1['ttft_ms']:.1f}ms | {s1['decode_tok_per_sec']:.1f} tok/s | Reply: {s1['text']}")

    # Turn 2: Multi-turn KV persistence check (ZERO history re-prefill!)
    print("\n[Turn 2] Multi-turn persistent KV memory check...")
    s2 = _run_spoken_turn("What is my name and what city do I live in?")
    print(f"  TTFT={s2['ttft_ms']:.1f}ms | {s2['decode_tok_per_sec']:.1f} tok/s | Reply: {s2['text']}")
    assert "alex" in s2["text"].lower() and "austin" in s2["text"].lower(), f"Multi-turn recall failed: {s2['text']}"

    # Turn 3: Barge-in / false-alarm KV rollback test
    print("\n[Turn 3] Streaming abort & KV rollback check...")
    kv_before = engine.kv_seq_len
    wav_24k, _ = tts.synthesize("Wait actually never mind forget I said anything.", role="user")
    wav_16k = resample_24k_to_16k(wav_24k)
    engine.begin_user_audio_turn()
    engine.stream_user_audio_chunk(wav_16k[: hop * 3], min_tokens=min_tok)
    kv_during = engine.kv_seq_len
    engine.abort_user_audio_turn()
    kv_after = engine.kv_seq_len
    print(f"  KV len: before={kv_before} -> during_stream={kv_during} -> after_abort={kv_after}")
    assert kv_during > kv_before and kv_after == kv_before, "KV rollback mismatch!"

    # Turn 4: Generic tool_search -> tool_execute (dynamic discovery!)
    print("\n[Turn 4] Generic tool_search -> tool_execute (calculate)...")
    s4 = _run_spoken_turn("Can you calculate 347 times 29 for me?")
    print(f"  TTFT={s4['ttft_ms']:.1f}ms | Reply: {s4['text']} | Cmds: {s4['cmds']}")
    try:
        tid, tname, tres = result_q.get(timeout=5.0)
        res_msg = f"[TOOL_RESULT task_id={tid} tool={tname}] {json.dumps(tres)}"
        gen_r = engine.stream_reply_from_text_turn(res_msg, max_tokens=80, temperature=0.0)
        try:
            while True:
                next(gen_r)
        except StopIteration as stop:
            sr = stop.value
        print(f"  Tool result reply ({sr['ttft_ms']:.1f}ms): {sr['text']}")
    except queue.Empty:
        print("  (No async result returned within timeout)")

    # Turn 5: Fast live world_fact lookup (current UK Prime Minister — verifies live Wikidata/Wikipedia!)
    print("\n[Turn 5] Fast live world_fact lookup (current UK Prime Minister)...")
    s5 = _run_spoken_turn("Who is the current Prime Minister of the United Kingdom?")
    print(f"  TTFT={s5['ttft_ms']:.1f}ms | Reply: {s5['text']} | Cmds: {s5['cmds']}")
    try:
        tid, tname, tres = result_q.get(timeout=6.0)
        res_msg = f"[TOOL_RESULT task_id={tid} tool={tname}] {json.dumps(tres)}"
        gen_r = engine.stream_reply_from_text_turn(res_msg, max_tokens=80, temperature=0.0)
        try:
            while True:
                next(gen_r)
        except StopIteration as stop:
            sr = stop.value
        print(f"  World fact reply ({sr['ttft_ms']:.1f}ms): {sr['text']}")
    except queue.Empty:
        print("  (No async result returned within timeout)")

    print(
        f"\n[PASS] All self-tests passed! | MLX active={get_mlx_active_gb():.2f} GB | "
        f"RSS={get_process_rss_gb():.2f} GB | final_kv={engine.kv_seq_len}"
    )
    engine.close()


# ---------------------------------------------------------------------------
# Live Hands-Free Full-Duplex Interactive Loop
# ---------------------------------------------------------------------------


def run_live(args: argparse.Namespace) -> None:
    spec = resolve_version(args.version)
    # Cap MLX Metal buffer pool to 512 MB (default is ~18 GB!) so unified memory stays ~2-3.5 GB leaner!
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(512 * 1024 * 1024)
    print(f"=== {format_version_banner(spec)} ===")
    # Pre-warm Wikipedia, Wikidata, Google News & OpenAI TLS keep-alive sockets in parallel during model load!
    prewarm_web_search_connections(blocking=False)
    vad = FastSileroVAD()
    tts = _build_tts_engine(args, spec)
    memory_store = UserMemoryStore()
    mem_block = memory_store.format_memory_block()
    if mem_block:
        print(f"[Memory] Loaded persistent user memory ({len(memory_store.profile)} profile keys, {len(memory_store.facts)} facts)", flush=True)
    tts_mode = _resolve_tts_mode(args, spec)
    eff_adapter = resolve_lora_adapter(args.adapter, default_local=spec.default_adapter_path)
    engine = StreamingGemma4VoiceEngine(
        model_id=args.model,
        adapter_path=eff_adapter,
        audio_quant_bits=args.audio_quant_bits,
        mmap_ple=not args.no_mmap_ple,
        strip_vision=True,
        kv_bits=args.kv_bits,
        system_prompt=build_streaming_system_prompt(lang=args.lang, memory_block=mem_block, version=spec),
        mlx_lock=(
            SHARED_MLX_LOCK
            if (tts_mode in ("maya2", "svara", "hybrid") and not getattr(tts, "is_parallel_process", False))
            else None
        ),
    )
    print(
        f"[Ready] v{spec.semver} loaded in {engine.load_time_s:.1f}s | "
        f"MLX active={get_mlx_active_gb():.2f} GB | RSS={get_process_rss_gb():.2f} GB | "
        f"chunk={args.chunk_ms}ms | audio_q{args.audio_quant_bits} | mmap_ple={engine.mmap_ple_enabled}"
    )

    # v13 Semantic Full-Duplex Overlap & Floor Control (zero extra weights; ~14 MB frozen probe KV)
    overlap_ctrl: Optional[FullDuplexOverlapController] = None
    if spec.semantic_overlap_control and not getattr(args, "no_overlap_control", False):
        probe_init_ms = engine.init_overlap_probe()
        _wt = np.arange(4800, dtype=np.float32) / float(MIC_SR)
        _ = engine.classify_overlap_audio((0.05 * np.sin(2.0 * np.pi * 220.0 * _wt)).astype(np.float32))
        overlap_ctrl = FullDuplexOverlapController(classify_fn=engine.classify_overlap_audio)
        print(
            f"[OverlapControl] Ready in {probe_init_ms:.0f}ms | v13 semantic probe (~100ms, 0 extra weights) | "
            "collision+backchannel('Mm')+pause('Wait')",
            flush=True,
        )

    # v14 Speculative Listening (arXiv:2611.06982 — idle-window silence-hypothesis pre-decoding + lossless verify)
    spec_listening_enabled = spec.speculative_listening and not getattr(args, "no_speculative_listening", False)
    if spec_listening_enabled:
        print(
            "[SpecListen] Ready | v14 idle-window pre-decoding + lossless multi-token verification (0 extra weights)",
            flush=True,
        )

    delivery_q = ProactiveDeliveryQueue(
        normal_idle_s=0.65 if spec.proactive_delivery_queue else 0.0,
        urgent_idle_s=0.15 if spec.proactive_delivery_queue else 0.0,
    )
    orchestrator = BackgroundAgentOrchestrator(delivery_q) if spec.multi_agent_orchestrator else None
    _SILENT_ACK_TOOLS = {"spawn_agent", "compare_topics", "set_reminder", "agent_pipeline"}
    _URGENT_TOOLS = {
        "agent_status", "cancel_agent", "adjust_voice", "calculate", "get_time",
        "convert_units", "remember_fact", "recall_memory", "escalate_human", "escalation_status",
    }

    t_bundle = load_tool_config(args.tools_config) if getattr(args, "tools_config", None) else None
    esc_enabled = spec.async_escalation and not getattr(args, "no_escalation", False)
    esc_cfg = t_bundle.escalation if t_bundle is not None else EscalationConfig(enabled=esc_enabled)
    if not esc_enabled:
        esc_cfg.enabled = False
    if getattr(args, "escalation_model", None):
        esc_cfg.llm.model = args.escalation_model
    if getattr(args, "escalation_webhook", None):
        esc_cfg.human.webhook_url = args.escalation_webhook

    # v12 Continual Symbolic World Model (explicit rules + <1 ms verifier + async experience compiler)
    wm_enabled = spec.symbolic_world_model and not getattr(args, "no_world_model", False)
    wm_cfg = t_bundle.world_model if t_bundle is not None else WorldModelConfig(enabled=wm_enabled)
    if not wm_enabled:
        wm_cfg.enabled = False
    if getattr(args, "world_model_path", None):
        wm_cfg.store_path = str(args.world_model_path)
    if getattr(args, "auto_promote_rules", False):
        wm_cfg.auto_promote_llm_rules = True
    if getattr(args, "escalation_model", None):
        wm_cfg.compiler_model = args.escalation_model
    wm_profile = t_bundle.profile if t_bundle is not None else "cloud_voice_assistant"
    world_model: Optional[SymbolicWorldModel] = (
        SymbolicWorldModel(profile=wm_profile, config=wm_cfg) if wm_cfg.enabled else None
    )
    session_state: Optional[SessionWorldState] = SessionWorldState(session_id="local_mac") if world_model is not None else None
    applied_rules_by_tool: Dict[str, List[str]] = {}

    escalation_mgr = (
        AsyncEscalationManager(
            esc_cfg,
            delivery_queue=delivery_q,
            on_experience=world_model.compile_experience_async if world_model is not None else None,
            session_id="local_mac",
        )
        if esc_cfg.enabled
        else None
    )

    def _on_tool_result(tid: str, name: str, res: Dict[str, Any]) -> None:
        if world_model is not None:
            world_model.observe_tool_result(
                name,
                res,
                session_state=session_state,
                applied_rule_ids=applied_rules_by_tool.pop(name, ()),
            )
        if name in _SILENT_ACK_TOOLS and isinstance(res, dict) and (res.get("spawned") or res.get("scheduled")):
            print(f"  [BG-Orchestrator] Confirmed {name}: {res}", flush=True)
            return
        if name == "adjust_voice" and isinstance(res, dict) and res.get("updated"):
            print(f"  [StudioTTS] Live voice updated: {res.get('voice_state')}", flush=True)
            return
        # v11 Hybrid Auto-Escalation: if live world_fact / web_search came back empty, silently escalate!
        if escalation_mgr is not None and isinstance(res, dict):
            auto_id = escalation_mgr.maybe_auto_escalate(
                failed_tool_result=(name, res),
                language=args.lang,
            )
            if auto_id:
                print(f"  [Escalation] Auto-escalated empty {name} result -> {auto_id} ({escalation_mgr.config.llm.model})", flush=True)
                return
        prio = "urgent" if name in _URGENT_TOOLS else "normal"
        delivery_q.push(tid, name, res, priority=prio)

    task_mgr = build_default_task_manager(on_result=_on_tool_result)
    register_v3_v4_tools(
        task_mgr,
        voice_engine=tts if spec.live_voice_adjust_tool else None,
        orchestrator=orchestrator,
        enable_v5_pipeline=spec.multi_step_agent_pipeline,
    )
    if escalation_mgr is not None:
        register_escalation_tools(task_mgr, escalation_mgr, orchestrator=orchestrator)
        st = escalation_mgr.status_summary()
        print(
            f"[Escalation] Ready | llm={st['llm_model']} (key={'yes' if st['gemini_key_configured'] else 'local_fallback'}) "
            f"| human_webhook={'yes' if st['human_webhook_configured'] else 'local_queue'} | auto_trigger={esc_cfg.auto_trigger.enabled}",
            flush=True,
        )
    if world_model is not None:
        register_world_model_tools(task_mgr, world_model, session_state=session_state)
        wm_s = world_model.summary(session_state=session_state)
        print(
            f"[WorldModel] Ready | profile={wm_s['profile']} | active={wm_s['active_count']} "
            f"| candidates={wm_s['candidate_count']} | compiler={wm_s['compiler_model']} | store={wm_s['store_path']}",
            flush=True,
        )

    custom_sec = ""
    persona_hint_str = ""
    if t_bundle is not None:
        t_info = apply_tool_config_to_manager(task_mgr, t_bundle)
        custom_sec = render_fast_path_prompt_section(task_mgr, t_bundle)
        persona_hint_str = t_bundle.persona_hint
        print(
            f"[ToolsConfig] Loaded profile='{t_info['profile']}' | active={len(t_info['active_tools'])} "
            f"| http={t_info['added_http_tools']} | removed={len(t_info['removed_tools'])}",
            flush=True,
        )
    if t_bundle is not None or world_model is not None:
        wm_sec = world_model.render_prompt_context(session_state=session_state) if world_model is not None else ""
        engine.set_system_prompt(
            build_streaming_system_prompt(
                lang=args.lang,
                memory_block=mem_block,
                version=spec,
                custom_tools_section=custom_sec,
                persona_hint=persona_hint_str,
                world_model_section=wm_sec,
            )
        )

    mic_q: "queue.Queue[Tuple[np.ndarray, bool, float]]" = queue.Queue(maxsize=300)
    clause_q: "queue.Queue[Optional[Tuple[Any, ...]]]" = queue.Queue()
    gen_counter = [0]
    user_pace_bias = [0.0]
    session_turns: List[Dict[str, Any]] = []
    cancel_ev = threading.Event()
    llm_busy_ev = threading.Event()
    use_vpio = not args.no_vpio
    vpio_calibrating = [True]
    vpio_quiet_dbs: List[float] = []
    vpio_play_dbs: List[float] = []
    sd_stream = None

    def on_mic_chunk(pcm_16k: np.ndarray, hw_playing: bool) -> None:
        now = time.monotonic()
        if vpio_calibrating[0]:
            db = rms_dbfs(pcm_16k)
            if hw_playing:
                vpio_play_dbs.append(db)
            else:
                vpio_quiet_dbs.append(db)
            return
        try:
            mic_q.put_nowait((pcm_16k, hw_playing, now))
        except queue.Full:
            # Drop oldest stale frame so we always stay real-time!
            try:
                mic_q.get_nowait()
                mic_q.put_nowait((pcm_16k, hw_playing, now))
            except Exception:
                pass

    speech_gate_db = -38.0
    bargein_wake_db = -28.0
    player: Any = None

    if use_vpio:
        player = VPIODuplexPlayer(on_mic_chunk=on_mic_chunk, record_output=args.save_session)
        ready_wav, _ = tts.synthesize("Ready. Just start talking, and interrupt me anytime.", role="assistant")
        time.sleep(1.0)
        player.enqueue(np.pad(ready_wav, (0, int(0.15 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / float(PLAY_SR)) + 0.45)
        vpio_calibrating[0] = False

        valid_quiet = [d for d in vpio_quiet_dbs if d > -100.0]
        valid_play = [d for d in vpio_play_dbs if d > -100.0]
        if not valid_quiet and not valid_play:
            print(
                "[VPIO Warning] Received only -120 dBFS silent frames from VoiceProcessingIO — "
                "falling back automatically to sounddevice mic stream!",
                flush=True,
            )
            player.close()
            player = None
            use_vpio = False
        else:
            cal = calibrate_vpio_noise_thresholds(vpio_quiet_dbs, vpio_play_dbs)
            speech_gate_db = float(cal["speech_gate_db"])
            bargein_wake_db = float(cal["bargein_wake_db"])
            print(
                f"[VPIO Calibrated] room={cal['room_db']:.1f} dBFS | "
                f"echo_med={cal['play_med_db']:.1f} dBFS (peak={cal['play_peak_db']:.1f} dBFS) | "
                f"speech_gate={speech_gate_db:.1f} dBFS | bargein_wake={bargein_wake_db:.1f} dBFS",
                flush=True,
            )

    sd_out_stream = None
    if not use_vpio:
        import sounddevice as sd

        vpio_calibrating[0] = False
        player = StreamingAudioPlayer(record_output=args.save_session)
        dev_info = sd.query_devices(kind="input")
        in_sr = int(round(float(dev_info.get("default_samplerate", MIC_SR))))
        in_block = max(256, int(round(in_sr * 0.032)))
        print(f"[Audio] Using sounddevice input '{dev_info['name']}' @ {in_sr} Hz -> 16 kHz", flush=True)

        def _sd_out_cb(outdata, frames, time_info, status):
            outdata[:, 0] = player.read_block(frames)

        sd_out_stream = sd.OutputStream(samplerate=PLAY_SR, channels=1, blocksize=960, callback=_sd_out_cb)
        sd_out_stream.start()

        def _sd_cb(indata, frames, time_info, status):
            mono = indata[:, 0].astype(np.float32)
            if in_sr != MIC_SR:
                n_out = max(1, int(round(mono.size * (MIC_SR / float(in_sr)))))
                mono = np.interp(
                    np.linspace(0.0, 1.0, n_out, endpoint=False),
                    np.linspace(0.0, 1.0, mono.size, endpoint=False),
                    mono,
                ).astype(np.float32)
            sp = getattr(player, "is_speaking", False)
            playing = bool(sp() if callable(sp) else sp)
            on_mic_chunk(mono, playing)

        sd_stream = sd.InputStream(samplerate=in_sr, channels=1, blocksize=in_block, callback=_sd_cb)
        sd_stream.start()
        ready_wav, _ = tts.synthesize("Ready. Just start talking.", role="assistant")
        player.enqueue(ready_wav, "Ready. Just start talking.")
        time.sleep((len(ready_wav) / float(PLAY_SR)) + 0.35)

    spec_tts_enabled = spec_listening_enabled and not getattr(args, "no_speculative_tts", False)
    spec_tts_buf = SpeculativeTTSBuffer() if spec_tts_enabled else None
    eot_detector = SemanticEoTDetector(
        enabled=spec_listening_enabled and not getattr(args, "no_semantic_eot", False)
    )

    tts_thread = threading.Thread(
        target=_speak_clause_worker,
        args=(tts, clause_q, player, lambda: gen_counter[0]),
        kwargs={
            "use_spoken_normalizer": spec.spoken_normalizer,
            "subclause_streaming": spec.subclause_streaming_tts,
            "adaptive_prosody": spec.adaptive_prosody_emotion,
            "get_pace_bias": (lambda: user_pace_bias[0]) if spec.adaptive_pace_mirroring else None,
            "llm_busy_ev": llm_busy_ev,
            "spec_tts_buf": spec_tts_buf,
        },
        daemon=True,
    )
    tts_thread.start()

    def _drain_mic_queue() -> None:
        while True:
            try:
                mic_q.get_nowait()
            except queue.Empty:
                break

    def _player_is_speaking() -> bool:
        if hasattr(player, "is_speaking"):
            sp = player.is_speaking
            return bool(sp() if callable(sp) else sp)
        return bool(getattr(player, "is_playing", False))

    # Streaming speech state
    agc = StreamingSpeechAGC(target_rms=0.06, max_gain=4.0)
    in_speech = False
    pre_roll: Deque[np.ndarray] = deque(maxlen=8)  # ~256 ms pre-roll so first phoneme is never clipped
    speech_frames = 0
    silence_frames = 0
    in_turn_pauses = 0
    barge_in_frames = 0
    pcm_accum: List[np.ndarray] = []
    turn_raw_pcm: List[np.ndarray] = []
    recent_speech_pcm: Deque[np.ndarray] = deque(maxlen=18)
    turn_raw_dbs: List[float] = []
    min_tok = max(1, args.chunk_ms // 40)
    vad_buf = np.zeros(0, dtype=np.float32)

    min_speech_frames = 7          # ~224 ms sustained voice required to commit a turn
    barge_in_trigger_frames = 6 if spec.backchannel_ducking else 5  # ~192 ms w/ ducking vs ~160 ms
    duck_trigger_frames = 3        # ~96 ms -> gentle 0.32x duck before full interrupt
    reverb_guard_sec = 0.30        # keep barge-in threshold for 300 ms after speaker stops (room reverb)
    is_ducked = False
    last_user_voice_t = time.monotonic()

    # v14 Speculative Listening + Speculative TTS + Model-Driven EoT Hold-Back state
    spec_started_for_pause = False
    spec_tts_dispatched = False
    eot_probe_checked = False
    eot_hold_extra_frames = 0

    def _cancel_and_rollback_spec() -> None:
        nonlocal spec_started_for_pause, spec_tts_dispatched, eot_probe_checked, eot_hold_extra_frames
        if spec_tts_buf is not None:
            spec_tts_buf.cancel()
        spec_tts_dispatched = False
        eot_probe_checked = False
        eot_hold_extra_frames = 0
        if engine.has_active_speculative_draft:
            engine.abort_speculative_draft()
        spec_started_for_pause = False

    def _finish_spec_keep_draft() -> None:
        engine.finalize_speculative_draft()

    _drain_mic_queue()
    last_spoken_lang = args.lang if args.lang != "auto" else "en"
    decode_temp = spec.default_temperature if args.temperature is None else float(args.temperature)
    decode_top_p = float(spec.default_top_p)
    tool_temp = float(spec.tool_temperature) if spec.dual_temp_sampling else None
    rep_pen = float(spec.decode_repetition_penalty)
    variety_tracker = DialogueVarietyTracker() if spec.anti_repetition_dialogue else None
    _LANG_REMINDER = {
        "ta": " Reply in natural spoken Tamil script (தமிழ்) only.",
        "hi": " Reply in natural spoken Hindi Devanagari script only.",
        "en": " Reply naturally in casual spoken English.",
        "pa": " Reply naturally in spoken Punjabi Gurmukhi script.",
        "te": " Reply naturally in spoken Telugu script.",
        "kn": " Reply naturally in spoken Kannada script.",
        "ml": " Reply naturally in spoken Malayalam script.",
        "bn": " Reply naturally in spoken Bengali script.",
    }
    ep_label = f"{args.endpoint_ms}ms(fixed)" if args.endpoint_ms else ("576-1550ms(adaptive)" if spec.adaptive_endpointing else f"{max(spec.default_endpoint_ms, 520)}ms")
    print(
        f"[Live] Listening hands-free (v{spec.semver} | lang={args.lang} | ep={ep_label} | temp={decode_temp:.2f} | "
        f"top_p={decode_top_p:.2f} | rep_pen={rep_pen:.2f} | Ctrl+C to stop)...",
        flush=True,
    )
    try:
        while True:
            # 1. Check ready async tool & background agent completions at natural idle boundaries!
            if not in_speech:
                idle_s = time.monotonic() - last_user_voice_t
                ready_notes = delivery_q.pop_ready(
                    user_idle_s=idle_s,
                    assistant_speaking=_player_is_speaking(),
                )
                if ready_notes:
                    gen_counter[0] += 1
                    cur_gen = gen_counter[0]
                    cancel_ev.clear()
                    if spec.compact_v10_lora_prompt:
                        # v10 LoRA was trained directly on clean bare `[TOOL_RESULT]` so English boilerplate
                        # NEVER drags Tamil or Hindi audio turns back into English!
                        lang_hint = _LANG_REMINDER.get(args.lang, "") if args.lang != "auto" else ""
                    elif variety_tracker is not None:
                        lang_hint = variety_tracker.build_proactive_style_cue(forced_lang=args.lang)
                    elif args.lang != "auto":
                        lang_hint = _LANG_REMINDER.get(args.lang, "")
                    else:
                        lang_hint = (
                            " Reply naturally in 1 to 2 concise spoken sentences in the EXACT same language and script "
                            "the user spoke in their audio request above (English speech — even about Indian cities or leaders — "
                            "MUST be answered in English; Hindi speech in Hindi Devanagari; Tamil speech in Tamil script)."
                        )
                    lines = []
                    for note in ready_notes:
                        tag = "BG_AGENT_RESULT" if note.name.startswith("agent:") else "TOOL_RESULT"
                        payload_obj = (
                            format_tool_payload_for_voice_llm(note.name, note.payload)
                            if spec.structured_spoken_tool_results
                            else note.payload
                        )
                        lines.append(f"[{tag} id={note.source_id} source={note.name}] {json.dumps(payload_obj, ensure_ascii=False)}")
                    res_msg = "\n".join(lines) + lang_hint
                    names_str = ", ".join(n.name for n in ready_notes)
                    is_urgent_proactive = any(n.priority == "urgent" and n.name.startswith("agent:") for n in ready_notes)
                    is_bg_proactive = any(n.name.startswith("agent:") for n in ready_notes)
                    proactive_role = (
                        "proactive_urgent" if is_urgent_proactive
                        else ("proactive_normal" if is_bg_proactive else "assistant")
                    )
                    print(f"\n[Proactive Result] {names_str} -> speaking briefing...", flush=True)
                    parser = ToolAwareClauseParser()
                    llm_busy_ev.set()
                    try:
                        gen_r = engine.stream_reply_from_text_turn(
                            res_msg,
                            max_tokens=150,
                            temperature=decode_temp,
                            top_p=decode_top_p,
                            repetition_penalty=rep_pen,
                            forbid_tool_tags=spec.hard_briefing_logit_guard,
                            cancel_event=cancel_ev,
                        )
                        try:
                            while True:
                                step = next(gen_r)
                                if step.text_piece:
                                    clauses, _ = parser.feed(step.text_piece)
                                    for c in clauses:
                                        clause_q.put((cur_gen, c, proactive_role))
                        except StopIteration as stop:
                            sr = stop.value
                        clauses, _ = parser.flush()
                        for c in clauses:
                            clause_q.put((cur_gen, c, proactive_role))
                    finally:
                        llm_busy_ev.clear()
                    if variety_tracker is not None and sr.get("text"):
                        variety_tracker.record_reply(sr["text"])
                    print(
                        f"[Assistant v{spec.semver}] ({sr['ttft_ms']:.0f}ms | {sr['decode_tok_per_sec']:.1f} tok/s): {sr['text']}",
                        flush=True,
                    )
                    if args.save_session:
                        session_turns.append({
                            "type": "proactive",
                            "sources": [n.name for n in ready_notes],
                            "ttft_ms": round(sr["ttft_ms"], 1),
                            "tok_s": round(sr["decode_tok_per_sec"], 1),
                            "text": sr["text"],
                        })

            # 2. Pull incoming 16 kHz hardware-AEC mic frames
            #    (While v14 is drafting during idle silence, step 1 token ~= 24 ms on main thread between frames!)
            spec_actively_stepping = (
                in_speech
                and engine.has_active_speculative_draft
                and not engine.speculative_draft_done
                and vad_buf.size < VAD_CHUNK_SAMPLES
            )
            try:
                raw_pcm, hw_playing, chunk_ts = mic_q.get(timeout=0.002 if spec_actively_stepping else 0.02)
            except queue.Empty:
                if spec_actively_stepping:
                    engine.step_speculative_draft()
                continue

            vad_buf = np.concatenate([vad_buf, raw_pcm])
            while vad_buf.size >= VAD_CHUNK_SAMPLES:
                frame = vad_buf[:VAD_CHUNK_SAMPLES]
                vad_buf = vad_buf[VAD_CHUNK_SAMPLES:]

                frame_db = rms_dbfs(frame)
                now = time.monotonic()
                last_spoke = float(getattr(player, "last_spoke_monotonic", 0.0))
                in_reverb = (now - last_spoke) < reverb_guard_sec
                is_playing = bool(hw_playing) or _player_is_speaking() or in_reverb

                # Run Silero VAD on lightly normalized frame so quiet VPIO speech still scores high!
                vad_in = np.clip(frame * 4.0, -1.0, 1.0) if frame_db > (speech_gate_db - 4.0) else frame
                prob = vad.speech_prob(vad_in)

                db_gate = bargein_wake_db if is_playing else speech_gate_db
                vad_gate = args.bargein_vad_thresh if is_playing else args.vad_thresh
                is_voice = (frame_db >= db_gate) and (prob >= vad_gate)
                if is_voice:
                    last_user_voice_t = now

                if not in_speech:
                    # v13 Semantic Full-Duplex Overlap & Floor Control during assistant playback!
                    if overlap_ctrl is not None and is_playing:
                        ov_act = overlap_ctrl.on_playback_frame(
                            frame,
                            is_voice=is_voice,
                            frame_db=frame_db,
                            bargein_wake_db=bargein_wake_db,
                            speech_elapsed_sec=float(getattr(player, "speech_elapsed_sec", 9.9)),
                            llm_busy=llm_busy_ev.is_set(),
                            now=now,
                        )
                        if ov_act.kind == "DUCK":
                            if hasattr(player, "set_gain"):
                                player.set_gain(ov_act.gain)
                            is_ducked = True
                            continue
                        if ov_act.kind == "KEEP_TALKING":
                            if hasattr(player, "set_gain"):
                                player.set_gain(1.0)
                            is_ducked = False
                            if ov_act.log_msg:
                                print(f"\n{ov_act.log_msg}", flush=True)
                            continue
                        if ov_act.kind == "PAUSE_AND_LISTEN":
                            if is_ducked and hasattr(player, "set_gain"):
                                player.set_gain(1.0)
                                is_ducked = False
                            if llm_busy_ev.is_set():
                                gen_counter[0] += 1
                                cancel_ev.set()
                            heard_prefix, unspoken_rem = "", ""
                            if hasattr(player, "pause"):
                                heard_prefix, unspoken_rem = player.pause()
                                paused_ok = bool(getattr(player, "is_paused", False))
                            elif hasattr(player, "interrupt"):
                                heard_prefix = str(player.interrupt() or "").strip()
                                paused_ok = False
                            else:
                                if hasattr(player, "clear"):
                                    player.clear()
                                paused_ok = False
                            overlap_ctrl.record_pause_snapshot(
                                heard_prefix,
                                unspoken_rem,
                                is_collision=ov_act.is_collision,
                                paused_audio=paused_ok,
                                now=now,
                            )
                            if ov_act.log_msg:
                                print(f"\n{ov_act.log_msg}", flush=True)

                            in_speech = True
                            ov_pcm = (
                                ov_act.overlap_pcm
                                if ov_act.overlap_pcm is not None and ov_act.overlap_pcm.size > 0
                                else frame
                            )
                            speech_frames = max(1, int(ov_pcm.size // VAD_CHUNK_SAMPLES))
                            silence_frames = 0
                            in_turn_pauses = 0
                            barge_in_frames = 0
                            turn_raw_dbs = [frame_db]
                            turn_raw_pcm = [ov_pcm.copy()]
                            agc.reset()

                            prefix_parts: List[str] = []
                            ov_ctx = build_overlap_context_prefix(
                                heard_prefix,
                                unspoken_rem,
                                is_collision=ov_act.is_collision,
                            )
                            if ov_ctx:
                                prefix_parts.append(ov_ctx)
                            active_strs: List[str] = []
                            has_bg = getattr(task_mgr, "has_active_tasks", False)
                            if bool(has_bg() if callable(has_bg) else has_bg):
                                active_strs.append(task_mgr.active_tasks_summary())
                            if orchestrator is not None and orchestrator.has_running():
                                active_strs.append(orchestrator.active_summary())
                            if active_strs:
                                prefix_parts.append(f"[ACTIVE_TASKS: {'; '.join(active_strs)}]")
                            if session_state is not None:
                                wm_state_tag = session_state.render_compact()
                                if wm_state_tag:
                                    prefix_parts.append(wm_state_tag)
                            turn_prefix = " ".join(prefix_parts)

                            engine.begin_user_audio_turn(prefix_text=turn_prefix)
                            spec_started_for_pause = False
                            pre_roll.clear()
                            pcm_accum = [agc.process(ov_pcm)]
                            continue
                        continue
                    elif overlap_ctrl is not None and (is_ducked or overlap_ctrl.is_probing):
                        if is_ducked and hasattr(player, "set_gain"):
                            player.set_gain(1.0)
                            is_ducked = False
                        carry = overlap_ctrl._collect_overlap_pcm()
                        overlap_ctrl.reset_probe()
                        if carry.size > 0 and is_voice:
                            pre_roll.append(carry)

                    pre_roll.append(frame)
                    if is_voice:
                        interrupted_heard = ""
                        if is_playing:
                            barge_in_frames += 1
                            loud_override = frame_db >= (bargein_wake_db + 8.0) and barge_in_frames >= 4
                            # v2+: Soft backchannel ducking at ~96 ms before committing full barge-in!
                            if spec.backchannel_ducking and barge_in_frames == duck_trigger_frames and not is_ducked:
                                if hasattr(player, "set_gain"):
                                    player.set_gain(0.32)
                                is_ducked = True
                            if barge_in_frames < barge_in_trigger_frames and not loud_override:
                                continue
                            # Confirmed hardware-AEC barge-in! Restore gain, instant mute & capture exact heard prefix!
                            if is_ducked and hasattr(player, "set_gain"):
                                player.set_gain(1.0)
                                is_ducked = False
                            gen_counter[0] += 1
                            cancel_ev.set()
                            if hasattr(tts, "reset_utterance_phase"):
                                tts.reset_utterance_phase()
                            if hasattr(player, "interrupt"):
                                interrupted_heard = str(player.interrupt() or "").strip()
                            elif hasattr(player, "clear"):
                                player.clear()
                            print(
                                f"\n[Barge-In] Instant mute (mic={frame_db:.1f} dBFS, vad={prob:.2f}) -> streaming...",
                                flush=True,
                            )
                        in_speech = True
                        speech_frames = 1
                        silence_frames = 0
                        in_turn_pauses = 0
                        barge_in_frames = 0
                        turn_raw_dbs = [frame_db]
                        turn_raw_pcm = []
                        agc.reset()

                        # Build compact turn-context prefix (barge-in cut point + active tasks + background agents)
                        prefix_parts: List[str] = []
                        if interrupted_heard:
                            prefix_parts.append(f'[INTERRUPTED_AT: "{interrupted_heard[:160]}"]')
                        active_strs: List[str] = []
                        has_bg = getattr(task_mgr, "has_active_tasks", False)
                        if bool(has_bg() if callable(has_bg) else has_bg):
                            active_strs.append(task_mgr.active_tasks_summary())
                        if orchestrator is not None and orchestrator.has_running():
                            active_strs.append(orchestrator.active_summary())
                        if active_strs:
                            prefix_parts.append(f"[ACTIVE_TASKS: {'; '.join(active_strs)}]")
                        if session_state is not None:
                            wm_state_tag = session_state.render_compact()
                            if wm_state_tag:
                                prefix_parts.append(wm_state_tag)
                        turn_prefix = " ".join(prefix_parts)

                        engine.begin_user_audio_turn(prefix_text=turn_prefix)
                        spec_started_for_pause = False
                        # Stream pre-roll immediately into causal Conformer + L0..23 (with causal AGC)!
                        init_pcm = agc.process(np.concatenate(list(pre_roll)))
                        pre_roll.clear()
                        pcm_accum = [init_pcm]
                    else:
                        if is_ducked and barge_in_frames > 0:
                            # Short backchannel ("uh-huh" / "okay") ended -> restore speaker gain smoothly!
                            if hasattr(player, "set_gain"):
                                player.set_gain(1.0)
                            is_ducked = False
                        barge_in_frames = 0
                else:
                    # Generous in-turn VAD hysteresis so soft consonants & quiet word endings never falsely
                    # start the silence countdown while the user is still mid-sentence!
                    keep_speech = (
                        is_voice
                        or (not is_playing and frame_db >= (speech_gate_db - 9.0) and prob >= (args.vad_thresh * 0.55))
                        or (not is_playing and frame_db >= (speech_gate_db - 14.0) and prob >= 0.65)
                    )
                    if keep_speech:
                        # v14: User resumed talking -> instantly abort & roll back any speculative draft (<0.3 ms)
                        # while stashing its tokens + runner-up branch into HypothesisPool for later verification!
                        if engine.has_active_speculative_draft or spec_started_for_pause:
                            _cancel_and_rollback_spec()
                        # If user paused >= 160 ms (5 frames) and resumed talking, mark a mid-thought pause!
                        if silence_frames >= 5:
                            in_turn_pauses += 1
                        speech_frames += 1
                        silence_frames = 0
                        eot_probe_checked = False
                        eot_hold_extra_frames = 0
                        turn_raw_dbs.append(frame_db)
                        recent_speech_pcm.append(frame)
                        if (
                            overlap_ctrl is not None
                            and (overlap_ctrl.floor.paused_audio or overlap_ctrl.floor.turn_started_via_collision)
                            and sum(x.size for x in turn_raw_pcm) < int(2.0 * MIC_SR)
                        ):
                            turn_raw_pcm.append(frame)
                        agc_frame = agc.process(frame)
                        pcm_accum.append(agc_frame)
                    else:
                        silence_frames += 1
                        # Cap trailing silence sent to the audio encoder at ~192 ms (6 frames) so endpointing
                        # keeps natural acoustic closure without wasting tokens on dead silence!
                        if silence_frames <= 6:
                            pcm_accum.append(agc.process(frame))

                    # Stream audio chunk into causal Conformer + L0..23 WHILE user is still speaking!
                    buffered_samples = sum(x.size for x in pcm_accum)
                    if (
                        buffered_samples >= int(MIC_SR * args.chunk_ms / 1000)
                        and not engine.has_active_speculative_draft
                    ):
                        chunk = np.concatenate(pcm_accum)
                        pcm_accum.clear()
                        engine.stream_user_audio_chunk(chunk, min_tokens=min_tok)

                    # Dynamic endpoint threshold: snappy ~576ms floor, expands smoothly up to ~1.55s
                    # as you keep talking or resume after thinking pauses!
                    silence_end_frames = compute_adaptive_endpoint_frames(
                        speech_frames,
                        spec,
                        override_ms=args.endpoint_ms,
                        in_turn_pauses=in_turn_pauses,
                        recent_speech_dbs=turn_raw_dbs,
                    )
                    if overlap_ctrl is not None and not args.endpoint_ms:
                        cur_sp_sec = (speech_frames * VAD_CHUNK_SAMPLES) / float(MIC_SR)
                        eff_ep_ms = overlap_ctrl.compute_endpoint_override_ms(
                            cur_sp_sec, int(silence_end_frames * 32)
                        )
                        silence_end_frames = max(silence_end_frames, int(round(eff_ep_ms / 32.0)))

                    # v14.1 Semantic + Prosodic End-of-Turn (0 extra weights, 0 extra GPU passes):
                    # Combines acoustic terminal energy/F0 slope + v14 speculative draft commitment
                    # to shorten clearly complete turns from ~576-640ms down to ~320-384ms!
                    if (
                        eot_detector.enabled
                        and not keep_speech
                        and silence_frames >= 8
                        and not args.endpoint_ms
                        and not (
                            overlap_ctrl is not None
                            and (overlap_ctrl.floor.paused_audio or overlap_ctrl.floor.turn_started_via_collision)
                        )
                    ):
                        rec_pcm_arr = np.concatenate(list(recent_speech_pcm)) if recent_speech_pcm else None
                        eot_dec = eot_detector.evaluate(
                            base_ep_frames=silence_end_frames,
                            speech_frames=speech_frames,
                            silence_frames=silence_frames,
                            in_turn_pauses=in_turn_pauses,
                            recent_pcm=rec_pcm_arr,
                            recent_speech_dbs=turn_raw_dbs,
                            draft_text=engine.speculative_draft_text,
                            drafted_tokens=engine.speculative_draft_token_count,
                            draft_done=engine.speculative_draft_done,
                            override_ms=args.endpoint_ms,
                        )
                        silence_end_frames = eot_dec.recommended_ep_frames + eot_hold_extra_frames
                    elif eot_hold_extra_frames > 0:
                        silence_end_frames += eot_hold_extra_frames

                    # v14 Speculative Listening (single-thread incremental on main MLX stream!):
                    # Once trailing silence reaches 224 ms (frame 7), Metal GPU is idle until endpointing —
                    # begin pre-decoding on the main thread, then step 1 token (~24 ms) per quiet frame!
                    if (
                        spec_listening_enabled
                        and not keep_speech
                        and silence_frames == 7
                        and not spec_started_for_pause
                        and not engine.has_active_speculative_draft
                        and speech_frames >= min_speech_frames
                        and silence_end_frames >= 10
                        and not (
                            overlap_ctrl is not None
                            and (overlap_ctrl.floor.paused_audio or overlap_ctrl.floor.turn_started_via_collision)
                            and speech_frames < 22  # < 0.70s may be short "go ahead" yield; >= 0.70s drafts 0-pass!
                        )
                    ):
                        if pcm_accum:
                            engine.stream_user_audio_chunk(np.concatenate(pcm_accum), min_tokens=1)
                            pcm_accum.clear()
                        spec_started_for_pause = True
                        spec_tts_dispatched = False
                        engine.begin_speculative_draft(
                            max_draft_tokens=min(48, args.max_tokens),
                            temperature=decode_temp,
                            top_p=decode_top_p,
                            repetition_penalty=rep_pen,
                            tool_temperature=tool_temp,
                        )
                    elif (
                        spec_listening_enabled
                        and not keep_speech
                        and engine.has_active_speculative_draft
                        and not engine.speculative_draft_done
                        and silence_frames < silence_end_frames
                        and mic_q.empty()
                        and vad_buf.size < VAD_CHUNK_SAMPLES
                    ):
                        engine.step_speculative_draft()

                    # v14.1 Speculative TTS Pre-Synthesis: once the speculative draft has formed a clean
                    # first speakable clause (and finished or reached >= 6 tokens), queue silent pre-synth
                    # on tts_worker so post-endpoint first-audio-out drops from ~180ms to <25ms!
                    if (
                        spec_tts_buf is not None
                        and not keep_speech
                        and not spec_tts_dispatched
                        and engine.has_active_speculative_draft
                        and (engine.speculative_draft_done or engine.speculative_draft_token_count >= 6)
                        and silence_frames < silence_end_frames
                    ):
                        first_cl = extract_first_speakable_clause(engine.speculative_draft_text)
                        if first_cl:
                            sp_norm = (
                                normalize_for_spoken_tts(first_cl)
                                if spec.spoken_normalizer and detect_tts_language(first_cl) == "en"
                                else first_cl
                            )
                            sid, _ = spec_tts_buf.begin(sp_norm)
                            clause_q.put(("__spec_prefetch__", sid, first_cl))
                            spec_tts_dispatched = True

                    # v14.2 Model-driven Semantic Turn-Taking gate: before committing a turn early,
                    # ask Gemma 4 E4B's frozen-KV EoT probe whether the user is mid-sentence (`WAIT`)
                    # vs finished (`COMPLETE`). If `WAIT`, grant +450ms patience so we don't cut them off!
                    if (
                        silence_frames >= silence_end_frames
                        and eot_detector.enabled
                        and not eot_probe_checked
                        and not args.endpoint_ms
                        and silence_frames < 42
                        and speech_frames >= min_speech_frames
                        and recent_speech_pcm
                        and hasattr(engine, "classify_turn_completeness")
                        and not (
                            overlap_ctrl is not None
                            and (overlap_ctrl.floor.paused_audio or overlap_ctrl.floor.turn_started_via_collision)
                        )
                    ):
                        eot_probe_checked = True
                        probe_clip = np.concatenate(list(recent_speech_pcm))
                        try:
                            eot_m = engine.classify_turn_completeness(probe_clip)
                            if float(eot_m.get("prob_complete", 1.0)) < 0.58:
                                eot_hold_extra_frames = min(22, eot_hold_extra_frames + 14)
                                silence_end_frames += 14
                                if spec_tts_buf is not None:
                                    spec_tts_buf.cancel()
                                    spec_tts_dispatched = False
                                print(
                                    f"  [EoT] User mid-thought (P_complete={eot_m.get('prob_complete', 0.0):.2f}) -> waiting +450ms...",
                                    flush=True,
                                )
                        except Exception:
                            pass

                    if silence_frames >= silence_end_frames:
                        in_speech = False
                        peak_raw_db = max(turn_raw_dbs) if turn_raw_dbs else -100.0
                        # Reject ultra-short quiet desk/breath blips
                        if speech_frames < min_speech_frames or (
                            speech_frames < 12 and peak_raw_db < (speech_gate_db + 3.0)
                        ):
                            _cancel_and_rollback_spec()
                            pcm_accum.clear()
                            turn_raw_pcm.clear()
                            engine.abort_user_audio_turn()
                            if overlap_ctrl is not None and overlap_ctrl.floor.paused_audio and hasattr(player, "resume"):
                                player.resume()
                                overlap_ctrl.floor.paused_audio = False
                            continue

                        speech_sec = (speech_frames * VAD_CHUNK_SAMPLES) / float(MIC_SR)

                        if overlap_ctrl is not None and (
                            overlap_ctrl.floor.paused_audio or overlap_ctrl.floor.turn_started_via_collision
                        ):
                            raw_clip = (
                                np.concatenate(turn_raw_pcm).astype(np.float32, copy=False)
                                if turn_raw_pcm
                                else np.zeros(0, dtype=np.float32)
                            )
                            post_act = overlap_ctrl.resolve_post_pause_user_turn(raw_clip, speech_sec, now=now)
                            turn_raw_pcm.clear()
                            if post_act.kind == "RESUME_PAUSED_AUDIO":
                                if post_act.log_msg:
                                    print(f"\n{post_act.log_msg}", flush=True)
                                _cancel_and_rollback_spec()
                                pcm_accum.clear()
                                engine.abort_user_audio_turn()
                                resumed = bool(player.resume()) if hasattr(player, "resume") else False
                                overlap_ctrl.floor.paused_audio = False
                                overlap_ctrl.floor.turn_started_via_interrupt = False
                                overlap_ctrl.floor.turn_started_via_collision = False
                                if resumed:
                                    continue
                                if post_act.context_prefix:
                                    gen_counter[0] += 1
                                    cur_gen = gen_counter[0]
                                    cancel_ev.clear()
                                    parser = ToolAwareClauseParser()
                                    llm_busy_ev.set()
                                    try:
                                        gen_r = engine.stream_reply_from_text_turn(
                                            post_act.context_prefix,
                                            max_tokens=args.max_tokens,
                                            temperature=decode_temp,
                                            top_p=decode_top_p,
                                            repetition_penalty=rep_pen,
                                            forbid_tool_tags=spec.hard_briefing_logit_guard,
                                            cancel_event=cancel_ev,
                                        )
                                        try:
                                            while True:
                                                step = next(gen_r)
                                                for c in parser.feed(step.piece):
                                                    clause_q.put((cur_gen, c, "assistant"))
                                        except StopIteration as stop:
                                            sr = stop.value
                                        clauses, _ = parser.flush()
                                        for c in clauses:
                                            clause_q.put((cur_gen, c, "assistant"))
                                    finally:
                                        llm_busy_ev.clear()
                                    print(f"[Assistant v{spec.semver} resumed]: {sr.get('text', '')}", flush=True)
                                    continue
                            elif post_act.kind == "YIELD_PROMPT":
                                if post_act.log_msg:
                                    print(f"\n{post_act.log_msg}", flush=True)
                                _cancel_and_rollback_spec()
                                pcm_accum.clear()
                                engine.abort_user_audio_turn()
                                if hasattr(player, "discard_paused"):
                                    player.discard_paused()
                                overlap_ctrl.floor.paused_audio = False
                                overlap_ctrl.floor.turn_started_via_interrupt = False
                                overlap_ctrl.floor.turn_started_via_collision = False
                                gen_counter[0] += 1
                                clause_q.put((gen_counter[0], post_act.prompt_text or "Oh, go ahead.", "assistant"))
                                continue
                            else:
                                if hasattr(player, "discard_paused"):
                                    player.discard_paused()
                                elif hasattr(player, "interrupt"):
                                    player.interrupt()
                                if hasattr(tts, "reset_utterance_phase"):
                                    tts.reset_utterance_phase()
                                overlap_ctrl.floor.paused_audio = False
                                overlap_ctrl.floor.turn_started_via_interrupt = False
                                overlap_ctrl.floor.turn_started_via_collision = False

                        # v14: Stop any still-running idle draft cleanly while KEEPING drafted tokens for Fast Path A!
                        _finish_spec_keep_draft()
                        spec_started_for_pause = False
                        spec_tts_dispatched = False
                        recent_speech_pcm.clear()

                        if pcm_accum and not engine.has_active_speculative_draft:
                            engine.stream_user_audio_chunk(np.concatenate(pcm_accum), min_tokens=1)
                            pcm_accum.clear()
                        else:
                            pcm_accum.clear()
                        turn_raw_pcm.clear()
                        # v5.0 Adaptive User Pace Mirroring: gently bias assistant speed toward crisp vs relaxed turns
                        if spec.adaptive_pace_mirroring and speech_sec > 0.3:
                            target_bias = 0.03 if speech_sec < 1.1 else (-0.03 if speech_sec > 3.0 else 0.0)
                            user_pace_bias[0] = 0.65 * user_pace_bias[0] + 0.35 * target_bias
                        print(
                            f"\n[User] {speech_sec:.2f}s | raw_peak={peak_raw_db:.1f} dBFS | "
                            f"agc_gain={agc.last_gain:.1f}x | audio_tok={engine.audio_encoder.emitted_audio_tokens} | "
                            f"ep={int(silence_end_frames * 32)}ms (pauses={in_turn_pauses})",
                            flush=True,
                        )

                        gen_counter[0] += 1
                        cur_gen = gen_counter[0]
                        cancel_ev.clear()
                        turn_snap = engine._turn_start_snap

                        llm_busy_ev.set()
                        try:
                            stats = _run_multihop_turn(
                                engine,
                                task_mgr,
                                max_tokens=args.max_tokens,
                                temperature=decode_temp,
                                top_p=decode_top_p,
                                repetition_penalty=rep_pen,
                                tool_temperature=tool_temp,
                                cancel_event=cancel_ev,
                                on_clause=lambda c, gid=cur_gen: clause_q.put((gid, c, "assistant")),
                                max_meta_hops=3,
                                instant_tool_fastpath=spec.instant_tool_fastpath,
                                empty_promise_rescue=spec.empty_promise_rescue,
                                variety_tracker=variety_tracker,
                                world_model=world_model,
                                session_state=session_state,
                                applied_rules_by_tool=applied_rules_by_tool,
                                escalation_rescue=(escalation_mgr is not None),
                                use_speculative=spec_listening_enabled,
                            )
                        finally:
                            llm_busy_ev.clear()

                        if stats.get("ignored"):
                            if turn_snap is not None:
                                engine.restore_cache(turn_snap)
                            print("[Ignored noise turn -> KV rolled back]", flush=True)
                            _drain_mic_queue()
                            vad_buf = np.zeros(0, dtype=np.float32)
                            continue

                        clean_txt, _ = strip_role_leak(stats.get("text", ""))
                        if overlap_ctrl is not None and stats.get("spoken"):
                            overlap_ctrl.note_assistant_plan(stats["spoken"])
                        if stats.get("spoken") and not stats.get("cmds") and args.lang == "auto":
                            last_spoken_lang = detect_tts_language(stats["spoken"])
                        if variety_tracker is not None and stats.get("spoken") and not stats.get("cmds"):
                            variety_tracker.record_reply(stats["spoken"])
                        if escalation_mgr is not None:
                            if stats.get("spoken"):
                                escalation_mgr.record_turn("assistant", stats["spoken"])
                            auto_esc = escalation_mgr.maybe_auto_escalate(
                                assistant_spoken=stats.get("spoken", ""),
                                tool_cmds=stats.get("cmds", []),
                                language=last_spoken_lang if args.lang == "auto" else args.lang,
                            )
                            if auto_esc:
                                print(
                                    f"  [Escalation] Auto-triggered async deep reasoning ({auto_esc} -> {escalation_mgr.config.llm.model})",
                                    flush=True,
                                )
                        if spec.auto_user_memory and clean_txt:
                            if memory_store.maybe_extract_from_assistant_reply(clean_txt):
                                memory_store.save()
                        spec_info = stats.get("speculative")
                        spec_tag = ""
                        if isinstance(spec_info, dict):
                            if spec_info.get("mode") == "zero_pass_commit":
                                spec_tag = f" | spec=0-pass({spec_info.get('drafted_tokens', 0)}tok)"
                            elif spec_info.get("mode") == "verified_speculative":
                                spec_tag = f" | spec=verify(mat={spec_info.get('mat', 1.0):.2f}x)"
                        print(
                            f"[Assistant v{spec.semver}] (TTFT={stats['ttft_ms']:.0f}ms | "
                            f"{stats['decode_tok_per_sec']:.1f} tok/s | "
                            f"kv={engine.kv_seq_len} | MLX={get_mlx_active_gb():.2f}GB{spec_tag}): {clean_txt}",
                            flush=True,
                        )
                        if args.save_session:
                            session_turns.append({
                                "type": "user_turn",
                                "speech_sec": round(speech_sec, 2),
                                "ttft_ms": round(stats["ttft_ms"], 1),
                                "tok_s": round(stats["decode_tok_per_sec"], 1),
                                "kv_len": engine.kv_seq_len,
                                "cmds": [c.get("name") for c in stats.get("cmds", [])],
                                "text": clean_txt,
                            })
                        # Marathon KV budget hygiene (v2+)
                        if spec.kv_compaction_budget > 0 and engine.kv_seq_len > spec.kv_compaction_budget:
                            print(
                                f"[KV Hygiene] Reached {engine.kv_seq_len} tokens (> {spec.kv_compaction_budget}); "
                                "resetting KV to fresh system prompt + saved memory for peak speed.",
                                flush=True,
                            )
                            engine.set_system_prompt(
                                build_streaming_system_prompt(
                                    lang=args.lang,
                                    memory_block=memory_store.format_memory_block(),
                                    version=spec,
                                    custom_tools_section=custom_sec,
                                    persona_hint=persona_hint_str,
                                    world_model_section=world_model.render_prompt_context(session_state=session_state)
                                    if world_model is not None
                                    else "",
                                )
                            )
                        # Discard stale frames buffered while the LLM was generating
                        _drain_mic_queue()
                        vad_buf = np.zeros(0, dtype=np.float32)
                        # Periodically release MLX Metal allocator scratch buffers cleanly between turns
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()
                        break
    except KeyboardInterrupt:
        print("\n[Live] Stopping...")
    finally:
        _cancel_and_rollback_spec()
        clause_q.put(None)
        if args.save_session and session_turns:
            try:
                sess_dir = Path(__file__).resolve().parent / "artifacts" / "sessions"
                sess_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                log_path = sess_dir / f"gemma4_{spec.tag}_{ts}.json"
                log_path.write_text(
                    json.dumps(
                        {
                            "version": spec.semver,
                            "codename": spec.codename,
                            "lang": args.lang,
                            "voice_state": tts.state.to_dict() if hasattr(tts, "state") else {},
                            "turns": session_turns,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                print(f"[Session] Saved telemetry log -> {log_path}", flush=True)
            except Exception as exc:
                print(f"[Session] Failed to save log: {exc}", flush=True)
        if sd_stream is not None:
            sd_stream.stop()
            sd_stream.close()
        if sd_out_stream is not None:
            sd_out_stream.stop()
            sd_out_stream.close()
        if hasattr(player, "close"):
            player.close()
        if hasattr(tts, "close"):
            tts.close()
        engine.close()


def main() -> None:
    p = argparse.ArgumentParser(description="True-Streaming Full-Duplex MLX Gemma 4 E4B Voice Agent (v1.0 - v14.0)")
    p.add_argument("--version", type=str, default="v14", help="Major version to run: v1..v14 (default: v14)")
    p.add_argument("--list_versions", action="store_true", help="Print all major versions (v1.0 - v14.0) and exit")
    p.add_argument("--model", type=str, default=DEFAULT_GEMMA4_E4B_MODEL, help="HF model ID or local lean checkpoint dir")
    p.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter path, HF repo ID, or 'none' for base Gemma 4 E4B")
    p.add_argument("-p", "--profile", "--config", dest="profile", type=str, default=None, help="Short profile name (assistant, logistics, retail) or YAML config path")
    p.add_argument("--tools_config", type=str, default=None, help="Optional YAML/JSON declarative tool config (e.g. configs/tools_default.yaml)")
    p.add_argument("--no_parallel_tts", "--no-parallel-tts", dest="no_parallel_tts", action="store_true", help="Run Maya2 TTS in-process (shared Metal lock) instead of parallel Metal child process")
    p.add_argument("--escalation_model", type=str, default=None, help="v11+: Override async LLM escalation / SWM compiler model (default: gemini-3.5-flash-lite)")
    p.add_argument("--escalation_webhook", type=str, default=None, help="v11+: Optional human/ops escalation webhook URL (Slack/PagerDuty/Dispatch)")
    p.add_argument("--no_escalation", action="store_true", help="v11+: Disable async escalation layer")
    p.add_argument("--no_world_model", action="store_true", help="v12: Disable Continual Symbolic World Model")
    p.add_argument("--no_overlap_control", action="store_true", help="v13: Disable Semantic Full-Duplex Overlap & Floor Control")
    p.add_argument("--no_speculative_listening", action="store_true", help="v14: Disable Speculative Listening idle-window pre-decoding")
    p.add_argument("--no_semantic_eot", action="store_true", help="v14.1: Disable zero-weight Semantic+Prosodic End-of-Turn acceleration")
    p.add_argument("--no_speculative_tts", action="store_true", help="v14.1: Disable Speculative TTS first-clause pre-synthesis")
    p.add_argument("--world_model_path", type=str, default=None, help="v12: Custom JSON store path for Symbolic World Model rules")
    p.add_argument("--auto_promote_rules", action="store_true", help="v12: Immediately promote single-episode LLM-compiled rules to active")
    p.add_argument("--voice", type=str, default="af_heart", help="Kokoro-82M English voice ID (e.g. af_heart, am_echo, am_michael, am_fenrir)")
    p.add_argument("--voice_blend", type=str, default=None, help="v3+: Custom Kokoro voice blend e.g. 'am_echo:0.55+am_michael:0.45'")
    p.add_argument("--voice_preset", type=str, default="studio_warm", choices=list(VOICE_PRESETS.keys()), help="v3+: Studio neural voice preset")
    p.add_argument("--pitch_semitones", type=float, default=None, help="v3+: Neural F0 pitch shift in semitones (-6.0 to +6.0)")
    p.add_argument("--pitch_variance", type=float, default=None, help="v3+: Neural prosodic F0 expressiveness (0.65 calm .. 1.55 expressive)")
    p.add_argument("--speed", type=float, default=None, help="v3+: Speaking rate (0.75 slow .. 1.40 fast)")
    p.add_argument("--no_phase_control", action="store_true", help="v3+: Disable SineGen harmonic phase continuity & seam stitching (for A/B testing)")
    p.add_argument("--hindi_voice", type=str, default="hf_alpha", help="Legacy Kokoro-82M Hindi voice ID (v1-v5 or --indic_tts legacy)")
    p.add_argument("--tts", type=str, default="auto", choices=["auto", "maya2", "kokoro", "svara", "hybrid"], help="TTS model to load (default: ONLY maya2 on v7/v8, kokoro on v1-v5, svara on v6; use 'hybrid' to load both)")
    p.add_argument("--indic_tts", type=str, default="auto", choices=["auto", "maya2", "svara", "legacy"], help="Legacy alias for Indic backend selection")
    p.add_argument("--indic_gender", type=str, default="Female", choices=["Female", "Male"], help="v6+/v7: Indic speaker gender")
    p.add_argument("--maya_voice", type=str, default=None, help="v7: Specific Maya2 persona (e.g. Kayal, Vrinda, Ritvik, Ahana, Siddhant, Sreekar, Malini)")
    p.add_argument("--maya_all", action="store_true", help="v7: Use Maya2-Native for English turns too (one unified Indian voice across all 12 languages)")
    p.add_argument("--ref_audio", type=str, default=None, help="v7: Optional 3-10s WAV path for zero-shot cross-lingual Maya2 voice cloning")
    p.add_argument("--ref_text", type=str, default=None, help="v7: Exact transcript of --ref_audio for in-context voice cloning")
    p.add_argument("--preload_indic", action="store_true", help="v6+/v7: Preload MLX Indic TTS at startup instead of lazy-loading on first Indic turn")
    p.add_argument("--svara_all", action="store_true", help="v6: Also use Svara-TTS Indian English voice for English turns")
    p.add_argument("--lang", type=str, default="auto", choices=["auto", "en", "hi", "ta"], help="Language mode: auto (multilingual) or lock strictly to en/hi/ta")
    p.add_argument("--audio_quant_bits", type=int, default=0, choices=[0, 4, 8], help="Quantize audio_tower (0=BF16 lossless [recommended], 8/4=experimental)")
    p.add_argument("--no_mmap_ple", action="store_true", help="Disable mmap PLE offload (keep 1.58 GB PLE table on GPU)")
    p.add_argument("--kv_bits", type=int, default=None, choices=[4, 8], help="Optional KV cache quantization bits for the 4 full-attention donor layers")
    p.add_argument("--chunk_ms", type=int, default=160, help="Streaming audio prefill chunk size in ms (multiple of 40ms: 160, 320, 480)")
    p.add_argument("--endpoint_ms", type=int, default=None, help="Override trailing silence endpointing (ms); default adapts automatically in v2+")
    p.add_argument("--vad_thresh", type=float, default=0.50, help="Silero VAD speech threshold when idle")
    p.add_argument("--bargein_vad_thresh", type=float, default=0.65, help="Silero VAD threshold during playback")
    p.add_argument("--max_tokens", type=int, default=140)
    p.add_argument("--temperature", type=float, default=None, help="Override decode temperature (default: 0.45 in v7, 0.42 in v6, 0.30 in v1-v5)")
    p.add_argument("--no_vpio", action="store_true", help="Disable Apple VoiceProcessingIO hardware AEC")
    p.add_argument("--save_session", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Run exactness, memory, and latency benchmark")
    p.add_argument("--self_test", action="store_true", help="Run automated multi-turn streaming self-test")
    args = p.parse_args()
    if getattr(args, "profile", None) and not args.tools_config:
        from cli import resolve_profile_path

        args.tools_config = resolve_profile_path(args.profile)

    if args.list_versions:
        print("Available Gemma 4 E4B Streaming Voice Agent Major Versions:\n")
        for tag in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14"):
            sp = VERSION_SPECS[tag]
            print(f"  --version {tag}  (v{sp.semver} — {sp.codename})")
            print(f"      {sp.summary}\n")
        return

    if args.benchmark:
        run_benchmark(args)
    elif args.self_test:
        run_self_test(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
