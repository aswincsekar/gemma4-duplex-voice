"""Major Version Registry (`v1.0` -> `v5.0`) for the Gemma 4 E4B Streaming Full-Duplex Voice Agent.

Allows running, comparing, and benchmarking every major evolutionary milestone side-by-side:
  - v1 (`v1.0`): Core True-Streaming Gemma 4 E4B (causal Conformer, L0..23 prefill, mmap PLE, VPIO AEC, basic Kokoro)
  - v2 (`v2.0`): Fast Conversational Engine (adaptive endpointing, backchannel ducking, spoken normalizer, natural dialogue, KV hygiene)
  - v3 (`v3.0`): Studio Neural Voice Engine (SineGen harmonic phase continuity, neural F0 pitch/expressiveness, pace, voice blending, mastering DSP, live `adjust_voice`)
  - v4 (`v4.0`): Multi-Agent Background Orchestrator (parallel named background agents, `compare_topics`, proactive reminders/watchers, priority delivery queue)
  - v5 (`v5.0`): Adaptive Prosody & Agent Pipeline Flagship (sub-clause streaming TTS with 40ms micro-frames, emotion/intent neural prosody + proactive chimes, instant-tool filler suppression, user pace mirroring, multi-step `agent_pipeline` workflows, `--save_session`)
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

DEFAULT_HF_LORA_REPO = "aswincsekar/gemma4-e4b-voice-lora"


@dataclass(frozen=True)
class VoiceAgentVersionSpec:
    tag: str
    semver: str
    codename: str
    summary: str
    # v2 features
    adaptive_endpointing: bool = False
    backchannel_ducking: bool = False
    spoken_normalizer: bool = False
    natural_dialogue_prompt: bool = False
    auto_user_memory: bool = False
    kv_compaction_budget: int = 0
    # v3 features
    studio_voice_dsp: bool = False
    sinegen_phase_continuity: bool = False
    phase_stitch_clauses: bool = False
    neural_pitch_control: bool = False
    broadcast_mastering: bool = False
    live_voice_adjust_tool: bool = False
    # v4 features
    multi_agent_orchestrator: bool = False
    proactive_delivery_queue: bool = False
    # v5 features
    adaptive_prosody_emotion: bool = False
    subclause_streaming_tts: bool = False
    instant_tool_fastpath: bool = False
    multi_step_agent_pipeline: bool = False
    adaptive_pace_mirroring: bool = False
    # v6 features
    svara_neural_indic_tts: bool = False
    human_dialogue_overhaul: bool = False
    decode_repetition_penalty: float = 1.0
    default_temperature: float = 0.30
    # v7 features
    maya2_neural_indic_tts: bool = False
    # v8 features
    smart_followup_dialogue: bool = False
    empty_promise_rescue: bool = False
    # v9 features (Human Voice-Call Persona & Anti-Template Dialogue)
    human_voice_call_persona: bool = False
    dual_temp_sampling: bool = False
    anti_repetition_dialogue: bool = False
    structured_spoken_tool_results: bool = False
    default_top_p: float = 0.95
    tool_temperature: float = 0.18
    # v10 features (Spoken-Dialogue LoRA + Hard Logit Guards + Compact Prompt)
    compact_v10_lora_prompt: bool = False
    hard_briefing_logit_guard: bool = False
    default_adapter_path: str = ""
    # v11 features (Hybrid Async Escalation: Fast E4B + Async Gemini 3.5 Flash-Lite & Human Webhook Handoff)
    async_escalation: bool = False
    default_escalation_model: str = "gemini-3.5-flash-lite"
    # v12 features (Continual Symbolic World Model & Async Experience Compiler)
    symbolic_world_model: bool = False
    # v13 features (Semantic Full-Duplex Overlap & Floor Control: Collision/Yield + "Mm" Backchannel + "Wait" Pause)
    semantic_overlap_control: bool = False
    # v14 features (Speculative Listening — arXiv:2611.06982: Idle-Window Silence-Hypothesis Pre-Decoding + Lossless Multi-Token Verification)
    speculative_listening: bool = False
    # Default latency tuning
    default_endpoint_ms: int = 520
    min_endpoint_ms: int = 520
    max_endpoint_ms: int = 520


VERSION_SPECS: Dict[str, VoiceAgentVersionSpec] = {
    "v1": VoiceAgentVersionSpec(
        tag="v1",
        semver="1.0.0",
        codename="Streaming Core",
        summary=(
            "True-streaming Gemma 4 E4B baseline: causal USM Conformer, L0..23 streaming prefill (-43% compute), "
            "bit-exact mmap PLE (-1.58 GB GPU RAM), Apple VPIO AEC, generic tool_search/tool_execute, "
            "fast Wikidata/Wikipedia world_fact + news, and standard Kokoro EN/HI + Vani TA."
        ),
        default_endpoint_ms=520,
        min_endpoint_ms=520,
        max_endpoint_ms=520,
    ),
    "v2": VoiceAgentVersionSpec(
        tag="v2",
        semver="2.0.0",
        codename="Fast Conversationalist",
        summary=(
            "v1.0 + adaptive acoustic endpointing (340-680 ms), soft backchannel ducking (0.32x gain instead of hard cut), "
            "spoken-text number/unit/currency normalizer, anti-repetition conversational prompt, automatic user memory extraction, "
            "and marathon-session KV budget hygiene."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        default_endpoint_ms=420,
        min_endpoint_ms=340,
        max_endpoint_ms=680,
    ),
    "v3": VoiceAgentVersionSpec(
        tag="v3",
        semver="3.0.0",
        codename="Studio Voice DSP",
        summary=(
            "v2.0 + native neural Kokoro-82M voice studio: SineGen harmonic phase continuity across clauses, "
            "zero-repeat pitch-synchronous phase stitching (-120 dB seam), formant-preserving neural F0 pitch & expressiveness, "
            "pace control, speaker timbre blending, broadcast mastering DSP (HPF, warmth EQ, LUFS norm, soft limiter), "
            "and live voice-command `adjust_voice` tool."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        default_endpoint_ms=400,
        min_endpoint_ms=320,
        max_endpoint_ms=660,
    ),
    "v4": VoiceAgentVersionSpec(
        tag="v4",
        semver="4.0.0",
        codename="Full-Duplex Agent Orchestrator",
        summary=(
            "v3.0 + full multi-agent background orchestrator: spawn/inspect/cancel named background agents "
            "(research, parallel comparison, workspace, proactive reminders/watchers), priority-aware non-intrusive "
            "proactive delivery queue, and multi-agent status/synthesis while keeping 60+ tok/s conversation flowing."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        default_endpoint_ms=380,
        min_endpoint_ms=320,
        max_endpoint_ms=660,
    ),
    "v5": VoiceAgentVersionSpec(
        tag="v5",
        semver="5.0.0",
        codename="Adaptive Prosody & Agent Pipeline Flagship",
        summary=(
            "v4.0 + sub-clause phase-continuous streaming TTS with 40 ms micro-frame playback (~40% lower TTFA), "
            "dynamic intent/emotion neural F0 prosody + subtle proactive chime cues, instant-tool (<120 ms) filler suppression, "
            "user speaking-pace mirroring, multi-step `agent_pipeline` workflows with live progress %, and optional `--save_session`."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v6": VoiceAgentVersionSpec(
        tag="v6",
        semver="6.0.0",
        codename="Natural Dialogue & Svara Neural Indic TTS",
        summary=(
            "v5.0 + native 4-bit MLX Svara-TTS neural Indic voice engine (19 Indian languages: Hindi, Tamil, Telugu, "
            "Kannada, Malayalam, Bengali, Punjabi, Marathi, Gujarati, Odia + Indian English with streaming SNAC 24 kHz, "
            "emotion tags & broadcast mastering), plus overhauled natural human conversational style (zero Wikipedia templates, "
            "colloquial Hindi/Tamil, anti-repetition decoding, and strict multilingual weather/fact tool grounding)."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.42,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v7": VoiceAgentVersionSpec(
        tag="v7",
        semver="7.0.0",
        codename="Maya2-Native Mimi Streaming & Conversational Indic",
        summary=(
            "v6.0 + Maya2-Native 8-bit MLX (Qwen3-1.7B + DepthDecoder + Kyutai Mimi 24 kHz causal streaming): "
            "180 ms TTFA & RTF 0.44 (2.3x faster than real-time!) across 12 languages (Tamil Kayal, Hindi Vrinda/Ritvik, "
            "Telugu, Malayalam, Kannada, Bengali, Marathi, Gujarati, Punjabi, Odia, Assamese & Indian English Ahana/Siddhant) "
            "with 20 conversational personas, built-in Indian text normalization, and optional 3-10s zero-shot voice cloning."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.45,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v8": VoiceAgentVersionSpec(
        tag="v8",
        semver="8.0.0",
        codename="Smart Follow-Up Dialogue & Grounded Tool Mastery",
        summary=(
            "v7.0 + smart follow-up dialogue & tool-use overhaul: single-RTT predecessor history in `world_fact` "
            "(instant 'who was before him?' answers across EN/HI/TA), strict anti-echo & anti-clarification-loop prompt "
            "with colloquial Tamil/Hindi/English demos, automatic empty-check-promise rescue (`<TOOL>` recovery), "
            "and Maya2-Native Mimi 180 ms streaming voice."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.40,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v9": VoiceAgentVersionSpec(
        tag="v9",
        semver="9.0.0",
        codename="Human Voice-Call Persona & Natural Dialogue",
        summary=(
            "v8.0 + natural phone-call dialogue overhaul: structured spoken tool facts (eliminates Wikipedia-sentence "
            "parroting & unasked predecessor dumps), dual-temperature decoding (0.18 inside <TOOL> JSON, warm 0.70 + "
            "top_p=0.90 + rep_pen=1.10 for human speech), compact persona-first few-shot call prompt, and live "
            "turn-to-turn anti-repetition hold-cue & opener variety tracking."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        decode_repetition_penalty=1.08,
        default_temperature=0.58,
        default_top_p=0.90,
        tool_temperature=0.18,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v10": VoiceAgentVersionSpec(
        tag="v10",
        semver="10.0.0",
        codename="Spoken-Dialogue LoRA & Hard Logit Guards",
        summary=(
            "v9.0 + native MLX QLoRA fine-tuned on 600+ curated multilingual (EN/TA/HI) human phone-call dialogues "
            "& tool flows, ultra-lean ~420-token system prompt (-65% vs v9, -78% vs v8), hard logit-level `<TOOL>` "
            "masking during `[Proactive Result]` briefings (0% tool-loop guarantee), clean bare structured `[TOOL_RESULT]` "
            "(eliminating English-prompt hijack on Tamil/Hindi turns), and universal web-search fallback in `world_fact`."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        compact_v10_lora_prompt=True,
        hard_briefing_logit_guard=True,
        default_adapter_path="artifacts/gemma4_v10_dialogue_lora",
        decode_repetition_penalty=1.06,
        default_temperature=0.50,
        default_top_p=0.90,
        tool_temperature=0.15,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v11": VoiceAgentVersionSpec(
        tag="v11",
        semver="11.0.0",
        codename="Hybrid Async Escalation (Fast E4B + Gemini 3.5 Flash-Lite & Human Handoff)",
        summary=(
            "v10.0 + Hybrid Async Escalation: keeps Gemma 4 E4B ultra-fast (~90 ms TTFT) for live conversation "
            "while asynchronously escalating deep reasoning/math/coding/ambiguous queries to Gemini 3.5 Flash-Lite "
            "(~1.4-2.5s Interactions API + thinking + Google Search grounding, with offline local fallback) AND supporting "
            "async human/ops webhook escalation (`escalate_human`) with live callback resolution."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        compact_v10_lora_prompt=True,
        hard_briefing_logit_guard=True,
        default_adapter_path="artifacts/gemma4_v10_dialogue_lora",
        async_escalation=True,
        default_escalation_model="gemini-3.5-flash-lite",
        decode_repetition_penalty=1.06,
        default_temperature=0.50,
        default_top_p=0.90,
        tool_temperature=0.15,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v12": VoiceAgentVersionSpec(
        tag="v12",
        semver="12.0.0",
        codename="Continual Symbolic World Model (SWM + Experience Compiler)",
        summary=(
            "v11.0 + Continual Symbolic World Model: explicit, inspectable, compressive domain model "
            "(active/candidate rules, deterministic <1 ms pre-tool verifier/redirector/preconditions, "
            "explicit call state transitions, and <=130-token prompt projection) paired with a background "
            "Experience Compiler (gemini-3.5-flash-lite) that distills escalations and human resolutions "
            "into reusable rules so future voice calls succeed locally with zero escalation."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        compact_v10_lora_prompt=True,
        hard_briefing_logit_guard=True,
        default_adapter_path="artifacts/gemma4_v10_dialogue_lora",
        async_escalation=True,
        default_escalation_model="gemini-3.5-flash-lite",
        symbolic_world_model=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.50,
        default_top_p=0.90,
        tool_temperature=0.15,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v13": VoiceAgentVersionSpec(
        tag="v13",
        semver="13.0.0",
        codename="Semantic Full-Duplex Overlap & Floor Control",
        summary=(
            "v12.0 + Semantic Full-Duplex Overlap & Floor Control: zero-weight Gemma 4 E4B frozen-KV audio probe "
            "(~100 ms, ~14 MB KV) distinguishing all three natural call overlaps in real time — "
            "(1) simultaneous-start collision & mutual-yield tie-breaking ('I...' / 'You go first'), "
            "(2) seamless continuer backchannels ('Mm' / 'Uh-huh' / 'Yeah' -> keeps talking with zero pause), and "
            "(3) instant non-destructive pause on interrupt cues ('Wait' / 'Hold on' -> 16 ms cosine pause, "
            "exact heard-prefix + unspoken-remainder grounding, post-interrupt grace window, and instant resume on 'go ahead')."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        compact_v10_lora_prompt=True,
        hard_briefing_logit_guard=True,
        default_adapter_path="artifacts/gemma4_v10_dialogue_lora",
        async_escalation=True,
        default_escalation_model="gemini-3.5-flash-lite",
        symbolic_world_model=True,
        semantic_overlap_control=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.50,
        default_top_p=0.90,
        tool_temperature=0.15,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
    "v14": VoiceAgentVersionSpec(
        tag="v14",
        semver="14.0.0",
        codename="Speculative Listening (Decode Before You Hear)",
        summary=(
            "v13.0 + Speculative Listening (arXiv:2611.06982): zero-extra-weight idle-window pre-decoding under "
            "the silence hypothesis during endpointing pauses (0.0 ms post-endpoint TTFT and 2.2x-6.5x faster "
            "post-endpoint decode with 100% bit-exact outputs), instant <0.3 ms KV + Conformer rollback if the "
            "user resumes speaking, and lossless single-pass multi-token verification with a cross-chunk N-gram "
            "& runner-up Hypothesis Pool (~1.6x-1.9x faster pause-resume decode, #MAT ~2.3x)."
        ),
        adaptive_endpointing=True,
        backchannel_ducking=True,
        spoken_normalizer=True,
        natural_dialogue_prompt=True,
        auto_user_memory=True,
        kv_compaction_budget=10000,
        studio_voice_dsp=True,
        sinegen_phase_continuity=True,
        phase_stitch_clauses=True,
        neural_pitch_control=True,
        broadcast_mastering=True,
        live_voice_adjust_tool=True,
        multi_agent_orchestrator=True,
        proactive_delivery_queue=True,
        adaptive_prosody_emotion=True,
        subclause_streaming_tts=True,
        instant_tool_fastpath=True,
        multi_step_agent_pipeline=True,
        adaptive_pace_mirroring=True,
        svara_neural_indic_tts=False,
        maya2_neural_indic_tts=True,
        human_dialogue_overhaul=True,
        smart_followup_dialogue=True,
        empty_promise_rescue=True,
        human_voice_call_persona=True,
        dual_temp_sampling=True,
        anti_repetition_dialogue=True,
        structured_spoken_tool_results=True,
        compact_v10_lora_prompt=True,
        hard_briefing_logit_guard=True,
        default_adapter_path="artifacts/gemma4_v10_dialogue_lora",
        async_escalation=True,
        default_escalation_model="gemini-3.5-flash-lite",
        symbolic_world_model=True,
        semantic_overlap_control=True,
        speculative_listening=True,
        decode_repetition_penalty=1.06,
        default_temperature=0.50,
        default_top_p=0.90,
        tool_temperature=0.15,
        default_endpoint_ms=360,
        min_endpoint_ms=300,
        max_endpoint_ms=640,
    ),
}


def resolve_version(version_str: str) -> VoiceAgentVersionSpec:
    v = str(version_str or "v14").strip().lower()
    if v.startswith("v") and "." in v:
        v = v.split(".", 1)[0]
    if v in ("1", "1.0", "1.0.0"):
        v = "v1"
    elif v in ("2", "2.0", "2.0.0"):
        v = "v2"
    elif v in ("3", "3.0", "3.0.0"):
        v = "v3"
    elif v in ("4", "4.0", "4.0.0"):
        v = "v4"
    elif v in ("5", "5.0", "5.0.0"):
        v = "v5"
    elif v in ("6", "6.0", "6.0.0"):
        v = "v6"
    elif v in ("7", "7.0", "7.0.0"):
        v = "v7"
    elif v in ("8", "8.0", "8.0.0"):
        v = "v8"
    elif v in ("9", "9.0", "9.0.0"):
        v = "v9"
    elif v in ("10", "10.0", "10.0.0"):
        v = "v10"
    elif v in ("11", "11.0", "11.0.0"):
        v = "v11"
    elif v in ("12", "12.0", "12.0.0"):
        v = "v12"
    elif v in ("13", "13.0", "13.0.0"):
        v = "v13"
    elif v in ("14", "14.0", "14.0.0", "latest"):
        v = "v14"
    if v not in VERSION_SPECS:
        raise ValueError(f"Unknown version {version_str!r}; choose from v1..v14.")
    return VERSION_SPECS[v]


def format_version_banner(spec: VoiceAgentVersionSpec) -> str:
    flags = []
    if spec.adaptive_endpointing:
        flags.append(f"adaptive_vad({spec.min_endpoint_ms}-{spec.max_endpoint_ms}ms)")
    if spec.speculative_listening:
        flags.append("v14_speculative_listening")
    if spec.semantic_overlap_control:
        flags.append("v13_semantic_overlap(collision+backchannel+pause)")
    elif spec.backchannel_ducking:
        flags.append("backchannel_duck")
    if spec.studio_voice_dsp:
        flags.append("neural_phase+pitch_dsp")
    if spec.multi_agent_orchestrator:
        flags.append("bg_orchestrator")
    if spec.adaptive_prosody_emotion:
        flags.append("v5_prosody+stream_tts")
    if spec.symbolic_world_model:
        flags.append(f"v12_symbolic_world_model+async_esc({spec.default_escalation_model})")
    elif spec.async_escalation:
        flags.append(f"v11_async_escalation({spec.default_escalation_model}+human)")
    elif spec.compact_v10_lora_prompt:
        flags.append("v10_spoken_lora+logit_guard+compact_420tok")
    elif spec.human_voice_call_persona:
        flags.append("v9_human_call_persona+dual_temp+anti_repeat")
    elif spec.smart_followup_dialogue:
        flags.append("v8_maya2_mimi+smart_followup+tool_rescue")
    elif spec.maya2_neural_indic_tts:
        flags.append("v7_maya2_mimi_180ms+human_dialogue")
    elif spec.svara_neural_indic_tts:
        flags.append("v6_svara_indic_19lang+human_dialogue")
    flag_str = ", ".join(flags) if flags else "core_streaming"
    return f"Gemma 4 E4B Voice Agent v{spec.semver} [{spec.codename}] ({flag_str})"


def compute_adaptive_endpoint_frames(
    speech_frames: int,
    spec: VoiceAgentVersionSpec,
    override_ms: Optional[int] = None,
    *,
    in_turn_pauses: int = 0,
    recent_speech_dbs: Optional[List[float]] = None,
    vad_chunk_samples: int = 512,
    mic_sr: int = 16000,
) -> int:
    """Compute dynamic trailing-silence endpoint threshold in 32 ms frames.

    Balanced for natural hands-free conversation so brief breaths and thinking pauses
    never cut the user off mid-sentence:
      - Short / opening utterances (`<= 1.2s`, 0 pauses): `~576 ms` floor (never cuts at 256 ms!)
      - Active multi-clause talking (`1.2s -> 7s+`): smoothly expands (`576 -> 1,350 ms`)
      - Resumed thinking pauses (`in_turn_pauses >= 1`): adds `+220 ms` per pause (up to `+480 ms`, cap `1,550 ms`)
      - Acoustic prosodic cue (only once `speech_sec >= 1.8s`): clear trailing energy drop (`>= 5.5 dB`)
        nudges wait by `-8%` (still `>= 544 ms`), while sustained/flat energy extends patience by `+15%`.
    """
    if override_ms is not None and override_ms > 0:
        return max(6, int(round(override_ms / 32.0)))
    if not spec.adaptive_endpointing:
        return max(16, int(round(max(float(spec.default_endpoint_ms), 520.0) / 32.0)))

    speech_sec = (max(0, int(speech_frames)) * int(vad_chunk_samples)) / float(mic_sr)
    # Enforce a natural conversational floor (>= 560 ms) so normal breaths/plosives never clip mid-sentence
    lo_ms = max(float(spec.min_endpoint_ms), 560.0)
    long_ceil_ms = (
        max(float(spec.max_endpoint_ms), 1350.0)
        if (spec.smart_followup_dialogue or spec.adaptive_prosody_emotion)
        else max(float(spec.max_endpoint_ms), 960.0)
    )

    if speech_sec <= 1.2:
        target_ms = lo_ms
    elif speech_sec <= 3.0:
        frac = (speech_sec - 1.2) / 1.8
        target_ms = lo_ms + frac * (780.0 - lo_ms)
    elif speech_sec <= 7.0:
        frac = (speech_sec - 3.0) / 4.0
        target_ms = 780.0 + frac * (min(1120.0, long_ceil_ms) - 780.0)
    else:
        frac = min(1.0, (speech_sec - 7.0) / 4.0)
        target_ms = min(1120.0, long_ceil_ms) + frac * max(0.0, long_ceil_ms - 1120.0)

    # Pause-resume patience: if user already paused briefly and kept talking, give generous breathing room!
    if in_turn_pauses > 0:
        target_ms += min(480.0, float(in_turn_pauses) * 220.0)

    # Acoustic finality cue from trailing vocal energy (only after >= 1.8s so short openings never get clipped!)
    if recent_speech_dbs and len(recent_speech_dbs) >= 18 and speech_sec >= 1.8:
        body_med = float(np.median(recent_speech_dbs[:-6]))
        tail_med = float(np.median(recent_speech_dbs[-6:]))
        drop_db = body_med - tail_med
        if drop_db >= 5.5 and in_turn_pauses == 0:
            target_ms *= 0.92  # modest nudge on clear falling finality
        elif drop_db <= 1.5:
            target_ms *= 1.15  # flat/sustained energy -> likely mid-clause hesitation

    target_ms = max(lo_ms, min(1550.0, target_ms))
    return max(17, int(round(target_ms / 32.0)))


def resolve_lora_adapter(
    requested: Optional[str] = None,
    *,
    default_local: str = "",
    hf_repo_id: str = DEFAULT_HF_LORA_REPO,
    allow_download: bool = True,
    subdir: Optional[str] = None,
) -> Optional[str]:
    """Resolve a LoRA adapter directory: local path -> Hugging Face auto-download -> graceful base-model fallback.

    Pass `requested="none"` or set `VOICE_AGENT_NO_LORA=1` to force base Gemma 4 E4B with zero adapter.
    """
    if os.environ.get("VOICE_AGENT_NO_LORA", "").strip().lower() in ("1", "true", "yes"):
        return None
    if requested is not None:
        req = str(requested).strip()
        if not req or req.lower() in ("none", "off", "false", "base"):
            return None
        p = Path(req).expanduser()
        if p.exists():
            return str(p)
        # Treat `org/repo` strings as Hugging Face repo IDs
        if "/" in req and not req.startswith((".", "/", "~")) and allow_download:
            return _download_hf_lora(req, subdir=subdir)
        print(f"[Gemma4] LoRA adapter not found at {req!r}; running base Gemma 4 E4B.", flush=True)
        return None

    # Auto mode for v10+: prefer local checkout if present, otherwise auto-download from Hugging Face
    if default_local:
        loc = Path(default_local).expanduser()
        if loc.exists():
            return str(loc)
        env_repo = os.environ.get("VOICE_AGENT_LORA_REPO", hf_repo_id).strip()
        if env_repo and allow_download:
            return _download_hf_lora(env_repo, subdir=subdir)
    return None


def _download_hf_lora(repo_id: str, *, subdir: Optional[str] = None) -> Optional[str]:
    try:
        from huggingface_hub import snapshot_download

        patterns = [f"{subdir}/*"] if subdir else ["adapter_config.json", "adapters.safetensors"]
        print(f"[Gemma4] Downloading spoken-dialogue LoRA from hf://{repo_id} (67 MB, cached locally)...", flush=True)
        snap = snapshot_download(repo_id=repo_id, allow_patterns=patterns)
        target = (Path(snap) / subdir) if subdir else Path(snap)
        if target.exists() and any(
            (target / fn).exists() for fn in ("adapters.safetensors", "adapter_model.safetensors", "adapter_config.json")
        ):
            return str(target)
        # Fallback: if a subdir (e.g. 'mlx') was requested but repo stores adapter weights at root
        if subdir:
            snap_root = snapshot_download(
                repo_id=repo_id, allow_patterns=["adapter_config.json", "adapters.safetensors"]
            )
            root_p = Path(snap_root)
            if (root_p / "adapters.safetensors").exists():
                return str(root_p)
    except Exception as exc:
        print(f"[Gemma4] Could not fetch HF LoRA {repo_id!r} ({exc}); falling back to base Gemma 4 E4B.", flush=True)
    return None
