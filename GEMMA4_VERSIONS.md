# Gemma 4 E4B Full-Duplex Voice Agent — Version History (`v1.0` → `v14.0`)

Every major milestone is selectable via `--version v1..v14` (`voice-agent versions` prints the live registry).

---

## Architecture Timeline

| Version | Codename | Key Capabilities |
| :--- | :--- | :--- |
| **`v1.0.0`** | Streaming Core | Causal streaming USM Conformer, `L0..23` streaming prefill (`-43%` compute), bit-exact `mmap` PLE (`-1.58 GB` GPU RAM), Apple CoreAudio VPIO hardware AEC, generic `tool_search` / `tool_execute`, Wikidata/Wikipedia `world_fact`. |
| **`v2.0.0`** | Fast Conversationalist | Adaptive acoustic endpointing, soft backchannel ducking (`0.32×`), spoken number/currency normalizer, persistent user memory, marathon KV budget hygiene. |
| **`v3.0.0`** | Studio Voice DSP | Kokoro-82M neural SineGen harmonic phase continuity (`-120 dB` seam), formant-preserving neural F0 pitch & expressiveness control, speaker timbre blending, broadcast mastering DSP, live `adjust_voice` tool. |
| **`v4.0.0`** | Full-Duplex Agent Orchestrator | Parallel named background agents (`spawn_agent`, `compare_topics`, `set_reminder`, `agent_status`, `cancel_agent`) + priority-aware proactive delivery queue. |
| **`v5.0.0`** | Adaptive Prosody & Pipeline | Sub-clause streaming TTS with `40 ms` micro-frames, intent/emotion prosody + subtle chimes, instant-tool (`<=110 ms`) filler suppression, user pace mirroring, multi-step `agent_pipeline`. |
| **`v6.0.0`** | Natural Dialogue & Svara Indic TTS | Native 4-bit MLX Svara-TTS across 19 Indian languages + natural dialogue overhaul. |
| **`v7.0.0`** | Maya2-Native Mimi Streaming | Single-model Maya2-Native 8-bit MLX (12 Indic + Indian English languages, Kyutai Mimi `~180 ms` TTFA, RTF `0.44`, 20 personas, optional zero-shot voice cloning). |
| **`v8.0.0`** | Smart Follow-Up & Tool Rescue | Single-RTT predecessor history in `world_fact`, anti-echo follow-up prompt, automatic empty-promise `<TOOL>` recovery. |
| **`v9.0.0`** | Human Voice-Call Persona | Structured spoken tool payloads, dual-temperature decoding (`0.18` inside `<TOOL>` JSON, warm speech temp outside), turn-to-turn opener/hold-cue variety tracking. |
| **`v10.0.0`** | Spoken-Dialogue LoRA & Logit Guards | Rank-16 EN/HI/TA spoken-dialogue LoRA (`aswincsekar/gemma4-e4b-voice-lora`), lean ~420-token system prompt (`-65%`), hard logit-level `<TOOL>` masking during proactive briefings. |
| **`v11.0.0`** | Hybrid Async Escalation | Keeps local 4B fast (~90 ms) while asynchronously escalating complex/ambiguous queries to `gemini-3.5-flash-lite` or a human/ops webhook (`escalate_human`). |
| **`v12.0.0`** | Continual Symbolic World Model | Explicit per-profile rules (`tool_redirect`, `param_transform`, `precondition`, `policy`), deterministic `<1 ms` pre-tool verifier, explicit session state machine, and async Experience Compiler that distills escalations into local rules. |
| **`v13.0.0`** | Semantic Full-Duplex Overlap & Floor Control | Zero-weight frozen-KV Gemma 4 audio probe (~100 ms, ~14 MB KV) distinguishing simultaneous-start collision/yield (`"You go first"`), continuer backchannels (`"Mm"` → keeps talking), and interrupt cues (`"Wait"` → non-destructive 16 ms cosine `pause()`/`resume()` + `[INTERRUPTED_AT]`/`[UNSPOKEN_REMAINDER]` grounding). |
| **`v14.0.0`** | **Speculative Listening (`Decode Before You Hear`)** | Inspired by [arXiv:2611.06982](https://arxiv.org/abs/2611.06982): zero-weight single-thread incremental pre-decoding during idle silence (`0–1 ms` post-endpoint TTFT, `2.2×–6.5×` faster post-endpoint decode, 100% bit-exact replies), `0.10–0.31 ms` lossless KV + Conformer rollback if the user resumes speaking, and lossless single-pass multi-token verification with a cross-chunk N-gram & runner-up `HypothesisPool` (`#MAT = 2.33×` benchmark / up to `5.25×` live). Also introduces zero-PyTorch ONNX Silero VAD, `gemma4_voice` Python SDK, Bearer API auth, and `/v1/realtime` OpenAI Realtime WebSocket compatibility. |
| **`v14.4.0`** | **Dual-Lane Full-Duplex Overlap, Parallel Tool Forking & MLX Web UI** | Adds local Apple Silicon MLX `voice-agent serve` (`http://localhost:8080`) with crisp light-theme AudioWorklet UI, zero-weight Gemma 4 **Model-Driven Semantic Turn-Taking** (`COMPLETE` vs `WAIT` frozen-KV probe + Patience selector), zero-weight **Verbatim Heard Probe** (`Show Heard` bubbles with audio-token & dB telemetry), **Adaptive Voice Barge-In**, and **Dual-Lane Full-Duplex Overlap & Background Tool Forking** (non-destructive micro-duck & PCM tail pause/resume + exact WebAudio `heard_prefix`/`unspoken_remainder` cursor so `"and also New Delhi"` mid-sentence forks `check_weather("New Delhi")` in parallel while finishing the current reply seamlessly). |
| **`v14.5.0`** | **Live Streaming Prefill WS, Anticipatory Tool Pre-Fetch, Assistant Backchannels & Mid-Flight Steering** | Upgrades `/ws/voice` with true 160 ms incremental Conformer + `L0..23` streaming prefill + idle speculative drafting (**46.9 ms** live post-endpoint WS TTFT on Apple Silicon MLX), **Mid-Sentence Anticipatory Read-Only Tool Pre-Fetching** (`SAFE_PREFETCH_TOOLS` zero-side-effect cache warming + 110 ms zero-filler hold-cue suppression), **Assistant Active-Listening Backchannels** (pre-synthesized soft Maya2 `"Mm-hmm."` / `"Right."` / `"Got it."` clips played on `>=3.2s` mid-thought pauses without mutating KV or mic capture), **Mid-Flight Tool Steering & Cancellation** (`REPLACE_TOOL` for `"oh wait, I meant Kochi instead"`, `CANCEL_TOOL` for `"cancel that lookup"`), and an automated **`benchmarks/bench_full_duplex_suite.py`** suite (offline deterministic + `--live` spoken-audio). |
| **`v14.6.0`** *(latest)* | **Multi-Tenant Session-Scoped High-ROI SWM (Local + Cloud)** | Turns the Symbolic World Model into an active `<1 ms` deterministic execution layer across both local Apple Silicon MLX and multi-user Cloud Run (`/ws/voice`, `/v1/realtime`, and `/v1/world-model*` via `?session_id=` / `X-Session-Id` with LRU-capped per-tenant stores and zero cross-tenant leakage): adds zero-API **Voice-Taught Personal Aliases & Preferences** (`home → Chennai`, `office → Bengaluru`, `Celsius/Fahrenheit`), automatic **Cross-Turn `SessionWorldState` Deictic Slot Carryover** (`"there"` / `"that city"` → `last_location` / `last_region`), local **Acoustic Correction Learning** from `REPLACE_TOOL`, and persistent browser `session_id` + live SWM pills in the Web UI. |

---

## Quick Comparison Commands

```bash
# Default flagship (v14)
voice-agent --profile assistant

# A/B compare v14 with Speculative Listening disabled
voice-agent --version v14 --no_speculative_listening

# Run any historical milestone side-by-side
voice-agent --version v13
voice-agent --version v10

# Reproduce Apple Silicon MLX benchmarks
python benchmarks/bench_speculative_listening.py
python benchmarks/bench_overlap_probe.py
```
