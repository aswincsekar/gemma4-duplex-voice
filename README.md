# Gemma 4 E4B Full-Duplex Voice Agent (`v14`)

A **local-first, hands-free, full-duplex voice agent** running **Gemma 4 E4B (4-bit MLX)** natively on Apple Silicon Macs (plus a CUDA/Cloud Run server with an **OpenAI Realtime-compatible WebSocket**). Features **zero-STT streaming audio-in**, **v14 Speculative Listening (`0–1 ms` post-endpoint LLM TTFT)**, **v13 Semantic Overlap & Floor Control** on bare laptop speakers, **zero-PyTorch ONNX Silero VAD**, **12-language Indic + English speech**, **YAML-configured REST tools**, **async cloud escalation**, and a **Continual Symbolic World Model (SWM)**.

[![CI](https://github.com/aswincsekar/gemma4-duplex-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/aswincsekar/gemma4-duplex-voice/actions/workflows/ci.yml)
[![Hugging Face LoRA](https://img.shields.io/badge/🤗%20Hugging%20Face-v10%20Spoken%20LoRA-yellow)](https://huggingface.co/aswincsekar/gemma4-e4b-voice-lora)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Honest End-to-End Latency Breakdown (Apple Silicon MLX, `v14`)

Rather than quoting a single synthetic number, here is the full mouth-to-ear latency budget measured on local Apple Silicon (`4-bit Gemma 4 E4B + 67 MB v10 LoRA + Maya2-Native 8-bit Mimi streaming`):

| Stage | Baseline (`v13` AR) | **`v14` Speculative Listening** | Notes |
| :--- | :---: | :---: | :--- |
| **Streaming Audio Prefill** | *overlapped* | *overlapped* | Causal Conformer + `L0..23` runs in `160 ms` chunks *while you speak* |
| **VAD + Semantic EoT Wait** | `576 ms` *(adaptive)* | **`320–384 ms`** *(high-conf)* / `576 ms` | Zero-weight prosodic + speculative draft EoT (`--no_semantic_eot` to A/B) |
| **Post-Endpoint LLM TTFT** | `87.8 ms` | **`0–1 ms`** | Idle-window pre-decoding starts at `224 ms` silence (`6/6` bit-exact) |
| **Post-Endpoint LLM Decode** | `690.8 ms` mean | **`317.1 ms` (`2.2×–6.5×` faster)** | Up to `610 tok/s` effective post-endpoint speed when reply finishes during pause |
| **TTS First-Audio (TTFA)** | `~180–260 ms` | **`<25 ms`** *(spec hit)* / `~180 ms` | Speculative first-clause pre-synthesis on `tts_worker` (`--no_speculative_tts` to A/B) |
| **Honest Mouth-to-Ear (End-of-Speech → First Phoneme)** | `~850–930 ms` | **`~360–460 ms`** *(EoT+SpecTTS)* / `~760 ms` *(base)* | 100% local on-device, zero cloud STT, zero cloud LLM |
| **Mid-Sentence Pause + Resume Rollback** | — | **`0.10–0.31 ms`** | Lossless KV + Conformer restore; `#MAT = 2.33×` bench / up to **`5.25×`** live |

> **Reproduce these numbers yourself** on any Apple Silicon Mac:
> ```bash
> python benchmarks/bench_speculative_listening.py
> python benchmarks/bench_overlap_probe.py
> python benchmarks/bench_full_duplex_suite.py          # Offline deterministic (TOR, Steering, Prefetch Safety)
> python benchmarks/bench_full_duplex_suite.py --live   # Live spoken-audio end-to-end against /ws/voice
> ```

---

## Highlights

- **Zero-STT Streaming Hearing & Zero-PyTorch Default Install:** Feeds raw 16 kHz audio in `160 ms` chunks straight into Gemma 4 E4B's causal Conformer + `L0..23` KV cache *while you speak*, with `mmap` PLE offload (~1.6 GB GPU RAM saved) and a pure **`onnxruntime` Silero VAD** (no PyTorch required on Apple Silicon MLX).
- **Speculative Listening (`v14` — inspired by [arXiv:2611.06982](https://arxiv.org/abs/2611.06982)):** Zero extra weights or training. During the idle silence window before endpointing fires, Gemma 4 E4B incrementally pre-decodes on the main MLX stream under the silence hypothesis (normal & `>= 0.70s` barge-in turns):
  - **Normal & `>= 0.70s` barge-in turns:** `87.8 ms` → **`0–1 ms`** post-endpoint TTFT and **`2.2×–6.5×`** faster post-endpoint decode with **100% bit-exact replies**.
  - **Mid-sentence pause & resume:** **`0.10–0.31 ms`** lossless KV + Conformer rollback if you keep talking, then lossless single-pass multi-token verification with a cross-chunk N-gram & runner-up **Hypothesis Pool** (**`1.57×–1.85×`** faster, `#MAT = 2.33×–5.25×`).
- **Dual-Lane Full-Duplex Overlap, Mid-Flight Steering, Anticipatory Pre-Fetch & Live Streaming Web UI (`v14.5`):** Run `voice-agent serve --port 8080` on Apple Silicon MLX (or CUDA) for a hands-free browser voice UI featuring:
  - **Live 160 ms Streaming Prefill & Speculative Listening over `/ws/voice`:** Streams audio chunks into Gemma 4's Conformer + `L0..23` while you talk and speculatively pre-decodes during `WAIT` pauses (**46.9 ms** live post-endpoint WS TTFT on Apple Silicon MLX).
  - **Parallel Tool Forking & Mid-Flight Steering (`ADDITIVE` / `REPLACE_TOOL` / `CANCEL_TOOL`):** Say *"and also New Delhi"* to fork a second lookup while finishing Chennai, *"oh wait, I meant Kochi instead"* to cancel and replace an in-flight lookup cleanly, or *"cancel that lookup"* to abort without stopping the conversation — all via a zero-weight detached Gemma 4 probe with non-destructive micro-ducking and exact WebAudio PCM tail pause/resume.
  - **Mid-Sentence Anticipatory Read-Only Pre-Fetching & Zero-Filler Hold Suppression:** Warms read-only tool caches (`check_weather`, `world_fact`, `web_search`, `get_time`, etc. — strictly blocking side-effect tools) while you're still speaking and skips `"Hang on."` filler whenever a tool resolves within `110 ms`.
  - **Assistant Active-Listening Backchannels:** Pre-synthesized soft Maya2 cues (`"Mm-hmm."`, `"Right."`, `"Got it."` at `0.42×` gain, `0 ms` runtime latency, zero KV mutation) play gently during `>= 3.2 s` mid-thought pauses without interrupting mic capture.
  - **Model-Driven Semantic Turn-Taking (`COMPLETE` vs `WAIT`) & Verbatim Heard Probe:** Zero-weight frozen-KV EoT probe lets you pause mid-sentence to think without being cut off (`0.00%` TOR), while `Show Heard` bubbles display verbatim transcription, audio-encoder token count, RMS dB, and EoT confidence.
- **Semantic Full-Duplex Overlap & Floor Control (`v13`):** Zero-weight frozen-KV audio probe on Gemma 4 E4B (~100 ms, ~14 MB KV, 16/16 synthetic separation) handles all three natural call overlaps on bare laptop speakers via Apple `VoiceProcessingIO` hardware AEC:
  1. **Talking Over Each Other (Both Sides Yield):** Fast simultaneous-start pause, remembers unspoken plan, resumes cleanly on `"You go first"` / `"Go ahead"`, and tie-breaks consecutive collisions.
  2. **`"Mm"` (Keeps Talking After Hearing It):** Subtle micro-duck (`0.58x`) + semantic backchannel recognition (`"Mm"`, `"Uh-huh"`, `"Yeah"`, `"Okay"`, `"हाँ"`, `"ஆமா"`) restores `1.0x` with zero pause.
  3. **`"Wait"` (Pause First, Then Answer):** Non-destructive CoreAudio 16 ms cosine `pause()`/`resume()`, exact `[INTERRUPTED_AT]` + `[UNSPOKEN_REMAINDER]` grounding, and a post-interrupt grace window.
- **Multilingual Out of the Box:** Switch seamlessly between **English, Hindi, Tamil** (and 9 more Indic languages with Maya2-Native 8-bit MLX, or install `.[kokoro]` and pass `--tts kokoro` for lower RAM ~3.9 GB in English + Hindi).
- **Declarative YAML Tooling + Hybrid Async Escalation (`v11`) + Multi-Tenant Session-Scoped SWM (`v14.6`):** Swap entire agent personas & REST APIs in 15 lines of YAML; escalate hard queries asynchronously to `gemini-3.5-flash-lite` or a human webhook; isolate per-user learned aliases (`"Remember my home city is Chennai"` → `home → Chennai`), cross-turn deictic slot carryover (`"there"` → active city/state), and `<1 ms` deterministic pre-tool rules via `?session_id=` / `X-Session-Id` across both local Apple Silicon MLX and multi-tenant Cloud Run (`/ws/voice`, `/v1/realtime`, `/v1/world-model*`).

---

## Architecture

```mermaid
flowchart LR
    Mic["MacBook Speakers / Headset"] <-->|"Apple VPIO Hardware AEC\n16 kHz in / 24 kHz out"| VAD["ONNX Silero VAD + v13 Overlap\n(576–1550 ms adaptive)"]
    VAD -->|"160 ms audio chunks\n(prefill while speaking)"| LLM["Gemma 4 E4B 4-bit MLX\n+ 67 MB v10 LoRA\nv14 Speculative Listening"]
    LLM -->|"Tool tags"| SWM["v12 Symbolic World Model\n(<1 ms pre-tool verifier\n+ state machine)"]
    SWM -->|"Non-blocking async"| Tools["Built-in + YAML HTTP Tools\n(weather, loads, search, REST)"]
    SWM -->|"Hard / historical / ops"| Esc["v11 Async Escalation\n(Gemini 3.5 Flash-Lite\n+ Human Webhook)"]
    Esc -->|"Async Experience Compiler"| SWM
    LLM -->|"Streaming clauses"| TTS["Maya2-Native 8-bit MLX\n(12 langs) or Kokoro-82M"]
    TTS -->|"24 kHz mastered PCM"| Mic
```

---

## Quick Start (Apple Silicon Mac — 2 Minutes)

### 1. Clone & Install
```bash
git clone https://github.com/aswincsekar/gemma4-duplex-voice.git
cd gemma4-duplex-voice

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
- **Zero PyTorch needed** for default `v14` on Apple Silicon MLX!
- Optional low-RAM English+Hindi Kokoro TTS: `pip install -e ".[kokoro]"`
- Requires macOS Xcode Command Line Tools (`xcode-select --install`) for bare-speaker hardware AEC; otherwise falls back automatically to `sounddevice`.

### 2. Optional Health Check & Setup
```bash
voice-agent doctor     # Check Apple Silicon, Swift/VPIO, ONNX VAD, packages & keys
voice-agent init       # Optional: creates .env (profile, TTS, GEMINI_API_KEY)
```
> **No API keys required!** Everything runs 100% locally out of the box. Adding `GEMINI_API_KEY` in `.env` unlocks `gemini-3.5-flash-lite` async escalation and automatic Symbolic World Model rule compilation.

### 3. Start Talking Hands-Free
```bash
# Default general voice assistant (v14 Speculative Listening + v13 Semantic Overlap)
voice-agent

# Browser Full-Duplex Web UI (Apple Silicon MLX or CUDA, Dual-Lane Overlap + Parallel Tool Forking)
voice-agent serve --port 8080   # open http://localhost:8080

# Freight / logistics dispatch demo (find_loads, book_load, shipment status)
voice-agent --profile logistics

# Lower-RAM mode (~3.9 GB instead of ~6.6 GB; requires `pip install -e ".[kokoro]"`)
voice-agent --profile assistant --tts kokoro
```

---

## Python SDK (`gemma4_voice`)

Embed the engine programmatically in 5 lines of Python:

```python
import numpy as np
from gemma4_voice import VoiceAgent

with VoiceAgent(profile="assistant", version="v14") as agent:
    # Text turn
    reply = agent.ask_text("What is the capital of Japan?")
    print(reply.text, f"({reply.ttft_ms:.1f} ms)")

    # Direct 16 kHz audio turn (zero STT, v14 Speculative Listening enabled)
    pcm_16k = np.zeros(16000, dtype=np.float32)  # replace with live 16 kHz mono float32 audio
    audio_reply = agent.ask_audio(pcm_16k)
    print(audio_reply.text, audio_reply.speculative)
```
*(Pass `mock=True` in CI/unit tests to exercise the full tool/SWM pipeline with zero GPU or model downloads.)*

---

## Built-In Profiles & YAML Tool Config

List available profiles anytime with `voice-agent profiles`:

| Profile | Command | Description |
| :--- | :--- | :--- |
| **`assistant`** *(default)* | `voice-agent --profile assistant` | General hands-free voice assistant (weather, web search, Wikidata world facts, live FX rates, notes, timers) |
| **`logistics`** | `voice-agent --profile logistics` | Freight dispatch voice agent (`find_loads`, `book_load` with SWM confirmation gate, `estimate_route`, TMS webhook) |
| **`retail`** | `voice-agent --profile retail` | In-store edge screen / catalog / inventory control (zero-TTS capable) |
| **`custom`** | `voice-agent --config configs/tools_custom_example.yaml` | Copy-paste starter template for plugging in your own REST APIs |

### Add Your Own REST API Tool in 15 Lines of YAML

```yaml
profile: support_desk
persona_hint: "You are a concise, friendly support voice assistant."

enabled_builtin_packs: [time_and_math, escalation, world_model]
fast_path_tools: [lookup_order, escalate]

http_tools:
  - name: lookup_order
    description: Look up customer order status and ETA by order ID.
    tags: [order, status, delivery, tracking, eta]
    url: "${API_BASE_URL}/v1/orders/{order_id}"
    method: GET
    headers:
      Authorization: "Bearer ${API_TOKEN}"
    parameters:
      type: object
      properties:
        order_id: { type: string, description: "Order ID (e.g. ORD-1042)" }
      required: [order_id]
```

Run with: `voice-agent --config configs/my_agent.yaml`

---

## Browser UI, Apple Silicon MLX Server & OpenAI Realtime WebSocket

```bash
pip install -e ".[web]"   # adds fastapi + uvicorn + httpx (no PyTorch needed on Apple Silicon MLX!)

# Optional: protect admin REST routes & WebSocket with Bearer / X-API-Key auth
export VOICE_AGENT_API_KEY="your-secret-token"

# Auto-detects Apple Silicon MLX (real Gemma 4 E4B + Maya2-Native TTS) or Linux CUDA!
voice-agent serve --port 8080 --open

# Or run lightweight mock mode for CI / zero-GPU testing
voice-agent serve --port 8080 --mock
```
*(Open `http://localhost:8080` — Chrome requires `localhost` or HTTPS for microphone access.)*

Endpoints exposed by [`cloud/server.py`](cloud/server.py):
- `GET /` + `WS /ws/voice` — Full-duplex browser UI (`AudioWorklet` mic capture, instant `<20 ms` barge-in, live profile hot-switching, telemetry bar, and Symbolic World Model rules panel)
- `WS /v1/realtime` — **Drop-in OpenAI Realtime-compatible WebSocket** with clause-level streaming `response.text.delta` & chunk-level `response.audio.delta` (PCM16 24 kHz), multi-hop `<TOOL />` execution, instant `response.cancel`, and optional server-side ONNX Silero VAD (`turn_detection: {"type": "server_vad"}`)
- `GET /healthz`, `GET /readyz` — Liveness & readiness probes (`v14.0.0`, reports `engine_backend`: `mlx` / `cuda` / `mock`)
- `GET /v1/world-model`, `POST /v1/world-model/rules`, `POST /v1/world-model/rules/{id}/promote`, `DELETE /v1/world-model/rules/{id}`, `POST /v1/world-model/compile`
- `GET /v1/escalations`, `POST /v1/escalations/{ticket_id}/resolve`

See [`cloud/README_GCP.md`](cloud/README_GCP.md) for GCP Cloud Run L4 GPU deployment.

---

## Reproducible Benchmarks & Tests

```bash
# Unit & mock server/SDK/Realtime tests (zero GPU required)
pip install -e ".[dev]"
python -m pytest -q

# Apple Silicon MLX benchmarks
python benchmarks/bench_speculative_listening.py
python benchmarks/bench_overlap_probe.py
```

See [`GEMMA4_VERSIONS.md`](GEMMA4_VERSIONS.md) for the full `v1 → v14` architecture timeline.

---

## License

MIT — see [LICENSE](LICENSE).
