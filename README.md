# Gemma 4 E4B Full-Duplex Voice Agent (`v14`)

A **local-first, hands-free, full-duplex voice agent** running **Gemma 4 E4B (4-bit MLX)** natively on Apple Silicon Macs (plus a CUDA/Cloud Run server) with **Speculative Listening (`v14` — `0.0 ms` post-endpoint TTFT & `2.2×–6.5×` faster post-endpoint decode)**, **semantic full-duplex overlap & floor control (`v13`)** on bare laptop speakers, **12-language Indic + English speech**, **YAML-configured REST tools**, **async cloud escalation**, and a **Continual Symbolic World Model (SWM)**.

[![Hugging Face LoRA](https://img.shields.io/badge/🤗%20Hugging%20Face-v10%20Spoken%20LoRA-yellow)](https://huggingface.co/aswincsekar/gemma4-e4b-voice-lora)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Highlights

- **Zero-STT Streaming Hearing:** Feeds raw 16 kHz audio in `160 ms` chunks straight into Gemma 4 E4B's causal Conformer + `L0..23` KV cache *while you are still talking*, with `mmap` PLE offload (~1.6 GB GPU RAM saved).
- **Bare-Speaker Full-Duplex Barge-In:** Uses Apple CoreAudio `VoiceProcessingIO` hardware AEC (`audio/vpio_duplex.swift`, auto-compiled on first run) + adaptive conversational endpointing (`576–1,550 ms` with mid-thought pause patience).
- **Multilingual Out of the Box:** Switch seamlessly between **English, Hindi, Tamil** (and 9 more Indic languages with Maya2-Native 8-bit MLX, or use `--tts kokoro` for lower RAM in English + Hindi).
- **Declarative YAML Tooling:** Swap entire agent personas & REST APIs with one YAML file (`assistant`, `logistics`, `retail`, or your own 20-line config) — zero Python edits needed.
- **Hybrid Async Escalation (`v11`):** Local 4B answers in ~90 ms; complex, historical, or uncertain questions escalate asynchronously to `gemini-3.5-flash-lite` (or a human webhook) without blocking the voice loop.
- **Continual Symbolic World Model (`v12`):** Compiles escalations and human resolutions into compact, deterministic `<1 ms` pre-tool rules (`tool_redirect`, `param_transform`, `precondition`, `policy`) stored per profile in `artifacts/world_models/<profile>.json`.
- **Semantic Full-Duplex Overlap & Floor Control (`v13`):** Zero-weight frozen-KV audio probe on Gemma 4 E4B (~100 ms, ~14 MB KV, 16/16 benchmark separation) handles all three natural call overlaps in the same call:
  1. **Talking Over Each Other (Both Sides Yield):** Fast simultaneous-start pause, remembers unspoken plan, resumes cleanly on `"You go first"` / `"Go ahead"`, and tie-breaks consecutive collisions so neither side deadlocks.
  2. **`"Mm"` (Keeps Talking After Hearing It):** Subtle micro-duck (`0.58x`) + semantic backchannel recognition (`"Mm"`, `"Uh-huh"`, `"Yeah"`, `"Okay"`, `"हाँ"`, `"ஆமா"`) restores `1.0x` smoothly with zero pause or KV disruption.
  3. **`"Wait"` (Pause First, Then Answer):** Non-destructive CoreAudio 16 ms cosine `pause()`/`resume()`, exact `[INTERRUPTED_AT]` + `[UNSPOKEN_REMAINDER]` grounding, and a post-interrupt grace window so `"Wait, what time did you just say?"` is answered crisply (`"Three o'clock."`).
- **Speculative Listening (`v14` — inspired by [arXiv:2611.06982](https://arxiv.org/abs/2611.06982)):** Zero extra weights or training. During the idle silence window before endpointing fires, Gemma 4 E4B incrementally pre-decodes the response on the main MLX stream under the silence hypothesis:
  - **Idle-window pre-decoding (normal & `>= 0.7s` barge-in turns):** Drops post-endpoint TTFT from **`87.8 ms` → `0–1 ms`** and speeds up post-endpoint decode **`2.2×–6.5×`** (up to `610 tok/s` effective live throughput) with **100% bit-exact identical replies**.
  - **Mid-sentence pause & resume:** Instant **`0.10–0.31 ms`** KV + Conformer rollback if you keep talking, followed by lossless single-pass multi-token verification with a cross-chunk N-gram & runner-up **Hypothesis Pool** (**`1.57×–1.85×`** faster pause-resume decode, `#MAT = 2.33×` benchmark and up to **`5.25×`** live on repeated `<TOOL>` calls).

---

## Architecture

```mermaid
flowchart LR
    Mic["MacBook Speakers / Headset"] <-->|"Apple VPIO Hardware AEC\n16 kHz in / 24 kHz out"| VAD["Adaptive VAD + Barge-In\n(576–1550 ms, soft ducking)"]
    VAD -->|"160 ms audio chunks\n(prefill while speaking)"| LLM["Gemma 4 E4B 4-bit MLX\n+ 67 MB v10 Spoken LoRA\n(mmap PLE, ~85–115 ms TTFT)"]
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
*(Requires macOS Xcode Command Line Tools (`xcode-select --install`) for bare-speaker hardware AEC; otherwise falls back automatically to `sounddevice`.)*

### 2. Optional 30-Second Setup & Health Check
```bash
voice-agent doctor     # Check Apple Silicon, Swift/VPIO, packages & keys
voice-agent init       # Optional: creates .env (profile, TTS, GEMINI_API_KEY)
```
> **No API keys required!** Everything runs 100% locally out of the box. Adding `GEMINI_API_KEY` in `.env` unlocks `gemini-3.5-flash-lite` async escalation and automatic Symbolic World Model rule compilation.

### 3. Start Talking Hands-Free
```bash
# Default general voice assistant (weather, live search, world facts, currency, timers)
voice-agent

# Freight / logistics dispatch demo (find_loads, book_load, shipment status)
voice-agent --profile logistics

# Lower-RAM mode (~3.9 GB instead of ~6.6 GB, English + Hindi via Kokoro-82M)
voice-agent --profile assistant --tts kokoro
```
On first launch, weights download automatically and cache in `~/.cache/huggingface`:
- `mlx-community/gemma-4-e4b-it-4bit` (base audio-LM)
- `aswincsekar/gemma4-e4b-voice-lora` (67 MB spoken-dialogue LoRA; pass `--adapter none` to run base Gemma 4 E4B)
- `theoracleguy/maya2-native-mlx-8bit` (or `hexgrad/Kokoro-82M` with `--tts kokoro`)

---

## Built-In Profiles & Easy Configuration

List available profiles anytime with `voice-agent profiles`:

| Profile | Command | Description |
| :--- | :--- | :--- |
| **`assistant`** *(default)* | `voice-agent --profile assistant` | General hands-free voice assistant (weather, web search, Wikidata world facts, live FX rates, notes, timers) |
| **`logistics`** | `voice-agent --profile logistics` | Freight dispatch voice agent (`find_loads`, `book_load` with SWM confirmation gate, `estimate_route`, TMS webhook) |
| **`retail`** | `voice-agent --profile retail` | In-store edge screen / catalog / inventory control (zero-TTS capable) |
| **`custom`** | `voice-agent --config configs/tools_custom_example.yaml` | Copy-paste starter template for plugging in your own REST APIs |

### Add Your Own REST API Tool in 15 Lines of YAML

Copy `configs/tools_custom_example.yaml` to `configs/my_agent.yaml`:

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

Then run:
```bash
voice-agent --config configs/my_agent.yaml
```

---

## Useful Flags & Commands

```bash
# Lock language (auto | en | hi | ta)
voice-agent --lang en

# Adjust end-of-speech pause patience (default adapts 576–1550 ms automatically)
voice-agent --endpoint_ms 850

# Switch Maya2 voice / gender (Female: Ahana, Kayal, Vrinda | Male: Siddhant, Ritvik, Sreekar)
voice-agent --indic_gender Male --maya_voice Siddhant

# Run any historical milestone v1..v14 side-by-side
voice-agent versions
voice-agent --version v14

# Start the FastAPI WebSocket server + browser client (http://localhost:8080)
pip install -e ".[cloud]"
voice-agent serve --port 8080 --mock   # remove --mock on a CUDA GPU host
```

---

## Cloud Deployment (GCP Cloud Run L4 GPU)

The exact same YAML configs, async escalation layer, and Continual Symbolic World Model also run as a containerized WebSocket/REST server in [`cloud/`](cloud/). See [`cloud/README_GCP.md`](cloud/README_GCP.md) for one-command deployment via `cloud/deploy_gcp_cloudrun.sh`.

REST endpoints include:
- `WS /ws/voice` — bidirectional streaming audio & tool events
- `GET /v1/world-model`, `POST /v1/world-model/rules`, `POST /v1/world-model/rules/{id}/promote`, `POST /v1/world-model/compile`
- `GET /v1/escalations`, `POST /v1/escalations/{ticket_id}/resolve`

---

## Development & Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

See [`GEMMA4_VERSIONS.md`](GEMMA4_VERSIONS.md) for the full `v1 → v12` architecture timeline.

---

## License

MIT — see [LICENSE](LICENSE).
