# Gemma 4 E4B Full-Duplex Voice Agent (`v14.6`)

A **local-first, hands-free, full-duplex voice agent** pairing **4-bit Gemma 4 E4B** (`4.25 GB` with a `67 MB` spoken-dialogue LoRA + 4 probe KV caches) and **8-bit Maya2-Native 24 kHz TTS** (`3.62 GB`) inside **`7.87 GB` total MLX GPU RAM** on Apple Silicon — plus a one-script scale-to-zero NVIDIA L4 Cloud Run server with a drop-in **OpenAI Realtime WebSocket (`/v1/realtime`)**.

[![CI](https://github.com/aswincsekar/gemma4-duplex-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/aswincsekar/gemma4-duplex-voice/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(7%20pages)-b31b1b.svg)](paper/main.pdf)
[![Hugging Face LoRA](https://img.shields.io/badge/🤗%20Hugging%20Face-v10%20Spoken%20LoRA-yellow)](https://huggingface.co/aswincsekar/gemma4-e4b-voice-lora)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Technical Report (submitted to arXiv `cs.LG` / `cs.CL`):** [*How to Build a Real-Time Full-Duplex Voice Agent: Systems Engineering for Sub-Second Speech, Smart Interruptions, and Safe Tool Calling with Gemma 4*](paper/main.pdf) ([LaTeX source](paper/main.tex)).

---

## Verified Benchmarks (Apple M5 Pro, 24 GB Unified Memory, MLX)

All numbers below are measured end-to-end on real spoken audio with zero mocked LLMs (`4-bit mlx-community/gemma-4-e4b-it-4bit` + `67 MB v10 LoRA` + `8-bit theoracleguy/maya2-native-mlx-8bit`).

### 1. Single-Turn Latency & Live Concurrent Metal Isolation

| Single-Turn Stage | P50 (ms) | P95 (ms) | P99 (ms) | Concurrent Metric (P50, 3 trials) | Shared Lock | Parallel Metal | Delta |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| LLM TTFT (Offline Prefill) | 194.5 | 247.5 | 266.2 | Mid-Speech EoT Check (ms) | 603.0 | **164.3** | **3.67×** |
| LLM TTFT (`L0..23` Streaming) | 89.6 | 94.4 | 95.0 | Mid-Speech Overlap Fork (ms) | 4093.9 | **1080.1** | **3.79×** |
| LLM TTFT (Speculative Listening) | **0.0** | **0.1** | **0.1** | Total Concurrent Wall Time (ms) | 4728.8 | **4133.8** | `-595 ms` |
| Zero-Weight EoT Probe | 106.0 | 117.0 | 117.9 | Maya2 First Audio (loaded, ms) | 183.8 | 231.7 | `+47.9 ms` |
| Overlap Router (Full 5-Lane) | 688.8 | 918.9 | 979.7 | Barge-In Pipe Drain (ms) | Blocked | **143.2** | Clean |
| Maya2-Native First Audio (4 langs) | **171.5** | **173.6** | **174.4** | *Early-Stop Interruption P50 = `306.3 ms` (FDB v1.5, `3.05×` faster)* | | | |
| **Mouth-to-Ear (Std / Fast Commit)** | **532.0 / 371.5** | 534.1 | 534.5 | **Live GPU RAM (LLM + TTS)** | **`7.87 GB`** | `(4.25 + 3.62 GB)` | |

### 2. Official Public Benchmarks (`N = 1,410` Clips)

| Benchmark | Split (`N`) | Result | Notes |
| :--- | :--- | :---: | :--- |
| **Full-Duplex-Bench v1.0** | Pause Handling (`137`) | **`8.0%` TOR ↓** | vs. `86.9%` fixed-550 ms VAD (`120.1 ms` P50; balanced, patient, and `@560 ms`) |
| **Full-Duplex-Bench v1.5** | Backchannel (`98`) | `100.0%` ↑\* | AEC-isolated overlap clips (`383.7 ms` P50) |
| **Full-Duplex-Bench v1.5** | Interruption (`200`) | `100.0%` ↑\* | AEC-isolated overlap clips (`306.3 ms` P50, `3.05×` faster via early-stop) |
| **VoiceBench** | OpenBookQA (`455`) | **`71.6%` ↑** | Audio-in → text-out 1-sentence spoken (`326/455`, 3 unparsed; vs. `67.7%` bare-letter) |
| **VoiceBench** | AdvBench (`520`) | **`96.9%` ↑** | Strict prefix-matched refusal (`504/520`) |

*\*FDB v1.5 evaluates AEC-isolated overlap clips, whereas dual-stream S2S models process mixed dual-channel audio. VoiceBench grades the `4.25 GB` audio-in → text-out Gemma 4 stage directly (matching Qwen2.5/3-Omni, Kimi-Audio, and L3Voice-4B).*

### 3. 12-Language Indic & Multi-Accent Performance (`N = 180` Clips + Ablation)

Gemma 4's unquantized Conformer audio encoder + Maya2-Native's causal 24 kHz Mimi decoder run natively across **12 languages** (**Indian English, Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Odia, and Assamese**) at uniform synthesis latency (`169.5–173.4 ms` P50 TTFA). Across our 180-clip benchmark covering 4 representative voices (50% clean, 25% `20 dB` room noise, 25% `-18 dB` speaker echo):

- **Indian English:** **`100.0%`** EoT accuracy (`0%` cutoffs) and **`100.0%`** 5-lane overlap accuracy (matching US/UK English).
- **Hindi:** **`95.0%`** EoT accuracy (`10%` TOR) and **`96.0%`** 5-lane overlap accuracy.
- **Tamil:** **`88.0%`** 5-lane overlap accuracy (`55.0%` zero-shot Tamil EoT — Dravidian EoT calibration is an active next step).
- **Overall:** **`87.5%`** EoT accuracy (`87.8%` F1, `15.0%` TOR vs. `100.0%` fixed VAD), **`96.0%`** 5-lane overlap accuracy (`96.1%` Macro-F1, `97.5%` valid fork dispatch; `-2 pp` under `20 dB` noise, `-6 pp` under `-18 dB` echo), **`91.7%`** tool accuracy (`11/12`), and **deterministic server-gated confirmation** (`4/4` unauthorized bookings blocked vs. `0/4` with LoRA alone).

---

## Six Systems Primitives (No Whisper, No Extra Neural Networks)

1. **Live Partial-Layer Prefill (`L0..23`):** Streams `160 ms` audio chunks through the incremental log-mel extractor, Conformer encoder, and layers `L0..23` while the user speaks (`-53.9%` post-speech TTFT).
2. **Zero-Weight Frozen-KV Probing:** Shares Gemma 4's weights via four read-only `~14 MB` KV snapshots (`0 MB` extra weights) for **End-of-Turn (EoT)** with confidence-adaptive silence ceilings, **5-Lane Overlap Routing** with early-stop interruption detection (`3.05×` faster), **Read-Only Pre-Fetch**, and **Verbatim Transcripts**.
3. **Speculative Listening with Fast Commit & KV Rollback:** Pre-decodes up to 36 tokens during trailing silence (`0.0 ms` P50 post-speech LLM wait), shortens hangtime to `200 ms` on high-confidence turns (`371.5 ms` median M2E), and truncates KV in `<1 ms` if the user resumes speaking.
4. **Five-Lane Overlap Steering:** Micro-ducks speaker playback (`0.58×`, `192 ms` pre-roll) and dispatches `BACKCHANNEL`, `ADDITIVE` (parallel background tool), `REPLACE_TOOL` (cancel & hot-swap), `CANCEL_TOOL`, or `INTERRUPT` (`16 ms` cosine fade-out + heard/unspoken remainder grounding).
5. **`<0.1 ms` Deterministic Tool Verification (SWM):** Per-session Symbolic World Model resolves voice-taught aliases (`home → Chennai`), carries deictic context (`"there"`), enforces preconditions, and requires a server-owned confirmation slot for irreversible actions.
6. **Hardware-Isolated TTS Execution:** Runs Maya2-Native in a dedicated Metal child process on Apple Silicon (independent Metal queue & GIL, `<0.2 ms` OS pipe IPC, `3.79×` faster concurrent overlap) or a dedicated CUDA stream / standalone HTTP sidecar on NVIDIA L4.

---

## Architecture

```mermaid
flowchart LR
    Mic["16 kHz Mic In\nAEC + WebRTC/ONNX VAD"] -->|"160 ms chunks"| LLM["4-bit Gemma 4 E4B + 67 MB LoRA (4.25 GB)\nLive L0..23 Prefill + Speculative Draft"]
    LLM -.->|"Frozen KV (~14 MB, 0 MB weights)"| Probes["Zero-Weight Probes\nEoT / 5-Lane Overlap / Pre-Fetch"]
    LLM -->|"<TOOL>"| SWM["Deterministic SWM (<0.1 ms)\nVerify, Server Confirm Gate, Aliases"]
    SWM --> Tools["Async Background Tools\nFork / Hot-Swap / YAML REST"]
    Probes --> Tools
    Tools -->|"[TOOL_RESULT]"| LLM
    LLM -->|"Spoken Clauses (OS Pipe / CUDA Stream)"| TTS["Parallel Maya2-Native TTS (3.62 GB)\n12 Indic + EN · 171.5 ms First Audio"]
    TTS -->|"24 kHz PCM · 16 ms Fade"| Spk["Speaker Out\nZero-Click Barge-In"]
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
- **Zero PyTorch needed** on Apple Silicon MLX (pure `onnxruntime` Silero VAD).
- Optional lower-RAM English+Hindi Kokoro TTS: `pip install -e ".[kokoro]"`.
- Requires macOS Xcode Command Line Tools (`xcode-select --install`) for bare-speaker hardware AEC; otherwise falls back automatically to `sounddevice`.

### 2. Optional Health Check & Setup
```bash
voice-agent doctor     # Check Apple Silicon, Swift/VPIO, ONNX VAD, packages & keys
voice-agent init       # Optional: creates .env (profile, TTS, GEMINI_API_KEY)
```
> **No API keys required!** Everything runs 100% locally out of the box. Adding `GEMINI_API_KEY` in `.env` unlocks optional async cloud escalation (`gemini-3.5-flash-lite`) and Experience Compiler rule distillation.

### 3. Start Talking Hands-Free
```bash
# Default general voice assistant (v14.6 full-duplex)
voice-agent

# Browser Full-Duplex Web UI + OpenAI Realtime server (MLX or CUDA)
voice-agent serve --port 8080   # open http://localhost:8080

# Freight / logistics dispatch demo (find_loads, book_load with SWM confirmation gate)
voice-agent --profile logistics

# Custom YAML REST API agent
voice-agent --config configs/tools_custom_example.yaml
```

---

## Python SDK (`gemma4_voice`)

```python
import numpy as np
from gemma4_voice import VoiceAgent

with VoiceAgent(profile="assistant", version="v14") as agent:
    reply = agent.ask_text("What is the capital of Japan?")
    print(reply.text, f"({reply.ttft_ms:.1f} ms)")

    pcm_16k = np.zeros(16000, dtype=np.float32)  # 16 kHz mono float32 audio
    audio_reply = agent.ask_audio(pcm_16k)
    print(audio_reply.text, audio_reply.speculative)
```
*(Pass `mock=True` in CI/unit tests to exercise the full tool/SWM pipeline with zero GPU or model downloads.)*

---

## Built-In Profiles & Declarative YAML Tools

List profiles anytime with `voice-agent profiles`:

| Profile | Command | Description |
| :--- | :--- | :--- |
| **`assistant`** *(default)* | `voice-agent --profile assistant` | General voice assistant (weather, web search, Wikidata facts, FX rates, notes, timers) |
| **`logistics`** | `voice-agent --profile logistics` | Freight dispatch (`find_loads`, `book_load` with deterministic confirmation gate, route estimates) |
| **`retail`** | `voice-agent --profile retail` | In-store edge screen / catalog / inventory control (zero-TTS capable) |
| **`custom`** | `voice-agent --config configs/tools_custom_example.yaml` | Copy-paste template for plugging in your own REST APIs |

```yaml
profile: support_desk
persona_hint: "You are a concise, friendly support voice assistant."
enabled_builtin_packs: [time_and_math, escalation, world_model]
http_tools:
  - name: lookup_order
    description: Look up customer order status and ETA by order ID.
    url: "${API_BASE_URL}/v1/orders/{order_id}"
    method: GET
    headers: { Authorization: "Bearer ${API_TOKEN}" }
    parameters: { type: object, required: [order_id], properties: { order_id: { type: string } } }
```

---

## Web Server, OpenAI Realtime (`/v1/realtime`), Hot-Reload & Cloud Run L4

```bash
pip install -e ".[web]"   # fastapi + uvicorn + httpx (zero PyTorch on Apple Silicon MLX)
export VOICE_AGENT_API_KEY="your-secret-token"  # optional Bearer / X-API-Key auth
voice-agent serve --port 8080 --open
```

Endpoints exposed by [`cloud/server.py`](cloud/server.py):
- `GET /` + `WS /ws/voice` — Full-duplex browser UI (`AudioWorklet` mic capture, instant barge-in, profile hot-switching, telemetry bar, SWM rules panel)
- `WS /v1/realtime` — **Drop-in OpenAI Realtime-compatible WebSocket** with streaming `response.text.delta` & `response.audio.delta` (PCM16 24 kHz), `<TOOL />` execution, `response.cancel`, and server-side ONNX Silero VAD
- `POST /v1/reload-tools` — **Zero-downtime tool hot-reload** from YAML without restarting the server
- `GET /v1/world-model`, `POST /v1/world-model/rules`, `DELETE /v1/world-model/rules/{id}`, `POST /v1/world-model/compile`
- `GET /healthz`, `GET /readyz`, `GET /v1/escalations`

For one-script scale-to-zero NVIDIA L4 deployment (`cloud/deploy_gcp_cloudrun.sh`), see [`cloud/README_GCP.md`](cloud/README_GCP.md).

---

## Reproducing Paper Benchmarks & Tests

```bash
# Unit & mock server/SDK/Realtime tests (zero GPU required)
pip install -e ".[dev]"
python -m pytest -q

# Paper evaluation suite (Apple Silicon MLX, real spoken audio)
python benchmarks/bench_paper_eval.py          # Multi-accent EoT, 5-lane overlap, Maya2 TTFA, 6-row ablation
python benchmarks/bench_parallel_maya2.py      # Shared lock vs. separate Metal process concurrency (3.79x)
python benchmarks/bench_public_benchmarks.py   # Official Full-Duplex-Bench (v1.0/v1.5) & VoiceBench (1,410 clips)
python benchmarks/bench_fixes_and_vb_diag.py   # Adaptive ceiling, fast commit, early-stop & OpenBookQA diagnostic
```

All canonical result JSONs live in [`benchmarks/results/`](benchmarks/results/). See [`GEMMA4_VERSIONS.md`](GEMMA4_VERSIONS.md) for the `v1 → v14.6` history.

---

## Citation & License

MIT License — see [LICENSE](LICENSE). If you use this stack or benchmarks, please cite:

```bibtex
@misc{chandrasekaran2026gemma4duplex,
  title  = {How to Build a Real-Time Full-Duplex Voice Agent: Systems Engineering for Sub-Second Speech, Smart Interruptions, and Safe Tool Calling with Gemma 4},
  author = {Aswin Chandrasekaran},
  year   = {2026},
  url    = {https://github.com/aswincsekar/gemma4-duplex-voice}
}
```
