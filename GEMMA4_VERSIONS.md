# Gemma 4 E4B Streaming Full-Duplex Voice Agent — Major Releases (`v1.0` → `v10.0`)

Every major milestone is preserved and runnable side-by-side via `--version v1|v2|v3|v4|v5|v6|v7|v8|v9|v10` so you can audition and compare them directly on your Apple M5 Pro.

---

## 1. Quick-Start Commands (Try Every Major Version)

```bash
# List all 10 major versions and their features
python live_gemma4_streaming_duplex.py --list_versions

# v1.0.0 — Streaming Core (baseline causal Conformer + L0..23 prefill + mmap PLE + stock Kokoro)
python live_gemma4_streaming_duplex.py --version v1

# v2.0.0 — Fast Conversationalist (+ adaptive endpointing, soft backchannel ducking, natural dialogue, memory)
python live_gemma4_streaming_duplex.py --version v2

# v3.0.0 — Studio Voice DSP (+ SineGen neural phase continuity, neural F0 pitch/variance, voice blending, mastering, live adjust_voice)
python live_gemma4_streaming_duplex.py --version v3 --voice_preset studio_warm

# v4.0.0 — Full-Duplex Agent Orchestrator (+ parallel compare_topics, spawn_agent, proactive reminders, priority queue)
python live_gemma4_streaming_duplex.py --version v4

# v5.0.0 — Adaptive Prosody & Agent Pipeline (+ 2.76x faster sub-clause streaming TTS, dynamic prosody + chimes, instant-tool fastpath, agent_pipeline)
python live_gemma4_streaming_duplex.py --version v5 --save_session

# v6.0.0 — Natural Dialogue & Svara Neural Indic TTS (19-language 4-bit MLX Svara-TTS + overhauled natural dialogue)
python live_gemma4_streaming_duplex.py --version v6 --preload_indic --save_session

# v7.0.0 — Maya2-Native Mimi Streaming & Conversational Indic (180 ms TTFA, RTF 0.44, 12 languages, 20 personas)
python live_gemma4_streaming_duplex.py --version v7 --maya_all --save_session

# v8.0.0 — Smart Follow-Up Dialogue & Grounded Tool Mastery (single-RTT predecessor history in world_fact, empty-promise tool rescue, Maya2 Mimi streaming)
python live_gemma4_streaming_duplex.py --version v8 --save_session

# v9.0.0 — Human Voice-Call Persona & Natural Dialogue (structured spoken tool facts, dual-temperature decoding 0.18 JSON / 0.58 speech + top_p=0.90, compact persona-first call prompt, turn-to-turn anti-repetition hold-cue & opener variety)
python live_gemma4_streaming_duplex.py --version v9

# v10.0.0 — Spoken-Dialogue LoRA & Hard Logit Guards (DEFAULT: L4-trained rank-16 EN/TA/HI voice-call LoRA auto-loaded in native MLX, 489-token compact prompt [-75% vs v8], hard logit-level <TOOL> masking on proactive briefings, universal search fallback — 30/30 [100%] on eval_voice_agent.py!)
python live_gemma4_streaming_duplex.py
```

### Voice Studio Presets, Pitch/Phase Controls & Language Locks (`v3+`)

```bash
# Try curated studio voice presets
python live_gemma4_streaming_duplex.py --version v5 --voice_preset studio_warm   # warm, natural female (af_heart, -0.3st)
python live_gemma4_streaming_duplex.py --version v5 --voice_preset crisp_pro     # blended male pro (am_echo:0.55+am_michael:0.45)
python live_gemma4_streaming_duplex.py --version v5 --voice_preset deep_calm     # resonant calm (am_fenrir:0.60+am_michael:0.40, -1.5st)
python live_gemma4_streaming_duplex.py --version v5 --voice_preset expressive    # lively intonation (af_heart, +0.4st, var=1.24)

# Custom neural pitch, expressiveness, pace, and timbre blend
python live_gemma4_streaming_duplex.py --version v5 \
  --voice_blend "am_echo:0.60+am_michael:0.40" \
  --pitch_semitones -1.2 --pitch_variance 1.15 --speed 1.06

# A/B test SineGen phase continuity OFF vs ON
python live_gemma4_streaming_duplex.py --version v5 --no_phase_control

# Strict language locks (eliminates Indic script drift during Hindi/Tamil speech)
python live_gemma4_streaming_duplex.py --version v5 --lang hi   # Hindi (Kokoro hf_alpha, 0 MB extra VRAM)
python live_gemma4_streaming_duplex.py --version v5 --lang ta   # Tamil (macOS offline Vani + strict தமிழ் lock)
python live_gemma4_streaming_duplex.py --version v5 --lang auto # Auto-detect EN / HI / TA
```

### Live Spoken Voice & Background Agent Commands to Try (`v4` / `v5`)

- **Live Voice Tuning (`v3+`)**: *"Lower your pitch a bit and speak slightly slower"*, *"Switch to crisp pro voice"*, *"Be more expressive"*, *"Reset your voice"*
- **Parallel Multi-Agent Comparison (`v4+`)**: *"In the background, compare the weather in Tokyo, Paris, and Pune."*
- **Proactive Countdown Reminders (`v4+`)**: *"Remind me in 15 seconds to check my tea."* (chimes in with a warm studio bell in `v5`!)
- **Multi-Step Background Pipeline (`v5`)**: *"Run a multi-step background pipeline on SpaceX Starship with facts and latest news."*
- **Agent Supervision (`v4+`)**: *"What background agents are running?"*, *"Cancel the battery research agent"*, *"Actually check Mumbai instead."*

---

## 2. Audition Pre-Generated Voice Quality Samples

Seven 24 kHz WAV samples were rendered on your M5 Pro in `artifacts/gemma4_versions_samples/`:

```bash
afplay artifacts/gemma4_versions_samples/v1_stock_default.wav          # v1/v2 stock Kokoro (-25.5 dBFS)
afplay artifacts/gemma4_versions_samples/v3_studio_warm.wav            # v3+ studio_warm (-20.5 dBFS, -120 dB seam)
afplay artifacts/gemma4_versions_samples/v3_crisp_pro_blend.wav        # v3+ blended am_echo+am_michael
afplay artifacts/gemma4_versions_samples/v3_deep_calm.wav              # v3+ blended am_fenrir+am_michael (-1.5 st)
afplay artifacts/gemma4_versions_samples/v3_expressive.wav             # v3+ expressive prosody (var=1.24)
afplay artifacts/gemma4_versions_samples/v3_hindi_studio.wav           # v3+ legacy Hindi Kokoro (hf_alpha) — compare vs v6!
afplay artifacts/gemma4_versions_samples/v5_adaptive_prosody_chime.wav # v5 proactive chimes + dynamic prosody + sub-clause streaming
afplay artifacts/gemma4_versions_samples/v6_svara_hindi.wav            # v6 Svara-TTS 4-bit MLX Neural Hindi (24 kHz)
afplay artifacts/gemma4_versions_samples/v6_svara_tamil.wav            # v6 Svara-TTS 4-bit MLX Neural Tamil (24 kHz)
afplay artifacts/gemma4_versions_samples/v6_svara_punjabi.wav          # v6 Svara-TTS 4-bit MLX Neural Punjabi (24 kHz)
afplay artifacts/gemma4_versions_samples/v6_svara_telugu.wav           # v6 Svara-TTS 4-bit MLX Neural Telugu (24 kHz)
afplay artifacts/gemma4_versions_samples/v6_svara_english_in.wav       # v6 Svara-TTS 4-bit MLX Indian English (24 kHz)
afplay artifacts/gemma4_versions_samples/v7_maya2_tamil_kayal.wav      # v7 Maya2-Native Mimi Tamil (Kayal, 188ms TTFA, RTF 0.44!)
afplay artifacts/gemma4_versions_samples/v7_maya2_hindi_vrinda.wav     # v7 Maya2-Native Mimi Hindi Female (Vrinda, 188ms TTFA, RTF 0.45!)
afplay artifacts/gemma4_versions_samples/v7_maya2_hindi_ritvik.wav     # v7 Maya2-Native Mimi Hindi Male (Ritvik, 180ms TTFA, RTF 0.43!)
afplay artifacts/gemma4_versions_samples/v7_maya2_english_ahana.wav    # v7 Maya2-Native Mimi Indian English Female (Ahana, 178ms TTFA!)
afplay artifacts/gemma4_versions_samples/v7_maya2_english_siddhant.wav # v7 Maya2-Native Mimi Indian English Male (Siddhant, 187ms TTFA!)
```

---

## 3. Measured M5 Pro Benchmark Comparison (`v1.0` → `v5.0`)

All metrics below were measured end-to-end on Apple M5 Pro (`artifacts/gemma4_versions_bench.json`, BF16 lossless `audio_tower`, `mmap_ple=True`, vision stripped, `127/127` pytest passing):

| Version | Codename | Endpointing (min–default) | CEO Live Lookup (`world_fact`) | Filler Suppressed (`<=110ms` hit) | Live `adjust_voice` | Parallel `compare_topics` | Proactive `set_reminder` | Multi-Step `agent_pipeline` | MLX GPU / RSS |
|---|---|---|---|---|---|---|---|---|---|
| **`v1`** | Streaming Core | 520 ms fixed | **59.3 ms** (`Sam Altman` ✅) | — | — | — | — | — | 3.14 GB / 2.09 GB |
| **`v2`** | Fast Conversationalist | 340–420 ms adaptive | **59.2 ms** (`Sam Altman` ✅) | — | — | — | — | — | 3.15 GB / 2.08 GB |
| **`v3`** | Studio Voice DSP | 320–400 ms adaptive | **57.4 ms** (`Sam Altman` ✅) | — | **✅** (`-0.3→-1.8st`, `1.04→0.90x`) | — | — | — | 3.17 GB / 2.07 GB |
| **`v4`** | Full-Duplex Agent Orchestrator | 320–380 ms adaptive | **56.4 ms** (`Sam Altman` ✅) | — | **✅** (`-0.3→-1.8st`, `1.04→0.90x`) | **✅** (`1.93s` parallel Tokyo+Pune) | **✅** (`3.01s` proactive) | — | 3.20 GB / 1.23 GB |
| **`v5`** | Adaptive Prosody & Agent Pipeline | **300–360 ms** adaptive | **60.7 ms** (`Sam Altman` ✅) | **✅** (0 filler!) | **✅** (`-0.3→-1.8st`, `1.04→0.90x`) | **✅** (`0.46s` parallel Tokyo+Pune) | **✅** (`3.01s` chime+alert) | **✅** (`1.36s` facts+news) | **3.23 GB / 0.95 GB** |
| **`v6`** | Natural Dialogue & Svara Neural Indic TTS | **300–360 ms** adaptive | **64 ms** varied natural phrasing ✅ | **✅** (0 filler!) | **✅** | **✅** | **✅** (chime+alert) | **✅** + **19-lang Svara MLX** (`573–758ms` TTFA, RTF `1.24`) | **5.03 GB / 1.23 GB** |
| **`v7`** | Maya2-Native Mimi Streaming & Conversational Indic | **300–360 ms** adaptive | **64 ms** varied natural phrasing ✅ | **✅** (0 filler!) | **✅** | **✅** | **✅** (chime+alert) | **✅** + **12-lang Maya2 Mimi MLX** (**`178–188ms` TTFA**, **RTF `0.43–0.45`**) | **6.52 GB / 1.45 GB** |
| **`v8`** *(default)* | Smart Follow-Up Dialogue & Grounded Tool Mastery | **300–360 ms** adaptive | **50–205 ms** + **predecessor history** ✅ | **✅** (0 filler!) | **✅** | **✅** | **✅** (chime+alert) | **✅** + Maya2 Mimi + **anti-echo / follow-up pronoun resolution / empty-promise rescue** | **6.6 GB / 0.8 GB** |

### Voice DSP & Streaming Audio Benchmarks (`voice_dsp_engine.py`)

| Metric | Baseline (`v1/v2` Stock) | Studio DSP (`v3/v4`) | Flagship Streaming (`v5`) |
|---|---|---|---|
| **Clause Boundary Seam Jump** | `-87.1 dB` (random SineGen phase) | **`-120.0 dB`** (SineGen phase carry + C0/C1 stitch) | **`-120.0 dB`** across all sub-clauses |
| **Long-Sentence Time-To-First-Audio (TTFA)** | `1,168 ms` | `1,168 ms` | **`422 ms` (`2.76×` faster)** across 3 sub-clauses |
| **Barge-In Playback Frame Granularity** | Full clause | Full clause | **`40 ms` micro-frames** (`960` samples) |
| **Neural F0 Pitch Control (Formant-Preserving)** | None | **`-2.0 st` → `184.6 Hz`**, **`0.0 st` → `195.1 Hz`**, **`+2.0 st` → `222.2 Hz`** | + dynamic per-clause emotion/intent prosody & user pace mirroring |
| **Broadcast Loudness (Active RMS)** | `-25.5 dBFS` (quiet) | **`-20.5 dBFS`** (consistent across all presets & Hindi) | **`-20.6 dBFS`** + soft studio chimes for reminders/agents |
| **Vocoder Speed (RTF)** | `0.130` (`7.7×` real-time) | `0.135` (`7.4×` real-time) | `0.135` (`7.4×` real-time) |

---

## 4. Key Architecture Files

- `gemma4_streaming_engine.py` — Causal streaming USM Conformer (`cos=0.999999`), `L0..23` streaming prefill (`-43%` compute), zero-copy `MmapQuantizedPLE` (`-1.58 GB` GPU RAM), vision stripping (`-336 MB`).
- `gemma4_versions.py` — Version registry (`v1.0.0` through `v5.0.0`).
- `voice_dsp_engine.py` — `StudioKokoroVoiceEngine` (native `SineGen` harmonic phase continuity, zero-repeat C0/C1 cross-correlation phase stitching, native `F0_pred` neural pitch & variance control, speaker blending, `BroadcastMasteringChain`, `v5` dynamic prosody, proactive chimes, and sub-clause streaming).
- `agents/bg_orchestrator.py` — `BackgroundAgentOrchestrator`, `ProactiveDeliveryQueue`, parallel `compare_topics`, proactive `set_reminder`, `spawn_agent`, `agent_status`, `cancel_agent`, and `v5` multi-step `agent_pipeline`.
- `agents/real_tools.py` — Live `world_fact` (Wikidata + Wikipedia section-0 infobox + corporate CEO disambiguation + persistent SQLite cache `artifacts/world_facts_cache.sqlite`) & live `latest_news` (Google News RSS).
- `live_gemma4_streaming_duplex.py` — Full-duplex live runner (Apple VPIO hardware AEC + calibration + `sounddevice` fallback, `--benchmark`, `--self_test`, `--save_session`).
- `bench_gemma4_versions.py` — Reproducible `v1`–`v5` benchmark & WAV sample generator.
- `tests/test_gemma4_streaming.py` — Unit tests (`13` dedicated Gemma 4 v1–v5 tests; `127/127` full repo suite passing).
