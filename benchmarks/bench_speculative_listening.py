"""Reproducible Apple Silicon MLX Benchmark: AR Baseline vs v14 Speculative Listening (arXiv:2611.06982).

Run on any Apple Silicon Mac:
    python benchmarks/bench_speculative_listening.py
    python benchmarks/bench_speculative_listening.py --adapter none   # base Gemma 4 E4B

Measures BOTH regimes on real 16 kHz spoken audio:
  - Regime A (Idle-Window Zero-Pass Commit): drafts during 350 ms trailing silence before endpointing.
  - Regime B (Mid-Sentence Pause + Resume): rolls back KV + Conformer (<0.5 ms), streams part 2,
    and runs lossless single-pass multi-token verification with HypothesisPool.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dialogue_v9 import build_v10_compact_prompt
from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine
from gemma4_versions import resolve_lora_adapter, resolve_version

REGIME_A_CASES = [
    ("Direct QA", "Hi, what is the capital of France?"),
    ("Direct Chat", "Tell me a super quick one-line joke."),
    ("Tool: Weather", "What's the weather in Tokyo right now?"),
    ("Tool: WorldFact", "Who is the current Prime Minister of the United Kingdom?"),
    ("Tool: Time", "What time is it in London?"),
    ("Tool: Reminder", "Set a reminder for thirty seconds to check the oven."),
]

REGIME_B_PAUSE_RESUME_CASES = [
    ("Pause+Resume Weather Tool", "What is the weather in Tokyo", "right now please?"),
    ("Pause+Resume WorldFact Tool", "Who is the current Chief Minister of Tamil Nadu", "at the moment?"),
    ("Pause+Resume Direct QA", "What is the capital of Japan", "can you tell me?"),
    ("Pause+Resume News Tool", "What is the latest news on Apple", "today?"),
]


def synth_16k(text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        aiff = Path(td) / "clip.aiff"
        wav = Path(td) / "clip.wav"
        subprocess.run(["say", "-v", "Samantha", "-r", "195", "-o", str(aiff), text], check=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
            check=True,
        )
        with wave.open(str(wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def stream_audio(eng: StreamingGemma4VoiceEngine, pcm: np.ndarray, chunk_ms: int = 160) -> None:
    step = int(16000 * chunk_ms / 1000)
    for i in range(0, pcm.size, step):
        eng.stream_user_audio_chunk(pcm[i : i + step], min_tokens=4)


def drain_gen(gen):
    try:
        while True:
            next(gen)
    except StopIteration as st:
        return st.value


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark AR vs v14 Speculative Listening on Apple Silicon MLX")
    p.add_argument("--model", default=DEFAULT_GEMMA4_E4B_MODEL)
    p.add_argument("--adapter", default=None, help="LoRA adapter path, HF repo, or 'none'")
    p.add_argument("--idle_budget_ms", type=float, default=350.0, help="Idle drafting budget during trailing silence")
    args = p.parse_args()

    spec = resolve_version("v14")
    eff_adapter = resolve_lora_adapter(args.adapter, default_local=spec.default_adapter_path)
    sys_prompt = build_v10_compact_prompt(lang="en", enable_escalation=False)

    print(f"Loading {args.model} (adapter={eff_adapter})...")
    eng = StreamingGemma4VoiceEngine(model_id=args.model, adapter_path=eff_adapter, system_prompt=sys_prompt)
    print(f"Loaded in {eng.load_time_s:.1f}s\n")

    # Warmup Metal graph
    warm_pcm = synth_16k("Hello there.")
    eng.reset_conversation()
    eng.begin_user_audio_turn()
    stream_audio(eng, warm_pcm)
    _ = drain_gen(eng.finish_user_audio_and_start_reply(max_tokens=30, temperature=0.0))

    print("=" * 105)
    print(f"REGIME A: Idle-Window Silence-Hypothesis Pre-Decoding ({args.idle_budget_ms:.0f} ms idle budget)")
    print("=" * 105)
    ar_ttfts, sl_ttfts, ar_tots, sl_tots = [], [], [], []
    exact_a = 0

    for label, prompt_txt in REGIME_A_CASES:
        pcm = synth_16k(prompt_txt)

        eng.reset_conversation()
        eng.begin_user_audio_turn()
        stream_audio(eng, pcm)
        t0 = time.monotonic()
        ar_res = drain_gen(eng.finish_user_audio_and_start_reply(max_tokens=64, temperature=0.0))
        ar_total_ms = (time.monotonic() - t0) * 1000.0
        ar_ttft_ms = float(ar_res["ttft_ms"])

        eng.reset_conversation()
        eng.begin_user_audio_turn()
        stream_audio(eng, pcm)
        _ = eng.speculative_draft_during_idle(max_draft_tokens=48, budget_ms=args.idle_budget_ms, temperature=0.0)
        t1 = time.monotonic()
        sl_res = drain_gen(eng.finish_user_audio_with_speculative_listening(max_tokens=64, temperature=0.0))
        sl_total_ms = (time.monotonic() - t1) * 1000.0
        sl_ttft_ms = float(sl_res["ttft_ms"])

        exact = ar_res["text"].strip() == sl_res["text"].strip()
        exact_a += int(exact)
        speedup = ar_total_ms / max(0.5, sl_total_ms)
        ar_ttfts.append(ar_ttft_ms)
        sl_ttfts.append(sl_ttft_ms)
        ar_tots.append(ar_total_ms)
        sl_tots.append(sl_total_ms)
        sp = sl_res.get("speculative", {})
        print(
            f"[{label:15s}] exact={str(exact):5s} | TTFT: {ar_ttft_ms:5.1f}ms -> {sl_ttft_ms:4.1f}ms | "
            f"Post-EP Total: {ar_total_ms:6.1f}ms -> {sl_total_ms:5.1f}ms ({speedup:5.1f}x) | "
            f"drafted={sp.get('drafted_tokens', 0):2d}/{ar_res['generated_tokens']:2d} tok, passes={sp.get('post_audio_passes', 0)}"
        )

    print(
        f"\nRegime A Summary: exact={exact_a}/{len(REGIME_A_CASES)} | "
        f"Mean Post-EP TTFT: {np.mean(ar_ttfts):.1f}ms -> {np.mean(sl_ttfts):.1f}ms | "
        f"Mean Post-EP Total: {np.mean(ar_tots):.1f}ms -> {np.mean(sl_tots):.1f}ms "
        f"({np.mean(ar_tots)/max(0.5, np.mean(sl_tots)):.1f}x faster)\n"
    )

    print("=" * 105)
    print("REGIME B: Mid-Sentence Pause + Resume -> Rollback + Single-Pass Multi-Token Verification")
    print("=" * 105)
    b_ar_tots, b_sl_tots, b_mats = [], [], []
    exact_b = 0

    for label, part1, part2 in REGIME_B_PAUSE_RESUME_CASES:
        pcm1 = synth_16k(part1)
        pcm2 = synth_16k(part2)
        sil_gap = np.zeros(int(0.35 * 16000), dtype=np.float32)

        eng.reset_conversation()
        eng.begin_user_audio_turn()
        stream_audio(eng, pcm1)
        stream_audio(eng, sil_gap)
        stream_audio(eng, pcm2)
        t0 = time.monotonic()
        ar_res = drain_gen(eng.finish_user_audio_and_start_reply(max_tokens=64, temperature=0.0))
        ar_total_ms = (time.monotonic() - t0) * 1000.0

        eng.reset_conversation()
        eng.begin_user_audio_turn()
        stream_audio(eng, pcm1)
        stream_audio(eng, sil_gap[: int(0.192 * 16000)])
        _ = eng.speculative_draft_during_idle(max_draft_tokens=48, budget_ms=380.0, temperature=0.0)
        t_rb0 = time.monotonic()
        eng.abort_speculative_draft()
        rb_ms = (time.monotonic() - t_rb0) * 1000.0
        stream_audio(eng, sil_gap[int(0.192 * 16000) :])
        stream_audio(eng, pcm2)
        t1 = time.monotonic()
        sl_res = drain_gen(eng.finish_user_audio_with_speculative_listening(max_tokens=64, temperature=0.0))
        sl_total_ms = (time.monotonic() - t1) * 1000.0

        exact = ar_res["text"].strip() == sl_res["text"].strip()
        exact_b += int(exact)
        speedup = ar_total_ms / max(0.5, sl_total_ms)
        sp = sl_res.get("speculative", {})
        b_ar_tots.append(ar_total_ms)
        b_sl_tots.append(sl_total_ms)
        b_mats.append(float(sp.get("mat", 1.0)))
        print(
            f"[{label:27s}] exact={str(exact):5s} | rb={rb_ms:.2f}ms | "
            f"Post-Audio: {ar_total_ms:6.1f}ms ({ar_res['generated_tokens']:2d} passes) -> "
            f"{sl_total_ms:5.1f}ms ({sp.get('post_audio_passes', 0):2d} passes) | "
            f"speedup={speedup:4.2f}x | #MAT={sp.get('mat', 1.0):.2f} | acc={sp.get('accepted_tokens', 0)}/{sp.get('drafted_tokens', 0)}"
        )

    print(
        f"\nRegime B Summary: exact={exact_b}/{len(REGIME_B_PAUSE_RESUME_CASES)} | "
        f"Mean Post-Audio Total: {np.mean(b_ar_tots):.1f}ms -> {np.mean(b_sl_tots):.1f}ms "
        f"({np.mean(b_ar_tots)/max(0.5, np.mean(b_sl_tots)):.2f}x speedup) | Mean #MAT={np.mean(b_mats):.2f}"
    )
    eng.close()


if __name__ == "__main__":
    main()
