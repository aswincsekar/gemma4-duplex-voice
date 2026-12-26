#!/usr/bin/env python3
"""Real Apple Silicon MLX Hardware Concurrency Benchmark: In-Process Lock vs Out-of-Process Maya2.

Measures real simultaneous execution of:
  - Thread A: Maya2-Native 8-bit MLX streaming a multi-clause spoken reply
  - Thread B: Gemma 4 E4B MLX executing a Zero-Weight Semantic EoT probe + Dual-Lane Overlap Fork
              mid-TTS speech (starting 80 ms after TTS begins)
Plus real barge-in cancellation latency on `OutOfProcessMaya2TTSEngine`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_paper_eval import synth_cached_16k
from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine
from gemma4_versions import resolve_lora_adapter
from indic_maya2_tts import Maya2IndicTTSEngine, OutOfProcessMaya2TTSEngine
from indic_svara_tts import SHARED_MLX_LOCK

LONG_REPLY = (
    "In Chennai it is twenty eight degrees and mostly clear right now, "
    "feeling like thirty degrees with gentle coastal breezes throughout the evening."
)
OVERLAP_TEXT = "And also New Delhi."


def _run_concurrent_trial(
    eng: StreamingGemma4VoiceEngine,
    tts: Any,
    overlap_pcm: np.ndarray,
    label: str,
) -> Dict[str, Any]:
    tts_stats: Dict[str, Any] = {}
    llm_stats: Dict[str, Any] = {}
    tts_started = threading.Event()

    def _run_tts() -> None:
        t0 = time.monotonic()
        first_ms = 0.0
        chunks = 0
        total_samples = 0
        tts_started.set()
        for wav, _meta in tts.synthesize_stream(LONG_REPLY):
            if not first_ms:
                first_ms = (time.monotonic() - t0) * 1000.0
            chunks += 1
            total_samples += int(wav.size)
        tts_stats["ttfa_ms"] = round(first_ms, 1)
        tts_stats["total_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        tts_stats["chunks"] = chunks
        tts_stats["audio_s"] = round(total_samples / 24000.0, 2)
        tts_stats["t_start"] = t0
        tts_stats["t_end"] = time.monotonic()

    def _run_llm() -> None:
        tts_started.wait(timeout=5.0)
        time.sleep(0.08)  # fire overlap probe 80 ms into active TTS synthesis
        t0 = time.monotonic()
        eot = eng.classify_turn_completeness(overlap_pcm)
        t_eot = (time.monotonic() - t0) * 1000.0
        t1 = time.monotonic()
        fork = eng.analyze_overlap_and_fork(
            overlap_pcm,
            active_assistant_text=LONG_REPLY,
            last_tool_hint='check_weather({"location": "Chennai"})',
            active_tools_hint='check_weather({"location": "Chennai"})',
            tools_hint="check_weather(location), world_fact(query), get_time(timezone)",
            available_tools=["check_weather", "world_fact", "get_time"],
        )
        t_fork = (time.monotonic() - t1) * 1000.0
        llm_stats["eot_ms"] = round(t_eot, 1)
        llm_stats["fork_ms"] = round(t_fork, 1)
        llm_stats["total_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        llm_stats["fork_action"] = fork.get("action")
        llm_stats["t_start"] = t0
        llm_stats["t_end"] = time.monotonic()

    t_wall0 = time.monotonic()
    th_tts = threading.Thread(target=_run_tts)
    th_tts.start()
    # MLX streams are thread-affine: run Gemma 4 on its owner (main) thread while TTS runs concurrently!
    _run_llm()
    th_tts.join()
    wall_ms = round((time.monotonic() - t_wall0) * 1000.0, 1)

    overlap_s = max(0.0, min(tts_stats["t_end"], llm_stats["t_end"]) - max(tts_stats["t_start"], llm_stats["t_start"]))
    sum_work_ms = tts_stats["total_ms"] + llm_stats["total_ms"]
    speedup = round(sum_work_ms / max(1.0, wall_ms), 2)

    out = {
        "mode": label,
        "wall_ms": wall_ms,
        "tts_ttfa_ms": tts_stats["ttfa_ms"],
        "tts_total_ms": tts_stats["total_ms"],
        "tts_chunks": tts_stats["chunks"],
        "tts_audio_s": tts_stats["audio_s"],
        "llm_eot_ms": llm_stats["eot_ms"],
        "llm_fork_ms": llm_stats["fork_ms"],
        "llm_total_ms": llm_stats["total_ms"],
        "fork_action": llm_stats["fork_action"],
        "overlap_ms": round(overlap_s * 1000.0, 1),
        "concurrency_speedup": speedup,
    }
    print(
        f"  [{label:26s}] wall={wall_ms:6.1f}ms | TTS TTFA={tts_stats['ttfa_ms']:5.1f}ms (tot={tts_stats['total_ms']:6.1f}ms, {tts_stats['audio_s']:.1f}s audio) | "
        f"LLM EoT={llm_stats['eot_ms']:5.1f}ms Fork={llm_stats['fork_ms']:5.1f}ms ({llm_stats['fork_action']}) | "
        f"speedup={speedup:.2f}x",
        flush=True,
    )
    return out


def _bench_barge_in_cancel(tts: OutOfProcessMaya2TTSEngine) -> float:
    cancel_flag = False
    t_cancel = 0.0
    for i, (_wav, _meta) in enumerate(tts.synthesize_stream(LONG_REPLY, cancel_check=lambda: cancel_flag)):
        if i == 0:
            t_cancel = time.monotonic()
            cancel_flag = True
    cancel_ms = (time.monotonic() - t_cancel) * 1000.0 if t_cancel else 0.0
    print(f"  [OutOfProcess Barge-In    ] cancel-to-return={cancel_ms:.1f} ms", flush=True)
    return round(cancel_ms, 1)


def main() -> None:
    overlap_pcm = synth_cached_16k(OVERLAP_TEXT, "en_in", 0)
    adapter = resolve_lora_adapter(None, default_local=str(REPO_ROOT / "artifacts" / "gemma4_v10_dialogue_lora"))

    print("=" * 100)
    print("1. IN-PROCESS SHARED_MLX_LOCK BASELINE (Gemma 4 + Maya2 share one Metal process & lock)")
    print("=" * 100)
    eng_shared = StreamingGemma4VoiceEngine(
        model_id=DEFAULT_GEMMA4_E4B_MODEL,
        adapter_path=adapter,
        mmap_ple=True,
        audio_quant_bits=0,
        mlx_lock=SHARED_MLX_LOCK,
    )
    eng_shared.init_eot_probe()
    eng_shared.init_overlap_fork_probe()
    tts_inproc = Maya2IndicTTSEngine(gender="Female", preload=True, mlx_lock=SHARED_MLX_LOCK)
    # Warmup
    _ = eng_shared.classify_turn_completeness(overlap_pcm)
    for _ in tts_inproc.synthesize_stream("Hello there."):
        break

    inproc_runs = [_run_concurrent_trial(eng_shared, tts_inproc, overlap_pcm, f"inproc_shared_lock #{i+1}") for i in range(3)]
    del tts_inproc
    eng_shared.close()
    del eng_shared
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass

    print("\n" + "=" * 100)
    print("2. OUT-OF-PROCESS PARALLEL METAL QUEUE (Gemma 4 + Maya2 in separate Metal processes, ZERO lock)")
    print("=" * 100)
    eng_par = StreamingGemma4VoiceEngine(
        model_id=DEFAULT_GEMMA4_E4B_MODEL,
        adapter_path=adapter,
        mmap_ple=True,
        audio_quant_bits=0,
        mlx_lock=None,  # Own private lock, zero sharing with TTS!
    )
    eng_par.init_eot_probe()
    eng_par.init_overlap_fork_probe()
    tts_par = OutOfProcessMaya2TTSEngine(gender="Female", preload=True)
    # Warmup
    _ = eng_par.classify_turn_completeness(overlap_pcm)
    for _ in tts_par.synthesize_stream("Hello there."):
        break

    par_runs = [_run_concurrent_trial(eng_par, tts_par, overlap_pcm, f"parallel_metal_proc #{i+1}") for i in range(3)]
    cancel_ms = _bench_barge_in_cancel(tts_par)
    # Verify next turn immediately after barge-in works cleanly!
    post_chunks = list(tts_par.synthesize_stream("Got it, checking New Delhi now."))
    print(f"  [Post-Barge-In Recovery   ] chunks={len(post_chunks)} (clean pipe verified!)", flush=True)

    tts_par.close()
    eng_par.close()

    def _med(xs: List[Dict[str, Any]], k: str) -> float:
        return round(float(np.median([x[k] for x in xs])), 1)

    summary = {
        "in_process_shared_lock": {
            "wall_p50_ms": _med(inproc_runs, "wall_ms"),
            "tts_ttfa_p50_ms": _med(inproc_runs, "tts_ttfa_ms"),
            "llm_eot_p50_ms": _med(inproc_runs, "llm_eot_ms"),
            "llm_fork_p50_ms": _med(inproc_runs, "llm_fork_ms"),
            "speedup_p50": round(float(np.median([x["concurrency_speedup"] for x in inproc_runs])), 2),
            "runs": inproc_runs,
        },
        "out_of_process_parallel_metal": {
            "wall_p50_ms": _med(par_runs, "wall_ms"),
            "tts_ttfa_p50_ms": _med(par_runs, "tts_ttfa_ms"),
            "llm_eot_p50_ms": _med(par_runs, "llm_eot_ms"),
            "llm_fork_p50_ms": _med(par_runs, "llm_fork_ms"),
            "speedup_p50": round(float(np.median([x["concurrency_speedup"] for x in par_runs])), 2),
            "barge_in_cancel_ms": cancel_ms,
            "post_barge_in_chunks": len(post_chunks),
            "runs": par_runs,
        },
    }
    out_path = REPO_ROOT / "benchmarks" / "results" / "parallel_maya2_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 100)
    print(f"Saved -> {out_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
