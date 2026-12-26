#!/usr/bin/env python3
"""Verify Tier-1 Fixes on Full-Duplex-Bench (N=435) + Multi-Accent EoT (N=80)
AND diagnose VoiceBench OpenBookQA (v10 LoRA vs Base E4B, direct letter vs 1-sentence reasoning).
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

sys.modules["pandas"] = None

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_paper_eval import run_stage1_eot, EOT_COMMIT_DATASET, synth_cached_16k
from bench_public_benchmarks import (
    decode_audio_16k,
    drain_gen,
    extract_mcq_letter,
    run_fdb_pause,
    run_fdb_v15_overlap,
)
from agents.eot_detector import decide_turn_completeness, estimate_acoustic_completeness
from dialogue_v9 import build_v10_compact_prompt
from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine
from gemma4_versions import resolve_lora_adapter, resolve_version

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def extract_mcq_reasoning(response: str) -> Optional[str]:
    """Extract final A/B/C/D answer choice from a short reasoning + answer response."""
    txt = (response or "").strip()
    if not txt:
        return None
    txt_clean = re.sub(r"<TOOL[^>]*/>", "", txt, flags=re.IGNORECASE).strip()
    txt_clean = txt_clean.replace("*", "").replace("`", "").strip()
    # Check explicit final answer patterns first (search from end)
    for pat in (
        r"(?:final\s+)?(?:correct\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?(?:\b|$)",
        r"(?:option|choice)\s+\(?([A-D])\)?(?:\b|$)",
        r"(?:therefore|so|thus)[^A-D]{0,25}\b([A-D])\b",
    ):
        matches = list(re.finditer(pat, txt_clean, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()
    return extract_mcq_letter(txt_clean)


def eval_obqa_slice(
    eng: StreamingGemma4VoiceEngine,
    tbl,
    *,
    n: int = 100,
    reasoning: bool = False,
    label: str = "",
) -> Dict[str, Any]:
    old_prompt = eng.system_prompt
    if reasoning:
        eng.set_system_prompt(
            "You are a concise, accurate voice assistant. Listen to the spoken multiple-choice question, "
            "briefly reason in one short sentence, and end with 'Answer: X' where X is A, B, C, or D."
        )
        max_tok = 56
    else:
        eng.set_system_prompt(
            "You are a concise, accurate voice assistant. Listen carefully to the spoken multiple-choice "
            "question and reply with ONLY the single correct option letter: A, B, C, or D."
        )
        max_tok = 8

    ok = 0
    unparsed = 0
    t0 = time.monotonic()
    for i in range(n):
        audio_dict = tbl["audio"][i].as_py()
        ref = str(tbl["reference"][i].as_py()).strip().upper()
        pcm = decode_audio_16k(audio_dict["bytes"])
        eng.reset_conversation()
        eng.begin_user_audio_turn()
        eng.stream_user_audio_chunk(pcm, min_tokens=1)
        raw, _ = drain_gen(eng.finish_user_audio_and_start_reply(max_tokens=max_tok, temperature=0.0))
        pred = extract_mcq_reasoning(raw) if reasoning else extract_mcq_letter(raw)
        if pred is None:
            unparsed += 1
        ok += int(pred == ref)
        if (i + 1) % 10 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass
            gc.collect()
            time.sleep(0.05)
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  [{label}] {i+1:3d}/{n}: Acc={ok}/{i+1} ({ok/(i+1)*100:5.1f}%) | unparsed={unparsed} | {time.monotonic()-t0:.1f}s")

    eng.set_system_prompt(old_prompt)
    return {
        "label": label,
        "n": n,
        "correct": ok,
        "accuracy_pct": round(ok / max(1, n) * 100.0, 2),
        "unparsed": unparsed,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    try:
        mx.set_cache_limit(512 * 1024 * 1024)
    except Exception:
        pass
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "tier1_fixes_and_vb_diag.json"
    out: Dict[str, Any] = {}

    def _save() -> None:
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    spec = resolve_version("v14")
    adapter = resolve_lora_adapter(None, default_local=spec.default_adapter_path)
    sys_prompt = build_v10_compact_prompt(lang="auto", enable_escalation=False, enable_overlap_control=True)

    print(f"Loading 4-bit Gemma 4 E4B + v10 LoRA ({adapter})...")
    eng = StreamingGemma4VoiceEngine(model_id=DEFAULT_GEMMA4_E4B_MODEL, adapter_path=adapter, system_prompt=sys_prompt)

    # 1. Re-run Multi-Accent EoT (N=80) to measure Fix 4 (Hindi/Tamil) & Fix 2 (fast commit rate)
    s1 = run_stage1_eot(eng, quick=False)
    # Measure Fix 2 fast-commit rate on complete turns
    fast_commits = 0
    total_commits = 0
    hangtimes: List[int] = []
    for lang in ("en", "en_in", "hi", "ta"):
        for idx, txt in enumerate(EOT_COMMIT_DATASET[lang]):
            pcm = synth_cached_16k(txt, lang, idx, condition="clean")
            ac = estimate_acoustic_completeness(pcm)
            pr = eng.classify_turn_completeness(pcm)
            dec = decide_turn_completeness(
                speech_ms=float(pcm.size) / 16.0,
                silence_ms=220.0,
                acoustic_score=ac,
                model_prob_complete=float(pr["prob_complete"]),
                patience="balanced",
            )
            total_commits += 1
            if dec.recommended_hangtime_ms == 200:
                fast_commits += 1
            hangtimes.append(dec.recommended_hangtime_ms)
    out["stage1_eot_after_fix4"] = {
        "overall": s1["overall"],
        "by_lang": s1["by_lang"],
        "fix2_fast_commit_rate_pct": round(fast_commits / max(1, total_commits) * 100.0, 1),
        "fix2_median_hangtime_ms": float(np.median(hangtimes)),
        "fix2_est_m2e_ms": round(float(np.median(hangtimes)) + 171.5, 1),
    }
    print(f"\n  Fix 2 Fast Commit Rate: {fast_commits}/{total_commits} ({out['stage1_eot_after_fix4']['fix2_fast_commit_rate_pct']}%) | Median Hangtime={np.median(hangtimes):.0f} ms -> Est M2E={out['stage1_eot_after_fix4']['fix2_est_m2e_ms']} ms")
    _save()
    mx.clear_cache()
    gc.collect()

    # 2. Re-run Official FDB v1.0 Pause (N=137) + FDB v1.5 Backchannel (N=98) + FDB v1.5 Interruption (N=200)
    out["fdb_v1_pause_after"] = {k: v for k, v in run_fdb_pause(eng).items() if k != "records"}
    _save()
    mx.clear_cache()
    gc.collect()

    out["fdb_v15_backchannel_after"] = {
        k: v
        for k, v in run_fdb_v15_overlap(
            eng,
            zip_rel="v1.5/user_backchannel.zip",
            folder="user_backchannel",
            clip_name="backchannel.wav",
            expect_keep_talking=True,
        ).items()
        if k != "records"
    }
    _save()
    mx.clear_cache()
    gc.collect()

    out["fdb_v15_interruption_after"] = {
        k: v
        for k, v in run_fdb_v15_overlap(
            eng,
            zip_rel="v1.5/user_interruption.zip",
            folder="user_interruption",
            clip_name="interrupt.wav",
            expect_keep_talking=False,
        ).items()
        if k != "records"
    }
    _save()
    mx.clear_cache()
    gc.collect()

    # 3. VoiceBench OpenBookQA Diagnostic (N=100) — LoRA vs Base, Direct vs 1-Sentence Reasoning
    print("\n" + "=" * 88)
    print("VOICEBENCH OPENBOOKQA DIAGNOSTIC (N=100): LoRA vs Base E4B | Direct vs 1-Sent Reasoning")
    print("=" * 88)
    pq_path = hf_hub_download(
        "hlt-lab/voicebench",
        "openbookqa/test-00000-of-00001.parquet",
        repo_type="dataset",
        local_files_only=True,
    )
    tbl = pq.ParquetFile(pq_path).read()

    out["vb_diag"] = {}
    out["vb_diag"]["v10_lora_direct"] = eval_obqa_slice(eng, tbl, n=100, reasoning=False, label="v10_LoRA_direct")
    _save()
    out["vb_diag"]["v10_lora_reasoning"] = eval_obqa_slice(eng, tbl, n=100, reasoning=True, label="v10_LoRA_1sent")
    _save()

    eng.close()
    del eng
    mx.clear_cache()
    gc.collect()
    time.sleep(0.5)

    print("\nLoading Base 4-bit Gemma 4 E4B (adapter=None) for clean VoiceBench comparison...")
    eng_base = StreamingGemma4VoiceEngine(model_id=DEFAULT_GEMMA4_E4B_MODEL, adapter_path=None, system_prompt=sys_prompt)
    out["vb_diag"]["base_e4b_direct"] = eval_obqa_slice(eng_base, tbl, n=100, reasoning=False, label="Base_E4B_direct")
    _save()
    out["vb_diag"]["base_e4b_reasoning"] = eval_obqa_slice(eng_base, tbl, n=100, reasoning=True, label="Base_E4B_1sent")
    _save()
    eng_base.close()

    print("\n" + "=" * 88)
    print("ALL VERIFICATION & DIAGNOSTIC RESULTS SAVED:", out_path)
    print("=" * 88)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
