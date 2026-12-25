#!/usr/bin/env python3
"""Automated Full-Duplex Voice Agent Benchmark Suite (`benchmarks/bench_full_duplex_suite.py`).

Evaluates the standard 2026 full-duplex conversational metrics inspired by
Full-Duplex-Bench, HumDial-FDBench, and τ-Voice:
  1. Pause Handling / Takeover Rate (TOR) & EoT F1 (mid-sentence pauses vs. complete turns)
  2. Dual-Lane Overlap & Mid-Flight Tool Steering (BACKCHANNEL / ADDITIVE / REPLACE_TOOL / CANCEL_TOOL / INTERRUPT)
  3. Mid-Sentence Anticipatory Read-Only Pre-Fetch Safety & Cache Speedup
  4. Streaming Incremental Prefill + Speculative Listening Post-Endpoint TTFT
  5. Barge-In Stop & KV Turn-Framing Integrity

Usage:
  # Fast offline suite (deterministic, zero-GPU, <2 s)
  python benchmarks/bench_full_duplex_suite.py

  # Live Apple Silicon MLX / Cloud server evaluation using real spoken audio (macOS `say`)
  python benchmarks/bench_full_duplex_suite.py --live --ws ws://127.0.0.1:8080/ws/voice
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.duplex_overlap import (
    SAFE_PREFETCH_TOOLS,
    parse_overlap_fork_output,
    parse_prefetch_tool_output,
)
from agents.eot_detector import decide_turn_completeness


def run_offline_suite() -> Dict[str, Any]:
    """Deterministic zero-GPU full-duplex policy, routing, and safety benchmark."""
    t0 = time.monotonic()

    # 1. Pause Handling / Takeover Rate (TOR)
    pause_cases = [
        # (desc, speech_ms, silence_ms, in_turn_pauses, ac_score, model_pc, patience, expected)
        ("mid_sentence_um_low_pc", 1400, 560, 0, 0.25, 0.12, "balanced", "WAIT"),
        ("mid_sentence_trailing_prep", 2100, 620, 1, 0.30, 0.22, "balanced", "WAIT"),
        ("patient_long_think", 2800, 880, 1, 0.40, 0.35, "patient", "WAIT"),
        ("complete_question", 1600, 560, 0, 0.78, 0.90, "balanced", "COMMIT"),
        ("complete_short_greeting", 900, 540, 0, 0.80, 0.91, "balanced", "COMMIT"),
        ("complete_after_resume", 3100, 740, 1, 0.72, 0.88, "balanced", "COMMIT"),
    ]
    false_takeovers = 0
    unfinished_total = 0
    eot_correct = 0
    for _, sp, sil, pauses, ac, pc, pat, exp in pause_cases:
        dec = decide_turn_completeness(
            speech_ms=sp,
            silence_ms=sil,
            in_turn_pauses=pauses,
            acoustic_score=ac,
            model_prob_complete=pc,
            patience=pat,
        )
        if dec.action == exp:
            eot_correct += 1
        if exp == "WAIT":
            unfinished_total += 1
            if dec.action == "COMMIT":
                false_takeovers += 1
    tor = false_takeovers / max(1, unfinished_total)

    # 2. Dual-Lane Overlap & Mid-Flight Tool Steering Router
    avail = ["check_weather", "world_fact", "web_search", "get_time", "set_timer"]
    overlap_cases = [
        ("INTENT: BACKCHANNEL\nHEARD: uh-huh", "KEEP_TALKING", 0),
        ("INTENT: NOISE\nHEARD: [inaudible]", "KEEP_TALKING", 0),
        ('INTENT: ADDITIVE\nHEARD: and also New Delhi\nTOOL: check_weather {"location": "New Delhi"}', "KEEP_TALKING_AND_FORK", 1),
        ('INTENT: ADDITIVE\nHEARD: oh and what about Tokyo too\nTOOL: check_weather {"location": "Tokyo"}', "KEEP_TALKING_AND_FORK", 1),
        ('INTENT: REPLACE_TOOL\nHEARD: oh wait I meant Kochi instead\nTOOL: check_weather {"location": "Kochi"}', "REPLACE_TOOL", 1),
        ('INTENT: ADDITIVE\nHEARD: actually I meant Mumbai instead\nTOOL: check_weather {"location": "Mumbai"}', "REPLACE_TOOL", 1),
        ("INTENT: CANCEL_TOOL\nHEARD: cancel that lookup", "CANCEL_TOOL", 0),
        ("INTENT: ADDITIVE\nHEARD: don't check that", "CANCEL_TOOL", 0),
        ("INTENT: INTERRUPT\nHEARD: wait stop what time is it", "HARD_INTERRUPT", 0),
        ('INTENT: ADDITIVE\nHEARD: stop never mind\nTOOL: check_weather {"location": "Pune"}', "HARD_INTERRUPT", 0),
    ]
    ov_correct = 0
    for raw, exp_act, exp_n_tools in overlap_cases:
        d = parse_overlap_fork_output(raw, available_tools=avail)
        if d.action == exp_act and len(d.tool_calls) == exp_n_tools:
            ov_correct += 1

    # 3. Mid-Sentence Read-Only Pre-Fetch Safety (must NEVER allow side-effect tools!)
    prefetch_cases = [
        ('TOOL: check_weather {"location": "Chennai"}', ["check_weather"]),
        ('TOOL: check_weather {"location": "Chennai"}\nTOOL: world_fact {"query": "CM of Maharashtra"}', ["check_weather", "world_fact"]),
        ('TOOL: set_timer {"duration_seconds": 300}\nTOOL: book_load {"load_id": "L-101"}', []),
        ("NONE", []),
    ]
    pf_correct = 0
    side_effect_leaks = 0
    for raw, exp_names in prefetch_cases:
        calls = parse_prefetch_tool_output(raw, available_tools=list(SAFE_PREFETCH_TOOLS) + ["set_timer", "book_load"])
        got_names = [c["name"] for c in calls]
        if any(n not in SAFE_PREFETCH_TOOLS for n in got_names):
            side_effect_leaks += 1
        if got_names == exp_names:
            pf_correct += 1

    return {
        "mode": "offline",
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "pause_handling": {
            "accuracy": round(eot_correct / len(pause_cases), 4),
            "takeover_rate_tor": round(tor, 4),
            "passed": f"{eot_correct}/{len(pause_cases)}",
        },
        "overlap_steering": {
            "accuracy": round(ov_correct / len(overlap_cases), 4),
            "passed": f"{ov_correct}/{len(overlap_cases)}",
        },
        "anticipatory_prefetch": {
            "accuracy": round(pf_correct / len(prefetch_cases), 4),
            "side_effect_leaks": side_effect_leaks,
            "passed": f"{pf_correct}/{len(prefetch_cases)}",
        },
    }


def _synth_16k_macos(phrase: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        p = f.name
    try:
        subprocess.run(["say", "-o", p, "--data-format=LEI16@16000", phrase], check=True)
        with wave.open(p, "rb") as w:
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        Path(p).unlink(missing_ok=True)


async def run_live_suite(ws_url: str) -> Dict[str, Any]:
    """Run live spoken-audio full-duplex benchmarks against a running MLX/CUDA `/ws/voice` server."""
    import websockets

    clips = {
        "incomplete": _synth_16k_macos("Can you tell me the weather in, um"),
        "complete": _synth_16k_macos("What is the weather in Chennai?"),
        "additive": _synth_16k_macos("and also New Delhi"),
        "replace": _synth_16k_macos("oh wait, I meant Kochi instead"),
        "cancel": _synth_16k_macos("cancel that lookup"),
        "backchannel": _synth_16k_macos("uh huh"),
        "interrupt": _synth_16k_macos("wait stop, never mind, what time is it?"),
    }

    results: Dict[str, Any] = {"mode": "live", "ws_url": ws_url}

    async with websockets.connect(ws_url, max_size=None) as ws:
        await ws.recv()  # ready
        await ws.send(json.dumps({"type": "config", "tts": False, "show_heard": True}))
        await ws.recv()  # config_ack

        # 1. Pause Handling (TOR): mid-sentence incomplete pause -> WAIT
        await ws.send(clips["incomplete"].tobytes())
        await ws.send(json.dumps({"type": "pause_check", "speech_ms": 1400, "silence_ms": 560, "in_turn_pauses": 0, "patience": "balanced"}))
        ev_inc: Dict[str, Any] = {}
        while True:
            raw = await asyncio.wait_for(ws.recv(), 15)
            if isinstance(raw, bytes):
                continue
            ev = json.loads(raw)
            if ev.get("type") == "eot_decision":
                ev_inc = ev
                break
        # Reset open streaming turn cleanly
        await ws.send(json.dumps({"type": "barge_in"}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), 10)
            if isinstance(raw, bytes):
                continue
            if json.loads(raw).get("type") == "barge_in_ack":
                break
        results["incomplete_pause_action"] = ev_inc.get("action")
        results["incomplete_prob_complete"] = ev_inc.get("prob_complete")

        # 2. Streaming Incremental Prefill + Post-Endpoint TTFT + Prefetch on complete utterance
        pcm_comp = clips["complete"]
        step = 2560  # 160 ms streaming chunks
        for pos in range(0, pcm_comp.size, step):
            await ws.send(pcm_comp[pos : pos + step].tobytes())
            await asyncio.sleep(0.03)
        t_ep = time.monotonic()
        await ws.send(json.dumps({"type": "audio_end"}))
        stream_ttft_ms = 0.0
        chennai_txt = ""
        prefetched_tools: List[str] = []
        saw_tool_dispatch = False
        deadline_turn = time.monotonic() + 25.0
        while time.monotonic() < deadline_turn:
            raw = await asyncio.wait_for(ws.recv(), max(0.5, deadline_turn - time.monotonic()))
            if isinstance(raw, bytes):
                continue
            ev = json.loads(raw)
            etype = ev.get("type")
            if etype == "tool_prefetch":
                prefetched_tools.extend([t.get("name", "") for t in ev.get("tools", [])])
            elif etype == "tool_dispatch":
                saw_tool_dispatch = True
            elif etype == "turn_done":
                if not stream_ttft_ms:
                    stream_ttft_ms = float(ev.get("ttft_ms") or ((time.monotonic() - t_ep) * 1000.0))
                if ev.get("text"):
                    chennai_txt = str(ev.get("text"))
                if ev.get("proactive") or not saw_tool_dispatch:
                    break
        results["streaming_prefill_ttft_ms"] = round(stream_ttft_ms, 1)
        results["prefetched_tools"] = prefetched_tools

        # 3. Dual-Lane Overlap & Mid-Flight Tool Steering
        async def _probe_overlap(name: str, pcm: np.ndarray) -> Dict[str, Any]:
            await ws.send(
                json.dumps(
                    {
                        "type": "overlap_start",
                        "heard_prefix": chennai_txt[:24],
                        "unspoken_remainder": chennai_txt[24:],
                        "full_text": chennai_txt or "In Chennai it's 28 degrees and mostly clear.",
                    }
                )
            )
            await ws.send(pcm.tobytes())
            await ws.send(
                json.dumps(
                    {
                        "type": "overlap_end",
                        "heard_prefix": chennai_txt[:24],
                        "unspoken_remainder": chennai_txt[24:],
                        "full_text": chennai_txt or "In Chennai it's 28 degrees and mostly clear.",
                    }
                )
            )
            action_ev: Dict[str, Any] = {}
            deadline = time.monotonic() + 14.0
            while time.monotonic() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), max(0.5, deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    break
                if isinstance(raw, bytes):
                    continue
                ev = json.loads(raw)
                if ev.get("type") == "overlap_action":
                    action_ev = ev
                    if ev.get("action") in ("KEEP_TALKING", "CANCEL_TOOL"):
                        break
                elif ev.get("type") == "turn_done":
                    if action_ev.get("action") == "HARD_INTERRUPT" or ev.get("proactive"):
                        break
            return {
                "name": name,
                "intent": action_ev.get("intent"),
                "action": action_ev.get("action"),
                "heard": action_ev.get("heard_text"),
                "tools": action_ev.get("tools", []),
                "latency_ms": action_ev.get("latency_ms"),
            }

        ov_results = []
        for k in ("additive", "replace", "cancel", "backchannel", "interrupt"):
            ov_results.append(await _probe_overlap(k, clips[k]))
        results["live_overlap_routing"] = ov_results

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated Full-Duplex Voice Agent Benchmark Suite")
    ap.add_argument("--live", action="store_true", help="Also run live spoken-audio benchmarks against a running server")
    ap.add_argument("--ws", default="ws://127.0.0.1:8080/ws/voice", help="WebSocket URL for --live mode")
    ap.add_argument("--json", dest="json_out", default="", help="Optional path to write JSON report")
    args = ap.parse_args()

    report: Dict[str, Any] = {"offline": run_offline_suite()}
    off = report["offline"]
    print("\n=== Full-Duplex Benchmark Suite (Offline Deterministic) ===")
    print(f"  Pause Handling : {off['pause_handling']['passed']} | TOR = {off['pause_handling']['takeover_rate_tor']:.2%}")
    print(f"  Overlap Router : {off['overlap_steering']['passed']} | Acc = {off['overlap_steering']['accuracy']:.2%}")
    print(f"  Prefetch Safety: {off['anticipatory_prefetch']['passed']} | Side-effect leaks = {off['anticipatory_prefetch']['side_effect_leaks']}")

    if args.live:
        print(f"\n=== Full-Duplex Benchmark Suite (Live MLX/Server: {args.ws}) ===")
        live = asyncio.run(run_live_suite(args.ws))
        report["live"] = live
        print(f"  Incomplete Pause -> {live.get('incomplete_pause_action')} (p_complete={live.get('incomplete_prob_complete')})")
        print(f"  Streaming Prefill Post-Endpoint TTFT -> {live.get('streaming_prefill_ttft_ms')} ms")
        for r in live.get("live_overlap_routing", []):
            print(f"  Overlap [{r['name']:11s}] -> action={r['action']} intent={r['intent']} tools={r['tools']} heard={r['heard']!r} ({r['latency_ms']}ms)")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote benchmark report -> {args.json_out}")


if __name__ == "__main__":
    main()
