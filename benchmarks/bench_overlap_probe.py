"""Reproducible Apple Silicon MLX Benchmark: v13 Zero-Weight Semantic Overlap Probe.

Evaluates accuracy and latency of Gemma 4 E4B's detached ~14 MB frozen-KV overlap classifier across:
  - BACKCHANNEL ("Mm", "Uh-huh", "Yeah", "Okay", "Right")
  - INTERRUPT ("Wait", "Hold on", "Wait, what time?", "Stop", "Excuse me", "Actually")
  - YIELD ("You go first", "Go ahead", "Sorry, go ahead", "After you")
  - NOISE (pure silence)

Run on any Apple Silicon Mac:
    python benchmarks/bench_overlap_probe.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine
from gemma4_versions import resolve_lora_adapter, resolve_version

CASES = [
    ("BACKCHANNEL", "Mm."),
    ("BACKCHANNEL", "Uh-huh."),
    ("BACKCHANNEL", "Yeah."),
    ("BACKCHANNEL", "Okay."),
    ("BACKCHANNEL", "Right."),
    ("INTERRUPT", "Wait."),
    ("INTERRUPT", "Hold on."),
    ("INTERRUPT", "Wait, what time did you say?"),
    ("INTERRUPT", "Stop."),
    ("INTERRUPT", "Excuse me."),
    ("INTERRUPT", "Actually no."),
    ("YIELD", "You go first."),
    ("YIELD", "Go ahead."),
    ("YIELD", "Sorry, go ahead."),
    ("YIELD", "After you."),
    ("NOISE", ""),
]


def synth_16k(text: str) -> np.ndarray:
    if not text:
        return np.zeros(int(0.32 * 16000), dtype=np.float32)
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


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark v13 Zero-Weight Semantic Overlap Probe")
    p.add_argument("--model", default=DEFAULT_GEMMA4_E4B_MODEL)
    p.add_argument("--adapter", default=None)
    args = p.parse_args()

    spec = resolve_version("v14")
    eff_adapter = resolve_lora_adapter(args.adapter, default_local=spec.default_adapter_path)
    eng = StreamingGemma4VoiceEngine(model_id=args.model, adapter_path=eff_adapter)
    init_ms = eng.init_overlap_probe()
    print(f"Overlap probe initialized in {init_ms:.1f} ms (0 extra weights)\n")

    # Warmup once
    _ = eng.classify_overlap_audio(synth_16k("Wait."))

    correct = 0
    lats = []
    for expected, phrase in CASES:
        pcm = synth_16k(phrase)
        res = eng.classify_overlap_audio(pcm)
        ok = res["label"] == expected
        correct += int(ok)
        if phrase:
            lats.append(float(res["latency_ms"]))
        probs = res["probs"]
        print(
            f"[{'PASS' if ok else 'FAIL'}] expected={expected:11s} got={res['label']:11s} | "
            f"{res['latency_ms']:5.1f}ms | B={probs['B']:.2f} I={probs['I']:.2f} Y={probs['Y']:.2f} N={probs['N']:.2f} | "
            f"{phrase or '<silence>'!r}"
        )

    print(
        f"\nAccuracy: {correct}/{len(CASES)} ({100.0 * correct / len(CASES):.1f}%) | "
        f"Median latency: {np.median(lats):.1f} ms (mean={np.mean(lats):.1f} ms)"
    )
    eng.close()


if __name__ == "__main__":
    main()
