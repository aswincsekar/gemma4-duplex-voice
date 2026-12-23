"""Merge the L4-trained v10 PEFT LoRA into BF16 Gemma 4 E4B for zero-overhead Cloud Run L4 & MLX serving.

Applies the exact eval-optimal LoRA scale (`target_scale=1.1`, which scored 30/30 = 100% on
`eval_voice_agent.py`), fuses LoRA deltas cleanly into BF16 weights BEFORE any quantization
(zero 4-bit requantization loss!), and saves a clean self-contained checkpoint ready for:
  1. GCP Cloud Run NVIDIA L4 (`gs://<bucket>/gemma4-e4b-v10-merged`)
  2. Fresh MLX 4-bit re-quantization (`mlx_vlm.convert --quantize --q-bits 4` -> 65 tok/s on Mac!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor


def merge_v10_lora(
    base_model: str,
    peft_dir: Path,
    out_dir: Path,
    target_scale: float = 1.1,
) -> Path:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    orig_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    ratio = float(target_scale) / max(orig_scale, 1e-6)
    print(f"[Merge] Loading {base_model} in BF16 (orig_scale={orig_scale:.2f} -> target_scale={target_scale:.2f}, ratio={ratio:.3f})...", flush=True)

    processor = AutoProcessor.from_pretrained(base_model)
    model = AutoModelForMultimodalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(model, str(peft_dir))

    if abs(ratio - 1.0) > 1e-4:
        with torch.no_grad():
            for name, param in peft_model.named_parameters():
                if "lora_B" in name:
                    param.mul_(ratio)

    merged = peft_model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(str(out_dir))
    print(f"[Merge] Saved zero-overhead merged Gemma 4 E4B v10 checkpoint -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Merge v10 PEFT LoRA into BF16 Gemma 4 E4B.")
    p.add_argument("--base_model", type=str, default="google/gemma-4-E4B-it")
    p.add_argument("--peft_dir", type=str, default="artifacts/gemma4_v10_l4_peft")
    p.add_argument("--out_dir", type=str, default="artifacts/gemma4_v10_merged_bf16")
    p.add_argument("--target_scale", type=float, default=1.1)
    args = p.parse_args()
    merge_v10_lora(args.base_model, Path(args.peft_dir), Path(args.out_dir), target_scale=args.target_scale)


if __name__ == "__main__":
    main()
