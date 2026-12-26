"""True-Streaming, High-Efficiency MLX Voice Engine for `google/gemma-4-E4B-it`.

Turns Gemma 4 E4B into a real-time, low-latency streaming audio-native voice engine on Apple Silicon
by exploiting 5 native architectural properties of Gemma 4 E4B:

  1. Exact Causal Streaming USM Conformer (`StreamingGemma4AudioEncoder`):
     - HTK log-mel frontend (16 kHz, 128 bins, 20 ms / 10 ms hop, zero global norm) runs frame-causally.
     - `SubSampleConvProjection` (2x stride-2 Conv2d) runs with exact 1-frame overlap states (zero extra lookahead).
     - All 12 Conformer blocks (`attention_context_right=0`, causal depthwise `Conv1d(k=5)`) run incrementally
       with per-layer `(K, V)` ring buffers (`len=12`, 480 ms) and `conv1d` tails (`len=4`).
     - Output is mathematically identical to offline full-utterance encoding at ANY chunk size (160 ms, 320 ms, 480 ms).

  2. Exact 43% Layer Skip During Streaming Audio Prefill (`L0..23` only):
     - Gemma 4 E4B has 42 layers where Layers 24..41 (`num_kv_shared_layers=18`) have NO KV cache of their own
       and reuse donor KV from Layers <24.
     - While the user is speaking, incoming 25 Hz audio embeddings are prefilled through Layers 0..23 ONLY,
       skipping 18 layers (43% of transformer compute/bandwidth) with 100% mathematical exactness.
     - On speech endpointing, all audio KV is already warm; closing the turn only runs ~6 tokens through `L0..41`.

  3. Bit-Exact Mmap-Offloaded Per-Layer Embeddings (`MmapQuantizedPLE`, -1.58 GB GPU RAM):
     - `embed_tokens_per_layer` is 1,585 MB (30.8% of the entire 4-bit model), yet audio tokens NEVER index it
       (always row 0) and decode only gathers 1 row (~6 KB) per token — never a matmul.
     - Reading 1 row on demand from the safetensors file via OS `mmap` keeps 1.58 GB completely off Metal GPU
       working memory with ~0.03 ms/token overhead and 100% lossless 262k vocab fidelity.

  4. On-the-Fly `audio_tower` Quantization (-300 to -445 MB) & Vision Tower Stripping (-336 MB):
     - Stock `mlx-community/gemma-4-e4b-it-4bit` keeps `audio_tower` in BF16 (610 MB) and `vision_tower` in BF16 (336 MB).
     - Strips vision weights immediately and quantizes `audio_tower` `ClippableLinear` projections to INT8/INT4.

  5. Persistent Multi-Turn KV Cache + Instant Rollback + `(e_tok, h_norm)` Continuous-Output Hook:
     - System prompt is prefilled once at boot; snapshots allow instant barge-in / `<ignore/>` rollback.
     - Exposes `(token_id, e_tok [2560], h_norm [2560])` per generated token for drop-in `v9` Continuous Mimi FlowBridge.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm import load as mlx_vlm_load
from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache

from agents.speculative_listening import (
    HypothesisPool,
    SpeculativeDraft,
    SpeculativeStats,
    verify_greedy_draft,
    verify_stochastic_draft,
)

MIC_SR = 16000
DEFAULT_GEMMA4_E4B_MODEL = "mlx-community/gemma-4-e4b-it-4bit"


def get_process_rss_gb() -> float:
    """Return current process resident memory (RSS) in GB on macOS."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return float(int(out)) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_mlx_active_gb() -> float:
    try:
        return float(mx.get_active_memory()) / (1024.0 ** 3)
    except Exception:
        return 0.0


def get_mlx_peak_gb() -> float:
    try:
        return float(mx.get_peak_memory()) / (1024.0 ** 3)
    except Exception:
        return 0.0


def resolve_model_dir(model_id_or_path: str) -> Path:
    """Resolve a local path or Hugging Face Hub model ID to its local snapshot directory."""
    p = Path(model_id_or_path).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id=model_id_or_path, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=model_id_or_path, local_files_only=False))


def _read_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def _find_tensor_in_dir(model_dir: Path, tensor_name: str) -> Optional[Tuple[Path, int, Dict[str, Any]]]:
    """Locate a tensor inside single-file or sharded safetensors in `model_dir`."""
    index_path = model_dir / "model.safetensors.index.json"
    candidates: List[Path] = []
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        fname = idx.get("weight_map", {}).get(tensor_name)
        if fname:
            candidates.append(model_dir / fname)
    for sf_path in sorted(model_dir.glob("*.safetensors")):
        if sf_path not in candidates:
            candidates.append(sf_path)
    for sf_path in candidates:
        if not sf_path.exists():
            continue
        data_offset, hdr = _read_safetensors_header(sf_path)
        if tensor_name in hdr:
            return sf_path, data_offset, hdr[tensor_name]
    return None


def _bfloat16_bytes_to_mlx(raw_u16: np.ndarray) -> mx.array:
    """Convert raw uint16 buffer containing bfloat16 bit patterns into an MLX bfloat16 array."""
    # Reinterpret uint16 -> uint32 high half -> float32 -> bfloat16 (exact bit preservation)
    u32 = raw_u16.astype(np.uint32) << 16
    f32 = u32.view(np.float32)
    return mx.array(f32, dtype=mx.bfloat16)


class MmapQuantizedPLE(nn.Module):
    """Bit-exact mmap-backed Per-Layer Embedding lookup (offloads 1,585 MB off Metal GPU).

    Reads only the requested token rows (~6 KB/token for Gemma 4 E4B 4-bit) from disk/OS page cache
    and dequantizes just those rows on Metal. Pre-caches row 0 (used for ALL audio tokens) in RAM
    so audio streaming incurs zero disk/mmap reads.
    """

    def __init__(
        self,
        sf_path: Path,
        data_offset: int,
        w_meta: Dict[str, Any],
        s_meta: Optional[Dict[str, Any]],
        b_meta: Optional[Dict[str, Any]],
        *,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
    ) -> None:
        super().__init__()
        self.sf_path = Path(sf_path)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = str(mode)
        self.quantized = s_meta is not None

        self._file = open(self.sf_path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

        self.w_shape = tuple(int(x) for x in w_meta["shape"])
        self.w_dtype = str(w_meta["dtype"])
        w_start = data_offset + int(w_meta["data_offsets"][0])
        w_end = data_offset + int(w_meta["data_offsets"][1])
        self._w_view = self._make_view(w_start, w_end, self.w_shape, self.w_dtype)

        if self.quantized and s_meta is not None:
            self.s_shape = tuple(int(x) for x in s_meta["shape"])
            self.s_dtype = str(s_meta["dtype"])
            s_start = data_offset + int(s_meta["data_offsets"][0])
            s_end = data_offset + int(s_meta["data_offsets"][1])
            self._s_view = self._make_view(s_start, s_end, self.s_shape, self.s_dtype)
        else:
            self._s_view = None
            self.s_dtype = "BF16"

        if self.quantized and b_meta is not None:
            self.b_shape = tuple(int(x) for x in b_meta["shape"])
            self.b_dtype = str(b_meta["dtype"])
            b_start = data_offset + int(b_meta["data_offsets"][0])
            b_end = data_offset + int(b_meta["data_offsets"][1])
            self._b_view = self._make_view(b_start, b_end, self.b_shape, self.b_dtype)
        else:
            self._b_view = None
            self.b_dtype = "BF16"

        # Pre-cache row 0 (used for every audio/image/video token!)
        self._row0_cache: mx.array = self._gather_rows_np(np.array([0], dtype=np.int64))[0]
        mx.eval(self._row0_cache)

    def _make_view(self, start: int, end: int, shape: Tuple[int, ...], dtype_str: str) -> np.ndarray:
        dt_map = {
            "U32": np.uint32,
            "I32": np.int32,
            "F32": np.float32,
            "F16": np.float16,
            "BF16": np.uint16,  # raw bit pattern
        }
        np_dt = dt_map[dtype_str]
        return np.frombuffer(self._mm, dtype=np_dt, count=int(np.prod(shape)), offset=start).reshape(shape)

    def _to_mlx_float(self, arr: np.ndarray, dtype_str: str) -> mx.array:
        if dtype_str == "BF16":
            return _bfloat16_bytes_to_mlx(arr)
        if dtype_str == "F16":
            return mx.array(arr, dtype=mx.float16)
        return mx.array(arr, dtype=mx.float32)

    def _gather_rows_np(self, flat_ids: np.ndarray) -> mx.array:
        w_rows = np.array(self._w_view[flat_ids], copy=True)
        if not self.quantized:
            return self._to_mlx_float(w_rows, self.w_dtype)

        w_mx = mx.array(w_rows)
        s_rows = np.array(self._s_view[flat_ids], copy=True)
        s_mx = self._to_mlx_float(s_rows, self.s_dtype)
        if self._b_view is not None:
            b_rows = np.array(self._b_view[flat_ids], copy=True)
            b_mx = self._to_mlx_float(b_rows, self.b_dtype)
        else:
            b_mx = None
        return mx.dequantize(
            w_mx,
            s_mx,
            b_mx,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        ids_np = np.asarray(x, dtype=np.int64).reshape(-1)
        if ids_np.size == 0:
            out_dim = int(self._row0_cache.shape[-1])
            return mx.zeros((*orig_shape, out_dim), dtype=self._row0_cache.dtype)
        # Fast path: all zeros (e.g. pure audio token chunk!)
        if not np.any(ids_np):
            out = mx.broadcast_to(self._row0_cache[None, :], (ids_np.size, self._row0_cache.shape[-1]))
            return out.reshape(*orig_shape, -1)
        out = self._gather_rows_np(ids_np)
        return out.reshape(*orig_shape, -1)

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._file.close()
        except Exception:
            pass


def install_mmap_ple(model: Any, model_dir: Path) -> bool:
    """Replace GPU-resident `embed_tokens_per_layer` with `MmapQuantizedPLE` (-1.58 GB GPU RAM)."""
    lm_model = model.language_model.model
    if getattr(lm_model, "embed_tokens_per_layer", None) is None:
        return False

    base_key = "language_model.model.embed_tokens_per_layer"
    w_info = _find_tensor_in_dir(model_dir, f"{base_key}.weight")
    if w_info is None:
        # Try alternate prefix
        base_key = "model.language_model.embed_tokens_per_layer"
        w_info = _find_tensor_in_dir(model_dir, f"{base_key}.weight")
    if w_info is None:
        return False

    sf_path, data_offset, w_meta = w_info
    _, hdr = _read_safetensors_header(sf_path)
    s_meta = hdr.get(f"{base_key}.scales")
    b_meta = hdr.get(f"{base_key}.biases")

    cur = lm_model.embed_tokens_per_layer
    bits = getattr(cur, "bits", 4)
    group_size = getattr(cur, "group_size", 64)
    mode = getattr(cur, "mode", "affine")

    mmap_ple = MmapQuantizedPLE(
        sf_path,
        data_offset,
        w_meta,
        s_meta,
        b_meta,
        bits=bits,
        group_size=group_size,
        mode=mode,
    )
    lm_model.embed_tokens_per_layer = mmap_ple
    gc.collect()
    mx.clear_cache()
    return True


def quantize_audio_tower(model: Any, bits: int = 8, group_size: int = 64) -> int:
    """Quantize BF16 linear projections inside `audio_tower` (610 MB -> ~310 MB INT8 / ~165 MB INT4).

    Preserves `ClippableLinear` clamping bounds, Conv2d/Conv1d, and RMSNorm/LayerNorm in full precision.
    Returns number of quantized Linear submodules.
    """
    if bits not in (4, 8) or getattr(model, "audio_tower", None) is None:
        return 0

    count = 0

    def _predicate(path: str, module: nn.Module) -> bool:
        nonlocal count
        if not isinstance(module, nn.Linear) or isinstance(module, nn.QuantizedLinear):
            return False
        # Skip tiny projections whose input dim isn't divisible by group_size
        in_dim = int(module.weight.shape[-1])
        if in_dim % group_size != 0:
            return False
        # Keep sensitive acoustic boundary / relative-pos projections in BF16 (~15 MB total)
        if any(s in path for s in ("subsample_conv_projection", "output_proj", "relative_k_proj")):
            return False
        count += 1
        return True

    nn.quantize(model.audio_tower, group_size=group_size, bits=bits, class_predicate=_predicate)
    mx.eval(model.audio_tower.parameters())
    gc.collect()
    mx.clear_cache()
    return count


def strip_vision_tower(model: Any) -> List[str]:
    """Strip unused vision encoder weights (~336 MB) for voice-only deployment."""
    stripped: List[str] = []
    for attr in ("vision_tower", "embed_vision"):
        if hasattr(model, attr) and getattr(model, attr) is not None:
            setattr(model, attr, None)
            stripped.append(attr)
    gc.collect()
    mx.clear_cache()
    return stripped


# ---------------------------------------------------------------------------
# Exact Causal Streaming Audio Frontend + USM Conformer (`audio_tower`)
# ---------------------------------------------------------------------------


class IncrementalGemma4MelExtractor:
    """Exact streaming wrapper around `Gemma4AudioFeatureExtractor` (16 kHz -> 128 HTK log-mel @ 100 Hz).

    Matches offline `feature_extractor._extract_spectrogram()` to ~1e-6 float32 precision while
    emitting mel frames incrementally as PCM chunks arrive.
    """

    def __init__(self, feature_extractor: Any) -> None:
        self.fe = feature_extractor
        self.sampling_rate = int(feature_extractor.sampling_rate)
        self.frame_length = int(feature_extractor.frame_length)  # 320 (20 ms)
        self.hop_length = int(feature_extractor.hop_length)      # 160 (10 ms)
        self.fft_length = int(feature_extractor.fft_length)      # 512
        self.frame_size_for_unfold = self.frame_length + 1       # 321
        self.window = np.asarray(feature_extractor.window, dtype=np.float32)
        self.mel_filters = np.asarray(feature_extractor.mel_filters, dtype=np.float32)
        self.mel_floor = float(np.asarray(feature_extractor.mel_floor).item())
        self.preemphasis = float(getattr(feature_extractor, "preemphasis", 0.0))
        self.preemphasis_htk_flavor = bool(getattr(feature_extractor, "preemphasis_htk_flavor", True))
        self.input_scale_factor = float(getattr(feature_extractor, "input_scale_factor", 1.0))
        self.per_bin_mean = getattr(feature_extractor, "per_bin_mean", None)
        self.per_bin_stddev = getattr(feature_extractor, "per_bin_stddev", None)
        self.reset()

    def reset(self) -> None:
        # Semicausal left-padding: prepend frame_length // 2 zeros once at utterance start
        self._pcm_buf = np.zeros(self.frame_length // 2, dtype=np.float32)
        self.total_samples = 0

    def push_pcm(self, pcm_16k: np.ndarray) -> np.ndarray:
        """Append 16 kHz float32 PCM samples and return newly completed `[T_mel, 128]` log-mel frames."""
        if pcm_16k is None or len(pcm_16k) == 0:
            return np.zeros((0, self.mel_filters.shape[1]), dtype=np.float32)
        x = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        self.total_samples += int(x.size)
        if self.input_scale_factor != 1.0:
            x = x * self.input_scale_factor
        self._pcm_buf = np.concatenate([self._pcm_buf, x], axis=0)

        avail = int(self._pcm_buf.size)
        if avail < self.frame_size_for_unfold:
            return np.zeros((0, self.mel_filters.shape[1]), dtype=np.float32)

        n_frames = (avail - self.frame_size_for_unfold) // self.hop_length + 1
        # Strided view for unfold: [n_frames, frame_size_for_unfold]
        strides = (self._pcm_buf.strides[0] * self.hop_length, self._pcm_buf.strides[0])
        frames_unfold = np.lib.stride_tricks.as_strided(
            self._pcm_buf,
            shape=(n_frames, self.frame_size_for_unfold),
            strides=strides,
        )

        if self.preemphasis > 0.0:
            if self.preemphasis_htk_flavor:
                first_in = frames_unfold[:, :1] * (1.0 - self.preemphasis)
                rest_in = frames_unfold[:, 1:-1] - self.preemphasis * frames_unfold[:, :-2]
                frames = np.concatenate([first_in, rest_in], axis=-1)
            else:
                frames = frames_unfold[:, 1:] - self.preemphasis * frames_unfold[:, :-1]
        else:
            frames = frames_unfold[:, :-1]

        frames = frames * self.window[None, :]
        stft = np.fft.rfft(frames, n=self.fft_length, axis=-1)
        mag = np.abs(stft).astype(np.float32)
        mel = np.matmul(mag, self.mel_filters)
        log_mel = np.log(mel + self.mel_floor).astype(np.float32)

        if self.per_bin_mean is not None:
            log_mel = log_mel - np.asarray(self.per_bin_mean, dtype=np.float32).reshape(1, -1)
        if self.per_bin_stddev is not None:
            log_mel = log_mel / np.asarray(self.per_bin_stddev, dtype=np.float32).reshape(1, -1)

        # Retain leftover samples needed for the next overlapping frame
        self._pcm_buf = self._pcm_buf[n_frames * self.hop_length :].copy()
        return log_mel


@dataclass
class ConformerLayerState:
    """Streaming causal state for one Gemma 4 Conformer block."""
    k_cache: Optional[mx.array] = None      # [1, T_past (<= max_past), H, D]
    v_cache: Optional[mx.array] = None      # [1, T_past (<= max_past), H, D]
    conv_cache: Optional[mx.array] = None   # [1, causal_padding (=4), D_model]


class StreamingGemma4AudioEncoder:
    """Exact incremental causal streaming wrapper for Gemma 4 `audio_tower` + `embed_audio`.

    Mathematically identical to running offline `embed_audio(audio_tower(full_mel, mask))`!
    Processes any chunk size >= 4 mel frames (40 ms = 1 audio token) with zero right-lookahead
    and zero redundant recomputation of past audio frames.
    """

    def __init__(self, model: Any, feature_extractor: Any) -> None:
        self.audio_tower = model.audio_tower
        self.embed_audio = model.embed_audio
        self.cfg = self.audio_tower.config
        self.mel_extractor = IncrementalGemma4MelExtractor(feature_extractor)

        self.num_layers = int(self.cfg.num_hidden_layers)
        self.max_past = max(0, int(self.cfg.attention_context_left) - 1)  # 12
        self.max_future = int(self.cfg.attention_context_right)           # 0
        assert self.max_future == 0, f"Expected strictly causal audio encoder (right=0), got {self.max_future}"
        self.conv_pad = int(self.cfg.conv_kernel_size) - 1                # 4

        # Precompute sinusoidal relative position embeddings once per layer!
        # pos_indices = [max_past, max_past-1, ..., 1, 0] -> index [max_past - dist] gives pos = dist
        self._rel_pos_k: List[mx.array] = []
        pos_indices = mx.arange(self.max_past, -1, -1)[None]  # [1, max_past + 1]
        for block in self.audio_tower.layers:
            rp = block.self_attn._rel_pos
            sin_emb = rp._get_timing_signal(pos_indices, mx.float32)
            sin_emb = rp.pos_proj(sin_emb.astype(rp.pos_proj.weight.dtype))
            sin_emb = sin_emb.reshape(self.max_past + 1, rp.num_heads, rp.head_dim).astype(mx.float32)
            # Store as [H, D, max_past + 1] for fast einsum/matmul
            self._rel_pos_k.append(sin_emb.transpose(1, 2, 0))
        mx.eval(self._rel_pos_k)

        self.reset()

    def reset(self) -> None:
        """Reset all streaming states for a new user utterance."""
        self.mel_extractor.reset()
        self._mel_pending: np.ndarray = np.zeros((0, 128), dtype=np.float32)
        self._prev_mel_frame: Optional[mx.array] = None  # [1, 1, 128, 1]
        self._prev_y0_frame: Optional[mx.array] = None   # [1, 1, 64, 128]
        self._layer_states: List[ConformerLayerState] = [
            ConformerLayerState() for _ in range(self.num_layers)
        ]
        self.emitted_audio_tokens: int = 0

    def save_state(self) -> Dict[str, Any]:
        """Lightweight exact snapshot of streaming audio encoder state for speculative rollback."""
        return {
            "mel_pcm_buf": self.mel_extractor._pcm_buf.copy(),
            "mel_total_samples": int(self.mel_extractor.total_samples),
            "mel_pending": self._mel_pending.copy(),
            "prev_mel_frame": mx.array(self._prev_mel_frame) if self._prev_mel_frame is not None else None,
            "prev_y0_frame": mx.array(self._prev_y0_frame) if self._prev_y0_frame is not None else None,
            "layer_states": [
                ConformerLayerState(
                    k_cache=mx.array(st.k_cache) if st.k_cache is not None else None,
                    v_cache=mx.array(st.v_cache) if st.v_cache is not None else None,
                    conv_cache=mx.array(st.conv_cache) if st.conv_cache is not None else None,
                )
                for st in self._layer_states
            ],
            "emitted_audio_tokens": int(self.emitted_audio_tokens),
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Restore streaming audio encoder state in-place (<0.1 ms)."""
        self.mel_extractor._pcm_buf = state["mel_pcm_buf"].copy()
        self.mel_extractor.total_samples = int(state["mel_total_samples"])
        self._mel_pending = state["mel_pending"].copy()
        self._prev_mel_frame = mx.array(state["prev_mel_frame"]) if state["prev_mel_frame"] is not None else None
        self._prev_y0_frame = mx.array(state["prev_y0_frame"]) if state["prev_y0_frame"] is not None else None
        self._layer_states = [
            ConformerLayerState(
                k_cache=mx.array(st.k_cache) if st.k_cache is not None else None,
                v_cache=mx.array(st.v_cache) if st.v_cache is not None else None,
                conv_cache=mx.array(st.conv_cache) if st.conv_cache is not None else None,
            )
            for st in state["layer_states"]
        ]
        self.emitted_audio_tokens = int(state["emitted_audio_tokens"])

    def _sscp_step(self, mel_chunk: np.ndarray, is_final: bool = False) -> Optional[mx.array]:
        """Exact incremental 2x stride-2 SSCP convolution (`[1, T_mel, 128] -> [1, T_tok, 1024]`)."""
        sscp = self.audio_tower.subsample_conv_projection
        dtype = sscp.layer0.conv.weight.dtype

        if mel_chunk.shape[0] == 0:
            if not is_final:
                return None
            # Final flush with 0 new mel frames -> nothing left to emit
            return None

        # [1, T, 128, 1] — match offline audio.py float32 input precision
        x = mx.array(mel_chunk[None, :, :, None], dtype=mx.float32)

        # Layer 0: kernel (3,3), stride (2,2), time pad (1,1), freq pad (1,1)
        if self._prev_mel_frame is None:
            left_mel = mx.zeros((1, 1, 128, 1), dtype=mx.float32)
        else:
            left_mel = self._prev_mel_frame

        x0_in = mx.concatenate([left_mel, x], axis=1)  # [1, 1 + T, 128, 1]
        if is_final:
            # Right time pad of 1 matches offline SSCPConvBlock padding=(1,1,1,1)
            x0_in = mx.pad(x0_in, [(0, 0), (0, 1), (1, 1), (0, 0)])
        else:
            # T is guaranteed multiple of 4 -> 1 + 4M frames -> exact 2M outputs with zero right pad!
            x0_in = mx.pad(x0_in, [(0, 0), (0, 0), (1, 1), (0, 0)])

        y0 = sscp.layer0.conv(x0_in)
        y0 = nn.relu(sscp.layer0.norm(y0))  # [1, T1, 64, 128]
        self._prev_mel_frame = x[:, -1:, :, :]

        # Layer 1: kernel (3,3), stride (2,2), time pad (1,1), freq pad (1,1)
        if self._prev_y0_frame is None:
            left_y0 = mx.zeros((1, 1, y0.shape[2], y0.shape[3]), dtype=y0.dtype)
        else:
            left_y0 = self._prev_y0_frame

        x1_in = mx.concatenate([left_y0, y0], axis=1)
        if is_final:
            x1_in = mx.pad(x1_in, [(0, 0), (0, 1), (1, 1), (0, 0)])
        else:
            # T1 = 2M -> 1 + 2M frames -> exact M outputs with zero right pad!
            x1_in = mx.pad(x1_in, [(0, 0), (0, 0), (1, 1), (0, 0)])

        y1 = sscp.layer1.conv(x1_in)
        y1 = nn.relu(sscp.layer1.norm(y1))  # [1, T2, 32, 32]
        if y0.shape[1] > 0:
            self._prev_y0_frame = y0[:, -1:, :, :]

        B, T2, F2, C2 = y1.shape
        if T2 == 0:
            return None
        flat = y1.reshape(B, T2, F2 * C2)
        return sscp.input_proj_linear(flat)

    def _causal_attn_step(
        self,
        layer_idx: int,
        attn: Any,
        x: mx.array,
        state: ConformerLayerState,
    ) -> mx.array:
        """Exact causal local-window relative-position attention matching `AudioAttention`."""
        B, T, _ = x.shape
        H, D = attn.num_heads, attn.head_dim

        q = attn.q_proj(x).astype(mx.float32).reshape(B, T, H, D)
        k_new = attn.k_proj(x).astype(mx.float32).reshape(B, T, H, D)
        v_new = attn.v_proj(x).astype(mx.float32).reshape(B, T, H, D)

        per_dim_scale = nn.softplus(attn.per_dim_scale)
        q = q * (attn.q_scale * per_dim_scale)
        k_new = k_new * attn.k_scale

        if state.k_cache is not None and state.v_cache is not None:
            k_all = mx.concatenate([state.k_cache, k_new], axis=1)
            v_all = mx.concatenate([state.v_cache, v_new], axis=1)
            n_past = int(state.k_cache.shape[1])
        else:
            k_all = k_new
            v_all = v_new
            n_past = 0

        # Update ring buffer with last `max_past` keys/values (12 frames = 480 ms)
        if k_all.shape[1] > self.max_past:
            state.k_cache = k_all[:, -self.max_past :, :, :]
            state.v_cache = v_all[:, -self.max_past :, :, :]
        else:
            state.k_cache = k_all
            state.v_cache = v_all

        K_len = int(k_all.shape[1])
        # Content term: [B, H, T, K_len]
        q_p = q.transpose(0, 2, 1, 3)            # [B, H, T, D]
        k_p = k_all.transpose(0, 2, 3, 1)        # [B, H, D, K_len]
        term_ac = q_p @ k_p                      # [B, H, T, K_len]

        # Exact relative position bias:
        # Query i sits at index `n_past + i` in k_all; key j sits at index `j`.
        # dist = (n_past + i) - j; valid iff 0 <= dist < max_past (matching AudioEncoder._build_causal_valid_mask!)
        q_pos = mx.arange(n_past, n_past + T)[:, None]  # [T, 1]
        k_pos = mx.arange(K_len)[None, :]               # [1, K_len]
        dist = q_pos - k_pos                            # [T, K_len]
        valid = (dist >= 0) & (dist < self.max_past)

        # Compute q @ rel_pos_k -> [B, H, T, max_past + 1], then gather by `idx = clamp(max_past - dist, 0, max_past)`
        rel_scores = q_p @ self._rel_pos_k[layer_idx][None, :, :, :]  # [B, H, T, max_past + 1]
        gather_idx = mx.clip(self.max_past - dist, 0, self.max_past)  # [T, K_len]
        gather_idx_b = mx.broadcast_to(gather_idx[None, None, :, :], (B, H, T, K_len))
        term_bd = mx.take_along_axis(rel_scores, gather_idx_b, axis=-1)

        logits = term_ac + term_bd
        logits = mx.tanh(logits / attn.softcap) * attn.softcap
        logits = mx.where(valid[None, None, :, :], logits, attn.invalid_logits_value)

        probs = mx.softmax(logits, axis=-1)             # [B, H, T, K_len]
        v_p = v_all.transpose(0, 2, 1, 3)               # [B, H, K_len, D]
        ctx = (probs @ v_p).transpose(0, 2, 1, 3).reshape(B, T, H * D)
        return attn.post(ctx)

    def _causal_lconv_step(self, lconv: Any, x: mx.array, state: ConformerLayerState) -> mx.array:
        """Exact causal depthwise Conv1d with 4-frame tail buffer."""
        residual = x
        h = lconv.pre_layer_norm(x)
        h = lconv.linear_start(h)
        h1, h2 = mx.split(h, 2, axis=-1)
        h = h1 * mx.sigmoid(h2)

        if state.conv_cache is None:
            pad = mx.zeros((h.shape[0], self.conv_pad, h.shape[2]), dtype=h.dtype)
        else:
            pad = state.conv_cache

        h_padded = mx.concatenate([pad, h], axis=1)
        state.conv_cache = h_padded[:, -self.conv_pad :, :]

        out = mx.conv_general(
            h_padded,
            lconv.depthwise_conv1d.weight,
            stride=1,
            padding=0,
            groups=h_padded.shape[-1],
        )
        out = mx.clip(out, -lconv.gradient_clipping, lconv.gradient_clipping)
        out = lconv.conv_norm(out)
        out = nn.silu(out)
        out = lconv.linear_end(out)
        return out + residual

    def _encode_tokens(self, x: mx.array) -> mx.array:
        """Run `[1, T_tok, 1024]` through all 12 stateful Conformer blocks + `output_proj` + `embed_audio`."""
        for idx, block in enumerate(self.audio_tower.layers):
            st = self._layer_states[idx]
            x = block.feed_forward1(x)

            residual = x
            h = mx.clip(x, -block.gradient_clipping, block.gradient_clipping)
            h = block.norm_pre_attn(h)
            h = self._causal_attn_step(idx, block.self_attn, h, st)
            h = mx.clip(h, -block.gradient_clipping, block.gradient_clipping)
            x = residual + block.norm_post_attn(h)

            x = self._causal_lconv_step(block.lconv1d, x, st)
            x = block.feed_forward2(x)
            x = mx.clip(x, -block.gradient_clipping, block.gradient_clipping)
            x = block.norm_out(x)

        if self.audio_tower.output_proj is not None:
            x = self.audio_tower.output_proj(x)
        embeds = self.embed_audio(x)  # [1, T_tok, 2560]
        self.emitted_audio_tokens += int(embeds.shape[1])
        return embeds

    def push_pcm(self, pcm_16k: np.ndarray, min_tokens: int = 4) -> Optional[mx.array]:
        """Push raw 16 kHz PCM and return newly encoded `[1, T_tok, 2560]` audio embeddings if >= `min_tokens` ready.

        Each audio token = 4 mel frames = 40 ms (`min_tokens=4` -> 160 ms chunks; `min_tokens=12` -> 480 ms).
        """
        new_mel = self.mel_extractor.push_pcm(pcm_16k)
        if new_mel.shape[0] > 0:
            self._mel_pending = (
                new_mel if self._mel_pending.shape[0] == 0 else np.concatenate([self._mel_pending, new_mel], axis=0)
            )

        ready_tokens = self._mel_pending.shape[0] // 4
        if ready_tokens < max(1, int(min_tokens)):
            return None

        take_mel = ready_tokens * 4
        chunk_mel = self._mel_pending[:take_mel]
        self._mel_pending = self._mel_pending[take_mel:]

        x = self._sscp_step(chunk_mel, is_final=False)
        if x is None or x.shape[1] == 0:
            return None
        return self._encode_tokens(x)

    def flush(self) -> Optional[mx.array]:
        """Flush any remaining buffered mel frames (<4*min_tokens) at speech endpoint."""
        if self._mel_pending.shape[0] == 0:
            return None
        rem = self._mel_pending
        self._mel_pending = np.zeros((0, 128), dtype=np.float32)

        # First process full multiples of 4 without right-pad, then any 1..3 remainder with final right-pad
        full_4 = (rem.shape[0] // 4) * 4
        tail = rem.shape[0] - full_4
        parts: List[mx.array] = []
        if full_4 > 0:
            x_full = self._sscp_step(rem[:full_4], is_final=(tail == 0))
            if x_full is not None and x_full.shape[1] > 0:
                parts.append(self._encode_tokens(x_full))
        if tail > 0:
            x_tail = self._sscp_step(rem[full_4:], is_final=True)
            if x_tail is not None and x_tail.shape[1] > 0:
                parts.append(self._encode_tokens(x_tail))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


# ---------------------------------------------------------------------------
# Streaming Full-Duplex LLM Engine with L0..23 Audio Prefill & KV Rollback
# ---------------------------------------------------------------------------


def clone_kv_caches(caches: List[Any]) -> List[Dict[str, Any]]:
    """Lightweight snapshot of Gemma 4's 24 primary KV caches for instant barge-in / ignore rollback."""
    snap: List[Dict[str, Any]] = []
    for c in caches:
        if c is None:
            snap.append({"none": True})
            continue
        is_quant = isinstance(c, QuantizedKVCache)
        item: Dict[str, Any] = {
            "none": False,
            "offset": int(c.offset),
            "is_rotating": isinstance(c, RotatingKVCache),
            "is_quant": is_quant,
        }
        if isinstance(c, RotatingKVCache):
            item["_idx"] = int(c._idx)
            item["max_size"] = int(c.max_size)
            item["keep"] = int(c.keep)
        if getattr(c, "keys", None) is not None and getattr(c, "values", None) is not None:
            if is_quant:
                # QuantizedKVCache stores tuples of (q, scales, biases)
                item["keys"] = tuple(mx.array(t) for t in c.keys)
                item["values"] = tuple(mx.array(t) for t in c.values)
            elif isinstance(c, RotatingKVCache):
                item["keys"] = mx.array(c.keys)
                item["values"] = mx.array(c.values)
            else:
                n = int(c.offset)
                item["keys"] = mx.array(c.keys[:, :, :n, :])
                item["values"] = mx.array(c.values[:, :, :n, :])
        else:
            item["keys"] = None
            item["values"] = None
        snap.append(item)
    return snap


def restore_kv_caches(caches: List[Any], snap: List[Dict[str, Any]]) -> None:
    """Restore Gemma 4's 24 primary KV caches in-place from a snapshot."""
    for c, item in zip(caches, snap):
        if item.get("none") or c is None:
            continue
        c.offset = int(item["offset"])
        if item.get("is_rotating"):
            c._idx = int(item["_idx"])
        if item["keys"] is None:
            c.keys = None
            c.values = None
        elif item.get("is_quant"):
            c.keys = tuple(mx.array(t) for t in item["keys"])
            c.values = tuple(mx.array(t) for t in item["values"])
        else:
            c.keys = mx.array(item["keys"])
            c.values = mx.array(item["values"])


@dataclass
class StreamingTokenStep:
    """One emitted decode step, optionally carrying `(e_tok, h_norm)` for v9 Continuous Mimi FlowBridge."""
    token_id: int
    text_piece: str
    e_tok: Optional[mx.array] = None    # [1, 1, 2560]
    h_norm: Optional[mx.array] = None   # [1, 1, 2560]


class _QuantSDPAHint:
    """Lightweight read-only marker so KV-shared layers (`L24..41`) invoke quantized SDPA on donor KV tuples."""

    __slots__ = ("bits", "group_size")

    def __init__(self, bits: int, group_size: int = 64) -> None:
        self.bits = int(bits)
        self.group_size = int(group_size)


class StreamingGemma4VoiceEngine:
    """High-efficiency, true-streaming MLX Gemma 4 E4B voice engine.

    Supports:
      - Streaming audio prefill while the user is still speaking (`prefill_audio_embeds` runs L0..23 ONLY!).
      - Persistent multi-turn KV cache (system prompt prefilled once; snapshot/restore for barge-in).
      - Vision tower stripping (-336 MB), audio_tower INT8/INT4 quant (-300..445 MB), mmap PLE (-1.58 GB).
      - Optional `(e_tok, h_norm)` capture per token for continuous speech output (`v9` FlowBridge).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_GEMMA4_E4B_MODEL,
        *,
        adapter_path: Optional[str] = None,
        audio_quant_bits: int = 0,
        mmap_ple: bool = True,
        strip_vision: bool = True,
        kv_bits: Optional[int] = None,
        system_prompt: str = "",
        mlx_lock: Optional[Any] = None,
    ) -> None:
        import contextlib

        self.model_id = model_id
        self.kv_bits = kv_bits
        self.audio_quant_bits = audio_quant_bits
        self.mmap_ple_enabled = False
        self._mlx_lock = mlx_lock if mlx_lock is not None else contextlib.nullcontext()
        t0 = time.monotonic()

        self.model_dir = resolve_model_dir(model_id)
        self.model, self.processor = mlx_vlm_load(str(self.model_dir))
        self.tokenizer = self.processor.tokenizer
        self.lm = self.model.language_model
        self.text_model = self.lm.model

        if adapter_path and Path(adapter_path).exists():
            from mlx_vlm.trainer.peft.utils import load_adapters

            load_adapters(self.lm, str(adapter_path))
            print(f"[Gemma4] Loaded language_model LoRA adapter <- {adapter_path}", flush=True)

        # 1. Strip unused vision tower (-336 MB)
        self.stripped_modules = strip_vision_tower(self.model) if strip_vision else []

        # 2. Quantize BF16 audio_tower (-300 to -445 MB)
        self.quantized_audio_linears = (
            quantize_audio_tower(self.model, bits=audio_quant_bits) if audio_quant_bits in (4, 8) else 0
        )

        # 3. Offload 1.58 GB PLE table to zero-copy OS mmap
        if mmap_ple:
            self.mmap_ple_enabled = install_mmap_ple(self.model, self.model_dir)

        # Special token IDs from config / tokenizer
        self.bos_id = int(
            getattr(self.model.config.text_config, "bos_token_id", None)
            or getattr(self.tokenizer, "bos_token_id", None)
            or self.tokenizer.convert_tokens_to_ids("<bos>")
        )
        self.boa_id = int(
            getattr(self.model.config, "boa_token_id", None)
            or self.tokenizer.convert_tokens_to_ids("<|audio>")
        )
        self.audio_id = int(
            getattr(self.model.config, "audio_token_id", None)
            or self.tokenizer.convert_tokens_to_ids("<|audio|>")
        )
        self.eoa_id = int(
            getattr(self.model.config, "eoa_token_id", None)
            or self.tokenizer.convert_tokens_to_ids("<audio|>")
        )
        self.sot_id = int(self.tokenizer.convert_tokens_to_ids("<|turn>"))   # 105
        self.eot_id = int(self.tokenizer.convert_tokens_to_ids("<turn|>"))   # 106
        self.nl_id = int(self.tokenizer.encode("\n", add_special_tokens=False)[-1])  # 107
        self.soc_id = int(self.tokenizer.convert_tokens_to_ids("<|channel>"))  # 100
        self.eoc_id = int(self.tokenizer.convert_tokens_to_ids("<channel|>"))  # 101
        self.sotc_id = int(self.tokenizer.convert_tokens_to_ids("<|tool_call>") or -1)  # 48
        self.eotc_id = int(self.tokenizer.convert_tokens_to_ids("<tool_call|>") or -1)  # 49
        self.quote_id = int(self.tokenizer.convert_tokens_to_ids('<|"|>') or -1)  # 52
        if self.sotc_id == self.tokenizer.unk_token_id:
            self.sotc_id = -1
        if self.eotc_id == self.tokenizer.unk_token_id:
            self.eotc_id = -1
        if self.quote_id == self.tokenizer.unk_token_id:
            self.quote_id = -1

        eos_cfg = getattr(self.model.config, "eos_token_id", None) or getattr(self.tokenizer, "eos_token_id", 1)
        self.eos_ids = set(eos_cfg if isinstance(eos_cfg, list) else [int(eos_cfg)])
        self.eos_ids.add(self.eot_id)

        # Precompute token IDs containing `<` (excluding EOS/special tokens) for hard logit-level
        # prevention of stray `<TOOL ... />` emissions during `[Proactive Result]` briefings!
        special_keep = set(self.eos_ids) | {self.bos_id, self.boa_id, self.audio_id, self.eoa_id, self.sot_id, self.eot_id, self.soc_id, self.eoc_id}
        tool_ban: List[int] = []
        try:
            vocab = self.tokenizer.get_vocab()
            for tok_str, tid in vocab.items():
                if tid in special_keep:
                    continue
                if "<" in tok_str:
                    tool_ban.append(int(tid))
        except Exception:
            for s_ban in ("<", " <", "<TOOL", " <TOOL", "\n<"):
                for tid in self.tokenizer.encode(s_ban, add_special_tokens=False):
                    if tid not in special_keep:
                        tool_ban.append(int(tid))
        if self.sotc_id >= 0:
            tool_ban.append(int(self.sotc_id))
        self._tool_tag_ban_mx: Optional[mx.array] = mx.array(sorted(set(tool_ban)), dtype=mx.int32) if tool_ban else None

        # Precompute turn boundary token sequences
        self._user_audio_open_ids = self.tokenizer.encode("<|turn>user\n", add_special_tokens=False) + [self.boa_id]
        self._user_audio_close_ids = [self.eoa_id, self.eot_id, self.nl_id] + self.tokenizer.encode(
            "<|turn>model\n", add_special_tokens=False
        )
        self._model_close_ids = [self.eot_id, self.nl_id]

        # Pre-cache row 0 of PLE (`[1, 1, 42, 256]`) so streaming audio chunks NEVER touch PLE table
        if self.text_model.hidden_size_per_layer_input:
            self._ple_zero_row = self.text_model.get_per_layer_inputs(mx.array([[0]], dtype=mx.int32))
            mx.eval(self._ple_zero_row)
        else:
            self._ple_zero_row = None

        # Causal streaming audio encoder (main conversation + lightweight zero-weight overlap probe)
        self.audio_encoder = StreamingGemma4AudioEncoder(self.model, self.processor.feature_extractor)
        self._overlap_audio_encoder: Optional[StreamingGemma4AudioEncoder] = None
        self._overlap_probe_cache: Optional[List[Any]] = None
        self._overlap_probe_snap: Optional[List[Dict[str, Any]]] = None
        self._overlap_label_ids: Optional[Dict[str, int]] = None
        self._overlap_close_ids: Optional[List[int]] = None

        # v14.2: Detached frozen-KV semantic End-of-Turn (COMPLETE vs WAIT) probe (0 extra weights)
        self._eot_probe_cache: Optional[List[Any]] = None
        self._eot_probe_snap: Optional[List[Dict[str, Any]]] = None
        self._eot_label_ids: Optional[Dict[str, int]] = None

        # v14.3: Detached frozen-KV verbatim "what Gemma 4 heard" ASR probe (0 extra weights)
        self._asr_probe_cache: Optional[List[Any]] = None
        self._asr_probe_snap: Optional[List[Dict[str, Any]]] = None
        self._overlap_fork_probe_cache: Optional[List[Any]] = None
        self._overlap_fork_probe_snap: Optional[List[Dict[str, Any]]] = None
        self._prefetch_probe_cache: Optional[List[Any]] = None
        self._prefetch_probe_snap: Optional[List[Dict[str, Any]]] = None

        # Persistent KV cache (only 24 primary layers! Layers 24..41 share KV from <24)
        self.first_kv_shared_idx = int(self.text_model.first_kv_shared_layer_idx)  # 24
        self.cache: List[Any] = self._make_cache()
        self._shared_kv_hints: List[Any] = self._make_shared_kv_hints()
        self.system_prompt: str = system_prompt
        self._base_cache_snap: Optional[List[Dict[str, Any]]] = None
        self._audio_turn_open: bool = False
        self._turn_start_snap: Optional[List[Dict[str, Any]]] = None
        # v14 Speculative Listening state (zero extra weights; session-wide hypothesis pool)
        self.hypothesis_pool: HypothesisPool = HypothesisPool(max_ngram=4, max_sequences=64, max_continuation=24)
        self._active_spec_draft: Optional[SpeculativeDraft] = None
        self._last_stashed_draft: Optional[SpeculativeDraft] = None
        self._spec_pre_draft_snap: Optional[List[Dict[str, Any]]] = None
        self._spec_audio_snap: Optional[Dict[str, Any]] = None
        self._spec_draft_state: Optional[Dict[str, Any]] = None

        if system_prompt:
            self.set_system_prompt(system_prompt)

        self.load_time_s = time.monotonic() - t0

    def _make_shared_kv_hints(self) -> List[Any]:
        """Build read-only SDPA hints for layers 24..41 when donor full-attention caches are quantized."""
        hints: List[Any] = []
        n_total = len(self.text_model.layers)
        for idx in range(self.first_kv_shared_idx, n_total):
            donor_idx = self.text_model.previous_kvs[idx]
            donor_cache = self.cache[donor_idx] if donor_idx < len(self.cache) else None
            if isinstance(donor_cache, QuantizedKVCache):
                hints.append(_QuantSDPAHint(bits=donor_cache.bits, group_size=donor_cache.group_size))
            else:
                hints.append(None)
        return hints

    def _make_cache(self) -> List[Any]:
        caches = self.model.make_cache()
        if self.kv_bits in (4, 8):
            out = []
            for c in caches:
                if isinstance(c, KVCache) and not isinstance(c, RotatingKVCache):
                    out.append(QuantizedKVCache(group_size=64, bits=int(self.kv_bits)))
                else:
                    out.append(c)
            return out
        return caches

    @property
    def kv_seq_len(self) -> int:
        if not self.cache:
            return 0
        return int(self.cache[0].offset)

    def _run_layers_0_to_23(
        self,
        h: mx.array,
        per_layer_inputs: Optional[mx.array],
        target_cache: Optional[List[Any]] = None,
    ) -> None:
        """Exact 43%-skip prefill: updates persistent KV cache for Layers 0..23 ONLY.

        Because Layers 24..41 have NO KV cache and strictly consume donor KV from Layers <24,
        skipping Layers 24..41 during streaming prefill is 100% mathematically identical to a full pass.
        """
        cache_ref = self.cache if target_cache is None else target_cache
        with self._mlx_lock:
            tm = self.text_model
            if tm.hidden_size_per_layer_input:
                pli_all = tm.project_per_layer_inputs(h, per_layer_inputs)
                # Only slice first 24 layers
                pli_list = [pli_all[:, :, i, :] for i in range(self.first_kv_shared_idx)]
            else:
                pli_list = [None] * self.first_kv_shared_idx

            masks = tm._make_masks(h, cache_ref + [None] * (len(tm.layers) - len(cache_ref)), None)
            for idx in range(self.first_kv_shared_idx):
                h, _, _ = tm.layers[idx](
                    h,
                    masks[idx],
                    cache_ref[idx],
                    per_layer_input=pli_list[idx],
                    shared_kv=None,
                    offset=None,
                )
            # Materialize updated KV cache tensors so Metal frees intermediate activations
            to_eval = []
            for c in cache_ref:
                for attr in (c.keys, c.values):
                    if attr is None:
                        continue
                    if isinstance(attr, tuple):
                        to_eval.extend(attr)
                    else:
                        to_eval.append(attr)
            if to_eval:
                mx.eval(to_eval)

    def _run_full_and_logits(
        self,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        per_layer_inputs: Optional[mx.array] = None,
        logits_to_keep: int = 1,
        return_h_norm: bool = False,
        target_cache: Optional[List[Any]] = None,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """Run full 42-layer forward pass (with L24..41 prefix trimmed to `logits_to_keep`) and return logits."""
        cache_ref = self.cache if target_cache is None else target_cache
        with self._mlx_lock:
            full_cache = list(cache_ref) + self._shared_kv_hints
            h_norm = self.text_model(
                inputs=input_ids,
                inputs_embeds=inputs_embeds,
                cache=full_cache,
                per_layer_inputs=per_layer_inputs,
                logits_to_keep=logits_to_keep,
            )
            if logits_to_keep:
                h_norm = h_norm[:, -int(logits_to_keep) :, :]
            logits = self.lm.logits_from_hidden(h_norm)
            mx.eval(logits)
            return logits, (h_norm if return_h_norm else None)

    def prefill_text_ids_fast(
        self,
        token_ids: Sequence[int],
        target_cache: Optional[List[Any]] = None,
    ) -> None:
        """Prefill text tokens through Layers 0..23 ONLY (43% faster than full prefill)."""
        if not token_ids:
            return
        ids_mx = mx.array([list(token_ids)], dtype=mx.int32)
        h = self.text_model.embed_tokens(ids_mx) * self.text_model.embed_scale
        pli = self.text_model.get_per_layer_inputs(ids_mx) if self.text_model.hidden_size_per_layer_input else None
        self._run_layers_0_to_23(h, pli, target_cache=target_cache)

    def prefill_audio_embeds_fast(
        self,
        audio_embeds: mx.array,
        target_cache: Optional[List[Any]] = None,
    ) -> None:
        """Prefill streaming `[1, T_tok, 2560]` audio embeddings through Layers 0..23 ONLY!

        Uses the pre-cached PLE row 0 (zero PLE table access) and skips all 18 KV-shared layers.
        """
        if audio_embeds is None or audio_embeds.shape[1] == 0:
            return
        T = int(audio_embeds.shape[1])
        h = audio_embeds.astype(self.text_model.norm.weight.dtype)
        if self._ple_zero_row is not None:
            pli = mx.broadcast_to(self._ple_zero_row, (1, T, self._ple_zero_row.shape[2], self._ple_zero_row.shape[3]))
        else:
            pli = None
        self._run_layers_0_to_23(h, pli, target_cache=target_cache)

    # ── Zero-RAM Native Semantic Overlap Probe (v13 Full-Duplex Floor Control) ──

    _OVERLAP_PROBE_PROMPT = (
        "You are a full-duplex call turn-taking classifier. Listen to the short user audio clip heard while the assistant was speaking.\n"
        "Output ONLY ONE capital letter:\n"
        "B = pure minimal backchannel ONLY (mm, mhm, uh-huh, yeah, yup, okay, right, sure, hmm, haan, achha, aama, sari) — user is passively listening; assistant keeps talking.\n"
        "Y = floor handoff / yield (you go first, go ahead, sorry go ahead, no you go, after you, keep going, please continue, aap boliye, neenga sollunga) — user explicitly tells assistant to speak.\n"
        "I = interruption, clarification, or new turn (wait, hold on, stop, what, sorry?, pardon, excuse me, no, actually, hey, ruko, nillu, or any question/request) — assistant MUST PAUSE immediately.\n"
        "N = non-speech (silence, breath, cough, desk tap)."
    )

    def init_overlap_probe(self) -> float:
        """Pre-prefill the frozen ~110-token overlap classifier prompt into a tiny detached KV cache.

        Zero extra model weights; reuses `self.model.audio_tower` + `self.text_model` with a separate
        scratch cache so live conversation KV is never touched.
        """
        t0 = time.monotonic()
        if self._overlap_audio_encoder is None:
            self._overlap_audio_encoder = StreamingGemma4AudioEncoder(
                self.model, self.processor.feature_extractor
            )
        probe_cache = self._make_cache()
        sys_text = f"<bos><|turn>system\n{self._OVERLAP_PROBE_PROMPT}<turn|>\n<|turn>user\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False) + [self.boa_id]
        self.prefill_text_ids_fast(sys_ids, target_cache=probe_cache)
        self._overlap_probe_snap = clone_kv_caches(probe_cache)
        self._overlap_probe_cache = probe_cache
        self._overlap_close_ids = list(self._user_audio_close_ids)

        label_ids: Dict[str, int] = {}
        for ch in ("B", "I", "Y", "N"):
            ids = self.tokenizer.encode(ch, add_special_tokens=False)
            if not ids:
                raise RuntimeError(f"Tokenizer returned empty IDs for overlap label {ch!r}")
            label_ids[ch] = int(ids[-1])
        self._overlap_label_ids = label_ids
        return (time.monotonic() - t0) * 1000.0

    def classify_overlap_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        backchannel_min_prob: float = 0.78,
        yield_min_prob: float = 0.45,
    ) -> Dict[str, Any]:
        """Classify a short 16 kHz overlapping user clip into BACKCHANNEL / INTERRUPT / YIELD / NOISE.

        Uses ONE forward pass over the pre-cached overlap prompt + 6..16 audio tokens (~95 ms on
        Apple Silicon MLX, ~13 MB KV cache, 0 MB extra weights, never touches main conversation KV).
        """
        t0 = time.monotonic()
        if self._overlap_probe_snap is None or self._overlap_probe_cache is None:
            self.init_overlap_probe()
        assert self._overlap_audio_encoder is not None
        assert self._overlap_probe_cache is not None
        assert self._overlap_probe_snap is not None
        assert self._overlap_label_ids is not None
        assert self._overlap_close_ids is not None

        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if pcm.size < int(0.08 * MIC_SR):
            return {
                "label": "NOISE",
                "probs": {"B": 0.0, "I": 0.0, "Y": 0.0, "N": 1.0},
                "latency_ms": (time.monotonic() - t0) * 1000.0,
                "audio_tokens": 0,
            }

        # Pure silence / sub-noise floor fast exit (0.0 ms, avoids amplifying static)
        peak = float(np.max(np.abs(pcm)))
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12))
        if peak < 0.006 or rms < 0.0012:
            return {
                "label": "NOISE",
                "probs": {"B": 0.0, "I": 0.0, "Y": 0.0, "N": 1.0},
                "latency_ms": (time.monotonic() - t0) * 1000.0,
                "audio_tokens": 0,
            }

        # Normalize clip peak gently so quiet "Mm" or "Wait" is crisp for USM Conformer
        pcm = np.clip(pcm * min(6.0, 0.35 / peak), -1.0, 1.0).astype(np.float32)

        # Restore frozen base probe cache (<0.5 ms) & encode clip offline in 1 shot
        restore_kv_caches(self._overlap_probe_cache, self._overlap_probe_snap)
        self._overlap_audio_encoder.reset()
        with self._mlx_lock:
            emb1 = self._overlap_audio_encoder.push_pcm(pcm, min_tokens=1)
            emb2 = self._overlap_audio_encoder.flush()
            parts = [e for e in (emb1, emb2) if e is not None and e.shape[1] > 0]
            if not parts:
                return {
                    "label": "NOISE",
                    "probs": {"B": 0.0, "I": 0.0, "Y": 0.0, "N": 1.0},
                    "latency_ms": (time.monotonic() - t0) * 1000.0,
                    "audio_tokens": 0,
                }
            audio_emb = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
            n_audio_tok = int(audio_emb.shape[1])

        self.prefill_audio_embeds_fast(audio_emb, target_cache=self._overlap_probe_cache)
        close_ids = self._overlap_close_ids
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1], target_cache=self._overlap_probe_cache)
        logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            target_cache=self._overlap_probe_cache,
        )
        # Extract exact 4-way softmax over {B, I, Y, N}
        last_logits = logits[0, -1, :]
        keys = ("B", "I", "Y", "N")
        sel_ids = mx.array([self._overlap_label_ids[k] for k in keys], dtype=mx.int32)
        sel_vals = np.array(last_logits[sel_ids].astype(mx.float32).tolist(), dtype=np.float64)
        sel_vals = sel_vals - float(np.max(sel_vals))
        exps = np.exp(sel_vals)
        probs_arr = exps / float(np.sum(exps) + 1e-12)
        probs = {k: float(p) for k, p in zip(keys, probs_arr)}

        # Calibrated decision rule: require clear confidence to ignore/keep talking;
        # otherwise prefer safe pause (INTERRUPT) on ambiguous clips.
        if probs["Y"] >= yield_min_prob and probs["Y"] >= probs["I"]:
            label = "YIELD"
        elif probs["B"] >= backchannel_min_prob and probs["B"] > probs["I"]:
            label = "BACKCHANNEL"
        elif probs["N"] >= 0.65 and probs["I"] < 0.25:
            label = "NOISE"
        else:
            label = "INTERRUPT"

        return {
            "label": label,
            "probs": probs,
            "latency_ms": (time.monotonic() - t0) * 1000.0,
            "audio_tokens": n_audio_tok,
        }

    # ── v14.2 Zero-Weight Model-Driven Semantic Turn-Taking (COMPLETE vs WAIT) Probe ──

    _EOT_PROBE_PROMPT = (
        "You are a strict turn-taking classifier for a live multilingual voice call (English, Indian English, Hindi, Tamil). "
        "Listen carefully to the LAST words of the user's audio and decide if the user is STILL MID-SENTENCE or FINISHED. "
        "Reply with ONLY one single letter: W or C.\n"
        "W = WAIT / INCOMPLETE (sentence cut off or trailing off on a preposition like 'to/in/for/from/at/about', "
        "conjunction like 'and/but/so/because', filler like 'um/uh', or missing the main noun/object — e.g. "
        "'I want to check the weather in, um', 'Can you find me a load from Dallas to', 'So basically I was thinking'; "
        "Hindi trailing cues like 'मतलब / अरे / कि / क्योंकि / से / और / का' e.g. 'मुझे जानना है कि आज मौसम कैसा है, मतलब'; "
        "Tamil trailing cues like 'அதாவது / என்னன்னா / உம் / ஏன்னா / இடையில / யாருன்னு / எவ்வளவுன்னு' e.g. 'ஒரு நிமிஷம், எனக்கு தெரிஞ்சுக்கணும் என்னன்னா').\n"
        "C = COMPLETE (full, grammatically complete question, command, or greeting ready for an immediate answer — e.g. "
        "'What is the weather in Tokyo right now?', 'Find flatbed loads from Dallas to Atlanta.', 'Hello, how are you?', "
        "'दिल्ली में अभी मौसम कैसा है?', 'சென்னையில் இப்போ வெதர் எப்படி இருக்கு?').\n"
        "When in doubt or if the ending sounds unfinished, ALWAYS output W."
    )

    def init_eot_probe(self) -> float:
        """Pre-prefill the detached ~100-token semantic turn-taking probe into a scratch KV cache."""
        t0 = time.monotonic()
        if self._overlap_audio_encoder is None:
            self._overlap_audio_encoder = StreamingGemma4AudioEncoder(
                self.model, self.processor.feature_extractor
            )
        probe_cache = self._make_cache()
        sys_text = f"<bos><|turn>system\n{self._EOT_PROBE_PROMPT}<turn|>\n<|turn>user\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False) + [self.boa_id]
        self.prefill_text_ids_fast(sys_ids, target_cache=probe_cache)
        self._eot_probe_snap = clone_kv_caches(probe_cache)
        self._eot_probe_cache = probe_cache
        if self._overlap_close_ids is None:
            self._overlap_close_ids = list(self._user_audio_close_ids)

        label_ids: Dict[str, int] = {}
        for ch in ("C", "W"):
            ids = self.tokenizer.encode(ch, add_special_tokens=False)
            if not ids:
                raise RuntimeError(f"Tokenizer returned empty IDs for EoT label {ch!r}")
            label_ids[ch] = int(ids[-1])
        self._eot_label_ids = label_ids
        return (time.monotonic() - t0) * 1000.0

    def classify_turn_completeness(self, pcm_16k: np.ndarray) -> Dict[str, Any]:
        """Classify whether the user's utterance so far is COMPLETE (`C`) or INCOMPLETE/WAIT (`W`).

        Runs ONE forward pass over the last <=3.5s of user speech against a detached frozen-KV
        probe (~75-95 ms on Apple Silicon MLX, 0 extra weights, never touches main conversation KV).
        """
        t0 = time.monotonic()
        if self._eot_probe_snap is None or self._eot_probe_cache is None:
            self.init_eot_probe()
        assert self._overlap_audio_encoder is not None
        assert self._eot_probe_cache is not None
        assert self._eot_probe_snap is not None
        assert self._eot_label_ids is not None
        assert self._overlap_close_ids is not None

        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        max_samples = int(3.5 * MIC_SR)
        if pcm.size > max_samples:
            pcm = pcm[-max_samples:]
        if pcm.size < int(0.12 * MIC_SR):
            return {
                "label": "WAIT",
                "prob_complete": 0.20,
                "prob_wait": 0.80,
                "latency_ms": (time.monotonic() - t0) * 1000.0,
            }

        peak = float(np.max(np.abs(pcm)))
        if peak < 0.005:
            return {
                "label": "WAIT",
                "prob_complete": 0.15,
                "prob_wait": 0.85,
                "latency_ms": (time.monotonic() - t0) * 1000.0,
            }
        pcm = np.clip(pcm * min(5.0, 0.35 / peak), -1.0, 1.0).astype(np.float32)

        restore_kv_caches(self._eot_probe_cache, self._eot_probe_snap)
        self._overlap_audio_encoder.reset()
        with self._mlx_lock:
            emb1 = self._overlap_audio_encoder.push_pcm(pcm, min_tokens=1)
            emb2 = self._overlap_audio_encoder.flush()
            parts = [e for e in (emb1, emb2) if e is not None and e.shape[1] > 0]
            if not parts:
                return {
                    "label": "WAIT",
                    "prob_complete": 0.25,
                    "prob_wait": 0.75,
                    "latency_ms": (time.monotonic() - t0) * 1000.0,
                }
            audio_emb = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

        self.prefill_audio_embeds_fast(audio_emb, target_cache=self._eot_probe_cache)
        close_ids = self._overlap_close_ids
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1], target_cache=self._eot_probe_cache)
        logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            target_cache=self._eot_probe_cache,
        )
        last_logits = logits[0, -1, :]
        sel_ids = mx.array([self._eot_label_ids["C"], self._eot_label_ids["W"]], dtype=mx.int32)
        vals = np.array(last_logits[sel_ids].astype(mx.float32).tolist(), dtype=np.float64)
        vals = vals - float(np.max(vals))
        exps = np.exp(vals)
        p_c = float(exps[0] / (exps[0] + exps[1] + 1e-12))
        p_w = 1.0 - p_c
        return {
            "label": "COMPLETE" if p_c >= 0.65 else "WAIT",
            "prob_complete": p_c,
            "prob_wait": p_w,
            "latency_ms": (time.monotonic() - t0) * 1000.0,
        }

    # ── v14.3 Zero-Weight Detached "What Gemma 4 Heard" Verbatim Transcript Probe ──

    _ASR_PROBE_PROMPT = (
        "Transcribe the exact words spoken in the user's audio verbatim in the original language. "
        "Output ONLY the spoken words with no quotes, no labels, and no commentary. "
        "If there is only silence or noise with no intelligible speech, output [inaudible]."
    )

    def init_asr_probe(self) -> float:
        """Pre-prefill the detached verbatim transcription probe into a tiny scratch KV cache."""
        t0 = time.monotonic()
        if self._overlap_audio_encoder is None:
            self._overlap_audio_encoder = StreamingGemma4AudioEncoder(
                self.model, self.processor.feature_extractor
            )
        probe_cache = self._make_cache()
        sys_text = f"<bos><|turn>system\n{self._ASR_PROBE_PROMPT}<turn|>\n<|turn>user\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False) + [self.boa_id]
        self.prefill_text_ids_fast(sys_ids, target_cache=probe_cache)
        self._asr_probe_snap = clone_kv_caches(probe_cache)
        self._asr_probe_cache = probe_cache
        if self._overlap_close_ids is None:
            self._overlap_close_ids = list(self._user_audio_close_ids)
        return (time.monotonic() - t0) * 1000.0

    def transcribe_audio_clip(
        self,
        pcm_16k: np.ndarray,
        *,
        max_tokens: int = 48,
    ) -> Dict[str, Any]:
        """Transcribe a 16 kHz user audio clip using Gemma 4 E4B's own USM Conformer + LM.

        Runs on a detached scratch KV cache (`0 MB` extra weights, never touches the live
        conversation KV cache) so the UI can display exactly what Gemma 4 heard alongside
        audio-encoder token count and loudness telemetry.
        """
        t0 = time.monotonic()
        if self._asr_probe_snap is None or self._asr_probe_cache is None:
            self.init_asr_probe()
        assert self._overlap_audio_encoder is not None
        assert self._asr_probe_cache is not None
        assert self._asr_probe_snap is not None
        assert self._overlap_close_ids is not None

        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        duration_s = float(pcm.size) / float(MIC_SR)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12)) if pcm.size else 0.0
        rms_db = float(20.0 * math.log10(max(rms, 1e-6)))
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if pcm.size < int(0.10 * MIC_SR) or peak < 0.004:
            return {
                "text": "[inaudible]",
                "duration_s": round(duration_s, 2),
                "audio_tokens": 0,
                "rms_db": round(rms_db, 1),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        max_samples = int(12.0 * MIC_SR)
        if pcm.size > max_samples:
            pcm = pcm[-max_samples:]
        pcm = np.clip(pcm * min(5.0, 0.35 / peak), -1.0, 1.0).astype(np.float32)

        restore_kv_caches(self._asr_probe_cache, self._asr_probe_snap)
        self._overlap_audio_encoder.reset()
        with self._mlx_lock:
            emb1 = self._overlap_audio_encoder.push_pcm(pcm, min_tokens=1)
            emb2 = self._overlap_audio_encoder.flush()
            parts = [e for e in (emb1, emb2) if e is not None and e.shape[1] > 0]
            if not parts:
                return {
                    "text": "[inaudible]",
                    "duration_s": round(duration_s, 2),
                    "audio_tokens": 0,
                    "rms_db": round(rms_db, 1),
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
            audio_emb = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
            n_audio_tok = int(audio_emb.shape[1])

        self.prefill_audio_embeds_fast(audio_emb, target_cache=self._asr_probe_cache)
        close_ids = self._overlap_close_ids
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1], target_cache=self._asr_probe_cache)
        cur_logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            target_cache=self._asr_probe_cache,
        )

        visible_ids: List[int] = []
        in_thought = False
        for step_idx in range(max(4, int(max_tokens))):
            with self._mlx_lock:
                tok_id = self._sample_token(cur_logits, 0.0, 1.0)
            if tok_id in self.eos_ids:
                break
            if tok_id == self.soc_id:
                in_thought = True
            elif tok_id == self.eoc_id:
                in_thought = False
            elif not in_thought:
                visible_ids.append(tok_id)
            if step_idx + 1 >= int(max_tokens):
                break
            cur_logits, _ = self._run_full_and_logits(
                input_ids=mx.array([[tok_id]], dtype=mx.int32),
                logits_to_keep=1,
                target_cache=self._asr_probe_cache,
            )

        transcript = self.tokenizer.decode(visible_ids, skip_special_tokens=True).strip()
        transcript = " ".join(transcript.split()).strip("\"'")
        return {
            "text": transcript or "[inaudible]",
            "duration_s": round(duration_s, 2),
            "audio_tokens": n_audio_tok,
            "rms_db": round(rms_db, 1),
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    # ── v14.4 Dual-Lane Full-Duplex Overlap & Background Tool-Fork Probe ──

    _OVERLAP_FORK_PROMPT = (
        "You are a real-time full-duplex voice overlap router. The user spoke WHILE the assistant was speaking or running a tool.\n"
        "Output ONLY 2 or 3 plain lines (no markdown, no explanation):\n"
        "INTENT: BACKCHANNEL | ADDITIVE | REPLACE_TOOL | CANCEL_TOOL | INTERRUPT | NOISE\n"
        "HEARD: <exact words user said>\n"
        "TOOL: <tool_name> <json_args>  (REQUIRED whenever INTENT is ADDITIVE or REPLACE_TOOL and a listed tool fetches the item)\n\n"
        "Rules:\n"
        "- BACKCHANNEL: minimal acknowledgement only ('mm', 'uh-huh', 'yeah', 'okay', 'right', 'nice', 'got it', 'haan', 'aama') -> assistant keeps talking.\n"
        "- ADDITIVE: user adds another city/item/query WITHOUT cancelling what the assistant is currently saying "
        "(e.g. 'and also New Delhi', 'also check Mumbai', 'what about Tokyo too?', 'oh and set a 5 minute timer').\n"
        "- REPLACE_TOOL: user corrects/replaces the running or just-requested tool target ('oh wait, I meant Kochi instead', 'no, check Mumbai instead of Chennai', 'switch that to Tokyo'). Always emit the replacement TOOL line!\n"
        "- CANCEL_TOOL: user ONLY cancels a background lookup/tool without asking a new question ('cancel that lookup', 'don't check that', 'never mind checking that').\n"
        "- INTERRUPT: user explicitly tells the assistant to stop/wait or pivots to a new question ('wait stop, never mind, what time is it?', 'stop', 'wait', 'hold on', 'sorry what did you say?').\n"
        "- NOISE: silence, breath, cough, speaker echo, or unintelligible sound.\n\n"
        "Example 1:\n"
        "INTENT: ADDITIVE\n"
        "HEARD: and also New Delhi\n"
        'TOOL: check_weather {"location": "New Delhi"}\n\n'
        "Example 2:\n"
        "INTENT: REPLACE_TOOL\n"
        "HEARD: oh wait I meant Kochi instead\n"
        'TOOL: check_weather {"location": "Kochi"}\n\n'
        "Example 3:\n"
        "INTENT: BACKCHANNEL\n"
        "HEARD: uh-huh"
    )

    def init_overlap_fork_probe(self) -> float:
        """Pre-prefill the detached dual-lane overlap & tool-fork prompt into a scratch KV cache."""
        t0 = time.monotonic()
        if self._overlap_audio_encoder is None:
            self._overlap_audio_encoder = StreamingGemma4AudioEncoder(
                self.model, self.processor.feature_extractor
            )
        probe_cache = self._make_cache()
        sys_text = f"<bos><|turn>system\n{self._OVERLAP_FORK_PROMPT}<turn|>\n<|turn>user\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False)
        self.prefill_text_ids_fast(sys_ids, target_cache=probe_cache)
        self._overlap_fork_probe_snap = clone_kv_caches(probe_cache)
        self._overlap_fork_probe_cache = probe_cache
        if self._overlap_close_ids is None:
            self._overlap_close_ids = list(self._user_audio_close_ids)
        return (time.monotonic() - t0) * 1000.0

    def analyze_overlap_and_fork(
        self,
        pcm_16k: np.ndarray,
        *,
        active_assistant_text: str = "",
        last_tool_hint: str = "",
        active_tools_hint: str = "",
        tools_hint: str = "",
        available_tools: Optional[Sequence[str]] = None,
        max_tokens: int = 44,
    ) -> Dict[str, Any]:
        """Classify overlapping user speech into BACKCHANNEL / ADDITIVE (+ forked tool) / INTERRUPT / NOISE.

        Runs on a detached scratch KV cache (`0 MB` extra weights, never mutates live conversation KV)
        so the assistant can keep finishing its current utterance while forking background tools in parallel!
        """
        from agents.duplex_overlap import OverlapForkDecision, parse_overlap_fork_output

        t0 = time.monotonic()
        if self._overlap_fork_probe_snap is None or self._overlap_fork_probe_cache is None:
            self.init_overlap_fork_probe()
        assert self._overlap_audio_encoder is not None
        assert self._overlap_fork_probe_cache is not None
        assert self._overlap_fork_probe_snap is not None
        assert self._overlap_close_ids is not None

        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        duration_s = float(pcm.size) / float(MIC_SR)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12)) if pcm.size else 0.0
        rms_db = float(20.0 * math.log10(max(rms, 1e-6)))
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if pcm.size < int(0.10 * MIC_SR) or peak < 0.005:
            return {
                "intent": "NOISE",
                "action": "KEEP_TALKING",
                "heard_text": "",
                "tool_calls": [],
                "duration_s": round(duration_s, 2),
                "audio_tokens": 0,
                "rms_db": round(rms_db, 1),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "raw_output": "",
            }

        max_samples = int(6.0 * MIC_SR)
        if pcm.size > max_samples:
            pcm = pcm[-max_samples:]
        pcm = np.clip(pcm * min(5.5, 0.35 / peak), -1.0, 1.0).astype(np.float32)

        restore_kv_caches(self._overlap_fork_probe_cache, self._overlap_fork_probe_snap)
        ctx_parts: List[str] = []
        if active_assistant_text.strip():
            ctx_parts.append(f"[ASSISTANT_SPEAKING] {active_assistant_text.strip()[:220]}")
        if active_tools_hint.strip():
            ctx_parts.append(f"[RUNNING_TOOLS] {active_tools_hint.strip()[:160]}")
        if last_tool_hint.strip():
            ctx_parts.append(f"[LAST_TOOL] {last_tool_hint.strip()[:140]}")
        if tools_hint.strip():
            ctx_parts.append(f"[TOOLS] {tools_hint.strip()[:380]}")
        prefix_str = ("\n".join(ctx_parts) + "\n") if ctx_parts else ""
        prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=False) + [self.boa_id]
        self.prefill_text_ids_fast(prefix_ids, target_cache=self._overlap_fork_probe_cache)

        self._overlap_audio_encoder.reset()
        with self._mlx_lock:
            emb1 = self._overlap_audio_encoder.push_pcm(pcm, min_tokens=1)
            emb2 = self._overlap_audio_encoder.flush()
            parts = [e for e in (emb1, emb2) if e is not None and e.shape[1] > 0]
            if not parts:
                return {
                    "intent": "NOISE",
                    "action": "KEEP_TALKING",
                    "heard_text": "",
                    "tool_calls": [],
                    "duration_s": round(duration_s, 2),
                    "audio_tokens": 0,
                    "rms_db": round(rms_db, 1),
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "raw_output": "",
                }
            audio_emb = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
            n_audio_tok = int(audio_emb.shape[1])

        self.prefill_audio_embeds_fast(audio_emb, target_cache=self._overlap_fork_probe_cache)
        close_ids = self._overlap_close_ids
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1], target_cache=self._overlap_fork_probe_cache)
        cur_logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            target_cache=self._overlap_fork_probe_cache,
        )

        visible_pieces: List[str] = []
        in_thought = False
        in_native_call = False
        native_call_ids: List[int] = []
        ban_ids = [self.soc_id] if getattr(self, "soc_id", None) is not None else []
        for step_idx in range(max(8, int(max_tokens))):
            with self._mlx_lock:
                step_logits = cur_logits
                if ban_ids:
                    step_logits = step_logits.astype(mx.float32)
                    for bid in ban_ids:
                        step_logits = step_logits.at[:, :, bid].add(-1e9)
                tok_id = self._sample_token(step_logits, 0.0, 1.0)
            if tok_id in self.eos_ids:
                break
            if tok_id == self.soc_id:
                in_thought = True
            elif tok_id == self.eoc_id:
                in_thought = False
            elif self.sotc_id is not None and tok_id == self.sotc_id:
                in_native_call = True
                native_call_ids.clear()
            elif in_native_call:
                if self.eotc_id is not None and tok_id == self.eotc_id:
                    in_native_call = False
                    xml_tag = self._format_native_tool_call(native_call_ids)
                    if xml_tag:
                        visible_pieces.append("\nTOOL: " + xml_tag)
                    native_call_ids.clear()
                else:
                    native_call_ids.append(tok_id)
            elif not in_thought:
                piece = self.tokenizer.decode([tok_id], skip_special_tokens=True)
                visible_pieces.append(piece)
                # Fast early-stop (Fix 3): when no background tools are active and the first
                # INTENT line already commits to INTERRUPT, stop decoding immediately (~5-6 tok)
                # for 3-4x faster barge-in reaction; for BACKCHANNEL/NOISE stop after HEARD line.
                if "\n" in piece:
                    so_far = "".join(visible_pieces)
                    lines_so_far = [ln.strip() for ln in so_far.splitlines() if ln.strip()]
                    if lines_so_far:
                        l0 = lines_so_far[0].upper()
                        if not active_tools_hint.strip() and l0 in ("INTENT: INTERRUPT", "INTENT: HARD_INTERRUPT"):
                            break
                        if len(lines_so_far) >= 2 and l0 in ("INTENT: BACKCHANNEL", "INTENT: NOISE"):
                            break
            if step_idx + 1 >= int(max_tokens):
                break
            cur_logits, _ = self._run_full_and_logits(
                input_ids=mx.array([[tok_id]], dtype=mx.int32),
                logits_to_keep=1,
                target_cache=self._overlap_fork_probe_cache,
            )

        raw_out = "".join(visible_pieces).strip()
        dec = parse_overlap_fork_output(raw_out, available_tools=available_tools)
        # Duration-aware NOISE guard (Fix 3): sustained audible speech (>= 1.25s) is never
        # transient background noise — escalate to HARD_INTERRUPT so real sentences aren't dropped.
        if dec.intent == "NOISE" and duration_s >= 1.25 and rms_db > -34.0:
            dec = OverlapForkDecision(
                intent="INTERRUPT",
                action="HARD_INTERRUPT",
                heard_text=dec.heard_text,
                tool_calls=[],
                raw_output=dec.raw_output,
            )
        return {
            "intent": dec.intent,
            "action": dec.action,
            "heard_text": dec.heard_text,
            "tool_calls": dec.tool_calls,
            "duration_s": round(duration_s, 2),
            "audio_tokens": n_audio_tok,
            "rms_db": round(rms_db, 1),
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "raw_output": raw_out,
        }

    # ── v14.5 Mid-Sentence Anticipatory Read-Only Tool Pre-Fetch Probe ──

    _PREFETCH_PROBE_PROMPT = (
        "You are a fast anticipatory read-only tool pre-fetcher. Listen to the user's partial live speech (they may still be talking).\n"
        "If the user has ALREADY clearly named a city, leader, fact, news topic, currency, or time query for one of the read-only tools below, "
        "output ONLY 1-2 lines in the format:\n"
        "TOOL: <tool_name> <json_args>\n"
        "Otherwise (if the entity is incomplete, ambiguous, or no read-only tool applies), output ONLY:\n"
        "NONE\n\n"
        "Allowed read-only tools: check_weather(location), world_fact(query), web_search(query), get_time(timezone), "
        "latest_news(topic), currency_rate(amount, from_currency, to_currency), convert_units(value, from_unit, to_unit), calculate(expression).\n"
        "NEVER emit side-effect tools (timers, reminders, notes, bookings). Output ONLY `TOOL: ...` lines or `NONE`."
    )

    def init_prefetch_probe(self) -> float:
        """Pre-prefill the detached mid-sentence read-only tool pre-fetch prompt into a scratch KV cache."""
        t0 = time.monotonic()
        if self._overlap_audio_encoder is None:
            self._overlap_audio_encoder = StreamingGemma4AudioEncoder(
                self.model, self.processor.feature_extractor
            )
        probe_cache = self._make_cache()
        sys_text = f"<bos><|turn>system\n{self._PREFETCH_PROBE_PROMPT}<turn|>\n<|turn>user\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False) + [self.boa_id]
        self.prefill_text_ids_fast(sys_ids, target_cache=probe_cache)
        self._prefetch_probe_snap = clone_kv_caches(probe_cache)
        self._prefetch_probe_cache = probe_cache
        if self._overlap_close_ids is None:
            self._overlap_close_ids = list(self._user_audio_close_ids)
        return (time.monotonic() - t0) * 1000.0

    def prefetch_tools_from_partial_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        available_tools: Optional[Sequence[str]] = None,
        max_tokens: int = 32,
    ) -> Dict[str, Any]:
        """Identify already-complete read-only tool calls from mid-sentence audio before the user stops talking."""
        from agents.duplex_overlap import parse_prefetch_tool_output

        t0 = time.monotonic()
        if self._prefetch_probe_snap is None or self._prefetch_probe_cache is None:
            self.init_prefetch_probe()
        assert self._overlap_audio_encoder is not None
        assert self._prefetch_probe_cache is not None
        assert self._prefetch_probe_snap is not None
        assert self._overlap_close_ids is not None

        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if pcm.size < int(1.0 * MIC_SR) or peak < 0.005:
            return {"tool_calls": [], "latency_ms": round((time.monotonic() - t0) * 1000.0, 1), "raw_output": ""}

        max_samples = int(8.0 * MIC_SR)
        if pcm.size > max_samples:
            pcm = pcm[-max_samples:]
        pcm = np.clip(pcm * min(5.0, 0.35 / peak), -1.0, 1.0).astype(np.float32)

        restore_kv_caches(self._prefetch_probe_cache, self._prefetch_probe_snap)
        self._overlap_audio_encoder.reset()
        with self._mlx_lock:
            emb1 = self._overlap_audio_encoder.push_pcm(pcm, min_tokens=1)
            emb2 = self._overlap_audio_encoder.flush()
            parts = [e for e in (emb1, emb2) if e is not None and e.shape[1] > 0]
            if not parts:
                return {"tool_calls": [], "latency_ms": round((time.monotonic() - t0) * 1000.0, 1), "raw_output": ""}
            audio_emb = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

        self.prefill_audio_embeds_fast(audio_emb, target_cache=self._prefetch_probe_cache)
        close_ids = self._overlap_close_ids
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1], target_cache=self._prefetch_probe_cache)
        cur_logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            target_cache=self._prefetch_probe_cache,
        )

        pieces: List[str] = []
        in_thought = False
        in_native_call = False
        native_call_ids: List[int] = []
        ban_ids = [self.soc_id] if getattr(self, "soc_id", None) is not None else []
        for step_idx in range(max(6, int(max_tokens))):
            with self._mlx_lock:
                step_logits = cur_logits
                if ban_ids:
                    step_logits = step_logits.astype(mx.float32)
                    for bid in ban_ids:
                        step_logits = step_logits.at[:, :, bid].add(-1e9)
                tok_id = self._sample_token(step_logits, 0.0, 1.0)
            if tok_id in self.eos_ids:
                break
            if tok_id == self.soc_id:
                in_thought = True
            elif tok_id == self.eoc_id:
                in_thought = False
            elif self.sotc_id is not None and tok_id == self.sotc_id:
                in_native_call = True
                native_call_ids.clear()
            elif in_native_call:
                if self.eotc_id is not None and tok_id == self.eotc_id:
                    in_native_call = False
                    xml_tag = self._format_native_tool_call(native_call_ids)
                    if xml_tag:
                        pieces.append("\nTOOL: " + xml_tag)
                    native_call_ids.clear()
                else:
                    native_call_ids.append(tok_id)
            elif not in_thought:
                pieces.append(self.tokenizer.decode([tok_id], skip_special_tokens=True))
            if step_idx + 1 >= int(max_tokens):
                break
            cur_logits, _ = self._run_full_and_logits(
                input_ids=mx.array([[tok_id]], dtype=mx.int32),
                logits_to_keep=1,
                target_cache=self._prefetch_probe_cache,
            )

        raw_out = "".join(pieces).strip()
        calls = parse_prefetch_tool_output(raw_out, available_tools=available_tools)
        return {
            "tool_calls": calls,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "raw_output": raw_out,
        }

    def set_system_prompt(self, system_prompt: str) -> float:
        """Reset conversation KV cache and prefill the system prompt once (using L0..23 fast prefill)."""
        t0 = time.monotonic()
        self.system_prompt = system_prompt
        self.cache = self._make_cache()
        self._audio_turn_open = False
        self.audio_encoder.reset()

        sys_text = f"<bos><|turn>system\n{system_prompt}<turn|>\n"
        sys_ids = self.tokenizer.encode(sys_text, add_special_tokens=False)
        self.prefill_text_ids_fast(sys_ids)
        self._base_cache_snap = clone_kv_caches(self.cache)
        return (time.monotonic() - t0) * 1000.0

    def reset_conversation(self) -> None:
        """Restore KV cache back to just after the system prompt (<1 ms)."""
        self.audio_encoder.reset()
        self._audio_turn_open = False
        self._active_spec_draft = None
        self._last_stashed_draft = None
        self._spec_pre_draft_snap = None
        self._spec_audio_snap = None
        self._spec_draft_state = None
        self.hypothesis_pool.clear()
        if self._base_cache_snap is not None:
            restore_kv_caches(self.cache, self._base_cache_snap)
        else:
            self.cache = self._make_cache()

    def snapshot_cache(self) -> List[Dict[str, Any]]:
        return clone_kv_caches(self.cache)

    def restore_cache(self, snap: List[Dict[str, Any]]) -> None:
        restore_kv_caches(self.cache, snap)
        self._audio_turn_open = False

    # ── Streaming User Speech API ──────────────────────────────────────────

    def begin_user_audio_turn(self, prefix_text: str = "") -> None:
        """Open a live streaming user audio turn (snapshots KV for rollback & prefills `<|turn>user\\n<|audio>`)."""
        self._turn_start_snap = self.snapshot_cache()
        self._active_spec_draft = None
        self._last_stashed_draft = None
        self._spec_pre_draft_snap = None
        self._spec_audio_snap = None
        self._spec_draft_state = None
        self.audio_encoder.reset()
        ids = list(self._user_audio_open_ids)
        if prefix_text:
            # Optional inline state tag before audio (e.g. `[BG_EVENT] ...`)
            ids = (
                self.tokenizer.encode(f"<|turn>user\n{prefix_text}\n", add_special_tokens=False)
                + [self.boa_id]
            )
        self.prefill_text_ids_fast(ids)
        self._audio_turn_open = True

    def stream_user_audio_chunk(self, pcm_16k: np.ndarray, min_tokens: int = 4) -> Tuple[int, float]:
        """Encode new 16 kHz PCM chunk causally & prefill into Layers 0..23 while the user is still speaking!

        Returns `(n_audio_tokens_prefilled, elapsed_ms)`.
        """
        if not self._audio_turn_open:
            self.begin_user_audio_turn()
        t0 = time.monotonic()
        with self._mlx_lock:
            embeds = self.audio_encoder.push_pcm(pcm_16k, min_tokens=min_tokens)
            if embeds is None or embeds.shape[1] == 0:
                return 0, (time.monotonic() - t0) * 1000.0
            self.prefill_audio_embeds_fast(embeds)
            return int(embeds.shape[1]), (time.monotonic() - t0) * 1000.0

    def abort_user_audio_turn(self) -> None:
        """Roll back an aborted/false-alarm streaming audio turn to before `begin_user_audio_turn()`."""
        self.audio_encoder.reset()
        self._active_spec_draft = None
        self._last_stashed_draft = None
        self._spec_pre_draft_snap = None
        self._spec_audio_snap = None
        self._spec_draft_state = None
        if self._turn_start_snap is not None:
            self.restore_cache(self._turn_start_snap)
            self._turn_start_snap = None
        self._audio_turn_open = False

    def commit_user_text_turn(self, text: str) -> mx.array:
        """Prefill a text-only user turn (e.g. `[TOOL_RESULT ...]` or `[BG_EVENT]`) and return first logits."""
        ids = self.tokenizer.encode(f"<|turn>user\n{text}<turn|>\n<|turn>model\n", add_special_tokens=False)
        if len(ids) > 1:
            self.prefill_text_ids_fast(ids[:-1])
        logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
        )
        mx.eval(logits)
        return logits

    def finish_user_audio_and_start_reply(
        self,
        suffix_text: str = "",
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
        cancel_event: Optional[Any] = None,
        return_continuous_features: bool = False,
    ) -> Generator[StreamingTokenStep, None, Dict[str, Any]]:
        """Flush final audio tail (<160 ms), close `<audio|><turn|>\\n<|turn>model\\n`, and stream reply tokens!

        Because all prior audio chunks were already prefilled in Layers 0..23 while the user spoke,
        only the final tail + 6 turn-close tokens run before Token 1 is emitted!
        """
        t_end_speech = time.monotonic()
        if not self._audio_turn_open:
            raise RuntimeError("No active user audio turn; call begin_user_audio_turn() / stream_user_audio_chunk() first.")

        # 1. Flush residual mel frames (<4*min_tokens) into L0..23
        with self._mlx_lock:
            tail_embeds = self.audio_encoder.flush()
        tail_toks = 0
        if tail_embeds is not None and tail_embeds.shape[1] > 0:
            self.prefill_audio_embeds_fast(tail_embeds)
            tail_toks = int(tail_embeds.shape[1])

        self._audio_turn_open = False

        # 2. Close audio + user turn and open model turn
        if suffix_text:
            close_ids = (
                [self.eoa_id]
                + self.tokenizer.encode(f"\n{suffix_text}", add_special_tokens=False)
                + [self.eot_id, self.nl_id]
                + self.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
            )
        else:
            close_ids = list(self._user_audio_close_ids)

        # Prefill all but last token via fast L0..23, then run the last token through L0..41 for first logits!
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1])

        logits, h_norm = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
            return_h_norm=return_continuous_features,
        )
        ttft_ms = (time.monotonic() - t_end_speech) * 1000.0

        stats = yield from self._decode_from_logits(
            logits,
            first_h_norm=h_norm,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            tool_temperature=tool_temperature,
            cancel_event=cancel_event,
            return_continuous_features=return_continuous_features,
            ttft_ms=ttft_ms,
            tail_audio_tokens=tail_toks,
        )
        return stats

    # ── v14 Speculative Listening: Idle-Window Silence Drafting & Single-Pass Verification ──

    @property
    def has_active_speculative_draft(self) -> bool:
        return self._active_spec_draft is not None

    @property
    def speculative_draft_text(self) -> str:
        if self._active_spec_draft is None:
            return ""
        return "".join(self._active_spec_draft.draft_pieces)

    @property
    def speculative_draft_token_count(self) -> int:
        if self._active_spec_draft is None:
            return 0
        return len(self._active_spec_draft.draft_ids)

    @property
    def speculative_draft_done(self) -> bool:
        if self._active_spec_draft is None or self._spec_draft_state is None:
            return True
        if self._active_spec_draft.finished_eos:
            return True
        return len(self._active_spec_draft.draft_ids) >= int(self._spec_draft_state["max_draft_tokens"])

    def abort_speculative_draft(self) -> bool:
        """Roll back an active idle-window speculative draft (<0.5 ms) when the user resumes speaking.

        Stashes the drafted tokens (and any runner-up branch) into `self.hypothesis_pool` so
        subsequent post-audio verification can still verify matching prefixes/tool-calls in 1 pass!
        """
        if self._active_spec_draft is None and self._spec_pre_draft_snap is None:
            self._spec_draft_state = None
            return False
        if self._active_spec_draft is not None:
            if len(self._active_spec_draft.draft_ids) >= 2:
                self.hypothesis_pool.add(self._active_spec_draft.draft_ids)
            if len(self._active_spec_draft.runner_up_ids) >= 2:
                self.hypothesis_pool.add(self._active_spec_draft.runner_up_ids)
            if self._active_spec_draft.draft_ids:
                self._last_stashed_draft = self._active_spec_draft
            self._active_spec_draft = None
        self._spec_draft_state = None
        if self._spec_pre_draft_snap is not None:
            restore_kv_caches(self.cache, self._spec_pre_draft_snap)
            self._spec_pre_draft_snap = None
        if self._spec_audio_snap is not None:
            self.audio_encoder.load_state(self._spec_audio_snap)
            self._spec_audio_snap = None
        self._audio_turn_open = True
        return True

    def begin_speculative_draft(
        self,
        *,
        max_draft_tokens: int = 48,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
    ) -> Optional[SpeculativeDraft]:
        """Start an incremental main-thread speculative draft under the silence hypothesis.

        Runs strictly on the caller's thread (same MLX Metal stream — zero cross-thread stream errors!).
        Call `step_speculative_draft()` on subsequent idle frames (1 token ~= 24 ms), then either
        `abort_speculative_draft()` if the user resumes talking or `finalize_speculative_draft()` at endpoint.
        """
        if not self._audio_turn_open:
            return None
        t0 = time.monotonic()
        self._spec_pre_draft_snap = self.snapshot_cache()
        self._spec_audio_snap = self.audio_encoder.save_state()
        self._active_spec_draft = None
        self._spec_draft_state = None
        audio_toks_start = int(self.audio_encoder.emitted_audio_tokens)

        with self._mlx_lock:
            tail_embeds = self.audio_encoder.flush()
        if tail_embeds is not None and tail_embeds.shape[1] > 0:
            self.prefill_audio_embeds_fast(tail_embeds)

        close_ids = list(self._user_audio_close_ids)
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1])

        logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
        )

        runner_up_first_id: Optional[int] = None
        with self._mlx_lock:
            first_row = np.asarray(logits[0, -1, :].astype(mx.float32))
        if first_row.size >= 2:
            top2 = np.argpartition(first_row, -2)[-2:]
            top2 = top2[np.argsort(-first_row[top2])]
            cand_ru = int(top2[1])
            if cand_ru not in self.eos_ids:
                runner_up_first_id = cand_ru

        draft = SpeculativeDraft(
            runner_up_first_id=runner_up_first_id,
            last_logits=logits,
            audio_tokens_at_start=audio_toks_start,
            draft_elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )
        self._active_spec_draft = draft
        self._spec_draft_state = {
            "max_draft_tokens": int(max_draft_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "tool_temperature": tool_temperature,
            "t0": t0,
        }
        return draft

    def step_speculative_draft(self) -> bool:
        """Advance the active main-thread speculative draft by 1 token (~24 ms).

        Returns True if more tokens can still be drafted, False if EOS or token budget was reached.
        """
        draft = self._active_spec_draft
        st = self._spec_draft_state
        if draft is None or st is None or draft.finished_eos or draft.last_logits is None:
            return False
        if len(draft.draft_ids) >= int(st["max_draft_tokens"]):
            return False

        eff_temp = float(st["temperature"])
        eff_rep = float(st["repetition_penalty"])
        tool_temp = st["tool_temperature"]
        if tool_temp is not None and draft.decoded_so_far:
            lo = draft.decoded_so_far.rfind("<")
            lc = draft.decoded_so_far.rfind(">")
            if lo > lc:
                eff_temp = float(tool_temp)
                eff_rep = 1.0

        with self._mlx_lock:
            tok_id = self._sample_token(
                draft.last_logits,
                eff_temp,
                float(st["top_p"]),
                recent_ids=draft.visible_ids,
                repetition_penalty=eff_rep,
            )
            row_f32 = np.asarray(draft.last_logits[0, -1, :].astype(mx.float32), dtype=np.float64)
        if eff_temp > 1e-5:
            sc = row_f32 / float(eff_temp)
            sc -= float(np.max(sc))
            ex = np.exp(sc)
            q_prob = float(ex[tok_id] / (np.sum(ex) + 1e-12))
        else:
            q_prob = 1.0

        if tok_id in self.eos_ids:
            draft.finished_eos = True
            draft.draft_elapsed_ms = (time.monotonic() - float(st["t0"])) * 1000.0
            if len(draft.draft_ids) >= 2:
                self.hypothesis_pool.add(draft.draft_ids)
            return False

        draft.draft_ids.append(tok_id)
        draft.draft_probs.append(q_prob)

        if tok_id == self.soc_id:
            draft.in_thought = True
            piece = ""
        elif tok_id == self.eoc_id:
            draft.in_thought = False
            piece = ""
        elif draft.in_thought:
            piece = ""
        elif self.sotc_id >= 0 and tok_id == self.sotc_id:
            draft.in_native_call = True
            draft.native_call_ids = []
            piece = ""
        elif self.eotc_id >= 0 and tok_id == self.eotc_id and draft.in_native_call:
            draft.in_native_call = False
            piece = self._convert_native_tool_call_tokens(draft.native_call_ids)
            draft.native_call_ids = []
        elif draft.in_native_call:
            draft.native_call_ids.append(tok_id)
            piece = ""
        else:
            draft.visible_ids.append(tok_id)
            full_str = self.tokenizer.decode(draft.visible_ids, skip_special_tokens=True)
            piece = full_str[len(draft.decoded_so_far) :]
            draft.decoded_so_far = full_str
        draft.draft_pieces.append(piece)

        cur_logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[tok_id]], dtype=mx.int32),
            logits_to_keep=1,
        )
        draft.last_logits = cur_logits
        draft.draft_elapsed_ms = (time.monotonic() - float(st["t0"])) * 1000.0
        return len(draft.draft_ids) < int(st["max_draft_tokens"])

    def finalize_speculative_draft(self) -> Optional[SpeculativeDraft]:
        """Freeze the incremental draft at endpointing so Fast Path A commits it at 0 ms TTFT."""
        draft = self._active_spec_draft
        if draft is not None and len(draft.draft_ids) >= 2:
            self.hypothesis_pool.add(draft.draft_ids)
        self._spec_draft_state = None
        return draft

    def speculative_draft_during_idle(
        self,
        *,
        max_draft_tokens: int = 32,
        budget_ms: float = 340.0,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
        draft_runner_up: bool = True,
        runner_up_max_tokens: int = 10,
        abort_event: Optional[Any] = None,
        stop_keep_event: Optional[Any] = None,
    ) -> Optional[SpeculativeDraft]:
        """Draft the upcoming response under the silence hypothesis during an idle listening window.

        Snapshots KV + audio encoder state so if the user resumes speaking (`abort_event` or
        `abort_speculative_draft()`), state rolls back losslessly in <0.5 ms while saving the
        draft + runner-up branch into `self.hypothesis_pool`.
        """
        if not self._audio_turn_open:
            return None
        if abort_event is not None and abort_event.is_set():
            return None

        t0 = time.monotonic()
        deadline_t = t0 + max(0.02, float(budget_ms) / 1000.0)

        # Snapshot pre-draft state for <0.5 ms lossless rollback if user resumes talking
        self._spec_pre_draft_snap = self.snapshot_cache()
        self._spec_audio_snap = self.audio_encoder.save_state()
        self._active_spec_draft = None
        audio_toks_start = int(self.audio_encoder.emitted_audio_tokens)

        def _rollback_aborted(draft_obj: SpeculativeDraft) -> None:
            if len(draft_obj.draft_ids) >= 2:
                self.hypothesis_pool.add(draft_obj.draft_ids)
            if len(draft_obj.runner_up_ids) >= 2:
                self.hypothesis_pool.add(draft_obj.runner_up_ids)
            if draft_obj.draft_ids:
                self._last_stashed_draft = draft_obj
            if self._spec_pre_draft_snap is not None:
                restore_kv_caches(self.cache, self._spec_pre_draft_snap)
                self._spec_pre_draft_snap = None
            if self._spec_audio_snap is not None:
                self.audio_encoder.load_state(self._spec_audio_snap)
                self._spec_audio_snap = None
            self._active_spec_draft = None
            self._audio_turn_open = True

        # Flush residual mel tail (<160 ms) into L0..23 on the speculative branch
        with self._mlx_lock:
            tail_embeds = self.audio_encoder.flush()
        if tail_embeds is not None and tail_embeds.shape[1] > 0:
            self.prefill_audio_embeds_fast(tail_embeds)

        close_ids = list(self._user_audio_close_ids)
        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1])

        post_close_snap = self.snapshot_cache() if draft_runner_up else None

        logits, _ = self._run_full_and_logits(
            input_ids=mx.array([[close_ids[-1]]], dtype=mx.int32),
            logits_to_keep=1,
        )

        # Capture runner-up first token (Observation 2: 88% of divergences happen at token 1!)
        runner_up_first_id: Optional[int] = None
        with self._mlx_lock:
            first_row = np.asarray(logits[0, -1, :].astype(mx.float32))
        if first_row.size >= 2:
            top2 = np.argpartition(first_row, -2)[-2:]
            top2 = top2[np.argsort(-first_row[top2])]
            cand_ru = int(top2[1])
            if cand_ru not in self.eos_ids:
                runner_up_first_id = cand_ru

        draft = SpeculativeDraft(
            runner_up_first_id=runner_up_first_id,
            audio_tokens_at_start=audio_toks_start,
        )
        cur_logits = logits
        in_thought = False
        in_native_call = False
        native_call_ids: List[int] = []
        visible_ids: List[int] = []
        decoded_so_far = ""

        for step_idx in range(max_draft_tokens):
            if abort_event is not None and abort_event.is_set():
                _rollback_aborted(draft)
                return None
            if step_idx > 0 and (
                time.monotonic() >= deadline_t
                or (stop_keep_event is not None and stop_keep_event.is_set())
            ):
                break

            eff_temp = temperature
            eff_rep = repetition_penalty
            if tool_temperature is not None and decoded_so_far:
                lo = decoded_so_far.rfind("<")
                lc = decoded_so_far.rfind(">")
                if lo > lc:
                    eff_temp = float(tool_temperature)
                    eff_rep = 1.0

            with self._mlx_lock:
                tok_id = self._sample_token(
                    cur_logits,
                    eff_temp,
                    top_p,
                    recent_ids=visible_ids,
                    repetition_penalty=eff_rep,
                )
                # Store exact draft probability for lossless speculative sampling if needed later
                row_f32 = np.asarray(cur_logits[0, -1, :].astype(mx.float32), dtype=np.float64)
            if eff_temp > 1e-5:
                sc = row_f32 / float(eff_temp)
                sc -= float(np.max(sc))
                ex = np.exp(sc)
                q_prob = float(ex[tok_id] / (np.sum(ex) + 1e-12))
            else:
                q_prob = 1.0

            if tok_id in self.eos_ids:
                draft.finished_eos = True
                break

            draft.draft_ids.append(tok_id)
            draft.draft_probs.append(q_prob)

            if tok_id == self.soc_id:
                in_thought = True
                piece = ""
            elif tok_id == self.eoc_id:
                in_thought = False
                piece = ""
            elif in_thought:
                piece = ""
            elif self.sotc_id >= 0 and tok_id == self.sotc_id:
                in_native_call = True
                native_call_ids = []
                piece = ""
            elif self.eotc_id >= 0 and tok_id == self.eotc_id and in_native_call:
                in_native_call = False
                piece = self._convert_native_tool_call_tokens(native_call_ids)
                native_call_ids = []
            elif in_native_call:
                native_call_ids.append(tok_id)
                piece = ""
            else:
                visible_ids.append(tok_id)
                full_str = self.tokenizer.decode(visible_ids, skip_special_tokens=True)
                piece = full_str[len(decoded_so_far) :]
                decoded_so_far = full_str
            draft.draft_pieces.append(piece)

            # Advance KV cache with drafted token and compute next logits
            cur_logits, _ = self._run_full_and_logits(
                input_ids=mx.array([[tok_id]], dtype=mx.int32),
                logits_to_keep=1,
            )

        if abort_event is not None and abort_event.is_set():
            _rollback_aborted(draft)
            return None

        draft.last_logits = cur_logits
        draft.in_thought = in_thought
        draft.in_native_call = in_native_call
        draft.native_call_ids = list(native_call_ids)
        draft.visible_ids = list(visible_ids)
        draft.decoded_so_far = decoded_so_far

        # Observation 2: if primary finished EOS with idle time left, draft runner-up branch into pool!
        if (
            draft_runner_up
            and draft.finished_eos
            and runner_up_first_id is not None
            and post_close_snap is not None
            and time.monotonic() < deadline_t
            and not (stop_keep_event is not None and stop_keep_event.is_set())
        ):
            post_primary_snap = self.snapshot_cache()
            restore_kv_caches(self.cache, post_close_snap)
            self.prefill_text_ids_fast([close_ids[-1]])
            ru_ids = [runner_up_first_id]
            ru_logits, _ = self._run_full_and_logits(
                input_ids=mx.array([[runner_up_first_id]], dtype=mx.int32),
                logits_to_keep=1,
            )
            for _ in range(max(1, runner_up_max_tokens - 1)):
                if (
                    (abort_event is not None and abort_event.is_set())
                    or (stop_keep_event is not None and stop_keep_event.is_set())
                    or time.monotonic() >= deadline_t
                ):
                    break
                with self._mlx_lock:
                    nxt = int(mx.argmax(ru_logits[:, -1, :], axis=-1).item())
                if nxt in self.eos_ids:
                    break
                ru_ids.append(nxt)
                ru_logits, _ = self._run_full_and_logits(
                    input_ids=mx.array([[nxt]], dtype=mx.int32),
                    logits_to_keep=1,
                )
            draft.runner_up_ids = ru_ids
            if len(ru_ids) >= 2:
                self.hypothesis_pool.add(ru_ids)
            restore_kv_caches(self.cache, post_primary_snap)

        if len(draft.draft_ids) >= 2:
            self.hypothesis_pool.add(draft.draft_ids)

        draft.draft_elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._active_spec_draft = draft
        return draft

    def finish_user_audio_with_speculative_listening(
        self,
        suffix_text: str = "",
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
        verify_chunk: int = 16,
        cancel_event: Optional[Any] = None,
        return_continuous_features: bool = False,
    ) -> Generator[StreamingTokenStep, None, Dict[str, Any]]:
        """Commit an idle-window draft at ~0 ms TTFT OR verify losslessly in 1 pass when new audio arrived.

        Fast Path A (zero new audio arrived since idle-window draft):
          All drafted tokens are already exact on the live KV cache -> emitted immediately at ~0.2 ms TTFT
          with 0 verification passes, then seamlessly continues decoding if EOS wasn't reached yet.

        Fast Path B (new audio arrived after drafting / hypothesis pool populated):
          Runs multi-token lossless verification (Equation 3 greedy or Leviathan et al. speculative sampling)
          against the stashed draft & cross-chunk `HypothesisPool` (including runner-up branch).
        """
        t_end_speech = time.monotonic()

        # ── Fast Path A: Exact Zero-Pass Commit (no new audio since speculative draft!) ──
        if self._active_spec_draft is not None and not suffix_text:
            draft = self._active_spec_draft
            self._active_spec_draft = None
            self._spec_draft_state = None
            self._spec_pre_draft_snap = None
            self._spec_audio_snap = None
            self._audio_turn_open = False

            generated_ids = list(draft.draft_ids)
            visible_ids = list(draft.visible_ids)
            decoded_so_far = draft.decoded_so_far
            in_thought = draft.in_thought
            in_native_call = draft.in_native_call
            native_call_ids = list(draft.native_call_ids)
            finished_naturally = draft.finished_eos
            ttft_ms = (time.monotonic() - t_end_speech) * 1000.0

            # Emit all pre-drafted tokens immediately at t = 0 ms!
            for tid, piece in zip(draft.draft_ids, draft.draft_pieces):
                if cancel_event is not None and cancel_event.is_set():
                    break
                yield StreamingTokenStep(token_id=tid, text_piece=piece)

            post_passes = 0
            cur_logits = draft.last_logits
            # Seamlessly continue decoding if draft hadn't reached EOS yet
            if (
                not finished_naturally
                and cur_logits is not None
                and len(generated_ids) < max_tokens
                and (cancel_event is None or not cancel_event.is_set())
            ):
                for _ in range(max_tokens - len(generated_ids)):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    eff_temp = temperature
                    eff_rep = repetition_penalty
                    if tool_temperature is not None and decoded_so_far:
                        lo = decoded_so_far.rfind("<")
                        lc = decoded_so_far.rfind(">")
                        if lo > lc:
                            eff_temp = float(tool_temperature)
                            eff_rep = 1.0
                    with self._mlx_lock:
                        tok_id = self._sample_token(
                            cur_logits,
                            eff_temp,
                            top_p,
                            recent_ids=visible_ids,
                            repetition_penalty=eff_rep,
                        )
                    if tok_id in self.eos_ids:
                        finished_naturally = True
                        break
                    generated_ids.append(tok_id)
                    if tok_id == self.soc_id:
                        in_thought = True
                        piece = ""
                    elif tok_id == self.eoc_id:
                        in_thought = False
                        piece = ""
                    elif in_thought:
                        piece = ""
                    elif self.sotc_id >= 0 and tok_id == self.sotc_id:
                        in_native_call = True
                        native_call_ids = []
                        piece = ""
                    elif self.eotc_id >= 0 and tok_id == self.eotc_id and in_native_call:
                        in_native_call = False
                        piece = self._convert_native_tool_call_tokens(native_call_ids)
                        native_call_ids = []
                    elif in_native_call:
                        native_call_ids.append(tok_id)
                        piece = ""
                    else:
                        visible_ids.append(tok_id)
                        full_str = self.tokenizer.decode(visible_ids, skip_special_tokens=True)
                        piece = full_str[len(decoded_so_far) :]
                        decoded_so_far = full_str
                    yield StreamingTokenStep(token_id=tok_id, text_piece=piece)
                    if len(generated_ids) >= max_tokens or (cancel_event is not None and cancel_event.is_set()):
                        break
                    cur_logits, _ = self._run_full_and_logits(
                        input_ids=mx.array([[tok_id]], dtype=mx.int32),
                        logits_to_keep=1,
                    )
                    post_passes += 1

            if finished_naturally or (cancel_event is None or not cancel_event.is_set()):
                self.prefill_text_ids_fast(self._model_close_ids)
            if len(generated_ids) >= 2:
                self.hypothesis_pool.add(generated_ids)

            total_ms = (time.monotonic() - t_end_speech) * 1000.0
            n_gen = len(generated_ids)
            sp_stats = SpeculativeStats(
                mode="zero_pass_commit",
                drafted_tokens=len(draft.draft_ids),
                accepted_tokens=len(draft.draft_ids),
                total_tokens=n_gen,
                post_audio_passes=post_passes,
                draft_ms=draft.draft_elapsed_ms,
                post_endpoint_ttft_ms=ttft_ms,
                post_endpoint_total_ms=total_ms,
            )
            return {
                "ttft_ms": ttft_ms,
                "tail_audio_tokens": 0,
                "total_audio_tokens": self.audio_encoder.emitted_audio_tokens,
                "generated_tokens": n_gen,
                "decode_tok_per_sec": (n_gen / max(1e-6, total_ms / 1000.0)) if n_gen > 0 else 0.0,
                "text": decoded_so_far,
                "finished_naturally": finished_naturally,
                "speculative": {
                    "mode": sp_stats.mode,
                    "drafted_tokens": sp_stats.drafted_tokens,
                    "accepted_tokens": sp_stats.accepted_tokens,
                    "post_audio_passes": sp_stats.post_audio_passes,
                    "mat": round(sp_stats.mat, 2),
                    "draft_ms": round(sp_stats.draft_ms, 1),
                    "total_ms": round(total_ms, 1),
                },
            }

        # ── Fast Path B: Lossless Multi-Token Verification + Hypothesis Pool (after new audio arrived!) ──
        stashed = self._last_stashed_draft
        self._last_stashed_draft = None
        if self._active_spec_draft is not None:
            # suffix_text was passed -> roll back and verify cleanly
            self.abort_speculative_draft()
            stashed = self._last_stashed_draft
            self._last_stashed_draft = None

        init_draft = (
            list(stashed.draft_ids[:verify_chunk])
            if (stashed is not None and stashed.draft_ids)
            else self.hypothesis_pool.best_initial_draft(max_tokens=verify_chunk)
        )
        init_probs = (
            list(stashed.draft_probs[: len(init_draft)])
            if (stashed is not None and stashed.draft_probs)
            else [1.0] * len(init_draft)
        )

        # If no candidate draft exists at all, run standard autoregressive finish cleanly
        if not init_draft:
            return (
                yield from self.finish_user_audio_and_start_reply(
                    suffix_text=suffix_text,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    tool_temperature=tool_temperature,
                    cancel_event=cancel_event,
                    return_continuous_features=return_continuous_features,
                )
            )

        if not self._audio_turn_open:
            raise RuntimeError("No active user audio turn.")

        with self._mlx_lock:
            tail_embeds = self.audio_encoder.flush()
        tail_toks = 0
        if tail_embeds is not None and tail_embeds.shape[1] > 0:
            self.prefill_audio_embeds_fast(tail_embeds)
            tail_toks = int(tail_embeds.shape[1])
        self._audio_turn_open = False

        if suffix_text:
            close_ids = (
                [self.eoa_id]
                + self.tokenizer.encode(f"\n{suffix_text}", add_special_tokens=False)
                + [self.eot_id, self.nl_id]
                + self.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
            )
        else:
            close_ids = list(self._user_audio_close_ids)

        if len(close_ids) > 1:
            self.prefill_text_ids_fast(close_ids[:-1])

        generated_ids: List[int] = []
        visible_ids: List[int] = []
        decoded_so_far = ""
        in_thought = False
        in_native_call = False
        native_call_ids: List[int] = []
        finished_naturally = False
        post_passes = 0
        total_drafted = 0
        total_accepted = 0
        pool_hits = 0
        runner_up_hit = False
        ttft_ms = 0.0

        anchor_id = close_ids[-1]
        cand_ids = init_draft
        cand_probs = init_probs
        first_pass = True

        while len(generated_ids) < max_tokens:
            if cancel_event is not None and cancel_event.is_set():
                break

            rem_budget = max_tokens - len(generated_ids)
            if cand_ids:
                cand_ids = cand_ids[: max(1, rem_budget - 1)] if rem_budget > 1 else []
            if cand_ids:
                pre_pass_snap = self.snapshot_cache()
                seq = [anchor_id] + cand_ids
                logits, _ = self._run_full_and_logits(
                    input_ids=mx.array([seq], dtype=mx.int32),
                    logits_to_keep=len(seq),
                )
                post_passes += 1
                total_drafted += len(cand_ids)
                if first_pass:
                    ttft_ms = (time.monotonic() - t_end_speech) * 1000.0
                    first_pass = False

                with self._mlx_lock:
                    logits_np = np.asarray(logits[0].astype(mx.float32))

                eff_temp = temperature
                if tool_temperature is not None and decoded_so_far:
                    lo = decoded_so_far.rfind("<")
                    lc = decoded_so_far.rfind(">")
                    if lo > lc:
                        eff_temp = float(tool_temperature)

                if eff_temp <= 1e-5:
                    committed, n_acc, hit_eos = verify_greedy_draft(
                        cand_ids, logits_np, eos_ids=self.eos_ids
                    )
                else:
                    committed, n_acc, hit_eos = verify_stochastic_draft(
                        cand_ids,
                        cand_probs,
                        logits_np,
                        temperature=eff_temp,
                        top_p=top_p,
                        eos_ids=self.eos_ids,
                    )

                total_accepted += n_acc
                if n_acc < len(cand_ids):
                    # Exact KV trim back to anchor + accepted prefix via fast L0..23 prefill!
                    restore_kv_caches(self.cache, pre_pass_snap)
                    self.prefill_text_ids_fast([anchor_id] + cand_ids[:n_acc])

                for tok_id in committed:
                    generated_ids.append(tok_id)
                    if tok_id == self.soc_id:
                        in_thought = True
                        piece = ""
                    elif tok_id == self.eoc_id:
                        in_thought = False
                        piece = ""
                    elif in_thought:
                        piece = ""
                    elif self.sotc_id >= 0 and tok_id == self.sotc_id:
                        in_native_call = True
                        native_call_ids = []
                        piece = ""
                    elif self.eotc_id >= 0 and tok_id == self.eotc_id and in_native_call:
                        in_native_call = False
                        piece = self._convert_native_tool_call_tokens(native_call_ids)
                        native_call_ids = []
                    elif in_native_call:
                        native_call_ids.append(tok_id)
                        piece = ""
                    else:
                        visible_ids.append(tok_id)
                        full_str = self.tokenizer.decode(visible_ids, skip_special_tokens=True)
                        piece = full_str[len(decoded_so_far) :]
                        decoded_so_far = full_str
                    yield StreamingTokenStep(token_id=tok_id, text_piece=piece)

                if hit_eos or len(generated_ids) >= max_tokens:
                    finished_naturally = hit_eos
                    if committed:
                        self.prefill_text_ids_fast([committed[-1]])
                    break

                anchor_id = committed[-1]
                if (
                    len(generated_ids) == 1
                    and stashed is not None
                    and stashed.runner_up_first_id is not None
                    and generated_ids[0] == stashed.runner_up_first_id
                ):
                    runner_up_hit = True
                # Look up longest matching suffix in cross-chunk HypothesisPool (includes runner-up branch!)
                cand_ids = self.hypothesis_pool.lookup(generated_ids, max_tokens=verify_chunk)
                if cand_ids:
                    pool_hits += 1
                    cand_probs = [1.0] * len(cand_ids)
            else:
                # Standard single-token step when pool has no continuation
                logits, _ = self._run_full_and_logits(
                    input_ids=mx.array([[anchor_id]], dtype=mx.int32),
                    logits_to_keep=1,
                )
                post_passes += 1
                if first_pass:
                    ttft_ms = (time.monotonic() - t_end_speech) * 1000.0
                    first_pass = False

                eff_temp = temperature
                eff_rep = repetition_penalty
                if tool_temperature is not None and decoded_so_far:
                    lo = decoded_so_far.rfind("<")
                    lc = decoded_so_far.rfind(">")
                    if lo > lc:
                        eff_temp = float(tool_temperature)
                        eff_rep = 1.0
                with self._mlx_lock:
                    tok_id = self._sample_token(
                        logits,
                        eff_temp,
                        top_p,
                        recent_ids=visible_ids,
                        repetition_penalty=eff_rep,
                    )
                if tok_id in self.eos_ids:
                    finished_naturally = True
                    break
                generated_ids.append(tok_id)
                if tok_id == self.soc_id:
                    in_thought = True
                    piece = ""
                elif tok_id == self.eoc_id:
                    in_thought = False
                    piece = ""
                elif in_thought:
                    piece = ""
                elif self.sotc_id >= 0 and tok_id == self.sotc_id:
                    in_native_call = True
                    native_call_ids = []
                    piece = ""
                elif self.eotc_id >= 0 and tok_id == self.eotc_id and in_native_call:
                    in_native_call = False
                    piece = self._convert_native_tool_call_tokens(native_call_ids)
                    native_call_ids = []
                elif in_native_call:
                    native_call_ids.append(tok_id)
                    piece = ""
                else:
                    visible_ids.append(tok_id)
                    full_str = self.tokenizer.decode(visible_ids, skip_special_tokens=True)
                    piece = full_str[len(decoded_so_far) :]
                    decoded_so_far = full_str
                yield StreamingTokenStep(token_id=tok_id, text_piece=piece)
                anchor_id = tok_id
                cand_ids = self.hypothesis_pool.lookup(generated_ids, max_tokens=verify_chunk)
                if cand_ids:
                    pool_hits += 1
                    cand_probs = [1.0] * len(cand_ids)

        if finished_naturally or (cancel_event is None or not cancel_event.is_set()):
            self.prefill_text_ids_fast(self._model_close_ids)
        if len(generated_ids) >= 2:
            self.hypothesis_pool.add(generated_ids)

        total_ms = (time.monotonic() - t_end_speech) * 1000.0
        n_gen = len(generated_ids)
        sp_stats = SpeculativeStats(
            mode="verified_speculative",
            drafted_tokens=total_drafted,
            accepted_tokens=total_accepted,
            total_tokens=n_gen,
            post_audio_passes=post_passes,
            pool_hits=pool_hits,
            runner_up_hit=runner_up_hit,
            draft_ms=stashed.draft_elapsed_ms if stashed is not None else 0.0,
            post_endpoint_ttft_ms=ttft_ms,
            post_endpoint_total_ms=total_ms,
        )
        return {
            "ttft_ms": ttft_ms,
            "tail_audio_tokens": tail_toks,
            "total_audio_tokens": self.audio_encoder.emitted_audio_tokens,
            "generated_tokens": n_gen,
            "decode_tok_per_sec": (n_gen / max(1e-6, total_ms / 1000.0)) if n_gen > 0 else 0.0,
            "text": decoded_so_far,
            "finished_naturally": finished_naturally,
            "speculative": {
                "mode": sp_stats.mode,
                "drafted_tokens": sp_stats.drafted_tokens,
                "accepted_tokens": sp_stats.accepted_tokens,
                "post_audio_passes": sp_stats.post_audio_passes,
                "pool_hits": sp_stats.pool_hits,
                "runner_up_hit": sp_stats.runner_up_hit,
                "mat": round(sp_stats.mat, 2),
                "total_ms": round(total_ms, 1),
            },
        }

    def stream_reply_from_text_turn(
        self,
        user_text: str,
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
        forbid_tool_tags: bool = False,
        cancel_event: Optional[Any] = None,
        return_continuous_features: bool = False,
    ) -> Generator[StreamingTokenStep, None, Dict[str, Any]]:
        """Stream a model reply after injecting a text turn (e.g. `[TOOL_RESULT]` or `[BG_EVENT]`)."""
        t0 = time.monotonic()
        logits = self.commit_user_text_turn(user_text)
        ttft_ms = (time.monotonic() - t0) * 1000.0
        stats = yield from self._decode_from_logits(
            logits,
            first_h_norm=None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            tool_temperature=tool_temperature,
            forbid_tool_tags=forbid_tool_tags,
            cancel_event=cancel_event,
            return_continuous_features=return_continuous_features,
            ttft_ms=ttft_ms,
            tail_audio_tokens=0,
        )
        return stats

    @staticmethod
    def _sample_token(
        logits: mx.array,
        temperature: float,
        top_p: float,
        recent_ids: Optional[Sequence[int]] = None,
        repetition_penalty: float = 1.0,
        banned_ids_mx: Optional[mx.array] = None,
    ) -> int:
        last = logits[:, -1, :]  # [1, V]
        if banned_ids_mx is not None and banned_ids_mx.size > 0:
            last = last.astype(mx.float32)
            last = last.at[:, banned_ids_mx].add(-1e9)
        if repetition_penalty > 1.001 and recent_ids:
            uniq = list(dict.fromkeys(recent_ids[-48:]))
            if uniq:
                last_np = np.asarray(last[0].astype(mx.float32)).copy()
                pen = float(repetition_penalty)
                for tid in uniq:
                    if 0 <= tid < last_np.shape[0]:
                        if last_np[tid] > 0:
                            last_np[tid] /= pen
                        else:
                            last_np[tid] *= pen
                last = mx.array(last_np[None, :])
        if temperature <= 1e-5:
            return int(mx.argmax(last, axis=-1).item())
        scaled = last / float(temperature)
        if 0.0 < top_p < 1.0:
            probs = mx.softmax(scaled, axis=-1)
            sorted_idx = mx.argsort(probs, axis=-1)[..., ::-1]
            sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
            cum = mx.cumsum(sorted_probs, axis=-1)
            # Keep tokens up to cumulative probability top_p (always keep top-1)
            keep = (cum - sorted_probs) <= top_p
            filtered = mx.where(keep, sorted_probs, 0.0)
            filtered = filtered / mx.maximum(mx.sum(filtered, axis=-1, keepdims=True), 1e-9)
            picked = int(mx.random.categorical(mx.log(mx.maximum(filtered, 1e-12))).item())
            return int(sorted_idx[0, picked].item())
        return int(mx.random.categorical(scaled).item())

    def _convert_native_tool_call_tokens(self, native_ids: Sequence[int]) -> str:
        """Convert Gemma 4 native `<|tool_call>call:name{...}<tool_call|>` token IDs into `<TOOL ... />`."""
        parts: List[str] = []
        chunk: List[int] = []
        for tid in native_ids:
            if self.quote_id >= 0 and tid == self.quote_id:
                if chunk:
                    parts.append(self.tokenizer.decode(chunk, skip_special_tokens=True))
                    chunk.clear()
                parts.append('"')
            else:
                chunk.append(int(tid))
        if chunk:
            parts.append(self.tokenizer.decode(chunk, skip_special_tokens=True))
        raw = "".join(parts).strip()
        if not raw:
            return ""
        # Emit wrapped native call marker so ToolAwareClauseParser parses it cleanly into a real tool call
        return f"<|tool_call>{raw}<tool_call|>"

    def _decode_from_logits(
        self,
        logits: mx.array,
        *,
        first_h_norm: Optional[mx.array],
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float = 1.0,
        tool_temperature: Optional[float] = None,
        forbid_tool_tags: bool = False,
        cancel_event: Optional[Any],
        return_continuous_features: bool,
        ttft_ms: float,
        tail_audio_tokens: int,
    ) -> Generator[StreamingTokenStep, None, Dict[str, Any]]:
        t_decode_start = time.monotonic()
        generated_ids: List[int] = []
        visible_ids: List[int] = []
        decoded_so_far = ""
        in_thought = False
        in_native_call = False
        native_call_ids: List[int] = []
        cur_logits = logits
        cur_h_norm = first_h_norm
        finished_naturally = False

        for step_idx in range(max_tokens):
            if cancel_event is not None and cancel_event.is_set():
                break

            # v9 Dual-Temperature Sampling: crisp low temperature inside `<TOOL ... />` JSON tags
            # so tool names/arguments stay 100% deterministic, warm conversational temp for spoken words!
            eff_temp = temperature
            eff_rep = repetition_penalty
            if tool_temperature is not None and (in_native_call or decoded_so_far):
                if in_native_call:
                    eff_temp = float(tool_temperature)
                    eff_rep = 1.0
                else:
                    last_open = decoded_so_far.rfind("<")
                    last_close = decoded_so_far.rfind(">")
                    if last_open > last_close:
                        eff_temp = float(tool_temperature)
                        eff_rep = 1.0

            with self._mlx_lock:
                tok_id = self._sample_token(
                    cur_logits,
                    eff_temp,
                    top_p,
                    recent_ids=visible_ids,
                    repetition_penalty=eff_rep,
                    banned_ids_mx=(self._tool_tag_ban_mx if forbid_tool_tags else None),
                )
            if tok_id in self.eos_ids:
                finished_naturally = True
                break

            generated_ids.append(tok_id)

            # Skip internal `<|channel>thought...<channel|>` tokens and buffer native `<|tool_call>...<tool_call|>`
            if tok_id == self.soc_id:
                in_thought = True
                piece = ""
            elif tok_id == self.eoc_id:
                in_thought = False
                piece = ""
            elif in_thought:
                piece = ""
            elif self.sotc_id >= 0 and tok_id == self.sotc_id:
                in_native_call = True
                native_call_ids = []
                piece = ""
            elif self.eotc_id >= 0 and tok_id == self.eotc_id and in_native_call:
                in_native_call = False
                piece = self._convert_native_tool_call_tokens(native_call_ids)
                native_call_ids = []
            elif in_native_call:
                native_call_ids.append(tok_id)
                piece = ""
            else:
                visible_ids.append(tok_id)
                full_str = self.tokenizer.decode(visible_ids, skip_special_tokens=True)
                piece = full_str[len(decoded_so_far) :]
                decoded_so_far = full_str

            e_tok = None
            if return_continuous_features:
                tid_arr = mx.array([[tok_id]], dtype=mx.int32)
                e_tok = self.text_model.embed_tokens(tid_arr) * self.text_model.embed_scale

            yield StreamingTokenStep(
                token_id=tok_id,
                text_piece=piece,
                e_tok=e_tok,
                h_norm=cur_h_norm if return_continuous_features else None,
            )

            if step_idx + 1 >= max_tokens:
                break
            if cancel_event is not None and cancel_event.is_set():
                break

            next_in = mx.array([[tok_id]], dtype=mx.int32)
            cur_logits, cur_h_norm = self._run_full_and_logits(
                input_ids=next_in,
                logits_to_keep=1,
                return_h_norm=return_continuous_features,
            )
            mx.eval(cur_logits)

        decode_s = max(1e-6, time.monotonic() - t_decode_start)
        n_gen = len(generated_ids)

        # Close assistant turn in KV cache cleanly if not cancelled mid-way
        if finished_naturally or (cancel_event is None or not cancel_event.is_set()):
            self.prefill_text_ids_fast(self._model_close_ids)

        return {
            "ttft_ms": ttft_ms,
            "tail_audio_tokens": tail_audio_tokens,
            "total_audio_tokens": self.audio_encoder.emitted_audio_tokens,
            "generated_tokens": n_gen,
            "decode_tok_per_sec": (n_gen / decode_s) if n_gen > 0 else 0.0,
            "text": decoded_so_far,
            "finished_naturally": finished_naturally,
        }

    def close(self) -> None:
        ple = getattr(self.text_model, "embed_tokens_per_layer", None)
        if isinstance(ple, MmapQuantizedPLE):
            ple.close()
