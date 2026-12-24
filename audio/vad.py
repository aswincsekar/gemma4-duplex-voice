"""Zero-PyTorch Silero VAD v5 runner on ONNX Runtime (CPU, ~2.2 MB model, zero Metal GPU contention).

Locates `silero_vad.onnx` without ever importing `torch` (saves ~1.8 GB install footprint and ~1s cold
startup on Apple Silicon MLX):
  1. Explicit `onnx_path` if provided.
  2. Installed `silero_vad` package's `data/silero_vad.onnx` via `importlib.util.find_spec` (no import!).
  3. Local cache `~/.cache/gemma4_duplex_voice/silero_vad.onnx` (auto-downloaded once if `auto_download=True`).
  4. Optional fallback to RMS energy gate if ONNX Runtime or the ONNX model is unavailable.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional
import urllib.request

import numpy as np

MIC_SR = 16000
VAD_CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz (Silero VAD v5)
SILERO_ONNX_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "gemma4_duplex_voice" / "silero_vad.onnx"


def _rms_dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12)), 1e-6)))


def resolve_silero_onnx_path(
    onnx_path: Optional[str] = None,
    *,
    auto_download: bool = True,
) -> Optional[Path]:
    """Find `silero_vad.onnx` without importing PyTorch."""
    if onnx_path:
        p = Path(onnx_path).expanduser()
        if p.is_file():
            return p

    # 1. Inspect installed `silero_vad` package data directory WITHOUT importing `silero_vad` (avoids torch!)
    try:
        spec = importlib.util.find_spec("silero_vad")
        if spec is not None and spec.origin:
            pkg_onnx = Path(spec.origin).resolve().parent / "data" / "silero_vad.onnx"
            if pkg_onnx.is_file():
                return pkg_onnx
    except Exception:
        pass

    # 2. Cached standalone ONNX model
    if DEFAULT_CACHE_PATH.is_file() and DEFAULT_CACHE_PATH.stat().st_size > 100_000:
        return DEFAULT_CACHE_PATH

    # 3. One-time lightweight (~2.2 MB) download to user cache
    if auto_download:
        try:
            DEFAULT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = DEFAULT_CACHE_PATH.with_suffix(".onnx.tmp")
            urllib.request.urlretrieve(SILERO_ONNX_URL, str(tmp_path))
            if tmp_path.is_file() and tmp_path.stat().st_size > 100_000:
                tmp_path.replace(DEFAULT_CACHE_PATH)
                return DEFAULT_CACHE_PATH
        except Exception:
            pass
    return None


class FastSileroVAD:
    """Bit-exact Silero VAD v5 on pure NumPy + ONNX Runtime (zero PyTorch required)."""

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        *,
        auto_download: bool = True,
    ) -> None:
        self._session = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._sr_arr = np.array(MIC_SR, dtype=np.int64)
        self.backend: str = "rms_fallback"

        try:
            import onnxruntime as ort  # type: ignore

            model_path = resolve_silero_onnx_path(onnx_path, auto_download=auto_download)
            if model_path is not None:
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                    sess_options=opts,
                )
                self.backend = "onnxruntime"
                self.reset()
        except Exception as exc:
            print(f"[VAD] Pure-ONNX Silero unavailable ({exc}); using RMS energy fallback.", flush=True)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def speech_prob(self, chunk_512: np.ndarray) -> float:
        x = np.asarray(chunk_512, dtype=np.float32).reshape(-1)
        if self._session is None:
            return 1.0 if _rms_dbfs(x) > -38.0 else 0.0
        if x.size != VAD_CHUNK_SAMPLES:
            if x.size < VAD_CHUNK_SAMPLES:
                x = np.pad(x, (0, VAD_CHUNK_SAMPLES - x.size))
            else:
                x = x[:VAD_CHUNK_SAMPLES]
        x_in = np.concatenate([self._context, x[None, :]], axis=1).astype(np.float32, copy=False)
        out, next_state = self._session.run(
            None,
            {"input": x_in, "state": self._state, "sr": self._sr_arr},
        )
        self._state = next_state
        self._context = x_in[:, -64:]
        return float(np.asarray(out).reshape(-1)[0])
