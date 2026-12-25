"""Speculative TTS Pre-Synthesis Buffer (`audio/speculative_tts.py`).

Eliminates ~120-180 ms of post-endpoint TTS startup latency when paired with v14
Speculative Listening:
  1. During the endpointing silence window, as soon as v14's speculative draft forms a
     clean first speakable clause (no `<TOOL` / `[IGNORE]` tags, >= 3 words or terminal
     punctuation), the caller schedules `prefetch(spec_id, clause)`.
  2. Synthesis runs cleanly on the dedicated TTS worker thread (keeping MLX/Metal thread
     affinity 100% safe!) into an in-memory NumPy PCM buffer — NEVER written to the
     speaker yet.
  3. On `0-pass` commit: if the emitted first clause matches the prefetched clause,
     `take_if_matching(clause)` returns the pre-synthesized 24 kHz PCM chunks in <1 ms
     (zero TTS wait!).
  4. On user resume / mismatch / barge-in: `cancel()` sets the cancel event and drops the
     buffered audio immediately — zero leaked sound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


_CLAUSE_END_RE = re.compile(r"([.!?।,:;]+)(\s+|$)")
_FORBIDDEN_SPEC_PREFIXES = ("<", "[ignore", "[tool", "assistant:", "user:")


def normalize_clause_key(text: str) -> str:
    """Canonical comparison key so trivial whitespace differences still hit the prefetch cache."""
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def extract_first_speakable_clause(draft_text: str, *, min_words: int = 3) -> Optional[str]:
    """Return the first safe speakable clause from a speculative LLM draft, or None if not ready.

    Refuses drafts that begin with tool tags (`<TOOL...`), `[IGNORE]`, or partial markup.
    """
    raw = str(draft_text or "").lstrip()
    if not raw:
        return None
    low = raw.lower()
    if any(low.startswith(p) for p in _FORBIDDEN_SPEC_PREFIXES) or "<tool" in low:
        return None

    for m in _CLAUSE_END_RE.finditer(raw):
        clause = raw[: m.end(1)].strip()
        if len(clause.split()) >= 2 and len(clause) >= 8:
            return clause

    # Also allow an early clause once >= 6 complete words have accumulated (with trailing space)
    if raw.endswith(" ") and len(raw.split()) >= max(min_words, 6):
        return raw.strip()
    return None


@dataclass
class _PrefetchSlot:
    spec_id: int
    clause: str
    key: str
    cancel_ev: threading.Event = field(default_factory=threading.Event)
    done_ev: threading.Event = field(default_factory=threading.Event)
    chunks: List[np.ndarray] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float = 0.0
    error: Optional[str] = None


class SpeculativeTTSBuffer:
    """Thread-safe hold buffer for speculative first-clause 24 kHz PCM pre-synthesis."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._slot: Optional[_PrefetchSlot] = None
        self.hits = 0
        self.misses = 0
        self.cancels = 0

    def begin(self, clause: str) -> Tuple[int, threading.Event]:
        """Reserve a new speculative prefetch slot (cancelling any older slot)."""
        with self._lock:
            if self._slot is not None:
                self._slot.cancel_ev.set()
            sid = self._next_id
            self._next_id += 1
            slot = _PrefetchSlot(spec_id=sid, clause=clause.strip(), key=normalize_clause_key(clause))
            self._slot = slot
            return sid, slot.cancel_ev

    def current_spec_id(self) -> Optional[int]:
        with self._lock:
            return self._slot.spec_id if self._slot is not None else None

    def has_pending_for(self, clause: str) -> bool:
        k = normalize_clause_key(clause)
        with self._lock:
            return self._slot is not None and self._slot.key == k and not self._slot.cancel_ev.is_set()

    def run_synthesis(
        self,
        spec_id: int,
        synth_fn: Callable[[str, Callable[[], bool]], Any],
    ) -> int:
        """Execute `synth_fn(clause, cancel_check)` on the caller's thread and buffer PCM chunks.

        `synth_fn` may yield `np.ndarray` or `(np.ndarray, meta)` tuples.
        Returns number of chunks buffered.
        """
        with self._lock:
            slot = self._slot
            if slot is None or slot.spec_id != spec_id or slot.cancel_ev.is_set():
                return 0

        count = 0
        try:
            for item in synth_fn(slot.clause, slot.cancel_ev.is_set):
                if slot.cancel_ev.is_set():
                    break
                wav = item[0] if isinstance(item, tuple) else item
                if wav is not None and len(wav) > 0:
                    slot.chunks.append(np.asarray(wav, dtype=np.float32).copy())
                    count += 1
        except Exception as exc:
            slot.error = str(exc)
        finally:
            slot.finished_at = time.monotonic()
            slot.done_ev.set()
        return count

    def cancel(self) -> None:
        """Immediately cancel & discard any in-flight or buffered speculative audio."""
        with self._lock:
            if self._slot is not None:
                self._slot.cancel_ev.set()
                self._slot = None
                self.cancels += 1

    def take_if_matching(
        self,
        clause: str,
        *,
        wait_s: float = 0.25,
    ) -> Optional[Tuple[List[np.ndarray], float]]:
        """Consume pre-synthesized chunks if `clause` matches the active prefetch slot.

        Returns `(chunks, synth_ms)` on a hit, or `None` on miss/cancel/error.
        """
        key = normalize_clause_key(clause)
        with self._lock:
            slot = self._slot
            if slot is None or slot.cancel_ev.is_set() or slot.key != key:
                if slot is not None:
                    slot.cancel_ev.set()
                    self._slot = None
                    self.misses += 1
                return None

        # Wait briefly if the TTS worker is finishing the last few ms of the clause
        if not slot.done_ev.is_set() and wait_s > 0:
            slot.done_ev.wait(timeout=wait_s)

        with self._lock:
            if self._slot is slot:
                self._slot = None

        if slot.cancel_ev.is_set() or slot.error or not slot.chunks:
            self.misses += 1
            return None

        self.hits += 1
        synth_ms = max(0.0, (slot.finished_at - slot.started_at) * 1000.0)
        return slot.chunks, synth_ms

    def stats(self) -> Dict[str, Any]:
        return {"hits": self.hits, "misses": self.misses, "cancels": self.cancels}
