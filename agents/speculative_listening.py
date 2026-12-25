"""v14 Speculative Listening — Training-Free, Lossless Input-Time Self-Speculative Decoding.

Implements the core mechanisms of "Decode Before You Hear: Speculative Listening for
Chunk-Interleaved Full-Duplex Speech Language Models" (Bian et al., arXiv:2611.06982, 2026),
adapted natively to streaming audio-native Gemma 4 E4B:

  1. Silence-Hypothesis Idle-Window Drafting:
     During idle listening windows (e.g. the 380–1,350 ms conversational endpointing window
     after trailing silence begins, or inter-chunk listening gaps), the unchanged target model
     snapshots its KV cache and drafts upcoming response / `<TOOL ... />` tokens under the
     silence hypothesis (`a_sil`).
  2. Cross-Chunk Hypothesis Pool (`C`) & Runner-Up Branch:
     Drafts from every idle window (plus a second branch started from the runner-up first token
     to cover first-token divergences — Observation 2, 88% of mismatches) are stored in a
     session-wide N-gram hypothesis pool.
  3. Lossless Single-Pass Verification & Zero-Latency Commit:
     - Fast Path A (no new audio arrived during the idle window): drafted tokens are already
       exact on the live KV cache and commit immediately at `t = 0 ms` post-endpoint.
     - Fast Path B (new audio arrived after drafting): a single multi-token forward pass
       verifies candidate drafts `(a_t, ỹ)` losslessly (Equation 3 greedy verification, or
       exact speculative sampling under temperature `T > 0`), continuing from the longest
       matching suffix in `HypothesisPool` so post-audio passes grow only with changed tokens.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SpeculativeDraft:
    """Captured speculative draft generated during an idle listening window."""

    draft_ids: List[int] = field(default_factory=list)
    draft_pieces: List[str] = field(default_factory=list)
    runner_up_first_id: Optional[int] = None
    runner_up_ids: List[int] = field(default_factory=list)
    finished_eos: bool = False
    draft_elapsed_ms: float = 0.0
    audio_tokens_at_start: int = 0
    # Logits after the last drafted token (for seamless continuation when Fast Path A commits!)
    last_logits: Optional[object] = None
    in_thought: bool = False
    in_native_call: bool = False
    native_call_ids: List[int] = field(default_factory=list)
    visible_ids: List[int] = field(default_factory=list)
    decoded_so_far: str = ""
    # Exact token probabilities used when drafting under temperature > 0
    draft_probs: List[float] = field(default_factory=list)


@dataclass
class SpeculativeStats:
    """Telemetry for a single turn's speculative listening speedup & acceptance."""

    mode: str = "ar"  # "ar" | "zero_pass_commit" | "verified_speculative"
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    total_tokens: int = 0
    post_audio_passes: int = 0
    pool_hits: int = 0
    runner_up_hit: bool = False
    draft_ms: float = 0.0
    post_endpoint_ttft_ms: float = 0.0
    post_endpoint_total_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.drafted_tokens <= 0:
            return 0.0
        return float(self.accepted_tokens) / float(self.drafted_tokens)

    @property
    def mat(self) -> float:
        """Mean Accepted Tokens per post-audio forward pass (AR baseline = 1.00)."""
        if self.post_audio_passes <= 0:
            return float(max(1, self.total_tokens))
        return float(self.total_tokens) / float(self.post_audio_passes)


class HypothesisPool:
    """Cross-chunk N-gram hypothesis pool `C` (Section 3.3 of arXiv:2611.06982).

    Stores all speculative drafts (primary + runner-up branches) and earlier session outputs.
    Given the suffix of the currently committed output, returns the longest-matching N-gram's
    continuation tokens for single-pass multi-token verification.
    """

    def __init__(
        self,
        *,
        max_ngram: int = 4,
        max_sequences: int = 64,
        max_continuation: int = 24,
    ) -> None:
        self.max_ngram = max(1, int(max_ngram))
        self.max_sequences = max(4, int(max_sequences))
        self.max_continuation = max(2, int(max_continuation))
        self._sequences: Deque[List[int]] = deque(maxlen=self.max_sequences)
        self._index: Dict[Tuple[int, ...], List[int]] = {}
        self._first_token_branches: Dict[int, List[int]] = {}

    def clear(self) -> None:
        self._sequences.clear()
        self._index.clear()
        self._first_token_branches.clear()

    def _rebuild_index(self) -> None:
        self._index.clear()
        self._first_token_branches.clear()
        for seq in self._sequences:
            self._index_sequence(seq)

    def _index_sequence(self, seq: Sequence[int]) -> None:
        n_seq = len(seq)
        if n_seq < 2:
            return
        # Map first token -> full tail continuation (covers Observation 2 runner-up branch!)
        self._first_token_branches[int(seq[0])] = list(seq[1 : 1 + self.max_continuation])
        for n in range(1, min(self.max_ngram, n_seq) + 1):
            for i in range(0, n_seq - n):
                key = tuple(int(t) for t in seq[i : i + n])
                cont = [int(t) for t in seq[i + n : i + n + self.max_continuation]]
                if cont:
                    # Newer drafts overwrite older ones (most recent context wins!)
                    self._index[key] = cont

    def add(self, token_ids: Sequence[int]) -> None:
        """Insert a draft sequence or committed output into the session hypothesis pool."""
        seq = [int(t) for t in token_ids]
        if len(seq) < 2:
            return
        evicted = len(self._sequences) == self._sequences.maxlen
        self._sequences.append(seq)
        if evicted:
            self._rebuild_index()
        else:
            self._index_sequence(seq)

    def lookup(
        self,
        committed_ids: Sequence[int],
        *,
        max_tokens: Optional[int] = None,
    ) -> List[int]:
        """Look up the longest matching suffix N-gram in `C` and return its continuation draft."""
        limit = self.max_continuation if max_tokens is None else max(1, int(max_tokens))
        if not committed_ids:
            # No committed tokens yet -> return most recent full sequence if available
            if self._sequences:
                return list(self._sequences[-1][:limit])
            return []

        # Special fast check: if exactly 1 token committed (e.g. corrected first token hit runner-up!),
        # check the first-token branch map directly.
        if len(committed_ids) == 1:
            branch = self._first_token_branches.get(int(committed_ids[0]))
            if branch:
                return list(branch[:limit])

        n_com = len(committed_ids)
        for n in range(min(self.max_ngram, n_com), 0, -1):
            key = tuple(int(t) for t in committed_ids[n_com - n : n_com])
            cont = self._index.get(key)
            if cont:
                return list(cont[:limit])
        return []

    def best_initial_draft(self, max_tokens: Optional[int] = None) -> List[int]:
        """Return the most recent primary draft for prefill+verify when audio arrives."""
        limit = self.max_continuation if max_tokens is None else max(1, int(max_tokens))
        if not self._sequences:
            return []
        return list(self._sequences[-1][:limit])

    def __len__(self) -> int:
        return len(self._sequences)


def verify_greedy_draft(
    draft_ids: Sequence[int],
    target_logits_np: np.ndarray,
    *,
    eos_ids: Sequence[int] = (),
) -> Tuple[List[int], int, bool]:
    """Exact lossless greedy verification (Equation 3 of arXiv:2611.06982).

    Parameters
    ----------
    draft_ids:
        Draft token IDs `[ỹ_1, ..., ỹ_γ]` fed after the anchor/close token.
    target_logits_np:
        Float array of shape `[γ + 1, V]` where row `i` is the target model distribution
        `p_θ(· | x_<t, a_t, ỹ_<i+1)` (row 0 predicts token 1; row `γ` predicts bonus token `γ+1`).
    eos_ids:
        Stop token IDs.

    Returns
    -------
    (committed_ids, n_draft_accepted, hit_eos)
        - `committed_ids`: exact accepted prefix + next corrected/bonus token (identical to AR!)
        - `n_draft_accepted`: number of draft tokens verified matching (`0 <= n <= γ`)
        - `hit_eos`: True if EOS was reached within this verified span.
    """
    gamma = len(draft_ids)
    assert target_logits_np.shape[0] >= gamma + 1, (
        f"Expected at least {gamma + 1} logit rows, got {target_logits_np.shape[0]}"
    )
    eos_set = set(int(e) for e in eos_ids)
    committed: List[int] = []
    n_accepted = 0

    for i in range(gamma):
        target_tok = int(np.argmax(target_logits_np[i]))
        draft_tok = int(draft_ids[i])
        if target_tok == draft_tok:
            n_accepted += 1
            if target_tok in eos_set:
                return committed, n_accepted, True
            committed.append(target_tok)
        else:
            # First mismatch at position i -> emit exact target correction and stop verifying
            if target_tok in eos_set:
                return committed, n_accepted, True
            committed.append(target_tok)
            return committed, n_accepted, False

    # All γ draft tokens matched! Also collect the free bonus token from row γ!
    bonus_tok = int(np.argmax(target_logits_np[gamma]))
    if bonus_tok in eos_set:
        return committed, n_accepted, True
    committed.append(bonus_tok)
    return committed, n_accepted, False


def _softmax_temp(logits_1d: np.ndarray, temperature: float, top_p: float = 1.0) -> np.ndarray:
    x = logits_1d.astype(np.float64) / max(1e-5, float(temperature))
    x = x - float(np.max(x))
    probs = np.exp(x)
    probs /= float(np.sum(probs) + 1e-12)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        keep_mask = (cum - sorted_p) <= top_p
        keep_mask[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep_mask]] = sorted_p[keep_mask]
        s = float(np.sum(filtered))
        if s > 0:
            probs = filtered / s
    return probs


def verify_stochastic_draft(
    draft_ids: Sequence[int],
    draft_probs: Sequence[float],
    target_logits_np: np.ndarray,
    *,
    temperature: float,
    top_p: float = 0.95,
    eos_ids: Sequence[int] = (),
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[int], int, bool]:
    """Lossless speculative sampling verification (Leviathan et al. 2023 / Chen et al. 2023).

    Preserves the EXACT target sampling distribution `p_θ(· | x_<t, a_t, y_<i)` under `T > 0`.
    """
    if temperature <= 1e-5:
        return verify_greedy_draft(draft_ids, target_logits_np, eos_ids=eos_ids)

    gen = rng if rng is not None else np.random.default_rng()
    gamma = len(draft_ids)
    eos_set = set(int(e) for e in eos_ids)
    committed: List[int] = []
    n_accepted = 0

    for i in range(gamma):
        d_tok = int(draft_ids[i])
        q_prob = max(1e-9, float(draft_probs[i]) if i < len(draft_probs) else 1.0)
        p_dist = _softmax_temp(target_logits_np[i], temperature, top_p)
        p_prob = float(p_dist[d_tok])

        accept_prob = min(1.0, p_prob / q_prob)
        if float(gen.random()) < accept_prob:
            n_accepted += 1
            if d_tok in eos_set:
                return committed, n_accepted, True
            committed.append(d_tok)
        else:
            # Sample residual correction from norm(max(0, p - q_onehot))
            # (for greedy draft q_onehot puts mass q_prob at d_tok)
            residual = p_dist.copy()
            residual[d_tok] = max(0.0, residual[d_tok] - q_prob)
            rem_sum = float(np.sum(residual))
            if rem_sum > 1e-9:
                residual /= rem_sum
            else:
                residual = p_dist
            corr_tok = int(gen.choice(len(residual), p=residual))
            if corr_tok in eos_set:
                return committed, n_accepted, True
            committed.append(corr_tok)
            return committed, n_accepted, False

    # All γ accepted -> sample free bonus token from row γ
    p_bonus = _softmax_temp(target_logits_np[gamma], temperature, top_p)
    bonus_tok = int(gen.choice(len(p_bonus), p=p_bonus))
    if bonus_tok in eos_set:
        return committed, n_accepted, True
    committed.append(bonus_tok)
    return committed, n_accepted, False
