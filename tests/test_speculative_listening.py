"""Unit tests for v14 Speculative Listening (arXiv:2611.06982): HypothesisPool & lossless verification."""

from __future__ import annotations

import numpy as np

from agents.speculative_listening import (
    HypothesisPool,
    SpeculativeStats,
    verify_greedy_draft,
    verify_stochastic_draft,
)


def test_hypothesis_pool_longest_ngram_and_runner_up_branch() -> None:
    pool = HypothesisPool(max_ngram=4, max_sequences=16, max_continuation=12)

    # Primary draft: <TOOL name="check_weather" args='{"location": "Tokyo"}' />
    primary = [10, 20, 30, 40, 50, 60, 70]
    # Runner-up branch starting from alternative first token 99
    runner_up = [99, 101, 102, 103, 104]
    pool.add(primary)
    pool.add(runner_up)

    # First-token divergence -> hits runner-up branch immediately!
    assert pool.lookup([99]) == [101, 102, 103, 104]

    # Longest N-gram suffix match inside primary draft
    assert pool.lookup([20, 30, 40]) == [50, 60, 70]
    assert pool.lookup([30, 40]) == [50, 60, 70]

    # Newer sequence overrides older N-gram continuation
    newer = [20, 30, 40, 88, 89]
    pool.add(newer)
    assert pool.lookup([20, 30, 40]) == [88, 89]
    assert pool.best_initial_draft() == newer


def test_verify_greedy_draft_full_acceptance_partial_and_eos() -> None:
    vocab = 12
    draft = [2, 5, 7]

    # Case 1: 100% draft match + bonus token 9
    logits = np.full((4, vocab), -5.0, dtype=np.float32)
    logits[0, 2] = 10.0
    logits[1, 5] = 10.0
    logits[2, 7] = 10.0
    logits[3, 9] = 10.0
    committed, n_acc, hit_eos = verify_greedy_draft(draft, logits, eos_ids=[11])
    assert committed == [2, 5, 7, 9]
    assert n_acc == 3
    assert hit_eos is False

    # Case 2: Mismatch at position 1 (draft had 5, target wants 8) -> commits [2, 8]
    logits2 = logits.copy()
    logits2[1, 5] = -5.0
    logits2[1, 8] = 10.0
    committed2, n_acc2, hit_eos2 = verify_greedy_draft(draft, logits2, eos_ids=[11])
    assert committed2 == [2, 8]
    assert n_acc2 == 1
    assert hit_eos2 is False

    # Case 3: Bonus token is EOS (11) -> commits [2, 5, 7], hit_eos=True
    logits3 = logits.copy()
    logits3[3, 9] = -5.0
    logits3[3, 11] = 10.0
    committed3, n_acc3, hit_eos3 = verify_greedy_draft(draft, logits3, eos_ids=[11])
    assert committed3 == [2, 5, 7]
    assert n_acc3 == 3
    assert hit_eos3 is True


def test_verify_stochastic_draft_preserves_target_distribution() -> None:
    # When target distribution strongly agrees with draft, acceptance is near 100%
    vocab = 10
    draft = [3, 4]
    logits = np.full((3, vocab), -10.0, dtype=np.float32)
    logits[0, 3] = 10.0
    logits[1, 4] = 10.0
    logits[2, 6] = 10.0
    rng = np.random.default_rng(42)
    committed, n_acc, hit_eos = verify_stochastic_draft(
        draft, [0.99, 0.99], logits, temperature=0.5, top_p=0.95, eos_ids=[9], rng=rng
    )
    assert committed == [3, 4, 6]
    assert n_acc == 2
    assert hit_eos is False

    # When target puts ~0 mass on draft token, stochastic verification MUST reject & sample target
    logits_diff = np.full((3, vocab), -10.0, dtype=np.float32)
    logits_diff[0, 1] = 10.0  # target wants 1, draft had 3
    committed_d, n_acc_d, _ = verify_stochastic_draft(
        draft, [0.99, 0.99], logits_diff, temperature=0.5, top_p=0.95, eos_ids=[9], rng=rng
    )
    assert committed_d == [1]
    assert n_acc_d == 0


def test_speculative_stats_mat_and_acceptance_rate() -> None:
    st = SpeculativeStats(
        mode="verified_speculative",
        drafted_tokens=20,
        accepted_tokens=18,
        total_tokens=20,
        post_audio_passes=2,
    )
    assert abs(st.acceptance_rate - 0.9) < 1e-6
    assert abs(st.mat - 10.0) < 1e-6


def test_v14_version_registry_and_banner() -> None:
    from gemma4_versions import VERSION_SPECS, format_version_banner, resolve_version

    spec = resolve_version("latest")
    assert spec.tag == "v14"
    assert spec.semver == "14.0.0"
    assert spec.speculative_listening is True
    assert spec.semantic_overlap_control is True
    assert spec.symbolic_world_model is True
    assert spec.async_escalation is True
    assert "v14_speculative_listening" in format_version_banner(spec)
    assert "v14" in VERSION_SPECS
    v13 = resolve_version("v13")
    assert v13.tag == "v13" and v13.speculative_listening is False
