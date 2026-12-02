"""Tests for the tiered statistical suite (Regimes A--E)."""

from __future__ import annotations

import numpy as np
import pytest

from gcmts.evaluation.stats import (
    crossed_lmm,
    model_confidence_set,
    paired_sign_flip_test,
    performance_profile,
    simulate_power,
    stratified_bootstrap_iqm,
    tost_equivalence,
    two_stage_hierarchical_bootstrap,
    two_way_cluster_bootstrap,
    westfall_young_max_t,
)


def test_sign_flip_exact_floor_and_determinism() -> None:
    result = paired_sign_flip_test(np.ones(10))
    assert result.exact
    assert result.n == 10
    assert result.p_value == pytest.approx(2.0 / 2**10)
    assert result == paired_sign_flip_test(np.ones(10))


def test_sign_flip_null_is_not_significant() -> None:
    rng = np.random.default_rng(3)
    result = paired_sign_flip_test(rng.normal(0.0, 1.0, size=20))
    assert 0.0 <= result.p_value <= 1.0
    assert result.p_value > 0.01


def test_westfall_young_max_t_step_down() -> None:
    matrix = np.column_stack([np.ones(10), np.ones(10) * 0.2])
    result = westfall_young_max_t(matrix)
    assert result.exact
    assert result.statistics[0] > result.statistics[1]
    assert result.adjusted_p[0] < 0.05
    assert result.adjusted_p[0] <= result.adjusted_p[1]


def test_crossed_lmm_recovers_positive_mean_and_heterogeneity() -> None:
    rng = np.random.default_rng(4)
    deltas = []
    suites = []
    seeds = []
    for suite in range(6):
        suite_shift = rng.normal(0.0, 0.5)
        for seed in range(10):
            deltas.append(0.3 + suite_shift + rng.normal(0.0, 0.4))
            suites.append(f"s{suite}")
            seeds.append(seed)
    result = crossed_lmm(deltas, suites, seeds)
    assert result.mu == pytest.approx(0.3, abs=0.25)
    assert result.tau2 >= 0.0
    assert 0.0 <= result.i2 <= 1.0
    assert result.n_obs == 60


def test_hierarchical_bootstrap_is_deterministic_and_brackets_mean() -> None:
    rng = np.random.default_rng(5)
    deltas = []
    suites = []
    seeds = []
    for suite in range(5):
        for seed in range(8):
            deltas.append(0.2 + rng.normal(0.0, 0.3))
            suites.append(f"s{suite}")
            seeds.append(seed)
    first = two_stage_hierarchical_bootstrap(deltas, suites, seeds, n_boot=300, rng_seed=7)
    second = two_stage_hierarchical_bootstrap(deltas, suites, seeds, n_boot=300, rng_seed=7)
    assert first == second
    assert first.low < first.mean < first.high


def test_model_confidence_set_excludes_clear_loser() -> None:
    rng = np.random.default_rng(6)
    losses = np.column_stack(
        [
            rng.normal(0.0, 0.02, size=80),
            rng.normal(0.001, 0.02, size=80),
            rng.normal(0.8, 0.02, size=80),
        ]
    )
    result = model_confidence_set(losses, n_boot=400, rng_seed=2)
    assert result.included[0] and result.included[1]
    assert not result.included[2]


def test_two_way_cluster_bootstrap() -> None:
    rng = np.random.default_rng(8)
    matrix = rng.normal(1.0, 0.2, size=(6, 12))
    first = two_way_cluster_bootstrap(matrix, n_boot=300, rng_seed=1)
    second = two_way_cluster_bootstrap(matrix, n_boot=300, rng_seed=1)
    assert first == second
    assert first.low < first.mean < first.high


def test_stratified_iqm_and_performance_profile() -> None:
    rng = np.random.default_rng(9)
    values = rng.normal(0.5, 0.2, size=60)
    strata = np.repeat(["a", "b", "c"], 20)
    first = stratified_bootstrap_iqm(values, strata, n_boot=200, rng_seed=2)
    second = stratified_bootstrap_iqm(values, strata, n_boot=200, rng_seed=2)
    assert first == second
    assert first.low < first.mean < first.high
    losses = np.array([[0.0, 0.05, 0.5], [1.0, 1.01, 1.2]])
    profile = performance_profile(losses, tau=0.1)
    assert profile[0] >= profile[1] >= profile[2]


def test_tost_distinguishes_equivalent_from_noisy() -> None:
    rng = np.random.default_rng(10)
    equivalent = tost_equivalence(rng.normal(0.0, 0.05, size=80), margin=0.5)
    non_equivalent = tost_equivalence(rng.normal(0.0, 1.0, size=5), margin=0.05)
    assert equivalent.equivalent
    assert not non_equivalent.equivalent


def test_simulated_power_increases_with_effect_and_flags_underpowered() -> None:
    low = simulate_power(0.0, 20, n_sim=100, rng_seed=1)
    high = simulate_power(1.0, 20, n_sim=100, rng_seed=1)
    assert high.power > low.power
    assert low.underpowered or low.power < 0.8
    assert not high.underpowered


def test_cardinality_aware_dispatch() -> None:
    from gcmts.evaluation.stats import dispatch_stat_plan

    low = dispatch_stat_plan(2, 1)
    low_multi = dispatch_stat_plan(3, 4)
    high = dispatch_stat_plan(8, 5)
    assert low.tier_type == "tier_b_low_suite" and not low.mcs
    assert low_multi.tier_type == "tier_b_low_suite" and not low_multi.mcs
    assert high.tier_type == "tier_a_multi_suite" and high.mcs


def test_effect_sizes_and_bca() -> None:
    from gcmts.evaluation.stats import (
        hodges_lehmann,
        matched_pairs_rank_biserial,
        paired_bca_bootstrap,
    )

    diffs = np.array([0.4, 0.5, 0.3, 0.6, 0.2, 0.5, 0.4, 0.3])
    ci = paired_bca_bootstrap(diffs, n_boot=300, rng_seed=3)
    assert ci.low < ci.mean < ci.high
    assert hodges_lehmann(diffs) > 0
    assert matched_pairs_rank_biserial(diffs) == 1.0


def test_rope_and_dominance() -> None:
    from gcmts.evaluation.stats import (
        bayesian_rope_probability,
        partial_dominance_graph,
    )

    rng = np.random.default_rng(11)
    diffs = rng.normal(0.01, 0.05, size=60)
    assert 0.0 <= bayesian_rope_probability(diffs, mde=0.2) <= 1.0
    matrix = np.column_stack(
        [rng.normal(0.0, 0.1, size=40), rng.normal(0.5, 0.1, size=40)]
    )
    graph = partial_dominance_graph(matrix, ["A", "B"])
    assert "B" in graph and "A" in graph["B"]


def test_convergence_certificate() -> None:
    from gcmts.evaluation.stats import convergence_certificate

    assert convergence_certificate([1.0, 1.0001, 1.0002, 1.0001], [1.0, 1.01, 1.02, 1.01])
    assert not convergence_certificate([1.0, 0.9, 0.8, 0.7], [1.0, 1.0, 1.0, 1.0])
