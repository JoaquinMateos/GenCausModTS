"""Statistical comparison utilities for the benchmark tables.

This module implements the protocol fixed in the repository plan
(Section 12.2 of ``.AGENTS.md``):

* :func:`paired_wilcoxon_holm` -- paired Wilcoxon signed-rank tests between
  every pair of methods, Holm-corrected over the family of tests, with pairs
  formed by ``(problem, seed)`` so that every comparison uses the same data
  instances.
* :func:`friedman_test` -- omnibus Friedman test over a rank matrix of shape
  ``(n_problems, n_methods)``.
* :func:`nemenyi` -- Nemenyi post-hoc test and critical-difference diagram.
* :func:`save_cd_figure` -- write a StaTDS figure as vector PDF and SVG.

Friedman, Nemenyi and the diagrams are delegated to StaTDS (Luna et al.,
Neurocomputing 595:127877, 2024), so the reported test and its figure come from
one implementation.

The statistics are computed on per-seed rows (the raw JSON records written by
:func:`gcmts.evaluation.report.save_rows`), so they are consistent with the
reported mean/std.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BootstrapCI",
    "CellPlan",
    "Comparison",
    "LMMResult",
    "MCResult",
    "MaxTResult",
    "PowerResult",
    "SignFlipResult",
    "TOSTResult",
    "bayesian_rope_probability",
    "bootstrap_ci",
    "bootstrap_case_cis",
    "cliffs_delta",
    "convergence_certificate",
    "crossed_lmm",
    "dispatch_stat_plan",
    "hodges_lehmann",
    "matched_pairs_rank_biserial",
    "partial_dominance_graph",
    "paired_bca_bootstrap",
    "load_rows",
    "model_confidence_set",
    "paired_sign_flip_test",
    "paired_wilcoxon_holm",
    "performance_profile",
    "simulate_power",
    "stratified_bootstrap_iqm",
    "tost_equivalence",
    "two_stage_hierarchical_bootstrap",
    "two_way_cluster_bootstrap",
    "westfall_young_max_t",
    "metric_matrix",
    "friedman_test",
    "nemenyi",
    "save_cd_figure",
    "plot_cd_diagram",
]

@dataclass(frozen=True)
class Comparison:
    """One Holm-corrected paired Wilcoxon comparison between two methods."""

    case_a: str
    case_b: str
    metric: str
    n_pairs: int
    statistic: float
    p_value: float
    p_holm: float
    significant: bool


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap confidence interval for a mean."""

    mean: float
    low: float
    high: float
    n: int
    alpha: float


def bootstrap_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean of ``values`` (non-finite dropped).

    Resampling is deterministic for a given ``rng_seed`` so reported intervals
    are reproducible. Fewer than two finite values yields a degenerate interval
    at the point estimate.
    """
    array = np.asarray([value for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, alpha)
    mean = float(array.mean())
    if array.size < 2:
        return BootstrapCI(mean, mean, mean, int(array.size), alpha)
    rng = np.random.default_rng(rng_seed)
    indices = rng.integers(0, array.size, size=(max(int(n_boot), 1), array.size))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(mean, float(low), float(high), int(array.size), alpha)


def bootstrap_case_cis(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    case_key: str = "case",
    alpha: float = 0.05,
    n_boot: int = 10_000,
    rng_seed: int = 0,
) -> dict[str, BootstrapCI]:
    """Per-case bootstrap CIs for ``metric`` over the rows written by ``save_rows``."""
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get(metric) is None or row.get(case_key) is None:
            continue
        grouped.setdefault(str(row[case_key]), []).append(float(row[metric]))
    return {
        case: bootstrap_ci(values, alpha=alpha, n_boot=n_boot, rng_seed=rng_seed + index)
        for index, (case, values) in enumerate(sorted(grouped.items()))
    }


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load raw per-seed benchmark rows from the JSON written by ``save_rows``."""
    import json

    return list(json.loads(Path(path).read_text(encoding="utf-8")))


def _keyed_values(
    rows: Sequence[Mapping[str, Any]],
    case: str,
    metric: str,
    *,
    case_key: str,
    problem_key: str,
    seed_key: str,
) -> dict[tuple[str, int], float]:
    """Map ``(problem, seed) -> metric`` for one case, averaging duplicates."""
    collected: dict[tuple[str, int], list[float]] = {}
    counter: dict[str, int] = {}
    for row in rows:
        if row.get(case_key) != case or row.get(metric) is None:
            continue
        problem = str(row.get(problem_key, "all"))
        raw_seed = row.get(seed_key)
        if raw_seed is None:
            raw_seed = counter.get(problem, 0)
            counter[problem] = int(raw_seed) + 1
        collected.setdefault((problem, int(raw_seed)), []).append(float(row[metric]))
    return {key: float(np.mean(values)) for key, values in collected.items()}


def paired_wilcoxon_holm(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    alpha: float = 0.05,
    case_key: str = "case",
    problem_key: str = "dataset",
    seed_key: str = "seed",
    min_pairs: int = 3,
) -> list[Comparison]:
    """Holm-corrected paired Wilcoxon signed-rank tests for every method pair.

    Rows are paired by ``(problem, seed)``; a pair of methods enters the
    correction only when at least ``min_pairs`` common instances exist. The
    returned list is sorted by the corrected p-value; ``significant`` uses the
    family-wise level ``alpha``.
    """
    from scipy.stats import wilcoxon

    cases = sorted({str(row[case_key]) for row in rows if row.get(case_key) is not None})
    values = {
        case: _keyed_values(
            rows,
            case,
            metric,
            case_key=case_key,
            problem_key=problem_key,
            seed_key=seed_key,
        )
        for case in cases
    }

    raw: list[tuple[str, str, int, float, float]] = []
    for i, case_a in enumerate(cases):
        for case_b in cases[i + 1 :]:
            common = sorted(set(values[case_a]) & set(values[case_b]))
            if len(common) < max(min_pairs, 2):
                continue
            a = np.array([values[case_a][key] for key in common])
            b = np.array([values[case_b][key] for key in common])
            differences = a - b
            if np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                result = wilcoxon(a, b)
                statistic, p_value = float(result.statistic), float(result.pvalue)
            raw.append((case_a, case_b, len(common), statistic, p_value))

    if not raw:
        return []

    p_values = np.array([entry[4] for entry in raw])
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty_like(p_values)
    running = 0.0
    total = len(raw)
    for rank, index in enumerate(order):
        value = (total - rank) * p_values[index]
        running = max(running, value)
        adjusted[index] = min(1.0, running)

    comparisons = [
        Comparison(
            case_a=case_a,
            case_b=case_b,
            metric=metric,
            n_pairs=n_pairs,
            statistic=statistic,
            p_value=p_value,
            p_holm=float(adjusted[index]),
            significant=bool(adjusted[index] < alpha),
        )
        for index, (case_a, case_b, n_pairs, statistic, p_value) in enumerate(raw)
    ]
    return sorted(comparisons, key=lambda c: (c.p_holm, c.p_value))


def metric_matrix(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    case_key: str = "case",
    problem_key: str = "dataset",
    seed_key: str = "seed",
) -> tuple[np.ndarray, list[str], list[str]]:
    """Aggregate rows into a ``(n_problems, n_cases)`` matrix of seed means.

    Missing ``(problem, case)`` entries are ``NaN`` so that callers can decide
    whether to drop incomplete blocks (the plan's "complete blocks only" rule).
    Returns ``(matrix, cases, problems)``.
    """
    cases = sorted({str(row[case_key]) for row in rows if row.get(case_key) is not None})
    problems = sorted({str(row.get(problem_key, "all")) for row in rows})
    matrix = np.full((len(problems), len(cases)), np.nan)
    problem_index = {name: i for i, name in enumerate(problems)}
    case_index = {name: j for j, name in enumerate(cases)}
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.get(metric) is None or row.get(case_key) is None:
            continue
        problem = str(row.get(problem_key, "all"))
        grouped.setdefault((problem, str(row[case_key])), []).append(float(row[metric]))
    for (problem, case), values in grouped.items():
        matrix[problem_index[problem], case_index[case]] = float(np.mean(values))
    return matrix, cases, problems


def _complete_matrix(rank_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rank_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("rank_matrix must be two-dimensional.")
    return matrix[~np.isnan(matrix).any(axis=1)]


def friedman_test(
    rank_matrix: np.ndarray, *, higher_is_better: bool = True
) -> dict[str, float]:
    """Omnibus Friedman test on a ``(n_problems, n_methods)`` metric matrix.

    The statistic comes from ``statds.no_parametrics.friedman``.
    ``higher_is_better`` only fixes the orientation of the internal ranks; the
    statistic itself is invariant to reversing them. The p-value is the exact
    chi-square tail of that statistic: StaTDS evaluates the same tail with a
    truncated series, which loses precision for large statistics (see
    ``scripts/statds_report.py``).
    """
    import pandas as pd
    from statds.no_parametrics import friedman as statds_friedman

    matrix = _complete_matrix(rank_matrix)
    if matrix.shape[0] < 2:
        raise ValueError("Friedman test requires at least two complete problems.")
    if matrix.shape[1] < 3:
        raise ValueError("Friedman test requires at least three methods.")
    frame = pd.DataFrame(
        matrix, columns=[f"method_{index}" for index in range(matrix.shape[1])]
    )
    frame.insert(0, "problem", np.arange(matrix.shape[0]))
    _, statistic, _, _, _ = statds_friedman(
        frame, alpha=0.05, minimize=not higher_is_better
    )
    from scipy.stats import chi2

    p_value = float(chi2.sf(float(statistic), matrix.shape[1] - 1))
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "n_problems": float(matrix.shape[0]),
        "n_methods": float(matrix.shape[1]),
    }


def nemenyi(
    rank_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    higher_is_better: bool = True,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Nemenyi post-hoc test, critical difference and StaTDS diagram.

    Ranks are oriented so that the best method receives rank one. The critical
    difference and the figure are produced by ``statds.no_parametrics.nemenyi``;
    the returned ``figure`` can be saved with :func:`save_cd_figure`.
    """
    from scipy.stats import rankdata
    from statds.no_parametrics import nemenyi as statds_nemenyi

    matrix = _complete_matrix(rank_matrix)
    if matrix.shape[0] < 2 or matrix.shape[1] < 3:
        raise ValueError("Nemenyi requires >= 2 complete problems and >= 3 methods.")
    n_problems, n_methods = matrix.shape
    orientation = -matrix if higher_is_better else matrix
    ranks = np.apply_along_axis(rankdata, 1, orientation)
    average_ranks = ranks.mean(axis=0)
    if names is None:
        labels = [f"method_{index}" for index in range(n_methods)]
    else:
        labels = list(names)
        if len(labels) != n_methods:
            raise ValueError("names must have one entry per method.")
    rank_map = {
        str(label): float(rank)
        for label, rank in zip(labels, average_ranks, strict=True)
    }
    _, critical_difference, figure = statds_nemenyi(
        rank_map, n_problems, alpha=alpha
    )
    return {
        "average_ranks": average_ranks,
        "critical_difference": float(critical_difference),
        "alpha": alpha,
        "n_problems": n_problems,
        "n_methods": n_methods,
        "ranks": ranks,
        "figure": figure,
    }


def save_cd_figure(
    figure: Any,
    path: str | Path,
    *,
    size: tuple[float, float] = (10.0, 3.4),
    title: str | None = None,
) -> Path:
    """Write a StaTDS critical-difference figure as vector PDF and SVG.

    The StaTDS canvas is very wide (15 in); it is resized to ``size`` and every
    label is enlarged to 17 pt so the ranking and the method names remain legible
    when the figure is included two per row. ``title`` labels the metric.
    """
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vector = out.suffix.lower() in {".pdf", ".svg"}
    if vector:
        figure.set_size_inches(*size)
    for text in figure.findobj(mtext.Text):
        text.set_fontsize(17)
    if title:
        figure.suptitle(title, fontsize=18, y=1.03)
    figure.savefig(out, bbox_inches="tight")
    if vector:
        sibling = out.with_suffix(".svg" if out.suffix.lower() != ".svg" else ".pdf")
        figure.savefig(sibling, bbox_inches="tight")
    plt.close(figure)
    return out


def plot_cd_diagram(
    average_ranks: Mapping[str, float] | Sequence[float],
    critical_difference: float | None = None,
    *,
    names: Sequence[str] | None = None,
    path: str | Path | None = None,
    title: str = "",
    alpha: float = 0.05,
    num_cases: int | None = None,
) -> Any:
    """Draw a critical-difference diagram through StaTDS.

    Kept for callers that already hold average ranks and a critical difference.
    StaTDS needs the number of problems, so when ``num_cases`` is omitted it is
    inferred from ``critical_difference``; prefer :func:`nemenyi`, which returns
    the figure together with the exact test result.
    """
    from statds.no_parametrics import nemenyi as statds_nemenyi
    from statds.stats import get_q_alpha_nemenyi

    if isinstance(average_ranks, Mapping):
        rank_map = {str(name): float(rank) for name, rank in average_ranks.items()}
    else:
        if names is None:
            raise ValueError("names are required when ranks are given as a sequence.")
        rank_map = {
            str(name): float(rank)
            for name, rank in zip(names, average_ranks, strict=True)
        }
    if num_cases is None:
        n_methods = len(rank_map)
        if critical_difference and critical_difference > 0:
            q_alpha = get_q_alpha_nemenyi(n_methods, alpha)
            num_cases = max(
                2,
                int(
                    round(
                        q_alpha**2
                        * n_methods
                        * (n_methods + 1)
                        / (6.0 * critical_difference**2)
                    )
                ),
            )
        else:
            num_cases = 2 * n_methods
    _, _, figure = statds_nemenyi(rank_map, num_cases, alpha=alpha)
    if title:
        figure.suptitle(title)
    if path is not None:
        save_cd_figure(figure, path)
    return figure


# ---------------------------------------------------------------------------
# Tiered inferential regimes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SignFlipResult:
    """Exact or Monte-Carlo paired sign-flip test."""

    statistic: float
    p_value: float
    n: int
    exact: bool
    n_permutations: int


@dataclass(frozen=True)
class MaxTResult:
    """Westfall--Young max-T step-down adjustment."""

    statistics: tuple[float, ...]
    adjusted_p: tuple[float, ...]
    significant: tuple[bool, ...]
    n: int
    exact: bool


@dataclass(frozen=True)
class LMMResult:
    """Crossed random-effects decomposition for a multi-suite cell."""

    mu: float
    se: float
    p_value: float
    tau2: float
    omega2: float
    sigma2: float
    i2: float
    n_obs: int


@dataclass(frozen=True)
class MCResult:
    """Model confidence set at level ``1 - alpha``."""

    included: tuple[bool, ...]
    p_values: tuple[float, ...]
    critical_value: float


@dataclass(frozen=True)
class TOSTResult:
    """Two one-sided tests for equivalence against ``[-margin, margin]``."""

    mean: float
    margin: float
    p_lower: float
    p_upper: float
    p_value: float
    equivalent: bool


@dataclass(frozen=True)
class PowerResult:
    """Simulated power for a pre-registered test."""

    effect_size: float
    n: int
    power: float
    underpowered: bool


def paired_sign_flip_test(
    differences: Sequence[float],
    *,
    alternative: str = "two-sided",
    max_exact_n: int = 20,
    n_permutations: int = 10_000,
    rng_seed: int = 0,
) -> SignFlipResult:
    """Paired sign-flip permutation test on continuous differences.

    The test is exact for ``n <= max_exact_n`` by enumerating all ``2**n``
    sign patterns.  Larger samples use a deterministic Monte-Carlo sample.
    """

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return SignFlipResult(float("nan"), float("nan"), 0, True, 0)
    observed = float(values.mean())
    if np.allclose(values, 0.0):
        return SignFlipResult(observed, 1.0, n, True, 2**n)

    exact = n <= max_exact_n
    if exact:
        patterns = 2**n
        codes = np.arange(patterns, dtype=np.uint64)[:, None]
        bits = ((codes >> np.arange(n, dtype=np.uint64)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        permuted = signs @ values / n
        total = patterns
    else:
        total = max(int(n_permutations), 1)
        rng = np.random.default_rng(rng_seed)
        signs = rng.choice((-1.0, 1.0), size=(total, n))
        permuted = signs @ values / n

    if alternative == "two-sided":
        extreme = np.abs(permuted) >= abs(observed) - 1e-12
    elif alternative == "greater":
        extreme = permuted >= observed - 1e-12
    elif alternative == "less":
        extreme = permuted <= observed + 1e-12
    else:
        raise ValueError(f"unknown alternative: {alternative}")
    p_value = float(np.count_nonzero(extreme) / total)
    return SignFlipResult(observed, p_value, n, exact, total)


def westfall_young_max_t(
    differences: np.ndarray,
    *,
    alpha: float = 0.05,
    max_exact_n: int = 20,
    n_permutations: int = 10_000,
    rng_seed: int = 0,
) -> MaxTResult:
    """Westfall--Young max-T step-down control over a contrast family.

    ``differences`` has shape ``(n_observations, n_contrasts)``.  The same
    sign-flip is applied to every contrast in a permutation, preserving their
    dependence.
    """

    matrix = np.asarray(differences, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("differences must be a 2-D array")
    matrix = matrix[np.all(np.isfinite(matrix), axis=1)]
    n, n_contrasts = matrix.shape
    if n < 2 or n_contrasts == 0:
        return MaxTResult(tuple(), tuple(), tuple(), n, True)

    means = matrix.mean(axis=0)
    sds = matrix.std(axis=0, ddof=1)
    scale = np.where(sds > 1e-12, sds, 1.0)
    stats = means / (scale / np.sqrt(n))

    exact = n <= max_exact_n
    if exact:
        total = 2**n
        codes = np.arange(total, dtype=np.uint64)[:, None]
        bits = ((codes >> np.arange(n, dtype=np.uint64)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
    else:
        total = max(int(n_permutations), 1)
        rng = np.random.default_rng(rng_seed)
        signs = rng.choice((-1.0, 1.0), size=(total, n))

    perm_means = signs @ matrix / n
    perm_stats = perm_means / (scale / np.sqrt(n))
    max_stats = np.max(np.abs(perm_stats), axis=1)

    observed_abs = np.abs(stats)
    order = np.argsort(-observed_abs, kind="stable")
    adjusted = np.empty(n_contrasts, dtype=float)
    previous = 0.0
    for rank, index in enumerate(order):
        p_raw = float(np.count_nonzero(max_stats >= observed_abs[index] - 1e-12) / total)
        previous = max(previous, min(1.0, p_raw))
        adjusted[index] = previous
    return MaxTResult(
        tuple(float(value) for value in stats),
        tuple(float(value) for value in adjusted),
        tuple(bool(value < alpha) for value in adjusted),
        n,
        exact,
    )


def crossed_lmm(
    deltas: Sequence[float],
    suites: Sequence[str],
    seeds: Sequence[int | str],
) -> LMMResult:
    """Crossed random-effects LMM for a multi-suite cell.

    Fits ``delta ~ 1 + (1 | suite) + (1 | seed)`` and reports the pooled mean,
    the suite variance ``tau2``, the seed variance ``omega2``, the residual
    variance ``sigma2`` and ``I2 = tau2 / (tau2 + omega2 + sigma2)``.
    """

    import pandas as pd
    import statsmodels.formula.api as smf

    frame = pd.DataFrame({"delta": list(deltas), "suite": list(suites), "seed": list(seeds)})
    frame = frame.dropna()
    if frame.empty:
        raise ValueError("crossed_lmm needs at least one finite observation")
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(
                "delta ~ 1",
                frame,
                groups=frame["suite"],
                vc_formula={"seed": "0 + C(seed)"},
            )
            fit = model.fit(reml=True, method="lbfgs")
        mu = float(fit.params["Intercept"])
        se = float(fit.bse["Intercept"])
        p_value = float(fit.pvalues["Intercept"])
        cov_re = getattr(fit, "cov_re", None)
        tau2 = float(np.asarray(cov_re).ravel()[0]) if cov_re is not None and np.asarray(cov_re).size else 0.0
        vcomp = np.asarray(getattr(fit, "vcomp", ()), dtype=float).ravel()
        omega2 = float(vcomp[0]) if vcomp.size else 0.0
        sigma2 = float(fit.scale)
        if not all(np.isfinite(value) for value in (mu, se, p_value, tau2, omega2, sigma2)):
            raise ValueError("non-finite LMM fit")
    except Exception:
        mu, se, p_value, tau2, omega2, sigma2 = _crossed_lmm_moments(frame)
    total = tau2 + omega2 + sigma2
    i2 = float(tau2 / total) if total > 0 else 0.0
    return LMMResult(mu, se, p_value, tau2, omega2, sigma2, i2, int(frame.shape[0]))


def _crossed_lmm_moments(frame: Any) -> tuple[float, float, float, float, float, float]:
    """Method-of-moments fallback for a crossed random-effects design."""

    import pandas as pd
    from scipy.stats import norm

    data = frame[["delta", "suite", "seed"]].copy()
    data["suite"] = data["suite"].astype(str)
    data["seed"] = data["seed"].astype(str)
    grand = float(data["delta"].mean())
    suite_means = data.groupby("suite")["delta"].mean()
    seed_means = data.groupby("seed")["delta"].mean()
    suite_effect = suite_means - grand
    seed_effect = seed_means - grand
    fitted = data["suite"].map(suite_effect) + data["seed"].map(seed_effect) + grand
    residual = data["delta"] - fitted
    n_suite = int(suite_means.size)
    n_seed = int(seed_means.size)
    df_error = max((n_suite - 1) * (n_seed - 1), 1)
    ms_error = float((residual**2).sum() / df_error)
    ms_suite = float(n_seed * (suite_effect**2).sum() / max(n_suite - 1, 1))
    ms_seed = float(n_suite * (seed_effect**2).sum() / max(n_seed - 1, 1))
    tau2 = max((ms_suite - ms_error) / max(n_seed, 1), 0.0)
    omega2 = max((ms_seed - ms_error) / max(n_suite, 1), 0.0)
    sigma2 = max(ms_error, 0.0)
    se = float(np.sqrt(tau2 / max(n_suite, 1) + omega2 / max(n_seed, 1) + sigma2 / max(n_suite * n_seed, 1)))
    p_value = float(2.0 * norm.sf(abs(grand / se))) if se > 0 else 1.0
    return grand, se, p_value, tau2, omega2, sigma2


def two_stage_hierarchical_bootstrap(
    deltas: Sequence[float],
    suites: Sequence[str],
    seeds: Sequence[int | str],
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Resample suites first, then seeds within each selected suite."""

    frame: dict[str, dict[object, list[float]]] = {}
    for value, suite, seed in zip(deltas, suites, seeds, strict=False):
        if value is None or not np.isfinite(value):
            continue
        frame.setdefault(str(suite), {}).setdefault(seed, []).append(float(value))
    suites_sorted = sorted(frame)
    if not suites_sorted:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, alpha)
    observed = float(np.mean([np.mean([np.mean(v) for v in frame[s].values()]) for s in suites_sorted]))
    rng = np.random.default_rng(rng_seed)
    draws: list[float] = []
    for _ in range(max(int(n_boot), 1)):
        chosen_suites = rng.choice(suites_sorted, size=len(suites_sorted), replace=True)
        values: list[float] = []
        for suite in chosen_suites:
            seed_keys = list(frame[suite])
            chosen_seeds = rng.choice(seed_keys, size=len(seed_keys), replace=True)
            for seed in chosen_seeds:
                seed_values = frame[suite][seed]
                values.append(float(rng.choice(seed_values)))
        draws.append(float(np.mean(values)))
    low, high = np.percentile(draws, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(observed, float(low), float(high), len(deltas), alpha)


def model_confidence_set(
    losses: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 2_000,
    rng_seed: int = 0,
    cluster_ids: Sequence[object] | None = None,
) -> MCResult:
    """Hansen-style model confidence set for lower-is-better losses.

    ``losses`` has shape ``(n_observations, n_models)``.  The set contains the
    models whose bootstrap loss gap to the best model is below the
    ``1 - alpha`` quantile of the bootstrap range.
    """

    matrix = np.asarray(losses, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("losses must be a 2-D array")
    n, n_models = matrix.shape
    if n == 0 or n_models == 0:
        return MCResult(tuple(), tuple(), float("nan"))
    rng = np.random.default_rng(rng_seed)
    boot_means = np.empty((max(int(n_boot), 1), n_models), dtype=float)
    if cluster_ids is None:
        for b in range(boot_means.shape[0]):
            idx = rng.integers(0, n, size=n)
            boot_means[b] = matrix[idx].mean(axis=0)
    else:
        clusters = np.asarray(cluster_ids)
        unique = np.unique(clusters)
        for b in range(boot_means.shape[0]):
            chosen = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([np.flatnonzero(clusters == c) for c in chosen])
            boot_means[b] = matrix[idx].mean(axis=0)

    # Paired bootstrap gaps to the bootstrap-best model.  A model stays in the
    # confidence set when the lower alpha quantile of its gap is not positive.
    boot_gaps = boot_means - boot_means.min(axis=1, keepdims=True)
    lower = np.quantile(boot_gaps, alpha, axis=0)
    included = tuple(bool(value <= 0.0) for value in lower)
    p_values = tuple(float(np.mean(boot_gaps[:, j] <= 0.0)) for j in range(n_models))
    critical = float(np.quantile(boot_gaps.max(axis=1), 1.0 - alpha))
    return MCResult(included, p_values, critical)


def two_way_cluster_bootstrap(
    values: np.ndarray,
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Resample rows and columns of a 2-D fixed-split matrix."""

    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("values must be a 2-D array")
    matrix = matrix[np.all(np.isfinite(matrix), axis=1)]
    if matrix.size == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, alpha)
    n_rows, n_cols = matrix.shape
    rng = np.random.default_rng(rng_seed)
    draws = np.empty(max(int(n_boot), 1), dtype=float)
    for b in range(draws.size):
        rows = rng.integers(0, n_rows, size=n_rows)
        cols = rng.integers(0, n_cols, size=n_cols)
        draws[b] = float(matrix[np.ix_(rows, cols)].mean())
    low, high = np.percentile(draws, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(float(matrix.mean()), float(low), float(high), int(matrix.size), alpha)


def stratified_bootstrap_iqm(
    values: Sequence[float],
    strata: Sequence[object],
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Stratified bootstrap of the interquartile mean."""

    from scipy.stats import trim_mean

    grouped: dict[str, list[float]] = {}
    for value, stratum in zip(values, strata, strict=False):
        if value is not None and np.isfinite(value):
            grouped.setdefault(str(stratum), []).append(float(value))
    if not grouped:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, alpha)
    all_values = [value for group in grouped.values() for value in group]
    observed = float(trim_mean(all_values, 0.25))
    rng = np.random.default_rng(rng_seed)
    draws = np.empty(max(int(n_boot), 1), dtype=float)
    keys = sorted(grouped)
    for b in range(draws.size):
        sample: list[float] = []
        for key in keys:
            group = grouped[key]
            sample.extend(float(rng.choice(group)) for _ in range(len(group)))
        draws[b] = float(trim_mean(sample, 0.25))
    low, high = np.percentile(draws, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(observed, float(low), float(high), len(all_values), alpha)


def performance_profile(losses: np.ndarray, *, tau: float = 0.1) -> np.ndarray:
    """Fraction of tasks on which each model is within ``tau`` of the best."""

    matrix = np.asarray(losses, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("losses must be a 2-D array")
    best = np.nanmin(matrix, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        within = np.where(best > 0, matrix <= best * (1.0 + tau), matrix <= best + tau)
    return within.mean(axis=0)


def tost_equivalence(
    differences: Sequence[float],
    *,
    margin: float,
    alpha: float = 0.05,
) -> TOSTResult:
    """Two one-sided t-tests for equivalence against ``[-margin, margin]``."""

    from scipy.stats import t as student_t

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n < 2:
        return TOSTResult(float(np.mean(values)) if n else float("nan"), margin, 1.0, 1.0, 1.0, False)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(n))
    if se == 0:
        equivalent = abs(mean) < margin
        p = 0.0 if equivalent else 1.0
        return TOSTResult(mean, margin, p, p, p, equivalent)
    df = n - 1
    t_lower = (mean + margin) / se
    t_upper = (mean - margin) / se
    p_lower = float(1.0 - student_t.cdf(t_lower, df))
    p_upper = float(student_t.cdf(t_upper, df))
    p_value = max(p_lower, p_upper)
    return TOSTResult(mean, margin, p_lower, p_upper, p_value, bool(p_value < alpha))


def simulate_power(
    effect_size: float,
    n: int,
    *,
    test: str = "sign_flip",
    margin: float | None = None,
    alpha: float = 0.05,
    n_sim: int = 500,
    rng_seed: int = 0,
) -> PowerResult:
    """Simulate power for the assigned test; deterministic given ``rng_seed``."""

    rng = np.random.default_rng(rng_seed)
    significant = 0
    for _ in range(max(int(n_sim), 1)):
        sample = rng.normal(effect_size, 1.0, size=n)
        if test == "tost":
            if margin is None:
                raise ValueError("TOST requires an equivalence margin")
            p_value = tost_equivalence(sample, margin=margin, alpha=alpha).p_value
        else:
            p_value = paired_sign_flip_test(sample, rng_seed=int(rng.integers(0, 2**31 - 1))).p_value
        significant += int(p_value < alpha)
    power = significant / max(int(n_sim), 1)
    return PowerResult(effect_size, n, power, bool(power < 0.8))


# ---------------------------------------------------------------------------
# Cardinality-aware protocol dispatch (R6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellPlan:
    """Statistical plan selected from cell cardinality and structure."""

    tier_type: str
    exact_test: str
    multiplicity: str
    mcs: bool
    effect_sizes: tuple[str, ...]
    notes: str


def dispatch_stat_plan(num_methods: int, num_suites: int) -> CellPlan:
    """Return the unified two-tier statistical plan for a cell.

    Tier A (>= 5 suites): paired Wilcoxon/sign-flip within each suite,
    stratified bootstrap intervals and IQM, then median/IQR across suites and a
    block-bootstrap model confidence set when at least four methods are present.
    Tier B (<= 4 suites): exact paired sign-flip within each suite, Holm
    correction across pairwise contrasts, BCa intervals and Hodges-Lehmann
    differences.  Tier B never pools suites and never fits an LMM or a
    suite-level cluster bootstrap.
    """

    if num_methods < 2:
        raise ValueError("a cell needs at least two methods")
    if num_suites >= 5:
        return CellPlan(
            tier_type="tier_a_multi_suite",
            exact_test="paired two-sided Wilcoxon signed-rank / sign-flip (10,000 resamples) within suite",
            multiplicity="Holm within suite; median/IQR across suites",
            mcs=num_methods >= 4,
            effect_sizes=("stratified bootstrap 95% CI", "IQM", "Hodges-Lehmann"),
            notes="block-bootstrap MCS over suites only when M>=4; no LMM and no ROPE",
        )
    return CellPlan(
        tier_type="tier_b_low_suite",
        exact_test="exact paired sign-flip (2^10 or 2^20 permutations) within suite",
        multiplicity="Holm-Bonferroni across pairwise contrasts within suite",
        mcs=False,
        effect_sizes=("BCa 95% CI", "Hodges-Lehmann"),
        notes="per-suite results only; no pooling, LMM or suite-level cluster bootstrap",
    )


def paired_bca_bootstrap(
    differences: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Paired BCa bootstrap confidence interval for the mean difference."""

    from scipy.stats import norm

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, alpha)
    observed = float(values.mean())
    if n < 2:
        return BootstrapCI(observed, observed, observed, n, alpha)
    rng = np.random.default_rng(rng_seed)
    indices = rng.integers(0, n, size=(max(int(n_boot), 1), n))
    boot = values[indices].mean(axis=1)
    prop = float(np.mean(boot < observed))
    prop = min(max(prop, 1.0 / (boot.size + 1)), 1.0 - 1.0 / (boot.size + 1))
    z0 = float(norm.ppf(prop))
    jack = np.array([np.delete(values, i).mean() for i in range(n)])
    jack_mean = jack.mean()
    denom = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5)
    accel = float(np.sum((jack_mean - jack) ** 3) / denom) if denom > 0 else 0.0
    z_alpha = norm.ppf([alpha / 2.0, 1.0 - alpha / 2.0])
    adjusted = norm.cdf(z0 + (z0 + z_alpha) / (1.0 - accel * (z0 + z_alpha)))
    low, high = np.quantile(boot, adjusted)
    return BootstrapCI(observed, float(low), float(high), n, alpha)


def hodges_lehmann(differences: Sequence[float]) -> float:
    """Hodges--Lehmann median of Walsh pairwise averages."""

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(values[0])
    averages = [(values[i] + values[j]) / 2.0 for i in range(n) for j in range(i, n)]
    return float(np.median(averages))


def matched_pairs_rank_biserial(differences: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation in [-1, 1]."""

    from scipy.stats import rankdata

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values) & (values != 0)]
    if values.size == 0:
        return 0.0
    ranks = rankdata(np.abs(values))
    positive = float(ranks[values > 0].sum())
    negative = float(ranks[values < 0].sum())
    total = positive + negative
    return (positive - negative) / total if total else 0.0


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta for two independent or paired samples."""

    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bayesian_rope_probability(
    differences: Sequence[float],
    *,
    mde: float,
    prior_sd: float | None = None,
) -> float:
    """Normal-approximation posterior probability of |Delta| < MDE."""

    from scipy.stats import norm

    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return float("nan")
    mean = float(values.mean())
    sd = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if prior_sd is not None and prior_sd > 0:
        prior_var = prior_sd**2
        data_var = sd**2 if sd > 0 else 1e-12
        post_var = 1.0 / (1.0 / prior_var + 1.0 / data_var)
        post_mean = post_var * (mean / data_var)
        sd = float(np.sqrt(post_var))
        mean = float(post_mean)
    if sd == 0:
        return 1.0 if abs(mean) < mde else 0.0
    return float(norm.cdf((mde - mean) / sd) - norm.cdf((-mde - mean) / sd))


def partial_dominance_graph(
    differences: np.ndarray,
    method_names: Sequence[str],
    *,
    alpha: float = 0.05,
) -> dict[str, list[str]]:
    """Hasse-style partial dominance graph from significant paired wins.

    ``differences[i, j]`` is method i minus method j on observation i; a
    positive mean favours i for higher-is-better metrics.
    """

    matrix = np.asarray(differences, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("differences must be a 2-D array")
    n_methods = matrix.shape[1]
    if len(method_names) != n_methods:
        raise ValueError("method_names length does not match differences")
    edges: dict[str, list[str]] = {name: [] for name in method_names}
    for i in range(n_methods):
        for j in range(n_methods):
            if i == j:
                continue
            result = paired_sign_flip_test(matrix[:, i] - matrix[:, j])
            if result.p_value < alpha and matrix[:, i].mean() > matrix[:, j].mean():
                edges[method_names[i]].append(method_names[j])
    return edges


def convergence_certificate(
    validation_losses: Sequence[float],
    gradient_norms: Sequence[float],
    *,
    window: int = 3,
    rel_tol: float = 1e-3,
) -> bool:
    """R4 convergence check: plateau plus gradient-norm stabilisation."""

    losses = np.asarray(validation_losses, dtype=float)
    grads = np.asarray(gradient_norms, dtype=float)
    if losses.size < window + 1 or grads.size < window + 1:
        return False
    recent = losses[-(window + 1) :]
    denom = max(abs(recent[0]), 1e-12)
    loss_ok = abs(recent[-1] - recent[0]) / denom < rel_tol
    grad_ok = np.std(grads[-window:]) / max(abs(np.mean(grads[-window:])), 1e-12) < 0.1
    return bool(loss_ok and grad_ok)
