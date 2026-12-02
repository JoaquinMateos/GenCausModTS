"""Re-analyse the checked-in benchmark rows without retraining.

This script is the "no-new-experiment" half of the remediation plan.  It reads
the per-seed JSON rows already produced by the benchmark runners and writes
corrected summaries that the paper can use immediately:

* per-suite CRL means, seed SDs and per-suite ranks;
* per-method mean ranks with a bootstrap CI over suites/configurations;
* per-suite/timing means from the stored `seconds` fields;
* CTEE per-benchmark skill scores relative to the no-effect and oracle-mean
  references, excluding the flagged GANITE rows;
* a compact JSON/CSV bundle under `analysis/`.

It does not train, evaluate or modify any model.  It only re-weights and
re-summarises existing rows.

Usage:
    ./.venv/bin/python scripts/reanalyze_existing.py
    ./.venv/bin/python scripts/reanalyze_existing.py --root . --out analysis
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# Metrics where lower is better.  The others are higher-is-better.
LOWER_IS_BETTER = {
    "r2_sep",
    "shd",
    "forecast1",
    "forecast4",
    "w2",
    "pehe",
    "ate_error",
    "cf_mae",
    "cf_mbe_abs",
    "mmd2",
    "recon_axiom",
    "reversibility",
}
# Metrics we summarise explicitly.  Keep the list small so the output is stable.
CRL_METRICS = ("mcc", "r2_diag", "r2_sep", "dci", "shd", "forecast1", "forecast4")
CTEE_METRICS = ("pehe", "cf_mae", "mmd2")

# The 18 shared temporal suites used in Table 5.  Visual and single-object
# blocks are excluded from the shared-suite rank summary.
SHARED_SUITES = {
    "npvar",
    "npvar_linear",
    "npvar_hard",
    "causal3d",
    "cartpole",
    "lorenz",
    "lorenz96",
    "pcl",
    "kuramoto",
    "lotka_volterra",
    "duffing",
    "fitzhugh_nagumo",
    "chua",
    "van_der_pol",
    "pendulum",
    "mountain_car",
    "varma",
    "ou",
}


def _rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise TypeError(f"{path} is not a row list")
    return [row for row in data if isinstance(row, dict)]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _sd(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def _bootstrap_ci(values: Iterable[float], reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    vals = np.asarray([float(v) for v in values if _finite(v)], dtype=float)
    if vals.size == 0:
        return (float("nan"), float("nan"))
    if vals.size == 1:
        return (float(vals[0]), float(vals[0]))
    rng = np.random.default_rng(seed)
    draws = rng.choice(vals, size=(reps, vals.size), replace=True).mean(axis=1)
    return (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))


def _rank_for_suite(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """Return method -> rank of the method's seed mean within one suite (1 = best)."""
    values: dict[str, list[float]] = {}
    for row in rows:
        method = row.get("method")
        value = row.get(metric)
        if method and _finite(value):
            values.setdefault(str(method), []).append(float(value))
    means = {method: float(np.mean(vals)) for method, vals in values.items()}
    if not means:
        return {}
    ordered = sorted(means.items(), key=lambda kv: kv[1], reverse=metric not in LOWER_IS_BETTER)
    # Average ties.
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and math.isclose(ordered[j + 1][1], ordered[i][1], rel_tol=0.0, abs_tol=1e-12):
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for method, _ in ordered[i : j + 1]:
            ranks[method] = rank
        i = j + 1
    return ranks


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def crl_reanalysis(root: Path, out: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(str(root / "outputs_final_v5" / "crl_shared_*.json"))):
        stem = Path(path).stem
        if any(tag in stem for tag in ("_agg", "_config", "_progress", "_stats")):
            continue
        rows.extend(_rows(Path(path)))
    rows = [r for r in rows if str(r.get("dataset")) in SHARED_SUITES]
    if not rows:
        return {}

    methods = sorted({str(r["method"]) for r in rows if r.get("method")})
    suites = sorted({str(r["dataset"]) for r in rows if r.get("dataset")})
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_suite[str(row.get("dataset"))].append(row)

    per_suite: dict[str, Any] = {}
    rank_rows: list[list[Any]] = []
    for suite in suites:
        suite_rows = by_suite[suite]
        entry: dict[str, Any] = {"n_methods": len({r.get("method") for r in suite_rows})}
        for metric in CRL_METRICS:
            per_method: dict[str, Any] = {}
            for method in methods:
                vals = [r.get(metric) for r in suite_rows if r.get("method") == method]
                if any(_finite(v) for v in vals):
                    per_method[method] = {"mean": _mean(vals), "sd": _sd(vals), "n": len(vals)}
            entry[metric] = per_method
            ranks = _rank_for_suite(suite_rows, metric)
            for method, rank in ranks.items():
                rank_rows.append([suite, metric, method, round(rank, 4)])
        per_suite[suite] = entry

    # Mean rank over suites, with bootstrap CI over suites.
    mean_ranks: dict[str, Any] = {}
    for metric in CRL_METRICS:
        per_method: dict[str, list[float]] = defaultdict(list)
        for suite in suites:
            ranks = _rank_for_suite(by_suite[suite], metric)
            for method, rank in ranks.items():
                per_method[method].append(rank)
        metric_entry: dict[str, Any] = {}
        for method, values in per_method.items():
            lo, hi = _bootstrap_ci(values)
            metric_entry[method] = {
                "mean_rank": float(np.mean(values)),
                "ci_low": lo,
                "ci_high": hi,
                "n_suites": len(values),
            }
        mean_ranks[metric] = metric_entry

    timing_rows: list[list[Any]] = []
    for suite in suites:
        for method in methods:
            vals = [r.get("seconds") for r in by_suite[suite] if r.get("method") == method]
            if any(_finite(v) for v in vals):
                timing_rows.append(["shared", suite, method, round(_mean(vals), 2), len(vals)])

    result = {
        "source": "outputs_final_v5/crl_shared_*.json",
        "n_rows": len(rows),
        "methods": methods,
        "suites": suites,
        "per_suite": per_suite,
        "mean_rank": mean_ranks,
        "timing": timing_rows,
    }
    (out / "crl_reanalysis.json").write_text(json.dumps(result, indent=2))
    _write_csv(out / "crl_ranks.csv", ["suite", "metric", "method", "rank"], rank_rows)
    _write_csv(out / "crl_timing.csv", ["block", "suite", "method", "mean_seconds", "n"], timing_rows)
    return result


def grid_reanalysis(root: Path, out: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(str(root / "outputs_final_grid_v5" / "crl_shared_grid_*.json"))):
        stem = Path(path).stem
        if any(tag in stem for tag in ("_agg", "_config", "_progress", "_stats")):
            continue
        rows.extend(_rows(Path(path)))
    if not rows:
        return {}

    methods = sorted({str(r["method"]) for r in rows if r.get("method")})
    configs = sorted({str(r["dataset"]) for r in rows if r.get("dataset")})
    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row.get("dataset"))].append(row)

    rank_rows: list[list[Any]] = []
    for config in configs:
        for metric in CRL_METRICS:
            ranks = _rank_for_suite(by_config[config], metric)
            for method, rank in ranks.items():
                rank_rows.append([config, metric, method, round(rank, 4)])

    mean_ranks: dict[str, Any] = {}
    for metric in CRL_METRICS:
        per_method: dict[str, list[float]] = defaultdict(list)
        for config in configs:
            ranks = _rank_for_suite(by_config[config], metric)
            for method, rank in ranks.items():
                per_method[method].append(rank)
        metric_entry: dict[str, Any] = {}
        for method, values in per_method.items():
            lo, hi = _bootstrap_ci(values)
            metric_entry[method] = {
                "mean_rank": float(np.mean(values)),
                "ci_low": lo,
                "ci_high": hi,
                "n_configs": len(values),
            }
        mean_ranks[metric] = metric_entry

    timing_rows: list[list[Any]] = []
    for config in configs:
        for method in methods:
            vals = [r.get("seconds") for r in by_config[config] if r.get("method") == method]
            if any(_finite(v) for v in vals):
                timing_rows.append(["grid", config, method, round(_mean(vals), 2), len(vals)])

    result = {
        "source": "outputs_final_grid_v5/crl_shared_grid_*.json",
        "n_rows": len(rows),
        "methods": methods,
        "configs": configs,
        "mean_rank": mean_ranks,
    }
    (out / "grid_reanalysis.json").write_text(json.dumps(result, indent=2))
    _write_csv(out / "grid_ranks.csv", ["config", "metric", "method", "rank"], rank_rows)
    _write_csv(out / "grid_timing.csv", ["block", "config", "method", "mean_seconds", "n"], timing_rows)
    return result


def ctee_reanalysis(root: Path, out: Path) -> dict[str, Any]:
    path = root / "outputs" / "ctee_benchmarks.json"
    if not path.exists():
        return {}
    rows = _rows(path)
    # Exclude the flagged GANITE rows from the comparative summary.
    rows = [r for r in rows if str(r.get("method", "")).strip().lower() != "ganite"]
    datasets = sorted({str(r["dataset"]) for r in rows if r.get("dataset")})
    methods = sorted({str(r["method"]) for r in rows if r.get("method")})

    out_rows: list[list[Any]] = []
    per_dataset: dict[str, Any] = {}
    for dataset in datasets:
        sub = [r for r in rows if str(r.get("dataset")) == dataset]
        oracle = _mean(r.get("pehe_mean") for r in sub)
        zero = _mean(r.get("pehe_zero") for r in sub)
        ds_entry: dict[str, Any] = {"oracle_mean_pehe": oracle, "no_effect_pehe": zero}
        for method in methods:
            vals = [r for r in sub if str(r.get("method")) == method]
            if not vals:
                continue
            pehe = [r.get("pehe") for r in vals]
            mean_pehe = _mean(pehe)
            lo, hi = _bootstrap_ci(pehe)
            skill = 1.0 - mean_pehe / oracle if math.isfinite(oracle) and oracle > 0 else float("nan")
            beats_oracle = sum(1 for v, o in zip(pehe, [r.get("pehe_mean") for r in vals]) if _finite(v) and _finite(o) and v < o)
            beats_zero = sum(1 for v, z in zip(pehe, [r.get("pehe_zero") for r in vals]) if _finite(v) and _finite(z) and v < z)
            ds_entry[method] = {
                "mean_pehe": mean_pehe,
                "sd_pehe": _sd(pehe),
                "ci_low": lo,
                "ci_high": hi,
                "skill_vs_oracle_mean": skill,
                "beats_oracle": beats_oracle,
                "beats_zero": beats_zero,
                "n": len(vals),
                "mean_cf_mae": _mean(r.get("cf_mae") for r in vals),
                "mean_mmd2": _mean(r.get("mmd2") for r in vals),
                "mean_eff": _mean(r.get("effectiveness_ok") for r in vals),
            }
            out_rows.append([
                dataset,
                method,
                round(mean_pehe, 4),
                round(ds_entry[method]["sd_pehe"], 4),
                round(lo, 4),
                round(hi, 4),
                round(oracle, 4),
                round(zero, 4),
                round(skill, 4),
                beats_oracle,
                beats_zero,
                len(vals),
            ])
        per_dataset[dataset] = ds_entry

    # Mean PEHE rank excluding GANITE.
    mean_ranks: dict[str, Any] = {}
    for method in methods:
        ranks: list[float] = []
        for dataset in datasets:
            sub = [r for r in rows if str(r.get("dataset")) == dataset]
            values = {}
            for r in sub:
                if str(r.get("method")) == method and _finite(r.get("pehe")):
                    values[method] = float(r["pehe"])
            # Rank within dataset using per-seed rows paired by seed.
            by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for r in sub:
                by_seed[int(r.get("seed", 0))].append(r)
            for seed_rows in by_seed.values():
                ordered = sorted(
                    [(str(r.get("method")), float(r["pehe"])) for r in seed_rows if _finite(r.get("pehe"))],
                    key=lambda kv: kv[1],
                )
                for i, (name, _) in enumerate(ordered, start=1):
                    if name == method:
                        ranks.append(float(i))
                        break
        if ranks:
            lo, hi = _bootstrap_ci(ranks)
            mean_ranks[method] = {
                "mean_rank": float(np.mean(ranks)),
                "ci_low": lo,
                "ci_high": hi,
                "n": len(ranks),
            }

    result = {
        "source": "outputs/ctee_benchmarks.json",
        "excluded": ["GANITE (flagged pre-v5)"],
        "n_rows": len(rows),
        "datasets": datasets,
        "per_dataset": per_dataset,
        "mean_pehe_rank": mean_ranks,
    }
    (out / "ctee_reanalysis.json").write_text(json.dumps(result, indent=2))
    _write_csv(
        out / "ctee_skill.csv",
        [
            "dataset",
            "method",
            "mean_pehe",
            "sd_pehe",
            "ci_low",
            "ci_high",
            "oracle_mean_pehe",
            "no_effect_pehe",
            "skill_vs_oracle_mean",
            "beats_oracle",
            "beats_zero",
            "n",
        ],
        out_rows,
    )
    return result


def static_timing(root: Path, out: Path) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for path in sorted(glob.glob(str(root / "outputs" / "ctee_static_*.json"))):
        stem = Path(path).stem
        if any(tag in stem for tag in ("_agg", "_config", "_progress", "_stats")):
            continue
        dataset = stem.replace("ctee_static_", "")
        data = _rows(Path(path))
        methods = sorted({str(r.get("method")) for r in data if r.get("method")})
        for method in methods:
            vals = [r.get("seconds") for r in data if str(r.get("method")) == method]
            if any(_finite(v) for v in vals):
                rows.append(["static", dataset, method, round(_mean(vals), 2), len(vals)])
    _write_csv(out / "static_timing.csv", ["block", "dataset", "method", "mean_seconds", "n"], rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    root = args.root
    out = (root / args.out).resolve() if not args.out.is_absolute() else args.out
    out.mkdir(parents=True, exist_ok=True)

    crl = crl_reanalysis(root, out)
    grid = grid_reanalysis(root, out)
    ctee = ctee_reanalysis(root, out)
    static_timing(root, out)

    summary = {
        "note": "Reanalysis of existing per-seed rows; no model training or evaluation was run.",
        "crl_rows": crl.get("n_rows"),
        "grid_rows": grid.get("n_rows"),
        "ctee_rows": ctee.get("n_rows"),
        "outputs": sorted(p.name for p in out.glob("*")),
    }
    (out / "README.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
