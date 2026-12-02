"""Compute no-effect / oracle-mean / constant-ATE reference rows from existing data.

This is a *baseline evaluation*, not a model run.  It reuses the same static and
real-cohort loaders/splits as ``run_ctee_static.py`` and writes the reference
rows needed by the corrected Tables 7--8.

Outputs:
    analysis/static_reference_baselines.json
    analysis/real_reference_baselines.json
    analysis/static_reference_baselines.csv
    analysis/real_reference_baselines.csv

Usage:
    ./.venv/bin/python scripts/add_reference_baselines.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Load the runner as a module so we use exactly the same splits/loaders.
RUNNER = Path(__file__).with_name("run_ctee_static.py")
_spec = importlib.util.spec_from_file_location("ctee_static_runner", RUNNER)
assert _spec is not None and _spec.loader is not None
runner = importlib.util.module_from_spec(_spec)
sys.modules["ctee_static_runner"] = runner
_spec.loader.exec_module(runner)

STATIC = {
    "ihdp": ("data/semi_synthetic", 100),
    "acic": ("data/acic", 100),
    "twins": ("data/static", 100),
    "news": ("data/static", 50),
}
REAL = {
    "lalonde_rct": ("data/real", 1),
    "jobs_rct": ("data/static", 1),
    "oregon_rct": ("data/real", 1),
    "nhefs": ("data/real", 1),
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _mean(values: list[float]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _sd(values: list[float]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _static_reference(dataset: str, data_dir: Path, n: int) -> dict[str, Any]:
    pehe_zero, pehe_mean, ate_zero, treat_all, no_treat = [], [], [], [], []
    mean_tau, oracle_policy = [], []
    for index in range(n):
        try:
            _train, test = runner._load_pair(dataset, index, data_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {dataset} {index}: {exc}")
            continue
        mu0 = np.asarray(test.mu0, dtype=float)
        mu1 = np.asarray(test.mu1, dtype=float)
        if not (np.isfinite(mu0).all() and np.isfinite(mu1).all()):
            continue
        tau = mu1 - mu0
        tau_bar = float(np.mean(tau))
        pehe_zero.append(float(np.sqrt(np.mean(tau**2))))
        pehe_mean.append(float(np.std(tau, ddof=0)))
        ate_zero.append(abs(tau_bar))
        treat_all.append(float(np.mean(mu1)))
        no_treat.append(float(np.mean(mu0)))
        mean_tau.append(tau_bar)
        oracle_policy.append(float(np.mean(mu1)) if tau_bar > 0 else float(np.mean(mu0)))
    return {
        "dataset": dataset,
        "n_replications": len(pehe_zero),
        "mean_tau": _mean(mean_tau),
        "no_effect": {"pehe": _mean(pehe_zero), "pehe_sd": _sd(pehe_zero), "ate_error": _mean(ate_zero), "ate_error_sd": _sd(ate_zero)},
        "oracle_mean": {"pehe": _mean(pehe_mean), "pehe_sd": _sd(pehe_mean), "ate_error": 0.0, "policy_level": _mean(oracle_policy), "policy_level_sd": _sd(oracle_policy)},
        "treat_all": {"policy_level": _mean(treat_all), "policy_level_sd": _sd(treat_all)},
        "no_treatment": {"policy_level": _mean(no_treat), "policy_level_sd": _sd(no_treat)},
    }


def _real_reference(dataset: str, data_dir: Path) -> dict[str, Any]:
    # The loader sets runner._REFERENCE_ATE for real cohorts.
    runner._REFERENCE_ATE.pop(dataset, None)
    try:
        runner._load_replication(dataset, 0, data_dir)
    except Exception as exc:  # noqa: BLE001
        return {"dataset": dataset, "error": str(exc)}
    ref = runner._REFERENCE_ATE.get(dataset)
    if ref is None:
        return {"dataset": dataset, "error": "no reference ATE"}
    return {
        "dataset": dataset,
        "reference_ate": float(ref),
        "no_effect": {"ate_error": abs(float(ref))},
        "constant_ate": {"ate_error": 0.0},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    static = {}
    for dataset, (directory, n) in STATIC.items():
        print(f"static {dataset} ({n})", flush=True)
        static[dataset] = _static_reference(dataset, Path(directory), n)

    real = {}
    for dataset, (directory, _) in REAL.items():
        print(f"real {dataset}", flush=True)
        real[dataset] = _real_reference(dataset, Path(directory))

    (out / "static_reference_baselines.json").write_text(json.dumps(static, indent=2))
    (out / "real_reference_baselines.json").write_text(json.dumps(real, indent=2))

    with (out / "static_reference_baselines.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "reference", "pehe", "pehe_sd", "ate_error", "ate_error_sd", "policy_level", "policy_level_sd", "n"])
        for dataset, entry in static.items():
            if "error" in entry:
                continue
            for name in ("no_effect", "oracle_mean"):
                row = entry[name]
                writer.writerow([dataset, name, row.get("pehe"), row.get("pehe_sd"), row.get("ate_error"), row.get("ate_error_sd"), "", "", entry["n_replications"]])
            for name in ("treat_all", "no_treatment"):
                row = entry[name]
                writer.writerow([dataset, name, "", "", "", "", row.get("policy_level"), row.get("policy_level_sd"), entry["n_replications"]])

    with (out / "real_reference_baselines.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "reference", "reference_ate", "ate_error"])
        for dataset, entry in real.items():
            if "error" in entry:
                continue
            writer.writerow([dataset, "no_effect", entry["reference_ate"], entry["no_effect"]["ate_error"]])
            writer.writerow([dataset, "constant_ate", entry["reference_ate"], entry["constant_ate"]["ate_error"]])

    print(json.dumps({"static": static, "real": real}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
