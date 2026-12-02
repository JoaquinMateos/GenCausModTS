#!/usr/bin/env python
"""Estimate full protocol-cell cost from a sharded timing pilot.

The estimate separates training, HPO, model-build and evaluation time.  It uses
the per-update cost measured in the pilot and the frozen full budget from
``BENCHMARK_PROTOCOL.yaml``.  HPO is charged once per method--suite pair
(20 trials x 3 tuning seeds x 500 updates) because the final runner caches the
selected configuration.  The wall-clock columns divide by the measured parallel
efficiency from the pilot; they are estimates, not guarantees.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from gcmts.benchmark.cells import load_cell_plans
from gcmts.benchmark.runner import _budget, plan_tasks

__all__ = ["main"]


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            for key in ("metrics", "budget", "convergence", "hpo"):
                if isinstance(row.get(key), str):
                    try:
                        row[key] = json.loads(row[key])
                    except json.JSONDecodeError:
                        pass
            rows.append(row)
    return rows


def _full_tasks() -> dict[str, list[tuple[str, str, int, str]]]:
    tasks = plan_tasks(None, seed_limit=None, include_controls=True)
    grouped: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)
    for plan, subblock, record, spec, seed in tasks:
        if not record.available_now:
            continue
        grouped[plan.cell_id].append((record.name, spec.name, seed, record.family))
    return grouped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/pilot_2026-12"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--efficiency", type=float, default=None)
    parser.add_argument("--visual-jobs", type=int, default=1)
    parser.add_argument("--visual-efficiency", type=float, default=1.0)
    parser.add_argument("--include-hpo", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hpo-trials", type=int, default=20)
    parser.add_argument("--hpo-seeds", type=int, default=3)
    parser.add_argument("--hpo-updates", type=int, default=500)
    args = parser.parse_args()

    rows = _load_rows(args.rows)
    plans = load_cell_plans()
    full = _full_tasks()
    efficiency = args.efficiency
    if efficiency is None and args.summary and args.summary.is_file():
        summary = json.loads(args.summary.read_text())
        efficiency = summary.get("parallel_efficiency")
    efficiency = float(efficiency or 0.5)

    # Pilot per-(method, suite) timing.  Training time per update excludes the
    # build and evaluation overhead.
    pilot: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        updates = max(int(row.get("updates", 0)), 1)
        train_seconds = float(row.get("train_seconds", row.get("seconds", 0.0)))
        build_seconds = float(row.get("build_seconds", 0.0))
        eval_seconds = float(row.get("eval_seconds", 0.0))
        pilot[str(row["cell_id"])][(str(row["method"]), str(row["suite"]))].append(
            {
                "per_update": train_seconds / updates,
                "build": build_seconds,
                "eval": eval_seconds,
            }
        )

    report: dict[str, Any] = {
        "jobs": args.jobs,
        "parallel_efficiency": efficiency,
        "include_hpo": args.include_hpo,
        "cells": {},
        "total": {},
    }
    totals = defaultdict(float)
    for cell_id, plan in plans.items():
        cell_pilot = pilot.get(cell_id, {})
        if not cell_pilot:
            continue
        all_pairs = [
            (method, suite, seed, family) for method, suite, seed, family in full.get(cell_id, [])
        ]
        pair_seeds: dict[tuple[str, str], list[int]] = defaultdict(list)
        families: dict[str, str] = {}
        for method, suite, seed, family in all_pairs:
            pair_seeds[(method, suite)].append(seed)
            families[method] = family
        # Cell-level fallbacks for pairs not measured in the timing scan.
        measured = [value for values in cell_pilot.values() for value in values]
        fallback = {
            "per_update": sum(item["per_update"] for item in measured) / len(measured),
            "build": sum(item["build"] for item in measured) / len(measured),
            "eval": sum(item["eval"] for item in measured) / len(measured),
        }
        training_seconds = 0.0
        hpo_seconds = 0.0
        build_seconds = 0.0
        eval_seconds = 0.0
        imputed_pairs = 0
        for (method, suite), seeds in sorted(pair_seeds.items()):
            values = cell_pilot.get((method, suite))
            if values:
                per_update = sum(item["per_update"] for item in values) / len(values)
                build = sum(item["build"] for item in values) / len(values)
                evaluation = sum(item["eval"] for item in values) / len(values)
            else:
                per_update = fallback["per_update"]
                build = fallback["build"]
                evaluation = fallback["eval"]
                imputed_pairs += 1
            family = families.get(method, "crl")
            budget = _budget(plan, family, 1.0, False)
            n_seeds = len(seeds)
            training_seconds += per_update * budget.updates * n_seeds
            build_seconds += build * n_seeds
            eval_seconds += evaluation * n_seeds
            if args.include_hpo:
                hpo_seconds += per_update * args.hpo_updates * args.hpo_trials * args.hpo_seeds
                build_seconds += build * args.hpo_trials * args.hpo_seeds
        serial_seconds = training_seconds + hpo_seconds + build_seconds + eval_seconds
        # Image cells are memory-heavy on the 11 GB GPU: run them with one
        # worker unless the host has enough headroom.
        cell_jobs = args.visual_jobs if cell_id in {"C5", "C6"} else args.jobs
        cell_efficiency = (
            args.visual_efficiency if cell_id in {"C5", "C6"} else efficiency
        )
        cell_summary = {
            "full_tasks": len(all_pairs),
            "full_method_suite_pairs": len(pair_seeds),
            "pilot_tasks": sum(len(values) for values in cell_pilot.values()),
            "pilot_pairs": len(cell_pilot),
            "imputed_pairs": imputed_pairs,
            "training_gpu_minutes": training_seconds / 60.0,
            "hpo_gpu_minutes": hpo_seconds / 60.0,
            "build_gpu_minutes": build_seconds / 60.0,
            "eval_gpu_minutes": eval_seconds / 60.0,
            "serial_gpu_minutes": serial_seconds / 60.0,
            "wall_minutes_jobs": serial_seconds
            / 60.0
            / max(cell_jobs, 1)
            / max(cell_efficiency, 1e-6),
        }
        report["cells"][cell_id] = cell_summary
        for key, value in cell_summary.items():
            if key not in {"full_tasks", "full_method_suite_pairs", "pilot_tasks", "pilot_pairs", "imputed_pairs"}:
                totals[key] += float(value)
    report["total"] = {
        "full_tasks": sum(int(cell["full_tasks"]) for cell in report["cells"].values()),
        "serial_gpu_minutes": totals["serial_gpu_minutes"],
        "training_gpu_minutes": totals["training_gpu_minutes"],
        "hpo_gpu_minutes": totals["hpo_gpu_minutes"],
        "build_gpu_minutes": totals["build_gpu_minutes"],
        "eval_gpu_minutes": totals["eval_gpu_minutes"],
        "wall_minutes_jobs": totals["wall_minutes_jobs"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "timing_estimate.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Preliminary full-run cost estimate",
        "",
        f"Parallel workers: **{args.jobs}** (visual cells: **{args.visual_jobs}**); "
        f"measured pilot efficiency: **{efficiency:.2f}** "
        f"(visual: **{args.visual_efficiency:.2f}**); "
        f"HPO included: **{args.include_hpo}** (20 trials x 3 seeds x 500 updates per method--suite pair).",
        "",
        "| Cell | Full tasks | Pilot tasks | Training (GPU-min) | HPO (GPU-min) | Build (GPU-min) | Eval (GPU-min) | Serial (GPU-min) | Wall with jobs (min) | Imputed pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell_id, cell in report["cells"].items():
        lines.append(
            f"| {cell_id} | {cell['full_tasks']} | {cell['pilot_tasks']} | "
            f"{cell['training_gpu_minutes']:.1f} | {cell['hpo_gpu_minutes']:.1f} | "
            f"{cell['build_gpu_minutes']:.1f} | {cell['eval_gpu_minutes']:.1f} | "
            f"{cell['serial_gpu_minutes']:.1f} | {cell['wall_minutes_jobs']:.1f} | "
            f"{cell['imputed_pairs']} |"
        )
    total = report["total"]
    lines.extend(
        [
            "",
            f"**Total:** {total['full_tasks']} full tasks, "
            f"{total['serial_gpu_minutes']:.1f} serial GPU-minutes, "
            f"{total['wall_minutes_jobs']:.1f} wall-minutes with {args.jobs} workers at "
            f"the measured efficiency.",
            "",
            "The estimate is a pilot-scale extrapolation. It charges HPO builds and "
            "training separately; official LEAP/CITRIS build overhead is included and "
            "often dominates. Re-measure with a medium-budget run before freezing the "
            "final schedule.",
        ]
    )
    (args.out_dir / "timing_estimate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
