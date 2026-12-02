#!/usr/bin/env python
"""Run one or more frozen protocol cells.

Examples
--------
Local smoke (one seed, tiny budgets, no HPO)::

    ./.venv/bin/python scripts/run_protocol_cells.py --cells C2 --smoke \
        --seeds 1 --hpo none --out-dir outputs/protocol_smoke

Full pilot on a GPU host::

    ./.venv/bin/python scripts/run_protocol_cells.py --cells C1-obs C3 \
        --device cuda --hpo full --out-dir outputs/protocol
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from gcmts.benchmark.cells import load_cell_plans
from gcmts.benchmark.runner import plan_tasks, run_cell, write_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=None, help="protocol cell ids")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--suites", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=None, help="override the seed count")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/protocol"))
    parser.add_argument("--epochs-scale", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hpo", choices=("none", "small", "full"), default="small")
    parser.add_argument("--hpo-trials", type=int, default=20)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-cells", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    plans = load_cell_plans()
    if args.list_cells:
        for cell_id, plan in plans.items():
            print(
                f"{cell_id:10s} status={plan.status:10s} seeds={plan.seeds:2d} "
                f"methods={len(plan.methods):2d} suites={len(plan.suites):2d} "
                f"tier={plan.tier}"
            )
        return 0
    cells = args.cells or list(plans)
    if args.dry_run:
        tasks = plan_tasks(cells, args.methods, args.suites, seed_limit=args.seeds)
        for plan, subblock, record, spec, seed in tasks:
            print(
                f"{plan.cell_id:10s} {subblock:10s} {record.name:28s} "
                f"{spec.name:32s} seed={seed}"
            )
        print(f"tasks={len(tasks)}")
        return 0
    all_rows = []
    for cell_id in cells:
        rows = run_cell(
            cell_id,
            methods=args.methods,
            suites=args.suites,
            seeds=args.seeds,
            device=args.device,
            out_dir=args.out_dir,
            epochs_scale=args.epochs_scale,
            smoke=args.smoke,
            hpo_mode=args.hpo,
            hpo_trials=args.hpo_trials,
            max_tasks=args.max_tasks,
        )
        all_rows.extend(rows)
    summary = {
        "cells": cells,
        "tasks": len(all_rows),
        "completed": sum(row.status == "complete" for row in all_rows),
        "failed": sum(row.status == "failed" for row in all_rows),
        "output": str(args.out_dir),
    }
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
