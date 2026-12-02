#!/usr/bin/env python
"""Run one shard of a protocol pilot manifest.

This is the worker entry point launched by ``run_protocol_parallel.py``.  It
receives a JSON list of ``{cell, subblock, method, suite, seed}`` tasks and
writes one JSONL row per task, including build/train/eval seconds.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from gcmts.benchmark.cells import load_cell_plans
from gcmts.benchmark.registry import METHODS
from gcmts.benchmark.runner import TaskResult, run_task
from gcmts.benchmark.suites import SUITES


def _failed_row(task: dict, error: Exception, status: str = "failed") -> dict:
    return {
        "cell_id": task.get("cell", ""),
        "subblock": task.get("subblock", task.get("cell", "")),
        "task_id": f"{task.get('suite', '')}:{task.get('seed', -1)}",
        "suite": task.get("suite", ""),
        "method": task.get("method", ""),
        "family": "",
        "seed": int(task.get("seed", -1)),
        "status": status,
        "notes": str(error),
        "metrics": "{}",
        "budget": "{}",
        "convergence": json.dumps({"certified": False, "reasons": [str(error)]}),
        "hpo": "{}",
        "seconds": 0.0,
        "device_minutes": 0.0,
        "build_seconds": 0.0,
        "train_seconds": 0.0,
        "eval_seconds": 0.0,
        "updates": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs-scale", type=float, default=0.02)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hpo", choices=("none", "small", "full"), default="none")
    parser.add_argument("--hpo-trials", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tasks = json.loads(args.manifest.read_text())
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks", [])
    plans = load_cell_plans()
    out_dir = args.out.parent
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for index, task in enumerate(tasks, start=1):
            started = time.perf_counter()
            cell_id = task["cell"]
            plan = plans[cell_id]
            record = METHODS[task["method"]]
            spec = SUITES[task["suite"]]
            subblock = task.get("subblock", cell_id)
            logging.info(
                "[%d/%d] %s/%s %s %s seed=%s",
                index,
                len(tasks),
                cell_id,
                subblock,
                record.name,
                spec.name,
                task["seed"],
            )
            try:
                result: TaskResult | None = run_task(
                    plan,
                    subblock,
                    record,
                    spec,
                    int(task["seed"]),
                    device=args.device,
                    out_dir=out_dir,
                    epochs_scale=args.epochs_scale,
                    smoke=args.smoke,
                    hpo_mode=args.hpo,
                    hpo_trials=args.hpo_trials,
                )
                if result is None:
                    row = _failed_row(
                        task,
                        RuntimeError("method is not declared for this suite"),
                        status="skipped",
                    )
                else:
                    row = result.to_row()
            except Exception as error:  # keep the shard alive; parent reports it
                logging.exception("task failed: %s", task)
                row = _failed_row(task, error)
            row["shard_seconds"] = time.perf_counter() - started
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
