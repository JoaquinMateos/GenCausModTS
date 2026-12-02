#!/usr/bin/env python
"""Sharded parallel runner for protocol pilots on one GPU.

The runner splits a task manifest across independent worker processes.  On
``gpu_212`` pin all workers to physical GPU 1 with ``--cuda-device 1``; each
worker sees it as ``cuda:0``.  The small models leave the GPU underutilised, so
several workers share it while the CPU-bound data generators run in parallel.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

__all__ = ["main"]


def _load_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.manifest:
        payload = json.loads(Path(args.manifest).read_text())
        tasks = payload.get("tasks", payload) if isinstance(payload, dict) else payload
        return [dict(task) for task in tasks]
    from gcmts.benchmark.runner import plan_tasks

    tasks = plan_tasks(
        args.cells,
        args.methods,
        args.suites,
        seed_limit=args.seeds,
        include_controls=True,
    )
    return [
        {
            "cell": plan.cell_id,
            "subblock": subblock,
            "method": record.name,
            "suite": spec.name,
            "seed": seed,
        }
        for plan, subblock, record, spec, seed in tasks
    ]


def _row_value(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _summarise(rows: list[dict[str, Any]], wall_seconds: float, jobs: int) -> dict[str, Any]:
    by_cell: dict[str, dict[str, Any]] = {}
    for row in rows:
        cell = str(row.get("cell_id", ""))
        bucket = by_cell.setdefault(
            cell,
            {
                "tasks": 0,
                "complete": 0,
                "failed": 0,
                "skipped": 0,
                "serial_seconds": 0.0,
                "build_seconds": 0.0,
                "train_seconds": 0.0,
                "eval_seconds": 0.0,
                "updates": 0,
                "device_minutes": 0.0,
                "methods": set(),
                "suites": set(),
            },
        )
        bucket["tasks"] += 1
        bucket["complete"] += int(row.get("status") == "complete")
        bucket["failed"] += int(row.get("status") == "failed")
        bucket["skipped"] += int(row.get("status") == "skipped")
        bucket["serial_seconds"] += _row_value(row, "seconds")
        bucket["build_seconds"] += _row_value(row, "build_seconds")
        bucket["train_seconds"] += _row_value(row, "train_seconds")
        bucket["eval_seconds"] += _row_value(row, "eval_seconds")
        bucket["updates"] += int(_row_value(row, "updates"))
        bucket["device_minutes"] += _row_value(row, "device_minutes")
        bucket["methods"].add(str(row.get("method", "")))
        bucket["suites"].add(str(row.get("suite", "")))
    serial = sum(bucket["serial_seconds"] for bucket in by_cell.values())
    for bucket in by_cell.values():
        bucket["methods"] = sorted(bucket["methods"])
        bucket["suites"] = sorted(bucket["suites"])
        bucket["estimated_wall_seconds"] = bucket["serial_seconds"] / max(jobs, 1)
    return {
        "tasks": len(rows),
        "complete": sum(row.get("status") == "complete" for row in rows),
        "failed": sum(row.get("status") == "failed" for row in rows),
        "skipped": sum(row.get("status") == "skipped" for row in rows),
        "jobs": jobs,
        "wall_seconds": wall_seconds,
        "serial_seconds": serial,
        "parallel_efficiency": serial / (wall_seconds * jobs) if wall_seconds and jobs else None,
        "by_cell": dict(sorted(by_cell.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--cells", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--suites", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cuda-device", default="1", help="physical GPU id for CUDA_VISIBLE_DEVICES")
    parser.add_argument("--epochs-scale", type=float, default=0.02)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hpo", choices=("none", "small", "full"), default="none")
    parser.add_argument("--hpo-trials", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/pilot_parallel"))
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = _load_tasks(args)
    if args.max_tasks is not None:
        tasks = tasks[: args.max_tasks]
    if not tasks:
        raise SystemExit("no tasks selected")
    shards: list[list[dict[str, Any]]] = [[] for _ in range(max(1, args.jobs))]
    for index, task in enumerate(tasks):
        shards[index % len(shards)].append(task)
    print(f"tasks={len(tasks)} shards={len(shards)} jobs={args.jobs}")
    if args.dry_run:
        for index, shard in enumerate(shards):
            print(f"  shard {index}: {len(shard)} tasks")
        return 0

    out_dir = args.out_dir
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.cuda_device,
            "PYTHONPATH": "src",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "GCMTS_PREFETCH": "0",
            "GCMTS_LIGHT_BATCH": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    processes: list[tuple[subprocess.Popen, Any, Path, Path]] = []
    started = time.perf_counter()
    for index, shard in enumerate(shards):
        if not shard:
            continue
        manifest = shard_dir / f"shard_{index}.json"
        manifest.write_text(json.dumps(shard, indent=2))
        output = shard_dir / f"shard_{index}.jsonl"
        log_path = shard_dir / f"shard_{index}.log"
        log = log_path.open("w", encoding="utf-8")
        command = [
            sys.executable,
            "scripts/run_protocol_shard.py",
            "--manifest",
            str(manifest),
            "--out",
            str(output),
            "--device",
            args.device,
            "--epochs-scale",
            str(args.epochs_scale),
            "--hpo",
            args.hpo,
            "--hpo-trials",
            str(args.hpo_trials),
        ]
        if args.smoke:
            command.append("--smoke")
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append((process, log, output, log_path))
    rows: list[dict[str, Any]] = []
    for process, log, output, log_path in processes:
        code = process.wait()
        log.close()
        if output.is_file():
            for line in output.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        print(f"shard exit={code} rows={len(rows)} log={log_path}")
    wall_seconds = time.perf_counter() - started
    merged = out_dir / "protocol_rows.jsonl"
    with merged.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = _summarise(rows, wall_seconds, args.jobs)
    (out_dir / "parallel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
