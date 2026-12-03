#!/usr/bin/env python
"""Precompute HPO choices for a protocol cell (or a shard of the pairs).

The final training runner loads these JSON files instead of re-running HPO for
every seed.  Shard by method--suite pair, not by seed, so two workers never
search the same pair simultaneously.

Example on GPU 1::

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/precompute_hpo.py \
        --cells C1-obs C1-hid --device cuda --shard-index 0 --shards 4

Example on a CPU-only worker::

    PYTHONPATH=src python scripts/precompute_hpo.py \
        --cells C2 C7-obs --device cpu --shard-index 0 --shards 2
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from gcmts.benchmark.hpo import HPO_TRIALS, hpo_updates_for_cell, run_hpo
from gcmts.benchmark.registry import METHODS
from gcmts.benchmark.runner import _hpo_cache_path, plan_tasks

__all__ = ["main"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--suites", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/protocol"))
    parser.add_argument("--trials", type=int, default=HPO_TRIALS)
    parser.add_argument("--updates", type=int, default=0, help="0 uses the cell-level HPO horizon")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    tasks = plan_tasks(args.cells, args.methods, args.suites, seed_limit=1)
    pairs = []
    seen = set()
    for plan, _subblock, record, spec, _seed in tasks:
        key = (plan.cell_id, record.name, spec.name)
        if key in seen or not record.available_now:
            continue
        seen.add(key)
        pairs.append((plan.cell_id, record.name, spec.name))
    pairs.sort()
    selected = [
        pair for index, pair in enumerate(pairs) if index % max(args.shards, 1) == args.shard_index
    ]
    logging.info(
        "shard %d/%d: %d of %d method--suite pairs",
        args.shard_index,
        args.shards,
        len(selected),
        len(pairs),
    )
    completed = 0
    skipped = 0
    for cell_id, method, suite in selected:
        cache = _hpo_cache_path(args.out_dir, cell_id, method, suite)
        if cache.is_file() and not args.force:
            skipped += 1
            continue
        record = METHODS[method]
        # Find the suite spec from a one-task plan.
        spec = next(
            item[3]
            for item in tasks
            if item[0].cell_id == cell_id and item[2].name == method and item[3].name == suite
        )
        logging.info("HPO %s | %s | %s", cell_id, method, suite)
        choice = run_hpo(
            record,
            spec,
            cell_id,
            device=args.device,
            trials=args.trials,
            updates=args.updates or hpo_updates_for_cell(cell_id),
            one_se=cell_id == "C5",
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(choice.to_dict(), indent=2))
        completed += 1
        logging.info(
            "HPO %s | %s | %s -> %s (score %.4g)",
            cell_id,
            method,
            suite,
            choice.params,
            choice.mean_score,
        )
    print(json.dumps({"shard": args.shard_index, "shards": args.shards, "completed": completed, "skipped": skipped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
