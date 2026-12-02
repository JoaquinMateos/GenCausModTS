#!/usr/bin/env python
"""Run the diagnostic child cells AB1--AB6.

These are diagnostic records and are written to their own tree; they are never
pooled with a parent cell.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

from gcmts.benchmark.ablations import (
    run_ab1,
    run_ab2,
    run_ab3,
    run_ab4,
    run_ab5,
    run_ab6,
)

ABLATIONS = {
    "AB1": run_ab1,
    "AB2": run_ab2,
    "AB3": run_ab3,
    "AB4": run_ab4,
    "AB5": run_ab5,
    "AB6": run_ab6,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablations", nargs="+", default=sorted(ABLATIONS))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("outputs/ablations"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.ablations:
        if name not in ABLATIONS:
            raise SystemExit(f"unknown ablation {name}")
        logging.info("Running %s", name)
        rows.extend(
            ABLATIONS[name](
                device=args.device,
                epochs=args.epochs,
                steps=args.steps,
                seed_limit=args.seeds,
                methods=args.methods,
            )
        )
    jsonl = args.out / "ablations.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_row(), sort_keys=True) + "\n")
    if rows:
        with (args.out / "ablations.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].to_row()))
            writer.writeheader()
            for row in rows:
                writer.writerow(row.to_row())
    print(json.dumps({"rows": len(rows), "out": str(jsonl)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
