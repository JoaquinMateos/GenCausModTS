#!/usr/bin/env python
"""Appendix C.3 validation gate: Stage 1 structural checks and Stage 2 calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gcmts.benchmark.calibration import run_stage1, run_stage2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--suites", nargs="+", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("outputs/validation_gate.json"))
    parser.add_argument("--stage2", action="store_true")
    args = parser.parse_args()
    stage1 = run_stage1(args.methods, args.suites)
    payload = {
        "stage1": [check.to_dict() for check in stage1],
        "stage1_passed": all(check.passed for check in stage1),
        "stage1_failures": [check.to_dict() for check in stage1 if not check.passed],
    }
    if args.stage2:
        stage2 = run_stage2(
            args.methods, device=args.device, epochs=args.epochs, steps=args.steps
        )
        payload["stage2"] = [record.to_dict() for record in stage2]
        payload["stage2_status"] = "diagnostic_record_no_exclusion"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("stage1_passed", "stage1_failures")}, indent=2))
    return 0 if payload["stage1_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
