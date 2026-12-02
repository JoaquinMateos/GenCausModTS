#!/usr/bin/env python
"""Compare source-fidelity pilot metrics with published source values.

Only entries with a published scalar are scored.  Entries marked
``not_comparable`` or ``qualitative`` are printed for transparency and are never
used to accept or reject a method.  This is a G2 diagnostic, not a gate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

__all__ = ["main"]


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row.get("metrics"), str):
            row["metrics"] = json.loads(row["metrics"])
        rows.append(row)
    return rows


def _mean(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [row["metrics"].get(metric) for row in rows if metric in row.get("metrics", {})]
    values = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot/source_fidelity.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/pilot_2026-12"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    entries = config.get("entries", [])
    rows = _rows(args.rows)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("method")), str(row.get("suite")), str(row.get("cell_id")))].append(row)

    report: list[dict[str, Any]] = []
    for entry in entries:
        method = entry["method"]
        cell = entry["cell"]
        suite = entry.get("our_suite", "")
        selected = grouped.get((method, suite, cell), [])
        our = _mean(selected, entry["our_metric"])
        our_alt = _mean(selected, entry["our_metric_alt"]) if entry.get("our_metric_alt") else None
        source = entry.get("source_value")
        source_alt = entry.get("source_alt")
        comparable = entry.get("comparable", "qualitative")
        tolerance = entry.get("tolerance")
        gap = float(our) - float(source) if our is not None and source is not None else None
        alt_gap = (
            float(our_alt) - float(source_alt)
            if our_alt is not None and source_alt is not None
            else None
        )
        within = None
        if gap is not None and tolerance is not None:
            within = abs(gap) <= float(tolerance)
        alt_within = None
        if alt_gap is not None and tolerance is not None:
            alt_within = abs(alt_gap) <= float(tolerance)
        report.append(
            {
                "method": method,
                "cell": cell,
                "suite": suite,
                "source_benchmark": entry.get("source_benchmark"),
                "source_metric": entry.get("source_metric"),
                "source_value": source,
                "source_alt": source_alt,
                "our_metric": entry.get("our_metric"),
                "our_value": our,
                "our_metric_alt": entry.get("our_metric_alt"),
                "our_value_alt": our_alt,
                "gap": gap,
                "gap_alt": alt_gap,
                "tolerance": tolerance,
                "within_tolerance": within,
                "within_tolerance_alt": alt_within,
                "comparable": comparable,
                "rows": len(selected),
                "reference": entry.get("reference"),
                "source_note": entry.get("source_note"),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "source_fidelity.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Source-fidelity preliminary check (G2 diagnostic)",
        "",
        "This is a pilot-scale comparison, not a replication and not a gate. "
        "Only entries with a published scalar are compared numerically; "
        "`not_comparable` and `qualitative` entries are shown for transparency.",
        "",
        "| Method | Cell | Source benchmark | Source metric | Source | Our metric | Ours | Gap | Tolerance | Verdict |",
        "|---|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for item in report:
        if item["source_value"] is None or item["our_value"] is None:
            verdict = "no scalar / qualitative"
        elif item["comparable"] in {"not_comparable"}:
            verdict = "not directly comparable"
        elif item["comparable"] == "qualitative":
            verdict = "qualitative only"
        elif item["within_tolerance"]:
            verdict = "within G2 band"
        else:
            verdict = "outside G2 band (diagnostic)"
        source = "--" if item["source_value"] is None else f"{float(item['source_value']):.3f}"
        ours = "--" if item["our_value"] is None else f"{float(item['our_value']):.3f}"
        gap = "--" if item["gap"] is None else f"{float(item['gap']):+.3f}"
        tol = "--" if item["tolerance"] is None else f"{float(item['tolerance']):.3f}"
        lines.append(
            f"| {item['method']} | {item['cell']} | {item['source_benchmark']} | "
            f"{item['source_metric']} | {source} | {item['our_metric']} | {ours} | "
            f"{gap} | {tol} | {verdict} |"
        )
        if item.get("our_metric_alt") and item.get("our_value_alt") is not None:
            lines.append(
                f"| {item['method']} (alt) | {item['cell']} | {item['source_benchmark']} | "
                f"{item['source_metric']} alt | {item['source_alt']} | {item['our_metric_alt']} | "
                f"{float(item['our_value_alt']):.3f} | {float(item['gap_alt']):+.3f} | {tol} | "
                f"{'within' if item['within_tolerance_alt'] else 'diagnostic'} |"
            )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "The official source benchmarks are not the same as the protocol suites "
            "for most rows (different latent size, mixing, horizon and generator). "
            "The numerical gap is therefore a fidelity diagnostic, not a performance "
            "claim. The final factorial run still uses the frozen shared protocol.",
        ]
    )
    (args.out_dir / "source_fidelity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
