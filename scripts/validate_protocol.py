"""Validate the canonical protocol-cell register.

Usage:
    ./.venv/bin/python scripts/validate_protocol.py
"""

from __future__ import annotations

from pathlib import Path

from gcmts.protocol import load_protocol


def main() -> None:
    path = Path(__file__).resolve().parents[2] / "BENCHMARK_PROTOCOL.yaml"
    register = load_protocol(path)
    print(
        f"protocol v{register.version}: "
        f"{len(register.protocol_cells)} primary cells, "
        f"{len(register.child_cells)} child cells, "
        f"{len(register.themes)} themes"
    )


if __name__ == "__main__":
    main()
