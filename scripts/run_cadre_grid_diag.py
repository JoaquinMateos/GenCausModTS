#!/usr/bin/env python3
"""Run the shared/grid CLI with an explicit HPO file applied in grid mode.

``run_crl_shared.run_grid`` does not call ``configure_hpo`` itself; this wrapper
loads the supplied HPO file before delegating to the normal CLI.  It is used
only for the isolated CaDRe diagnostic runs, so the completed grid and shared
results are untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_crl_shared as shared  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    hpo = None
    for index, value in enumerate(argv):
        if value == "--hpo-config" and index + 1 < len(argv):
            hpo = argv[index + 1]
            break
    if not hpo:
        raise SystemExit("--hpo-config is required for the isolated diagnostic wrapper")
    shared.configure_hpo(hpo)
    sys.argv = [sys.argv[0], *argv]
    return shared.main()


if __name__ == "__main__":
    raise SystemExit(main())
