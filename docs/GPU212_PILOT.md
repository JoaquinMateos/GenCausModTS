# `gpu_212` pilot runbook

Host: `kdislab-g2080-2`, two NVIDIA RTX 2080 Ti (11 GB each), Python 3.14.8 in
`~/gcmts/.venv`. The protocol register lives one level above the `gcmts` repo;
copy it to the remote home before running.

## Setup (preserves the existing `~/gcmts` work)

```bash
# local
cd gcmts
git push origin main
scp ../BENCHMARK_PROTOCOL.yaml gpu_212:~/BENCHMARK_PROTOCOL.yaml

# remote: separate worktree, no reset of the existing ~/gcmts tree
cd ~/gcmts
git fetch origin main
git worktree add -f ~/gcmts_protocol origin/main
cd ~/gcmts_protocol
PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/validate_protocol.py
```

## Bounded pilots (already executed 2 Dec 2026)

```bash
cd ~/gcmts_protocol
PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_validation_gate.py \
  --out /tmp/gcmts_stage1_remote.json

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C1-obs C1-hid C2 C3 C4 C5 C6 C7-obs C7-graph C8 \
  --device cuda --smoke --seeds 1 --hpo none --max-tasks 1 \
  --out-dir /tmp/gcmts_pilot_smoke

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C2 --methods DCL SNICA CaRiNG \
  --device cuda --smoke --seeds 2 --hpo none \
  --out-dir /tmp/gcmts_pilot_multi

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C4 --methods APPEX "Gradient-flow SDE" "Hasan SDE" "Latent SDE (Wang)" CEGEN \
  --device cuda --smoke --seeds 2 --hpo none \
  --out-dir /tmp/gcmts_pilot_multi

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C8 --methods TNCM-VAE LCD \
  --device cuda --smoke --seeds 2 --hpo none \
  --out-dir /tmp/gcmts_pilot_multi

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C7-obs --methods GANITE CEPAE CRN CaTSG \
  --suites harmonic linear_SEM tumour_growth MIMIC_III_IV_semi_synthetic \
  --device cuda --smoke --seeds 2 --hpo none \
  --out-dir /tmp/gcmts_pilot_multi

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C7-graph --methods PFD-BDCM "CaTSG (graph-conditioned)" \
  "CTVN (graph-conditioned)" VGAN-CHG \
  --device cuda --smoke --seeds 1 --hpo none \
  --out-dir /tmp/gcmts_pilot_multi
```

The pilot log is archived under `analysis/remote_pilot_2026-12/`. It is a
smoke/pilot record: 74 tasks, 0 failures, 1.10 device-minutes, 1,184 updates,
69/74 convergence certificates (the five failures are 16-update CRN/CEPAE
smoke rows).

## Preliminary timing and source-fidelity pass (2 Dec 2026)

The pre-final diagnostic is archived in `analysis/preliminary_2026-12/`:

- Initial 67-task timing scan at 2% budget: 8.7 min wall, 20.5 min serial,
  0.59 parallel efficiency.
- Post-optimisation scan split into 58 core tasks (4 workers: 2.1 min wall) and
  9 visual tasks (1 worker: 2.4 min wall) to avoid image-adapter OOM; 0 failures,
  5 legal C2 skips.
- 23-task fidelity pass at 10% budget: 23/23 complete.
- 13-task medium fidelity pass at 25% budget: 13/13 complete.
- TDRL optimisation: 1.88 s → 0.064 s per step, numerically exact.

The resulting per-cell full-run estimates, source-metric comparison and the
TDRL/HPO bottleneck analysis are in
`analysis/preliminary_2026-12/README.md`. After the TDRL optimisation the full
protocol is estimated at ~12.7 days with HPO on four GPU-1 workers (~7.9 days
training-only), with C5/C6 using one worker each. The final factorial run
remains unlaunched; see `docs/FINAL_EXECUTION_PLAN.md` for the allocation.

## Pre-final run (not launched)

```bash
# freeze the task manifest and HPO choices first; use a tagged commit
PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_protocol_cells.py \
  --cells C1-obs C1-hid C2 C3 C4 C5 C6 C7-obs C7-graph C8 \
  --device cuda --hpo full --out-dir outputs/protocol

PYTHONPATH=src ~/gcmts/.venv/bin/python scripts/run_ablations.py \
  --ablations AB1 AB2 AB3 AB4 AB5 AB6 --device cuda --out outputs/ablations
```

Do not launch the final factorial runs until the HPO choices, the task-manifest
hash, the seed schedule and the data tree are frozen.
