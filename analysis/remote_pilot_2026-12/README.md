# Bounded `gpu_212` pilot (2 December 2026)

This directory stores the log of a **bounded pilot**, not a result set. The
runs used smoke-scale budgets (2 epochs, 8 steps/epoch, `--hpo none`) and are
excluded from every manuscript table. They exist to verify that the
protocol-native runner, the new method adapters and the new DGP suites execute
on the remote RTX 2080 Ti host without divergence.

## Runs

| Run | Cells | Methods | Seeds | Tasks |
|---|---|---|---:|---:|
| One-task smoke | all ten cells | first declared method per cell | 1 | 10 |
| C2 multi-seed | C2 | DCL, SNICA, CaRiNG | 2 | 8 |
| C4 multi-seed | C4a/C4b | APPEX, Gradient-flow SDE, Hasan SDE, Latent SDE (Wang), CEGEN | 2 | 12 |
| C8 multi-seed | C8 | TNCM-VAE, LCD | 2 | 4 |
| C7-obs multi-seed | C7-obs (4 suites) | GANITE, CEPAE, CRN, CaTSG | 2 | 32 |
| C7-graph | C7-graph (2 suites) | PFD-BDCM, CaTSG (graph), CTVN (graph), VGAN-CHG | 1 | 8 |

Total: **74 tasks, 74 complete, 0 failed**. Device time: **1.10 GPU-minutes**
for the pilot; total logged updates: **1,184**. The largest per-step FLOP count
is the official CITRIS image adapter (about `1.58e11` FLOPs/step).

## Convergence certificates

69 of 74 rows pass the structural convergence certificate. The five failures
are CRN and CEPAE rows whose training loss did not decrease over the first 10%
window in a 16-update smoke run; all five are finite and their validation losses
are finite. They are expected smoke artefacts, not evidence against the
methods. The final run uses the pre-registered budgets (100 epochs for C7,
10,000 steps for C4/C8) and must re-certify every row.

A post-change C4 re-run (after the SDE Jacobian diagnostic was made
evaluation-only) also completed 6/6 tasks with 0 failures, 0.04 device-minutes
and 6/6 convergence certificates; those rows are in `c4_latest_rows.jsonl` and
are not double-counted in the 74-task total.

## Files

- `smoke_rows.jsonl` — one-task-per-cell smoke rows.
- `multi_seed_rows.jsonl` — C2/C4/C7/C8 pilot rows.
- `c4_latest_rows.jsonl` — post-change C4 re-run (6 tasks).
- `stage1.json` — Stage 1 structural gate on the remote host (passed, 0 failures).
- `summary.json` — machine-readable counts, device-minutes, updates, FLOPs and
  per-cell metric coverage.

No metric in this directory is copied into `latex/` and no cell is promoted from
`target` to `rankable`.
