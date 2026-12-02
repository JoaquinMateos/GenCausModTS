# Preliminary experiments on `gpu_212` GPU 1 — 2 December 2026

This is a **preliminary diagnostic**, not a result set. It was run before the
final factorial launch to answer two questions: (i) how far are the current
adapters from the published source metrics at a small budget, and (ii) how long
would the full protocol take per cell on GPU 1 with parallel workers.

## 1. Environment and caveat

- Host: `kdislab-g2080-2`, physical **GPU 1** (RTX 2080 Ti, 11 GB), via
  `CUDA_VISIBLE_DEVICES=1`.
- GPU 1 was **not idle**: our own long-running `TDRLOfficial` validation process
  (PID 183177, started 26 Nov, 3.15 GB, ~93% GPU utilisation, 99% of one CPU)
  was still training. The measured times below are therefore **conservative
  upper bounds**, not clean-machine times.
- Four worker processes shared GPU 1; each worker used single-threaded BLAS
  (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). The small models leave the GPU
  underutilised, so workers mainly overlap CPU-bound data generation and metric
  computation.
- Budgets are pilot-scale: timing pass `--epochs-scale 0.02`, fidelity passes
  `0.10` and `0.25`, one seed, `--hpo none`.

## 2. Runs completed

| Run | Tasks | Complete | Failed | Skipped | Wall | Serial | Parallel efficiency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Timing scan, 4 workers, scale 0.02 | 67 | 62 | 0 | 5 (C2 method–suite unavailability) | 520 s (8.7 min) | 1,231 s (20.5 min) | 0.59 |
| Fidelity pass, 4 workers, scale 0.10 | 23 | 23 | 0 | 0 | 902 s (15.0 min) | 1,382 s (23.0 min) | 0.38 |
| Fidelity pass, 4 workers, scale 0.25 | 13 | 13 | 0 | 0 | 2,019 s (33.6 min) | 2,944 s (49.1 min) | 0.36 |

The timing manifest covers every cell and the main method families; the five
skips are protocol-legal C2 method–suite absences (DCL/SNICA/CaRiNG are not
available on every C2 suite). All executables, including the graph-conditioned
and diffusion methods, ran without failure after the light-batch adjacency fix.

Artifacts:

- `timing_rows.jsonl`, `timing_parallel_summary.json` — timing scan.
- `fidelity_rows.jsonl` — 10% fidelity pass.
- `fidelity_medium_rows.jsonl` — 25% fidelity pass.
- `timing_estimate.md` / `.json` — full-run estimate with HPO.
- `no_hpo/timing_estimate.md` / `.json` — training-only estimate.
- `source_fidelity.md` — 10% source comparison.
- `medium/source_fidelity.md` — 25% source comparison (preferred for C1/C5/C7).

## 3. Source-metric comparison

The 25% pass is the relevant one for C1, C5 and C7. It is still far from a full
run, and several source benchmarks are not the same generator, so the gap is a
G2 fidelity diagnostic, not a replication verdict.

| Method | Cell | Source metric | Published | Ours (25%) | Gap | G2 band |
|---|---|---|---:|---:|---:|---|
| LEAP | C1-obs | MCC | 0.983 | 0.508 | −0.475 | outside |
| TDRL | C1-obs | MCC | 0.840 | 0.712 | −0.128 | outside |
| NCTRL | C1-hid | MCC | 0.989 | 0.693 | −0.296 | outside |
| iVAE | C1-obs | MCC | 0.897 | 0.401 | −0.497 | outside |
| CITRIS | C5 | R²_diag | 0.90 | 0.074 | −0.826 | outside |
| iCITRIS | C5 | R²_diag | 0.96 | 0.071 | −0.889 | outside |
| CRN | C7-obs | normalised RMSE, τ=1 | 0.30 | 0.965 | +0.665 | outside (rough) |
| Causal Transformer | C7-obs | normalised RMSE, τ=1 | 0.20 | 1.755 | +1.555 | outside (rough) |
| EDTS | C7-obs | normalised RMSE, τ=1 | 0.48 | 0.963 | +0.483 | outside (rough) |

Interpretation:

- **C1 is budget-limited.** Moving from 2% to 25% improved LEAP 0.409→0.508,
  TDRL 0.631→0.712, NCTRL 0.619→0.693 and iVAE 0.332→0.401. The source numbers
  are on easier source benchmarks (n=8, L=2) and after longer training; the
  trend is in the right direction but the release does not yet reproduce them.
- **C5 is not directly comparable in this environment.** The official CITRIS
  `.npz` releases are absent, so the loader falls back to the synthetic visual
  release. The published R²_diag of 0.90/0.96 is on Instantaneous Temporal
  Causal3DIdent; the fallback is a different renderer. The visual comparison
  should be repeated after downloading the official release.
- **C7 normalisation differs.** Our `nrmse` divides by the counterfactual SD;
  the source papers normalise by standardised outcomes (Causal Transformer) or
  maximum tumour volume (EDTS). The values are therefore direction/scale
  diagnostics, not equal-unit comparisons. CRN/EDTS are close to each other in
  our tumour run (0.965 vs 0.963), while the source ranks CT above CRN/EDTS.
- **No scalar published:** MOSAIC support@k, CaTSG KL/MMD, APPEX drift/diffusion
  MAE and Hasan SDE are recorded in `source_fidelity.yaml` as qualitative or
  not-comparable; no equality claim is made.

## 4. Full-run time estimate

The estimate uses the measured per-update cost, the frozen full updates per
cell (4,000 for standard CRL, 2,000 for C7, 10,000 for C4/C8), the full seed
schedule, and the full HPO design (20 trials × 3 tuning seeds × 500 updates per
method–suite pair). Build and evaluation time are charged separately. Wall time
uses the measured 4-worker efficiency (0.59).

### 4.1 With the pre-registered HPO design

| Cell | Full tasks | Serial GPU-min | Wall, 4 workers | Wall, 4 workers (days) |
|---|---:|---:|---:|---:|
| C1-obs | 720 | 61,951 | 26,185 min | **18.2** |
| C1-hid | 1,440 | 56,868 | 24,036 min | **16.7** |
| C2 | 40 | 120 | 51 min | 0.04 |
| C3 | 720 | 4,209 | 1,779 min | **1.24** |
| C4 | 120 | 901 | 381 min | **0.26** |
| C5 | 320 | 2,089 | 883 min | **0.61** |
| C6 | 400 | 15,136 | 6,398 min | **4.44** |
| C7-obs | 770 | 1,864 | 788 min | **0.55** |
| C7-graph | 160 | 178 | 75 min | 0.05 |
| C8 | 40 | 138 | 58 min | 0.04 |
| **Total** | **4,730** | **143,453** | **60,633 min** | **42.2** |

Scenarios for the same serial work:

| Workers | Assumed efficiency | Wall with HPO | Wall training-only |
|---:|---:|---:|---:|
| 4 | 0.59 (measured) | 42.2 days | 24.9 days |
| 8 | 0.45 (assumed) | 27.7 days | 16.4 days |
| 16 | 0.30 (assumed) | 20.8 days | 12.3 days |

### 4.2 Training only (no HPO)

| Cell | Serial GPU-min | Wall, 4 workers | Days |
|---|---:|---:|---:|
| C1-obs | 35,432 | 14,976 min | 10.4 |
| C1-hid | 32,564 | 13,764 min | 9.6 |
| C2 | 71 | 30 min | 0.02 |
| C3 | 2,405 | 1,017 min | 0.71 |
| C4 | 784 | 331 min | 0.23 |
| C5 | 1,532 | 647 min | 0.45 |
| C6 | 11,032 | 4,663 min | 3.2 |
| C7-obs | 747 | 316 min | 0.22 |
| C7-graph | 102 | 43 min | 0.03 |
| C8 | 120 | 51 min | 0.04 |
| **Total** | **84,788** | **35,927 min** | **24.9** |

## 5. Bottlenecks

- **TDRL dominates C1.** Measured cost is ~2.0 s/update; the shared-protocol
  budget is 4,000 updates × 10 seeds × 18 suites. TDRL alone is roughly 20 days
  of serial training per C1 cell, before HPO.
- **HPO is ~41% of the total.** TDRL HPO alone is 30,000 updates per
  method–suite pair; at ~2 s/update this is ~16.7 h per pair and ~12.5 days over
  18 suites. LEAP is much cheaper per update (~0.3 s) but its build is ~2 s,
  and CITRIS/iCITRIS evaluation costs ~7–10 s per task.
- **Cheap cells** are C2, C4, C7-graph, C8 and C7-obs; together they are a few
  days at 4 workers and can be launched first.
- **C3 and C5** are about one day each; **C6** is ~4.4 days; **C1-obs/C1-hid**
  are each ~2 weeks with HPO at 4 workers.

## 6. Decision input for the final run

The full protocol is not practical as-is on one GPU 1 with the measured
parallel efficiency. Before launching the factorial run, one of the following
is needed:

1. **Optimise TDRL** (the dominant cost): chunk the nonparametric prior and
   Jacobian, reduce redundant validation, or compile the hot path. This is the
   highest-leverage change.
2. **Reduce the HPO cost** within a protocol revision: e.g. fewer trials or
   fewer validation updates for the expensive CRL family. The current
   pre-registered 20×3×500 design costs as much as a large fraction of final
   training.
3. **Add workers/GPUs.** Even 16 workers at 0.30 efficiency leaves ~21 days with
   HPO; the ceiling is CPU/data-generation and TDRL, not GPU memory.
4. **Stage the run.** Launch C2/C4/C5/C7/C8/C3 first (about 3 days at 4
   workers), then C6, then C1 only after TDRL is optimised.

The final factorial run remains unlaunched; no manuscript metric cell was
changed.
