# Preliminary experiments on `gpu_212` GPU 1 — 2 December 2026

This is a **preliminary diagnostic**, not a result set. It was run before the
final factorial launch to answer two questions: (i) how far are the current
adapters from the published source metrics at a small budget, and (ii) how long
would the full protocol take per cell on GPU 1 with parallel workers.

> **Update after the TDRL optimisation.** The first timing estimate (42.2 days
> with HPO) exposed TDRL as the bottleneck. The adapter now removes a duplicate
> encoder/decoder pass and replaces the full Jacobian with an exact
> vector–Jacobian product; the TDRL step went from 1.88 s to 0.064 s on GPU 1
> (~29×). The superseding estimate is **12.7 days with HPO** and **7.9 days
> training-only** on four GPU-1 workers. The tables in §4 are the optimised
> estimates; the earlier numbers are retained only in the discussion of the
> bottleneck and are explicitly marked as superseded in §5.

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
| Timing scan, pre-optimisation, 4 workers, scale 0.02 | 67 | 62 | 0 | 5 (C2 method–suite unavailability) | 520 s (8.7 min) | 1,231 s (20.5 min) | 0.59 |
| Timing scan, post-optimisation, core 4 workers + visual 1 worker, scale 0.02 | 58 + 9 | 53 + 9 | 0 | 5 | 128 s + 142 s | 340 s + 138 s | 0.66 / 0.97 |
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

## 4. Full-run time estimate (post-optimisation)

The estimate uses the measured per-update cost from the **v2 timing scan**
(after the TDRL optimisation), the frozen full updates per cell (4,000 for
standard CRL, 2,000 for C7, 10,000 for C4/C8), the full seed schedule, and the
full HPO design (20 trials × 3 tuning seeds × 500 updates per method–suite
pair). Build and evaluation time are charged separately. Wall time uses the
measured 4-worker efficiency (0.66) for ordinary cells and one worker (0.97) for
the memory-heavy visual cells C5/C6.

### 4.1 With the pre-registered HPO design

| Cell | Full tasks | Serial GPU-min | Wall | Days |
|---|---:|---:|---:|---:|
| C1-obs | 720 | 12,521 | 4,725 min | **3.28** |
| C1-hid | 1,440 | 13,925 | 5,255 min | **3.65** |
| C2 | 40 | 104 | 39 min | 0.03 |
| C3 | 720 | 3,570 | 1,347 min | **0.94** |
| C4 | 120 | 785 | 296 min | **0.21** |
| C5 | 320 | 1,820 | 1,884 min | **1.31** |
| C6 | 400 | 3,789 | 3,922 min | **2.72** |
| C7-obs | 770 | 1,788 | 675 min | **0.47** |
| C7-graph | 160 | 221 | 83 min | 0.06 |
| C8 | 40 | 118 | 44 min | 0.03 |
| **Total** | **4,730** | **38,640** | **18,271 min** | **12.69** |

Scenarios for the same serial work:

| Workers | Assumed efficiency | Wall with HPO | Wall training-only |
|---:|---:|---:|---:|
| 4 | 0.66 (measured) | 12.7 days | 7.9 days |
| 8 | 0.45 (assumed) | 10.4 days | 6.6 days |
| 16 | 0.30 (assumed) | 8.8 days | 5.7 days |

### 4.2 Training only (no HPO)

| Cell | Serial GPU-min | Wall | Days |
|---|---:|---:|---:|
| C1-obs | 7,136 | 2,693 min | 1.87 |
| C1-hid | 7,985 | 3,013 min | 2.09 |
| C2 | 62 | 23 min | 0.02 |
| C3 | 2,040 | 770 min | 0.53 |
| C4 | 683 | 258 min | 0.18 |
| C5 | 1,336 | 1,383 min | 0.96 |
| C6 | 2,769 | 2,867 min | 1.99 |
| C7-obs | 717 | 270 min | 0.19 |
| C7-graph | 127 | 48 min | 0.03 |
| C8 | 102 | 39 min | 0.03 |
| **Total** | **22,956** | **11,363 min** | **7.89** |

## 5. Bottlenecks and optimisation

- **Original estimate (superseded):** 42.2 days with HPO, 24.9 days
  training-only, with TDRL at ~2.0 s/update.
- **Current estimate:** 12.7 days with HPO, 7.9 days training-only, with TDRL
  at ~0.064 s/update. The optimisation is exact: the loss matches the vendor
  `training_step` to 0.0 and the VJP log-determinant matches the full Jacobian
  to machine precision (`tests/test_tdrl_prior.py`).
- **HPO remains the largest single block** (~4.8 days of the 12.7), followed by
  C1-hid/C1-obs training. HPO is embarrassingly parallel across method–suite
  pairs and can be spread over GPU 1, the local M4 and CPU-only machines.
- **Visual cells are memory-bound, not compute-bound.** C5/C6 need one worker
  per 11 GB GPU; four workers OOM on the image adapters.
- **Cheap cells** C2, C4, C7-graph, C8 run in hours; C7-obs is under half a day.

## 6. Decision input for the final run

The optimised protocol is now practical on GPU 1 in roughly **two weeks with
HPO at four workers**, or about **one week training-only** if HPO is precomputed
and spread across the CPU/M4 machines. The recommended order is:

1. Precompute HPO by method–suite pair (GPU 1 + local M4 + CPU workers).
2. Run C2, C4, C7-graph, C8 and C7-obs first (these are hours).
3. Run C3 and C5 next (about one day each).
4. Run C6 (~2.7 days with HPO; ~2 days training) and C1-obs/C1-hid (~3.3 and
   3.7 days with HPO) on GPU 1.
5. Run AB1–AB6, with AB6 on CPU/local.

The final factorial run remains unlaunched; no manuscript metric cell was
changed. The detailed allocation, commands and HPO phase are in
`docs/FINAL_EXECUTION_PLAN.md`.
