# Final execution plan (prepared, not launched)

Status: 2 December 2026. This plan assumes the protocol freeze in
`BENCHMARK_PROTOCOL.yaml` and the code commit that contains the TDRL
optimisation, the parallel pilot runner and the HPO precomputation tool.

## 0. What changed after the preliminary run

The preliminary timing scan identified TDRL as the dominant cost: ~1.88 s per
optimisation step. The adapter was recomputing the encoder/decoder inside the
vendor `training_step`, and the nonparametric transition prior materialised a
full Jacobian for every latent and batch slice.

Two exact optimisations were applied:

1. **Remove the duplicate forward pass.** `TDRLOfficial.loss` now computes the
   official ELBO from the `forward` output instead of calling the vendor
   `training_step` again. The loss is numerically identical (checked to 0.0).
2. **Replace the full Jacobian with an exact vector–Jacobian product.** The
   triangular Jacobian's diagonal entry is the derivative of each row's scalar
   residual with respect to that row's last input; one VJP with ones gives that
   entry exactly. The prior log-determinant is identical to the old
   full-Jacobian computation (unit test
   `tests/test_tdrl_prior.py::test_np_change_prior_vjp_matches_full_jacobian`).
   CUDA uses the vmap path; CPU uses the direct path. The prior chunk default is
   6 on CUDA and 2 on CPU.

Measured on GPU 1, batch 64, horizon 16:

| TDRL step | Seconds/step |
|---|---:|
| Original full Jacobian, chunk 2 | 1.88 |
| New VJP, adaptive CUDA default | **0.064** |

The optimised step is ~29× faster. The full-run estimate with the same
pre-registered HPO design falls from **42.2 days** to **12.7 days** on four
GPU-1 workers; training-only falls from 24.9 to 7.9 days.

Re-run estimates (4 workers, measured efficiency 0.66; visual cells use one
worker at 0.97):

| Cell | Wall with HPO | Training only |
|---|---:|---:|
| C1-obs | 3.28 d | 1.87 d |
| C1-hid | 3.65 d | 2.09 d |
| C2 | 0.03 d | 0.02 d |
| C3 | 0.94 d | 0.53 d |
| C4 | 0.21 d | 0.18 d |
| C5 | 1.31 d | 0.96 d |
| C6 | 2.72 d | 1.99 d |
| C7-obs | 0.47 d | 0.19 d |
| C7-graph | 0.06 d | 0.03 d |
| C8 | 0.03 d | 0.03 d |
| **Total** | **12.69 d** | **7.89 d** |

## 1. Hardware roles

| Machine | Role | Allocation |
|---|---|---|
| `gpu_212`, GPU 1 | primary CUDA worker | C1-obs, C1-hid, C3, C4, C5, C6, C7-obs, C7-graph, C8; HPO for the same |
| `gpu_212`, GPU 0 | optional second CUDA worker | run a disjoint cell once the current GPU-0 users finish; never split one cell across GPUs |
| local Apple M4 (MPS) | local pilot and CPU/MPS-friendly cells | C2, C8, C7-obs (non-diffusion methods), AB6 re-scoring, data generation, validation gate |
| other CPU-only machines | embarrassingly parallel HPO and cheap cells | C2, C8, C7-obs VAE/LSTM methods, AB6, HPO shards for non-image methods |

Rules:

- **One cell is executed on one device class.** Do not mix MPS, CPU and CUDA
  rows inside a paired cell; if a cell is split across machines, every method
  in that cell must use the same device class and the device is recorded.
- **Visual cells C5/C6 use one worker per 11 GB GPU.** A 4-worker scan hit
  CUDA OOM on GPU 1 because the image adapters use ~5 GB per process.
- **GPU 1 is currently shared** with the legacy `TDRL` validation process
  (PID 183177). Before the final run, let it finish or archive its log and stop
  it; it is legacy validation, not protocol evidence.
- All workers set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  `GCMTS_PREFETCH=0`, `GCMTS_LIGHT_BATCH=1`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 2. Phase 0 — preflight

```bash
cd gcmts
git status --short                 # must be clean
git rev-parse HEAD                 # record the commit hash
./.venv/bin/python scripts/validate_protocol.py
./.venv/bin/python -m pytest -q   # current tree: 346 passed, 1 skipped
./.venv/bin/python scripts/run_validation_gate.py \
  --out outputs/validation_gate.json --stage2 --device cuda
```

Freeze and hash the task manifest before any final cell:

```bash
sha256sum BENCHMARK_PROTOCOL.yaml configs/protocol/cells.yaml \
  configs/pilot/timing_core_manifest.json > outputs/freeze.sha256
```

## 3. Phase 1 — precompute HPO

HPO is run **once per method–suite pair**, not once per seed. Shard by pair, not
by seed, so two workers never search the same pair concurrently.

```bash
# GPU 1, four pair-shards
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src ./.venv/bin/python scripts/precompute_hpo.py \
    --cells C1-obs C1-hid C3 C4 C5 C6 C7-obs C7-graph C8 \
    --device cuda --out-dir outputs/protocol \
    --shard-index $i --shards 4 > outputs/hpo_gpu_$i.log 2>&1 &
done
wait

# local M4 or CPU-only worker: cheap C2 and C7-obs pairs
PYTHONPATH=src ./.venv/bin/python scripts/precompute_hpo.py \
  --cells C2 --device mps --out-dir outputs/protocol --shard-index 0 --shards 1

PYTHONPATH=src ./.venv/bin/python scripts/precompute_hpo.py \
  --cells C7-obs --device cpu --out-dir outputs/protocol --shard-index 0 --shards 1
```

The cache layout is
`outputs/protocol/hpo/{cell}/{method}__{suite}.json`. A pair is complete when
the JSON exists; rerunning skips it. The HPO budget is fixed: 20 trials, three
tuning seeds `(1000, 1001, 1002)`, 500 updates per trial (1,250 for C4/C8), the
cell-level validation objective, and separate one-standard-error rules for HPO
and for the C5 checkpoint. Every trial is logged in the
JSON (`trials`, `mean_score`, `std_score`, `selection_rule`).

## 4. Phase 2 — final cells

Use `--hpo full` so the runner loads the precomputed cache; a missing cache
would trigger HPO again.

```bash
# GPU 1: core cells, four workers (separate invocations avoid visual OOM)
for cell in C1-obs C1-hid C3 C4 C7-obs C7-graph C8; do
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src ./.venv/bin/python scripts/run_protocol_parallel.py \
    --cells $cell --jobs 4 --device cuda --hpo full \
    --out-dir outputs/protocol > outputs/final_$cell.log 2>&1
done

# GPU 1: visual cells, one worker each
for cell in C5 C6; do
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src ./.venv/bin/python scripts/run_protocol_parallel.py \
    --cells $cell --jobs 1 --device cuda --hpo full \
    --out-dir outputs/protocol > outputs/final_$cell.log 2>&1
done
```

Local/CPU-friendly cells can run in parallel with the GPU cells:

```bash
# local M4 (MPS) — C2
PYTHONPATH=src ./.venv/bin/python scripts/run_protocol_parallel.py \
  --cells C2 --jobs 2 --device mps --hpo full \
  --out-dir outputs/protocol_local > outputs/final_C2_mps.log 2>&1

# CPU-only worker — C8 and C2 backup/verification
PYTHONPATH=src ./.venv/bin/python scripts/run_protocol_parallel.py \
  --cells C2 C8 --jobs 2 --device cpu --hpo full \
  --out-dir outputs/protocol_cpu > outputs/final_cpu.log 2>&1
```

A device-equivalence check on one seed per cell is recommended before treating
MPS/CPU rows as interchangeable with CUDA; the existing M4↔CUDA check is within
0.01 MCC on the shared CRL suites. The final analysis must group by `device`
and never pool a cell across devices.

## 5. Phase 3 — ablations

```bash
# GPU 1: AB1 (noise abduction), AB2 (treatment history), AB3 (mechanism)
PYTHONPATH=src ./.venv/bin/python scripts/run_ablations.py \
  --ablations AB1 AB2 AB3 --device cuda --out outputs/ablations

# GPU 1: AB4/AB5 (assumption violations and intervention targets)
PYTHONPATH=src ./.venv/bin/python scripts/run_ablations.py \
  --ablations AB4 AB5 --device cuda --out outputs/ablations

# CPU-only / local: AB6 re-scores saved predictions; no retraining
PYTHONPATH=src ./.venv/bin/python scripts/run_ablations.py \
  --ablations AB6 --device cpu --out outputs/ablations
```

## 6. Phase 4 — analysis and reporting

1. Merge rows per cell, never across cells.
2. Run the tiered statistical suite: Tier A (C1-obs, C1-hid, C3, C7-obs) and
   Tier B (C4, C5, C6, C7-graph); C2/C8 diagnostic, C9 non-ranked.
3. Regenerate the tables from the frozen tree with no `--allow-mixed` and no
   `--allow-partial`.
4. Rebuild `main.pdf`, `appendix.pdf`, `supplementary.pdf` and
   `main_complete.pdf`; verify zero undefined references and citations.

## 7. HPO in the paper

Appendix E now states the unified form: cell-level validation objective
$\widehat{\mathcal L}_m(\lambda;s)$ averaged over three tuning seeds, the
minimiser, the one-standard-error band, and the shared 20-trial budget with a
500-update minimum (1,250 for C4/C8). Random search is the default because it is a strong and embarrassingly
parallel baseline \cite{bergstraRandomSearchHyperParameter2012}; Bayesian
optimisation \cite{snoekPracticalBayesianOptimization2012} or Optuna
\cite{akibaOptunaNextGeneration2019} is the optional sampler when trials are
expensive, with the sampler recorded and frozen. The paragraph cites the
source-paper practice (Causal Transformer, EDTS, LEAP) and the best-practice
review \cite{bischlHyperparameterOptimizationFoundations2021}.

## 8. Stop conditions

- A non-finite loss or gradient is a failed row, not a zero.
- A method that cannot run on a suite is `skipped`, not imputed.
- A cell whose realised MDE exceeds its target is underpowered and is not
  ranked.
- No final table is generated until every declared method in the cell has a
  complete record (or an explicitly declared diagnostic absence).
