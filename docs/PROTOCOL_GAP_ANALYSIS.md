# Protocol gap analysis and implementation register

This register maps the frozen protocol (`BENCHMARK_PROTOCOL.yaml`, v12) to the
executable tree. It is an implementation audit, not evidence: every rankable
cell remains a `target` and every metric cell in the manuscript remains `--`.

## 1. Before/after inventory

| Cell | Declared methods | Before this pass | Implemented in this pass | Suite coverage |
|---|---|---|---|---|
| C1-obs | LEAP, TDRL, iVAE, CDHM (diag.) | official LEAP/TDRL/iVAE; CDHM missing | `CDHM` | 18 shared CRL suites |
| C1-hid | NCTRL, CtrlNS, UDA, LEAP, TDRL, Regime-SSM, GCIM, DAG-VAE | official NCTRL + LEAP/TDRL without `u`; CtrlNS, UDA and three diagnostics missing | `CtrlNS`, `UDA`, `RegimeSSM`, `GCIM`, `DAGVAE` | 18 shared CRL suites |
| C2 | DCL, SNICA, CaRiNG | all missing | `DCL`, `SNICA`, `CaRiNG` | 3 source-separation suites |
| C3 | MOSAIC, CaDRe, IDOL, Diff. causal discovery (diag.) | official MOSAIC and CaDRe; IDOL and the diagnostic missing | `IDOL`, `DiffCausalDiscovery`; MOSAIC support diagnostic | 18 shared CRL suites |
| C4 | APPEX, Gradient-flow SDE, Hasan SDE, CEGEN (diag.), Latent SDE (Wang, diag.) | CEGEN only | `APPEX`, `GradientFlowSDE`, `HasanSDE`, `LatentSDEWang` | C4a observed (2 suites) and C4b latent (1 sub-block) |
| C5 | CITRIS, iCITRIS, CITRIS-NF, iSSM | official CITRIS/iCITRIS | `CITRISNF`, `iSSM` | 4 visual releases |
| C6 | iVAE, LEAP, TDRL, NCTRL, SlowVAE | official iVAE/LEAP/TDRL/NCTRL | `SlowVAE` | 4 visual releases |
| C7-obs | GANITE, Wu-IPTW, CRN, Causal Transformer, EDTS, CEPAE, CITE-VAE, CTVN, CaTSG, Fed-CausalDiff; controls PatchTST, Chronos | GANITE, Wu-IPTW, CRN, CEPAE, CaTSG | `CausalTransformer`, `EDTS`, `CITEVAE`, `CTVN`, `FedCausalDiff`, `PatchTST`, `ChronosZeroShot` | 7 temporal CTEE suites |
| C7-graph | PFD-BDCM, VGAN-CHG (diag.), CaTSG (graph), CTVN (graph) | VGAN-CHG | `PFDBDCM`, `CaTSGGraph`, `CTVN(graph_conditioned=True)` | 2 graph-conditioned suites |
| C8 | TNCM-VAE, LCD (diag.) | none | `TNCMVAE`, `LCD` | 1 AR(1)/OU SCM |

## 2. DGP suites added

The 18 shared CRL suites, the four CITRIS releases and the harmonic, tumour and
linear-SEM CTEE simulators already existed. The following protocol instances
were missing and are implemented in `gcmts/data/protocol_suites.py`:

- C2: `NonlinearMixingGenerator` (full-rank nonlinear mixing),
  `SwitchingLinearDSGenerator` (switching-linear dynamics),
  `RankDeficientMixingGenerator` (non-invertible mixing with time-lag context).
- C4: `GradientFlowSDEGenerator` (transient double-well drift) and
  `LatentSDEGenerator` (latent paired-frame SDE).
- C7: `MIMICIIIVSemiSyntheticGenerator`, `NonlinearPhysiologicalGenerator`,
  `PFSTDSCMGenerator`, `EEGMultidoseGenerator`.
- C8: `AR1OUSCMGenerator`.
- C5/C6 local fallback: `SyntheticVisualReleaseGenerator` when the official
  CITRIS `.npz` release is absent; the fallback is flagged in every row.

Every CTEE generator shares exogenous noise between the factual and
counterfactual worlds, so the L3 target is exact. Every generator exposes the
ground-truth latent path, the treatment/regime/intervention context and, where
defined, the structural adjacency.

## 3. Execution harness

| Component | Path | Role |
|---|---|---|
| Method/provenance registry | `gcmts/src/gcmts/benchmark/registry.py` | declared vs implemented provenance, interface, ambiguity class, native metric |
| Suite registry | `gcmts/src/gcmts/benchmark/suites.py` | 35 protocol instances plus the C4b latent sub-block |
| Cell planner | `gcmts/src/gcmts/benchmark/cells.py` | binds YAML cells to methods, suites, seeds, budgets and C4 sub-blocks |
| Deterministic runner | `gcmts/src/gcmts/benchmark/runner.py` | one row per `(cell, sub-block, suite, method, seed)` |
| HPO/checkpoint/cost | `gcmts/src/gcmts/benchmark/hpo.py` | 3 tuning seeds, 20 trials, 500-update validation, 1-SE selection, convergence certificate, FLOPs/step |
| Cell-native metrics | `gcmts/src/gcmts/benchmark/metrics.py` | MCC/R2/DCI/isolation, SHD/AUPRC/coefficient error, PEHE/skill/EATE/CF/MMD2/axioms, OOD forecast |
| Ablations AB1--AB6 | `gcmts/src/gcmts/benchmark/ablations.py` | diagnostic child cells |
| Validation gate | `gcmts/src/gcmts/benchmark/calibration.py` | Appendix C.3 Stage 1 and Stage 2 |
| CLI | `scripts/run_protocol_cells.py` | cell execution and dry-run matrix |
| CLI | `scripts/run_protocol_parallel.py` | sharded parallel cell execution (GPU-1 pilot path) |
| CLI | `scripts/precompute_hpo.py` | per-method-suite HPO cache, sharded by pair |
| CLI | `scripts/run_ablations.py` | AB1--AB6 execution |
| CLI | `scripts/run_validation_gate.py` | Stage 1/2 gate |
| Plan | `docs/FINAL_EXECUTION_PLAN.md` | hardware allocation, HPO phase, final commands |
| Config | `configs/protocol/hardware_plan.yaml` | machine-readable device/cell allocation |
| Configs | `configs/protocol/cells.yaml`, `configs/protocol/ablations.yaml` | frozen cell/ablation bindings |

The runner never pools cells: `cell_id` and `subblock` are part of every row,
and `assert_same_cell` rejects cross-cell pooling. C4a (APPEX, Gradient-flow
SDE, CEGEN) and C4b (Hasan SDE, Latent SDE (Wang)) are separate rows with no
shared summary. C7-obs and C7-graph are separate cells with separate suites.

## 4. Provenance corrections

Two classes of correction are recorded rather than hidden:

1. Methods declared `off` whose official repository is not wired into this tree
   are implemented paper-faithfully and recorded as **declared `off`,
   implemented `ad`**: `CtrlNS`, `IDOL`, `APPEX`, `CITRIS-NF`, `iSSM`,
   `Wu-IPTW`, `EDTS`. The row keeps both fields; the runner writes the
   implementation provenance into every result.
2. Methods with official or vendored code remain `off`: LEAP, TDRL, iVAE,
   NCTRL, MOSAIC, CITRIS, iCITRIS. `CRN`, the Causal Transformer, PatchTST and
   Chronos are `base`; VGAN-CHG is `sur` and diagnostic only.

## 5. Validation performed locally

- Stage 1 structural gate: 141 checks, **0 failures**, including tensor shapes,
  finite losses/gradients, intervention-operator invariance, causal masking for
  autoregressive decoders and noiseless linear-Gaussian oracle recovery at
  `1e-5`.
- Stage 2 calibration: 39 diagnostic records, **0 non-finite**, status
  `diagnostic_record_no_exclusion` (calibration never excludes a method).
- Full unit suite: **345 passed, 1 skipped**.
- Local smoke matrix: all ten protocol cells completed one task each with
  `--smoke --seeds 1 --hpo none`, **10/10 complete, 0 failed**. The rows are
  smoke artefacts under `/tmp`, not results and not copied into the manuscript.
- Ablation smoke: AB1--AB6 each produced rows on a representative method; no
  ablation row is pooled with a parent cell.
- TDRL cost optimisation: removed the duplicate encoder/decoder pass inside the
  vendor `training_step` and replaced the full per-latent Jacobian with an exact
  vector–Jacobian product. The loss is unchanged to 0.0 and the prior
  log-determinant matches the old Jacobian to machine precision. Measured step
  time fell from 1.88 s to 0.064 s on GPU 1; the full-run estimate fell from
  42.2 to 12.7 days with HPO at four workers.

## 6. Remote pilot status

The local implementation and smoke matrix are complete. The bounded pilot
commands for `gpu_212` are in `docs/GPU212_PILOT.md`; the final factorial runs
are intentionally not launched. No metric cell in `latex/` is populated.

## 7. Remaining pre-final work

1. Run the bounded `gpu_212` pilots (C2/C4/C7/C8 smoke plus one small
   multi-seed block) and record the cost/convergence logs.
2. Freeze the HPO choices and the task-manifest hash before the final run.
3. Rebuild `main.pdf`, `appendix.pdf`, `main_complete.pdf` and
   `supplementary.pdf` and verify zero undefined references.
4. Tag the benchmark commit and assign the Zenodo DOI at submission.
