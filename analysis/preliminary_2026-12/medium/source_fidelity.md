# Source-fidelity preliminary check (G2 diagnostic)

This is a pilot-scale comparison, not a replication and not a gate. Only entries with a published scalar are compared numerically; `not_comparable` and `qualitative` entries are shown for transparency.

| Method | Cell | Source benchmark | Source metric | Source | Our metric | Ours | Gap | Tolerance | Verdict |
|---|---|---|---|---:|---|---:|---:|---:|---|
| LEAP | C1-obs | synthetic NP and VAR processes (n=8, L=2) | MCC | 0.983 | mcc | 0.508 | -0.475 | 0.050 | outside G2 band (diagnostic) |
| TDRL | C1-obs | NCTRL synthetic datasets A and B | MCC | 0.840 | mcc | 0.712 | -0.128 | 0.050 | outside G2 band (diagnostic) |
| NCTRL | C1-hid | NCTRL synthetic datasets A and B | MCC | 0.989 | mcc | 0.693 | -0.296 | 0.050 | outside G2 band (diagnostic) |
| iVAE | C1-obs | NCTRL synthetic datasets A and B | MCC | 0.897 | mcc | 0.401 | -0.497 | 0.050 | outside G2 band (diagnostic) |
| SlowVAE | C6 | NCTRL synthetic datasets A and B | MCC | 0.338 | mcc | -- | -- | 0.050 | no scalar / qualitative |
| MOSAIC | C3 | MOSAIC synthetic benchmark (n=6, five seeds) | MCC | 0.912 | mcc | -- | -- | 0.050 | no scalar / qualitative |
| CITRIS | C5 | Instantaneous Temporal Causal3DIdent | R2_diag | 0.900 | r2_diag | 0.074 | -0.826 | 0.050 | outside G2 band (diagnostic) |
| CITRIS (alt) | C5 | Instantaneous Temporal Causal3DIdent | R2_diag alt | 0.23 | r2_sep | 0.092 | -0.138 | 0.050 | diagnostic |
| iCITRIS | C5 | Instantaneous Temporal Causal3DIdent | R2_diag | 0.960 | r2_diag | 0.071 | -0.889 | 0.050 | outside G2 band (diagnostic) |
| iCITRIS (alt) | C5 | Instantaneous Temporal Causal3DIdent | R2_diag alt | 0.07 | r2_sep | 0.098 | +0.028 | 0.050 | within |
| iVAE | C6 | Instantaneous Temporal Causal3DIdent | R2_diag | 0.790 | r2_diag | -- | -- | 0.050 | no scalar / qualitative |
| GANITE | C7-obs | IHDP (static CATE) and Twins | sqrt(PEHE) | 2.400 | pehe | -- | -- | 0.100 | no scalar / qualitative |
| CRN | C7-obs | tumour-growth / MIMIC-III normalized RMSE | normalized RMSE at tau=1 | 0.300 | nrmse | 0.965 | +0.665 | 0.250 | outside G2 band (diagnostic) |
| Causal Transformer | C7-obs | MIMIC-III normalized RMSE | normalized RMSE at tau=1 | 0.200 | nrmse | 1.755 | +1.555 | 0.250 | outside G2 band (diagnostic) |
| EDTS | C7-obs | tumour-growth time-varying treatment types/dosages | normalized RMSE at tau=1 | 0.480 | nrmse | 0.963 | +0.483 | 0.250 | outside G2 band (diagnostic) |
| CEPAE | C7-obs | CEPAE synthetic-1 | cf MAE | 0.068 | cf_mae_long | -- | -- | 0.050 | no scalar / qualitative |
| CaTSG | C7-obs | CaTSG synthetic and real TSG | KL / MMD | -- | mmd2_long | -- | -- | -- | no scalar / qualitative |
| APPEX | C4 | linear-Gaussian SDE snapshots | drift/diffusion MAE and SHD | -- | coefficient_error | -- | -- | 2.000 | no scalar / qualitative |

## Notes

The official source benchmarks are not the same as the protocol suites for most rows (different latent size, mixing, horizon and generator). The numerical gap is therefore a fidelity diagnostic, not a performance claim. The final factorial run still uses the frozen shared protocol.
