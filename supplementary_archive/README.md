# Supplementary Archive

This directory is the archive-relative bundle of provenance files referenced by
the manuscript and Supplementary Material:

- `BENCHMARK_PROTOCOL.yaml` — canonical protocol-cell register with post-freeze audit metadata
- `PROVENANCE.md` — implementation, calibration, Phase 1 audits and reproduction manifest
- `outputs/validation_gate.json` — saved two-stage validation gate output
- `analysis/final_stats/` — final statistics artifacts (per-suite summaries,
  complete all-pairs paired contrasts with HL intervals and raw/Holm p-values,
  H1 diagnostics, performance profiles, cost/Pareto and cost-normalization
  data, AB6 logged-estimator re-scoring audit, median CIs, power, controls and
  Wu-IPTW sensitivity)
- `tables/` — complete offloaded per-suite LaTeX tables and the C7-obs
  worst-case auxiliary table (indexed in the appendix archive-index table)
- `MANIFEST.json` — SHA-256 checksums for every bundled file

Rebuild from the repository root with:

```bash
python gcmts/scripts/build_supplementary_archive.py
```
