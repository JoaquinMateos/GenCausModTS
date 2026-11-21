# Experiment output layout

Canonical outputs for the current v5 freeze:

| Directory | Contents |
|---|---|
| `outputs_final_v5/` | v5 shared CRL suites, visual suites, per-suite rows, progress and statistics |
| `outputs_crl_benchmarks_v5/` | v5 ten-seed implementation-validation rows (currently partial; A.8/A.9-style remaining cases pending) |
| `outputs_final_grid_v5/` | corrected five-seed configuration grid, shards A and B |
| `outputs/` | frozen ten-seed CTEE, static-panel, SDD, adjacent and real-cohort tables used by the manuscript |

Historical, exploratory, smoke, pre-v5 and superseded outputs are under:

```text
outputs_archive/2026-11-21_pre_grid/
```

That archive is retained for audit and can be compressed or removed after the
freeze. The archive is not read by the final table-generation command.

The final table-generation command uses only the canonical directories:

```bash
cd gcmts
.venv/bin/python scripts/make_paper_tables.py \
  --shared-dir outputs_final_v5 \
  --grid-dir outputs_final_grid_v5 \
  --outputs-dir outputs \
  --latex-dir ../latex \
  --allow-mixed
```

Until the grid and the remaining validation cases finish, add
`--allow-partial` and keep all pending cells red.
