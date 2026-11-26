#!/usr/bin/env bash
# CaDRe-only diagnostic runs on the v5 grid.  These write to a separate
# directory and do not modify the completed shared/grid outputs.
#
# The baseline CaDRe rows are in outputs_final_grid_v5.  The variants here
# change only the CaDRe KL weights in a copied HPO file; no source or existing
# result is modified.
set -u
cd "$(dirname "$0")/.."
LOG=${LOG:-logs/cadre_grid_diag.log}
OUT=${OUT:-outputs_cadre_grid_diag_v2}
CORES=${CORES:-0-1}
SEEDS=${SEEDS:-1}
mkdir -p "$OUT" "$(dirname "$LOG")"

for variant in kl_z_001 kl_z_003 kl_z_010; do
  echo "START CaDRe diagnostic $variant $(date)" >> "$LOG"
  taskset -c "$CORES" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_cadre_grid_diag.py --grid \
    --seeds "$SEEDS" --epochs-scale 0.01 --batch-size 32 --device cuda \
    --hpo-config "configs/cadre_grid_diag/${variant}.json" \
    --early-stopping-patience 50 --restore-best-weights --no-baselines \
    --only CaDRe --stem "cadre_diag_${variant}" --out-dir "$OUT/$variant" \
    >> "$LOG" 2>&1 || echo "FAILED CaDRe diagnostic $variant $(date)" >> "$LOG"
  echo "DONE CaDRe diagnostic $variant $(date)" >> "$LOG"
done
