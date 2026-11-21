#!/usr/bin/env bash
# Run the corrected five-seed v5 configuration grid only, in two shards on GPU 1.
set -u
cd "$(dirname "$0")/.."
LOG=${LOG:-logs/v5.log}
mkdir -p outputs_final_grid_v5
echo "START grid shard a $(date)" >> "$LOG"
taskset -c 0-1 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  NUMEXPR_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_crl_shared.py --grid \
  --seeds 5 --epochs-scale 0.01 --batch-size 32 --device cuda \
  --hpo-config configs/crl_hpo_global.json --early-stopping-patience 50 \
  --restore-best-weights --no-baselines --shard-index 0 --shard-total 2 \
  --stem crl_shared_grid_a --out-dir outputs_final_grid_v5 >> "$LOG" 2>&1 & G1=$!
echo "START grid shard b $(date)" >> "$LOG"
taskset -c 2-3 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  NUMEXPR_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_crl_shared.py --grid \
  --seeds 5 --epochs-scale 0.01 --batch-size 32 --device cuda \
  --hpo-config configs/crl_hpo_global.json --early-stopping-patience 50 \
  --restore-best-weights --no-baselines --shard-index 1 --shard-total 2 \
  --stem crl_shared_grid_b --out-dir outputs_final_grid_v5 >> "$LOG" 2>&1 & G2=$!
wait "$G1" "$G2"
echo "GRID_DONE $(date)" >> "$LOG"
