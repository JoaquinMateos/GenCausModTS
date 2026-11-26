#!/usr/bin/env bash
# Run the remaining validation cases sequentially (one case at a time), merging
# each completed case into the canonical validation file.  This preserves the
# already completed rows and avoids the resource contention of four shards.
set -u
cd "$(dirname "$0")/.."
LOG=${LOG:-logs/v5.log}
BASE=outputs_crl_benchmarks_v5
CASES=(cegen_sde mosaic_modules nctrl_regimes tdrl_modular)

case_dir() {
  case "$1" in
    cegen_sde) echo outputs_crl_validation_left_cegen ;;
    mosaic_modules) echo outputs_crl_validation_left_mosaic ;;
    nctrl_regimes) echo outputs_crl_validation_left_nctrl ;;
    tdrl_modular) echo outputs_crl_validation_left_tdrl ;;
  esac
}

merge_validation() {
  .venv/bin/python - "$BASE" outputs_crl_validation_left_cegen \
    outputs_crl_validation_left_mosaic outputs_crl_validation_left_nctrl \
    outputs_crl_validation_left_tdrl <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
rows = []
if (base / "crl_benchmarks.json").exists():
    rows.extend(json.loads((base / "crl_benchmarks.json").read_text()))
for d in map(Path, sys.argv[2:]):
    p = d / "crl_benchmarks.json"
    if p.exists():
        rows.extend(json.loads(p.read_text()))
by = {(r.get("case"), r.get("seed")): r for r in rows}
merged = [by[k] for k in sorted(by, key=lambda k: (str(k[0]), int(k[1])))]
(base / "crl_benchmarks.json").write_text(json.dumps(merged, indent=2))
print("validation rows available", len(merged))
PY
}

for case in "${CASES[@]}"; do
  out=$(case_dir "$case")
  mkdir -p "$out"
  echo "START iterative validation $case $(date)" >> "$LOG"
  taskset -c 0-1 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    GCMTS_TDRL_VECTORIZE=1 GCMTS_TDRL_PRIOR_CHUNK=8 \
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_crl_benchmarks.py \
    --seeds 10 --device cuda --out-dir "$out" --only "$case" >> "$LOG" 2>&1 || \
    echo "FAILED iterative validation $case $(date)" >> "$LOG"
  merge_validation
  echo "DONE iterative validation $case $(date)" >> "$LOG"
done
echo "VALIDATION_ITERATIVE_DONE $(date)" >> "$LOG"
