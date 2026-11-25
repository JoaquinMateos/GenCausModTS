#!/usr/bin/env bash
# Run the four outstanding v5 validation cases as independent shards.
# This does not touch outputs_final_v5 or outputs_final_grid_v5.
set -u
cd "$(dirname "$0")/.."
LOG=${LOG:-logs/v5.log}
BASE=outputs_crl_benchmarks_v5
OUT_TDRL=outputs_crl_validation_left_tdrl
OUT_NCTRL=outputs_crl_validation_left_nctrl
OUT_MOSAIC=outputs_crl_validation_left_mosaic
OUT_CEGEN=outputs_crl_validation_left_cegen
mkdir -p "$OUT_TDRL" "$OUT_NCTRL" "$OUT_MOSAIC" "$OUT_CEGEN"

run_case() {
  local out=$1 core=$2 case=$3
  echo "START validation-left $case $(date)" >> "$LOG"
  taskset -c "$core" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    GCMTS_TDRL_VECTORIZE=1 GCMTS_TDRL_PRIOR_CHUNK=8 \
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_crl_benchmarks.py \
    --seeds 10 --device cuda --out-dir "$out" --only "$case" >> "$LOG" 2>&1 || \
    echo "FAILED validation-left $case $(date)" >> "$LOG"
  echo "DONE validation-left $case $(date)" >> "$LOG"
}

run_case "$OUT_TDRL" 0 tdrl_modular & P1=$!
run_case "$OUT_NCTRL" 1 nctrl_regimes & P2=$!
run_case "$OUT_MOSAIC" 2 mosaic_modules & P3=$!
run_case "$OUT_CEGEN" 3 cegen_sde & P4=$!

# Merge completed shards into the canonical file without waiting for the
# slowest shard, so partial validation remains visible and usable.
while kill -0 "$P1" 2>/dev/null || kill -0 "$P2" 2>/dev/null || \
      kill -0 "$P3" 2>/dev/null || kill -0 "$P4" 2>/dev/null; do
  .venv/bin/python - "$BASE" "$OUT_TDRL" "$OUT_NCTRL" "$OUT_MOSAIC" "$OUT_CEGEN" <<'PY'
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
  sleep 120
done
.venv/bin/python - "$BASE" "$OUT_TDRL" "$OUT_NCTRL" "$OUT_MOSAIC" "$OUT_CEGEN" <<'PY'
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
print("final validation rows available", len(merged))
PY
echo "VALIDATION_LEFT_DONE $(date)" >> "$LOG"
