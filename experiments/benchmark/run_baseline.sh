#!/usr/bin/env bash
# Step-0 baseline pain quantification over the existing per-frame-IK pkls.
# Usage: run_baseline.sh [dance ...]   (default: kemusan_flashmob)
set -uo pipefail
cd "$(dirname "$0")"
PY=/home/xinmiao/.conda/envs/gmr/bin/python
DANCES=("$@"); [[ ${#DANCES[@]} -eq 0 ]] && DANCES=(kemusan_flashmob)
STAMP=$(date +%Y%m%d_%H%M)
for d in "${DANCES[@]}"; do
  MUJOCO_GL=egl "$PY" metrics.py --dance "$d" \
    --out "../results/baseline_v0/metrics_${d}_${STAMP}.json"
done
