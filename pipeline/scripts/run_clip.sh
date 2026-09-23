#!/bin/bash
# Run GVHMR inference (+ optional render) then GMR->G1 retarget for one staged clip.
# Usage: run_clip.sh <clipname> <render:0|1>
set -e
CLIP="$1"; RENDER="${2:-0}"
GVHMR=/home/xinmiao/code/GVHMR
GMR=/home/xinmiao/code/GMR
GVPY=/home/xinmiao/.conda/envs/gvhmr/bin/python
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python
CLIPFILE="$GVHMR/inputs/dance_clips/$CLIP.mp4"

echo "==== [$CLIP] GVHMR inference (render=$RENDER) $(date) ===="
cd "$GVHMR"
export GVHMR_NO_RENDER=$([ "$RENDER" = "1" ] && echo 0 || echo 1)
$GVPY tools/demo/demo.py --video "$CLIPFILE" -s --output_root "$GVHMR/outputs/demo"
PT="$GVHMR/outputs/demo/$CLIP/hmr4d_results.pt"
echo "==== [$CLIP] .pt: $PT ($(stat -c%s "$PT" 2>/dev/null) bytes) ===="

echo "==== [$CLIP] GMR->G1 retarget (headless) $(date) ===="
cd "$GMR"
MUJOCO_GL=egl $GMRPY scripts/gvhmr_to_robot_headless.py \
  --gvhmr_pred_file "$PT" --robot unitree_g1 \
  --save_path "$GMR/outputs/g1_$CLIP.pkl"
echo "==== [$CLIP] DONE pkl: $GMR/outputs/g1_$CLIP.pkl $(date) ===="
