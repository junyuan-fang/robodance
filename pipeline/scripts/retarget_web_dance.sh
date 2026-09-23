#!/usr/bin/env bash
# Retarget one prepped G1 web-dance CSV to X2 / H1 / Tienkung via the ccrp
# robot_retargeter, then convert each target CSV to a GMR pkl.
#
# Usage: retarget_web_dance.sh <dance>
#   expects /home/xinmiao/code/robot_retargeter/dataset/web_dance/<dance>_g1.csv
#   writes  /home/xinmiao/code/GMR/outputs/{x2,h1,tienkung}_<dance>.pkl
set -euo pipefail

DANCE="$1"
RR=/home/xinmiao/code/robot_retargeter
GMR=/home/xinmiao/code/GMR
PY="$RR/../../.conda/envs/robot_retargeter/bin/python"
[[ -x "$PY" ]] || PY=/home/xinmiao/.conda/envs/robot_retargeter/bin/python
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python

MOTION="dataset/web_dance/${DANCE}_g1.csv"
KP="${DANCE}_g1_from_g1"

cd "$RR"
export MUJOCO_GL=egl

# robot config name -> output pkl short name
declare -A SHORT=( [agibot_x2]=x2 [h1]=h1 [tienkung]=tienkung )

for ROBOT in agibot_x2 h1 tienkung; do
  echo "=========== [$DANCE] retarget -> $ROBOT ==========="
  echo "[1/3] robot_replay"
  "$PY" scripts/robot_replay.py --no-viewer \
    --motion-file "$MOTION" \
    --source-robot-config config/robot/g1.yaml \
    --target-robot-config "config/robot/${ROBOT}.yaml" \
    --fps 30

  echo "[2/3] robot_retarget"
  "$PY" scripts/robot_retarget.py --config "config/robot/${ROBOT}.yaml" \
    --keypoints-name "$KP" --no-render-debug

  CSV="output_data/robot_motion/${KP}_${ROBOT}.csv"
  OUT="$GMR/outputs/${SHORT[$ROBOT]}_${DANCE}.pkl"
  echo "[3/3] csv -> pkl : $CSV -> $OUT"
  "$GMRPY" "$GMR/scripts/x2_csv_to_pkl.py" --csv "$CSV" --save_path "$OUT"
done

echo "=========== [$DANCE] retarget DONE ==========="
