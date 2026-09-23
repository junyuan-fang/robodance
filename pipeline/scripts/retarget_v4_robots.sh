#!/usr/bin/env bash
# Retarget the prepped G1 web-dance CSV to the 4 NEW v4-roster humanoids
# (booster_t1, limx_oli, pnd_adam, h1_2) via the ccrp robot_retargeter, then
# convert each target CSV to a GMR pkl. Mirrors scripts/retarget_new_robots.sh.
#
# Usage: retarget_v4_robots.sh [dance ...]   (default: kemusan_flashmob)
#   expects /home/xinmiao/code/robot_retargeter/dataset/web_dance/<dance>_g1.csv
#   writes  /home/xinmiao/code/GMR/outputs/{booster_t1,limx_oli,pnd_adam,h1_2}_<dance>.pkl
set -uo pipefail

RR=/home/xinmiao/code/robot_retargeter
GMR=/home/xinmiao/code/GMR
PY=/home/xinmiao/.conda/envs/robot_retargeter/bin/python
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python

DANCES=("$@")
[[ ${#DANCES[@]} -eq 0 ]] && DANCES=(kemusan_flashmob)
ROBOTS=(booster_t1 limx_oli pnd_adam h1_2)

cd "$RR"
export MUJOCO_GL=egl

fail=0
for ROBOT in "${ROBOTS[@]}"; do
  for DANCE in "${DANCES[@]}"; do
    MOTION="dataset/web_dance/${DANCE}_g1.csv"
    KP="${DANCE}_g1_from_g1"
    echo "=========== [$ROBOT / $DANCE] $(date +%H:%M:%S) ==========="

    echo "[1/3] robot_replay"
    "$PY" scripts/robot_replay.py --no-viewer \
      --motion-file "$MOTION" \
      --source-robot-config config/robot/g1.yaml \
      --target-robot-config "config/robot/${ROBOT}.yaml" \
      --fps 30 || { echo "REPLAY FAIL $ROBOT $DANCE"; fail=1; continue; }

    echo "[2/3] robot_retarget"
    "$PY" scripts/robot_retarget.py --config "config/robot/${ROBOT}.yaml" \
      --keypoints-name "$KP" --no-render-debug \
      || { echo "RETARGET FAIL $ROBOT $DANCE"; fail=1; continue; }

    CSV="output_data/robot_motion/${KP}_${ROBOT}.csv"
    OUT="$GMR/outputs/${ROBOT}_${DANCE}.pkl"
    echo "[3/3] csv -> pkl : $CSV -> $OUT"
    "$GMRPY" "$GMR/scripts/x2_csv_to_pkl.py" --csv "$CSV" --save_path "$OUT" \
      || { echo "CONVERT FAIL $ROBOT $DANCE"; fail=1; continue; }
  done
done

echo "=========== retarget_v4_robots DONE (fail=$fail) $(date +%H:%M:%S) ==========="
