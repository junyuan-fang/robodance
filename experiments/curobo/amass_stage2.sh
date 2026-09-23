#!/usr/bin/env bash
# AMASS generalization stage 2: ccrp retarget each prepped G1 CSV to the fleet
# robots, then convert each target CSV -> GMR pkl. Mirrors GMR's
# scripts/retarget_{web_dance,new_robots,v4_robots}.sh internals but (a) loops
# ALL amass slugs, (b) is robust per-cell (a single robot/seq failure doesn't
# abort the batch), (c) covers the 11 fleet robots in one place.
#
# Writes /home/xinmiao/code/GMR/outputs/<short>_amass_<slug>.pkl.
set -uo pipefail
RR=/home/xinmiao/code/robot_retargeter
GMR=/home/xinmiao/code/GMR
DF=/home/xinmiao/code/dancefleet
PY=/home/xinmiao/.conda/envs/robot_retargeter/bin/python
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python
SEQS="$DF/curobo/amass_seqs.txt"
LOG=$GMR/outputs/amass_logs
mkdir -p "$LOG"

# ccrp robot config name -> output pkl short prefix (matches fleet_common pkl_pattern)
ROBOTS=(agibot_x2 h1 tienkung kuavo pm01 noetix_n2 h2 booster_t1 limx_oli pnd_adam h1_2)
declare -A SHORT=( [agibot_x2]=x2 [h1]=h1 [tienkung]=tienkung [kuavo]=kuavo \
  [pm01]=pm01 [noetix_n2]=noetix_n2 [h2]=h2 [booster_t1]=booster_t1 \
  [limx_oli]=limx_oli [pnd_adam]=pnd_adam [h1_2]=h1_2 )

# allow subsetting robots/slugs via args: amass_stage2.sh [robot1,robot2] [slug1,slug2]
if [[ $# -ge 1 && -n "$1" ]]; then IFS=',' read -ra ROBOTS <<< "$1"; fi
SLUG_FILTER=""
if [[ $# -ge 2 && -n "$2" ]]; then SLUG_FILTER="$2"; fi

cd "$RR"
export MUJOCO_GL=egl
fail=0; ok=0

while IFS=$'\t' read -r slug rel cat; do
  [[ -z "$slug" ]] && continue
  if [[ -n "$SLUG_FILTER" && ",$SLUG_FILTER," != *",$slug,"* ]]; then continue; fi
  MOTION="dataset/web_dance/amass_${slug}_g1.csv"
  KP="amass_${slug}_g1_from_g1"
  [[ -f "$MOTION" ]] || { echo "MISSING $MOTION, skip slug $slug"; continue; }
  for ROBOT in "${ROBOTS[@]}"; do
    lg="$LOG/retarget_${ROBOT}_${slug}.log"
    {
      echo "=== [$ROBOT / $slug] $(date +%H:%M:%S) ==="
      "$PY" scripts/robot_replay.py --no-viewer --motion-file "$MOTION" \
        --source-robot-config config/robot/g1.yaml \
        --target-robot-config "config/robot/${ROBOT}.yaml" --fps 30 \
      && "$PY" scripts/robot_retarget.py --config "config/robot/${ROBOT}.yaml" \
        --keypoints-name "$KP" --no-render-debug \
      && "$GMRPY" "$GMR/scripts/x2_csv_to_pkl.py" \
        --csv "output_data/robot_motion/${KP}_${ROBOT}.csv" \
        --save_path "$GMR/outputs/${SHORT[$ROBOT]}_amass_${slug}.pkl"
    } > "$lg" 2>&1
    if [[ -f "$GMR/outputs/${SHORT[$ROBOT]}_amass_${slug}.pkl" ]]; then
      echo "[ok]   $ROBOT $slug"; ok=$((ok+1))
    else
      echo "[FAIL] $ROBOT $slug (see $lg)"; fail=$((fail+1))
    fi
  done
done < "$SEQS"

echo "===== stage2 DONE ok=$ok fail=$fail $(date +%H:%M:%S) ====="
