#!/usr/bin/env bash
# Render the v6 rows-of-4 (10-robot) troupe for the web dances, post-process,
# make a gif, and refresh the SILENT export files. Does NOT touch *_music.mp4
# or source_*.mp4 — the editor teammate owns those.
#
# Usage: render_v6.sh [dance ...]   (default: miku kemusan apt shuffle)
set -uo pipefail
cd /home/xinmiao/code/GMR
PY=/home/xinmiao/.conda/envs/gmr/bin/python
EXP=outputs/humanoid_retargeting_export
O=outputs

# Known short web-dance lengths. Any other dance (e.g. a full multi-minute
# routine) auto-detects its frame count from the g1 pkl, so the long-form phased
# camera (group_dance_v5.py default --cam_cycle_seconds 35) kicks in automatically.
declare -A NF=( [miku]=660 [kemusan]=690 [apt]=660 [shuffle]=750 )

DANCES=("$@")
[[ ${#DANCES[@]} -eq 0 ]] && DANCES=(miku kemusan apt shuffle)

for d in "${DANCES[@]}"; do
  nf="${NF[$d]:-}"
  if [[ -z "$nf" ]]; then
    nf=$($PY -c "import pickle;print(len(pickle.load(open('$O/g1_${d}_stage.pkl','rb'))['dof_pos']))") \
      || { echo "RENDER FAIL $d (no g1 pkl to size)"; continue; }
    echo "[$d] auto-detected $nf frames from g1 pkl"
  fi
  echo "=== [$d] render v6 ($nf frames) $(date +%H:%M:%S) ==="
  MUJOCO_GL=egl $PY scripts/group_dance_v5.py --layout v6 \
    --g1_pkl $O/g1_${d}_stage.pkl --h1_pkl $O/h1_${d}.pkl \
    --tienkung_pkl $O/tienkung_${d}.pkl --x2_pkl $O/x2_${d}.pkl \
    --kuavo_pkl $O/kuavo_${d}.pkl --pm01_pkl $O/pm01_${d}.pkl \
    --noetix_n2_pkl $O/noetix_n2_${d}.pkl --h2_pkl $O/h2_${d}.pkl \
    --start_frame 0 --num_frames "$nf" --fps 30 --hold_seconds 3 \
    --output $O/group_dance_v6_${d}.mp4 || { echo "RENDER FAIL $d"; continue; }

  bash scripts/v5_post.sh $O/group_dance_v6_${d}.mp4 $O/group_dance_v6_${d}_polished.mp4 \
    || { echo "POST FAIL $d"; continue; }
  ffmpeg -y -loglevel error -i $O/group_dance_v6_${d}_polished.mp4 \
    -vf "fps=15,scale=800:-1" $O/group_dance_v6_${d}.gif

  cp -f $O/group_dance_v6_${d}_polished.mp4 $EXP/robot_dance_${d}.mp4
  cp -f $O/group_dance_v6_${d}.gif          $EXP/robot_dance_${d}.gif
  echo "=== [$d] DONE $(date +%H:%M:%S) -> $EXP/robot_dance_${d}.mp4 ==="
done
echo "ALL_DONE $(date +%H:%M:%S)"
