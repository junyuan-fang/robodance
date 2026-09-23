#!/usr/bin/env bash
# Long-form v6 render of the full 科目三 routine (kemusan_full, 4592f @30 = 153s).
# Phased camera (default 35s cycle -> ~4.4 cycles), full clip + 3s hold, 1080p30.
# Post -> polished, gif at fps=12 scale=640 (skipped if it exceeds ~40 MB), then
# copy the SILENT polished mp4 (+gif if kept) to the export dir. Does NOT touch
# source_*.mp4 / *_music.mp4.
set -uo pipefail
cd /home/xinmiao/code/GMR
PY=/home/xinmiao/.conda/envs/gmr/bin/python
O=outputs
EXP=outputs/humanoid_retargeting_export
d=kemusan_full
NF=$($PY -c "import pickle;print(len(pickle.load(open('$O/g1_${d}_stage.pkl','rb'))['dof_pos']))")
echo "=== [$d] render v6 long-form: $NF frames $(date +%H:%M:%S) ==="

MUJOCO_GL=egl $PY scripts/group_dance_v5.py --layout v6 \
  --g1_pkl $O/g1_${d}_stage.pkl --h1_pkl $O/h1_${d}.pkl \
  --tienkung_pkl $O/tienkung_${d}.pkl --x2_pkl $O/x2_${d}.pkl \
  --kuavo_pkl $O/kuavo_${d}.pkl --pm01_pkl $O/pm01_${d}.pkl \
  --noetix_n2_pkl $O/noetix_n2_${d}.pkl --h2_pkl $O/h2_${d}.pkl \
  --start_frame 0 --num_frames "$NF" --fps 30 --hold_seconds 3 \
  --cam_cycle_seconds 35 \
  --output $O/group_dance_v5_${d}.mp4 || { echo "RENDER FAIL $d"; exit 1; }

bash scripts/v5_post.sh $O/group_dance_v5_${d}.mp4 $O/group_dance_v5_${d}_polished.mp4 \
  || { echo "POST FAIL $d"; exit 1; }

# GIF: fps=12 scale=640, keep only if <= 40 MB.
ffmpeg -y -loglevel error -i $O/group_dance_v5_${d}_polished.mp4 \
  -vf "fps=12,scale=640:-1" $O/group_dance_v5_${d}.gif
gifbytes=$(stat -c%s $O/group_dance_v5_${d}.gif 2>/dev/null || echo 0)
gifmb=$(( gifbytes / 1048576 ))
echo "[gif] $O/group_dance_v5_${d}.gif = ${gifmb} MB"

cp -f $O/group_dance_v5_${d}_polished.mp4 $EXP/robot_dance_${d}.mp4
if (( gifbytes > 0 && gifbytes <= 41943040 )); then
  cp -f $O/group_dance_v5_${d}.gif $EXP/robot_dance_${d}.gif
  echo "GIF_KEPT ${gifmb}MB"
else
  rm -f $O/group_dance_v5_${d}.gif
  echo "GIF_SKIPPED (${gifmb}MB > 40MB cap)"
fi
echo "=== [$d] DONE $(date +%H:%M:%S) -> $EXP/robot_dance_${d}.mp4 ==="
