# robodance — any dance video → 10-robot cinematic troupe

Master guide for a future Claude session (or human). This project turns **one
dance video** into a **cinematic video of a troupe of humanoid robots** performing
the same choreography on a lit stage. It is the consolidated, verified record of a
multi-week project; the load-bearing scripts live in `scripts/` (copies — the
originals still run from `~/code/GMR` and `~/code/GVHMR`, which the paths inside
them assume).

> This directory is an archive/index. The scripts reference absolute paths into
> `~/code/GMR`, `~/code/GVHMR`, and `~/code/robot_retargeter`; run them from those
> original locations (or with those repos present). Nothing here is a git repo —
> do not `git init`.

---

## 1. What exists on disk (the real repos)

| Repo | Purpose | Conda env |
|------|---------|-----------|
| `~/code/GVHMR` | Monocular video → SMPL-X → per-frame human motion (`hmr4d_results.pt`) | `/home/xinmiao/.conda/envs/gvhmr` |
| `~/code/GMR` | Motion retarget to robots + all rendering/compositing | `/home/xinmiao/.conda/envs/gmr` (headless render needs `MUJOCO_GL=egl`) |
| `~/code/robot_retargeter` | ccrp toolkit: G1 csv → every other robot via mink IK | `/home/xinmiao/.conda/envs/robot_retargeter` |

Outputs land in `~/code/GMR/outputs/`; final deliverables in
`~/code/GMR/outputs/humanoid_retargeting_export/`. Source clips are staged in
`~/code/GVHMR/inputs/dance_clips/<name>.mp4`; raw downloads live in
`~/code/GMR/dance_videos/`.

## 2. Architecture map (data flow)

```
dance video (front-facing, full-body, real audio)
   │  trim/crop with ffmpeg → GVHMR/inputs/dance_clips/<name>.mp4  (30 fps)
   ▼
[GVHMR]  run_clip.sh <name> 0
   │  demo.py -s (static cam)          → outputs/demo/<name>/hmr4d_results.pt
   │  gvhmr_to_robot_headless.py       → GMR/outputs/g1_<name>.pkl  (+ facing sidecar)
   ▼
[GMR]  prep_web_dance.py               → g1_<name>_stage.pkl  (ground + face-camera + trim)
   │   g1_pkl_to_csv.py                → robot_retargeter/dataset/web_dance/<name>_g1.csv
   ▼
[ccrp]  retarget_web_dance.sh <name>   → x2/h1/tienkung_<name>.pkl     ┐ run the two
        retarget_new_robots.sh <name>  → kuavo/pm01/noetix_n2/h2_<name>.pkl ┘ in PARALLEL
   ▼
[GMR render]  group_dance_v5.py (or render_v6.sh / mimic scripts)  → group_dance_*.mp4 (silent)
   │   v5_post.sh                      → *_polished.mp4  (vignette + 2-pass x264 crf18)
   ▼
[ffmpeg composite]  silent render + PIP of source clip + music     → robot_dance_<name>_final.mp4
   ▼
[delivery]  scp to Windows box  /  Feishu push via cc-send-safe (zip workaround)
```

Every stage is 30 fps end to end. Never resample — the dance speed is baked into
the frame rate.

## 3. End-to-end command sequence for a NEW dance video

Let `NAME` be the dance slug (e.g. `apt`). Envs are referenced by absolute path so
no `conda activate` is needed.

```bash
GVHMR=/home/xinmiao/code/GVHMR
GMR=/home/xinmiao/code/GMR
RR=/home/xinmiao/code/robot_retargeter
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python

# 0) Prepare the clip: trim to the dance window, force 30 fps. If it is a GROUP
#    video, center-crop so the C位 (target dancer) is the only complete central
#    figure — see skills/multi-person-extraction.md.
ffmpeg -y -i raw.mp4 -ss <start> -to <end> -r 30 -an \
  $GVHMR/inputs/dance_clips/$NAME.mp4       # add -vf "crop=W:H:X:Y" for group clips

# 1) GVHMR inference + headless GMR→G1 retarget (one command; render flag 0 = no SMPL render)
bash $GVHMR/_setup_logs/run_clip.sh $NAME 0
#    → $GMR/outputs/g1_$NAME.pkl  (+ g1_$NAME.facing.txt, merged into g1_facing.json)

# 2) Prep the G1 pkl: FK-grounding + face-camera yaw + idle trim.
#    Use --no_trim for full routines where t=0 must equal motion-frame-0 (PIP/audio sync).
cd $GMR
MUJOCO_GL=egl $GMRPY scripts/prep_web_dance.py \
  --in outputs/g1_$NAME.pkl --out outputs/g1_${NAME}_stage.pkl        # [--no_trim]

# 3) G1 pkl → ccrp source CSV (direct 36-col slice; NOTE the flags are --pkl / --csv)
$GMRPY scripts/g1_pkl_to_csv.py \
  --pkl outputs/g1_${NAME}_stage.pkl \
  --csv $RR/dataset/web_dance/${NAME}_g1.csv

# 4) Fleet retarget — run BOTH scripts in parallel (disjoint robot sets, no collision)
bash $GMR/scripts/retarget_web_dance.sh  $NAME &   # x2, h1, tienkung
bash $GMR/scripts/retarget_new_robots.sh $NAME &   # kuavo, pm01, noetix_n2, h2
wait
#    → outputs/{x2,h1,tienkung,kuavo,pm01,noetix_n2}_$NAME.pkl + h2_$NAME.pkl

# 5) Render. For a short web dance (< ~45 s) the simple path is render_v6.sh, which
#    calls group_dance_v5.py, then v5_post.sh, then makes a gif and copies to export.
#    (Add $NAME to the NF map in render_v6.sh, or let it auto-size from the g1 pkl.)
bash $GMR/scripts/render_v6.sh $NAME
```

Render options (pick one):

- **Default troupe render** — `group_dance_v5.py --layout v6` (10 robots) or
  `--layout v4` (original 6). For clips longer than ~45 s pass
  `--cam_cycle_seconds 35` so the camera tiles a phased establish→dolly→sweep→crane
  cycle instead of one arc (`render_kemusan_full.sh` is the long-form wrapper).
- **Camera-mimic** — to reproduce a specific source video's shot language, adapt
  `group_dance_boyband.py` / `_boyband_render_inline.py` (behind-the-formation
  push-in + 180° orbit reveal) or `_flashmob_render_v3.py` (pan-reveal + freeze
  entrance). See `skills/camera-language.md`.

Final composite (silent render + picture-in-picture source clip + music), 30 fps,
frame-aligned by construction (render frame 0 == source clip t=0):

```bash
# PIP box bottom-right (512x288 16:9, 2px white@0.35 border), fades out over 0.4s
# when the source clip ends and the formation hold begins. Music via -ss on the
# audio input at the verified offset (see skills/delivery.md for per-dance offsets).
ffmpeg -y -i group_dance_v6_${NAME}_polished.mp4 \
  -ss <music_offset> -i <music.mp3> \
  -i $GVHMR/inputs/dance_clips/$NAME.mp4 \
  -filter_complex "[2:v]scale=512:288:force_original_aspect_ratio=decrease,\
pad=512:288:(ow-iw)/2:(oh-ih)/2:0x1a1a1a,drawbox=t=2:color=white@0.35[pip];\
[0:v][pip]overlay=W-w-12:H-h-12:enable='lt(t,<clip_dur>)'[v]" \
  -map "[v]" -map 1:a -c:v libx264 -crf 18 -c:a aac -b:a 192k -shortest \
  outputs/humanoid_retargeting_export/robot_dance_${NAME}_final.mp4
```

## 4. pkl motion format (the interchange contract)

Every motion pkl (G1 and all retargeted robots) is a pickled dict:

| key | shape / type | notes |
|-----|--------------|-------|
| `root_pos` | `(N, 3)` float32 | pelvis/base world XYZ, metres |
| `root_rot` | `(N, 4)` float32 | base orientation quaternion, **xyzw** order |
| `dof_pos`  | `(N, ndof)` float32 | joint angles in the robot MJCF's `qpos[7:]` order |
| `fps`      | int | **MUST be 30** end to end |

- MuJoCo's free-joint quaternion in `qpos[3:7]` is **wxyz** — every script converts
  xyzw↔wxyz at the boundary (`[r[3], r[0], r[1], r[2]]`). Do not store wxyz in the pkl.
- `dof_pos` is a **direct slice** of `qpos[7:]` for that robot's MJCF. The ccrp
  retarget CSVs already emit root pos + xyzw quat + `qpos[7:]` joints, so
  `x2_csv_to_pkl.py` is a straight column split (it is used for **all** robots, not
  just X2, despite the name).

### Per-robot DOF and the `*_ccrp` model rule

| robot | pkl key / short name | ndof | MJCF used (in GMR `assets/`) |
|-------|----------------------|------|------------------------------|
| Unitree G1 | `g1` | 29 | `unitree_g1/g1_mocap_29dof.xml` |
| AgiBot Lingxi X2 | `x2` | 31 | `agibot_x2/x2_ultra.xml` (nq=38) |
| Unitree H1 | `h1` | 19 | `h1_ccrp/mjcf/h1.xml` |
| Tienkung 天工 | `tienkung` | 29 | `tienkung_ccrp/urdf/tiangong2dex_29.xml` |
| Kuavo | `kuavo` | 29 | `kuavo_ccrp/xml/biped_s53.xml` |
| ENGINEAI PM01 | `pm01` | 24 | `pm01_ccrp/xml/serial_pm01_edu.xml` |
| Noetix N2 | `noetix_n2` | 18 | `noetix_n2_ccrp/mjcf/n2_18dof.xml` |
| Unitree H2 | `h2` | 31 | `h2_ccrp/H2.xml` |

**Rule: for every robot that came through ccrp you MUST use the `*_ccrp` MJCF**
(registered in `general_motion_retargeting/params.py` `ROBOT_XML_DICT`), not the
stock `assets/unitree_h1` / `assets/tienkung`. The pkl `dof_pos` column order is
defined by the ccrp retarget MJCF; loading a different model silently scrambles the
joints. G1 is the exception — GMR's `unitree_g1` qpos order is byte-identical to
ccrp's `g1_description`, verified, so `g1_pkl_to_csv.py` needs no remap.

## 5. Quality gates (check before shipping)

1. **Frame count == source.** Every retargeted pkl and the render must have the
   same N as the g1 pkl. A short/long pkl means a retarget or resample bug.
2. **Torso not drunk.** Per-frame torso tilt vs the clip's own mean: **mean < 15°,
   p95 < 35°** (`_metrics_robot.py`). Robots without a strong torso-orientation IK
   anchor tip over to satisfy arm targets.
3. **FK-computed foot grounding — never hardcode a vertical offset.** `prep_web_dance.py`
   FKs the clip through the G1 model, measures the lowest foot **vertex** z over the
   whole clip, and shifts so that minimum kisses the floor (+0.005 m). The upstream
   G1 pkls turn out already grounded; the rumored "GVHMR root z ~0.25 m high" did
   **not** apply. Hardcoding -0.25 would bury the robots.
4. **Ignore root-z cross-correlation lag.** For low-vertical-motion dances the
   root-z best-lag "sync" check in `_metrics_robot.py` is **noise** — do not treat
   it as load-bearing. Rely on frame-count, torso tilt, and visual inspection.
5. **Always extract and visually inspect frames before shipping.** Solo-render the
   G1 pkl (or grab frames from the group render) at 2–3 timestamps and compare
   against the source video. Visual sync is ground truth; automated timing scores
   only narrow the search.

## 6. Skills (hard-won lessons — read the one that matches your problem)

- `skills/multi-person-extraction.md` — GVHMR locks one person; center-crop group
  videos so the C位 is the only complete central figure.
- `skills/timing-alignment.md` — aligning existing motion to a new video; when
  audio alignment is uninformative (repetitive DJ tracks), fall back to motion-activity
  cross-correlation.
- `skills/freeze-and-transitions.md` — never freeze a robot mid-step; pick a planted
  frame and morph into the live timeline.
- `skills/camera-language.md` — translating a source video's 运镜 into MjvCamera
  keyframes (the real keyframe tables from the render scripts).
- `skills/sourcing.md` — hunting usable dance videos (criteria + platform gotchas).
- `skills/delivery.md` — export naming, music offsets, scp/Feishu push.

## 7. The produced videos

7 final deliverables in `~/code/GMR/outputs/humanoid_retargeting_export/`
(`robot_dance_<name>_final.mp4`): 4 short web dances (miku / kemusan 科目三 / apt /
shuffle), the full 科目三 routine (156 s), the wedding-groomsmen boyband remake
(56.8 s), and the suit flash-mob v3 (35.6 s, C位-extracted motion). See `README.md`
for the gallery.

## Gotcha: arm splay in a ccrp retarget = elbow keypoint bound to the wrong body
If a robot's standing pose has arms spread sideways (T-pose-ish) while others hang
naturally, check its `config/robot/<name>.yaml`: the `*_arm` ik_match entry must
point at the robot's TRUE elbow body (the body containing the Elbow_Pitch joint —
verify via `m.jnt_bodyid`), not a wrist/hand link. Real case: booster_t1.yaml bound
the human-elbow target to `left_hand_link` (wrist); fix = rebind robot_links +
ik_match to AL3/AR3, re-retarget (seconds), arms hang correctly. Diagnose with a
frame-0 solo render + joint-vs-limit dump.
