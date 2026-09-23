# Benchmark datasets for the dancefleet paper

Status of the three standard datasets we want as citable benchmarks. LAFAN1 (main)
is done and needs no registration; AIST++ and AMASS need a human to register (they
require the user's identity / license agreement) — everything below the fold is the
copy-paste-ready post-approval recipe.

| Dataset | Role | Registration | Status |
|---------|------|--------------|--------|
| LAFAN1 (Ubisoft) | main benchmark, 10 seqs × 12 robots | none (bvh already at `GMR/assets/lafan1/`) | **DONE** — see `results/baseline_v0/LAFAN1_SUMMARY.md` |
| Unitree LAFAN1 Retargeting (G1) | external published baseline **B5** | none (public HF) | **DONE** — `benchmark/unitree_lafan1_g1/`, `results/baseline_v0/unitree_B5_g1.json` |
| AIST++ | dance benchmark (in-the-wild choreography) | **user must register** | doc-only (below) |
| AMASS / DanceDB | optional extra dance mocap | **user must register** | doc-only (below) |

---

## Task 2 record — Unitree LAFAN1 Retargeting Dataset (baseline B5) — DONE

- **Source**: HuggingFace `lvhaidong/LAFAN1_Retargeting_Dataset` (public, no gate). This
  is the widely-cited Unitree-community retarget: Interaction-Mesh + IK numerical
  optimization with end-effector pose + joint position/velocity constraints for
  anti-foot-slip. Kinematics only (their README explicitly notes no dynamics/actuator
  limits — "the robot cannot perfectly execute the retargeted trajectories").
- **Note on the name**: the task referenced `unitreerobotics/LAFAN1_Retargeting_Dataset`.
  That exact repo 401s / no longer exists under the `unitreerobotics` org; the canonical
  public copy is `lvhaidong/...` (dozens of forks exist under the same basename). It ships
  G1, H1, H1_2 only — we use the **G1** portion (matches our fleet's G1 anchor).
- **What we pulled**: 9 of our 10 sequences (their set has no `obstacles` category, so
  `obstacles1_subject2` has no B5 counterpart). ~21 MB total, in `benchmark/unitree_lafan1_g1/`.
- **Format** (verified against our model): 30 FPS, headerless CSV, 36 cols/row =
  `root XYZ (3) | root quat QX QY QZ QW = xyzw (4) | 29 joints (7:36)`. The 29-joint
  order is **byte-identical** to GMR `unitree_g1` `qpos[7:]` (left leg 6, right leg 6,
  waist yaw/roll/pitch, left arm 7, right arm 7), and the quat is already xyzw — so the
  conversion is a straight column split, no remap, no quat swap.
- **Converter**: `benchmark/unitree_csv_to_pkl.py`. **Eval**: `benchmark/unitree_eval.py`
  (converts all 9 + scores with our `metrics.analyze`, model_key `unitree_g1`). Rerun:
  ```bash
  cd benchmark && MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python unitree_eval.py
  ```
- Re-download (if ever needed):
  ```bash
  BASE=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1
  for f in dance1_subject2 dance2_subject4 walk1_subject5 walk3_subject2 run1_subject2 \
           sprint1_subject2 fight1_subject2 fightAndSports1_subject1 jumps1_subject1; do
    curl -sL -o benchmark/unitree_lafan1_g1/$f.csv $BASE/$f.csv; done
  ```

---

## Task 3 — AIST++ (dance benchmark, needs registration)

**Why**: AIST++ is the standard 3D dance-motion benchmark (1,408 sequences, 10 genres,
30 subjects). It gives us in-the-wild choreography with citable provenance, complementing
LAFAN1's mocap. We want the **SMPL motion annotations, NOT the videos/images** (the image
set is 10.1M frames / hundreds of GB — do not download it).

**Registration / license process** (the user must do this — it ties to their identity):
1. Read + agree to the **Terms of Use of the AIST Dance Video Database** (prerequisite,
   linked from the download page). Registration for the underlying AIST DB is via the
   AIST DB site; AIST++ itself is a Google research release under a research license.
2. Go to the download page: <https://google.github.io/aistplusplus_dataset/download.html>.
3. The only file we need is the **motion annotations** archive:
   `aist_plusplus_final.zip` → after unzip, the `motions/` subfolder of `.pkl` files
   (one per sequence, e.g. `gWA_sFM_cAll_d27_mWA5_ch15.pkl`). Also grab `keypoints3d/`
   only if we later want a keypoint-tracking-error ground truth.
   - **Expected size**: motion + keypoint annotations ≈ **1–2 GB zipped** (the heavy
     part of AIST++ is the images, which we skip). Fits the disk budget.
4. API/downloader: `git clone https://github.com/google/aistplusplus_api`; it ships a
   `download.py`/`downloader.py` and loaders. The motion pkls can also be fetched directly
   once the Terms are agreed.

**Conversion path into our pipeline** (SMPL → SMPL-X → GMR → fleet):
AIST++ motion pkls store SMPL (not SMPL-X): keys `smpl_poses` (N, 72) axis-angle,
`smpl_scaling` (1,), `smpl_trans` (N, 3), at **60 FPS**. Our `smpl_to_smplx.py` expects an
`.npz` with `poses`/`betas`/`trans`/`mocap_frame_rate`, so one tiny adapter bridges them:

```python
# aist_pkl_to_smpl_npz.py  (write this post-approval; ~15 lines)
import pickle, numpy as np, sys
d = pickle.load(open(sys.argv[1], "rb"))
poses  = np.asarray(d["smpl_poses"], np.float32)          # (N,72) axis-angle
trans  = np.asarray(d["smpl_trans"], np.float32) / float(d["smpl_scaling"][0])  # to metres
np.savez(sys.argv[2], poses=poses, trans=trans,
         betas=np.zeros(10, np.float32), gender="neutral",
         mocap_frame_rate=60)                              # AIST++ is 60 fps
```
Then the existing chain:
```bash
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python
# 1) SMPL npz -> SMPL-X npz  (pads betas 10->16, splits root_orient/pose_body)
$GMRPY scripts/smpl_to_smplx.py  --input <seq>.npz  --output <seq>_smplx.npz   # (or --src/--tgt dir mode)
# 2) SMPL-X -> G1  (uses ik_configs/smplx_to_g1.json; SMPLX_NEUTRAL.npz already in assets/body_models/smplx/)
MUJOCO_GL=egl $GMRPY scripts/smplx_to_robot.py --smplx_file <seq>_smplx.npz --robot unitree_g1 \
    --save_path outputs/g1_aist_<seq>.pkl
# 3) resample 60->30 fps (LAFAN1/our pipeline is 30 fps end-to-end — decimate every other frame
#    at the pkl stage, NOT via ffmpeg), then the SAME downstream as LAFAN1:
#    prep_web_dance.py --no_trim  ->  g1_pkl_to_csv.py  ->  retarget_{web_dance,new_robots,v4_robots}.sh  ->  metrics
```
**Gotchas to remember**:
- AIST++ is **60 fps**; everything downstream here assumes 30 fps. Decimate the G1 pkl
  (`root_pos/root_rot/dof_pos[::2]`, set `fps=30`) before `prep_web_dance.py`. Do not
  ffmpeg-resample.
- `smpl_scaling` must be divided into `smpl_trans` to get metric translation (AIST++ trans
  is in the scaled SMPL space).
- Verify `load_smplx_file` in `general_motion_retargeting/utils/smpl.py` handles the npz
  (the GVHMR fix pinned `num_betas=16` + zero `expression`; the same model is reused here).
- Pick ~8–12 sequences spanning genres (e.g. break `gBR`, pop `gPO`, house `gHO`, LA-style
  `gLH`, waack `gWA`) for a genre-balanced dance benchmark; use the `_sFM_` (advanced) basic
  choreographies, single-dancer, camera `cAll`.

---

## AMASS / DanceDB (optional extra dance mocap)

**Why**: optional — SMPL-X mocap of professional dancers (DanceDB subset: 20 subjects,
153 sequences, ~3.5 h). Native SMPL-X, so it skips the SMPL→SMPL-X step. Lower priority
than AIST++ (AIST++ is the recognized dance-motion *benchmark*; DanceDB is extra data).

**Registration** (user must do — license agreement tied to identity):
1. Register + log in at <https://amass.is.tue.mpg.de> and accept the AMASS license.
2. On the Download page, grab the **DanceDB** body-data archive in the **SMPL-X G**
   (gender-neutral, SMPL-X) flavor — NOT the SMPL-H flavor (we want SMPL-X to match the GMR
   smplx path). Size: the single DanceDB subset is a few hundred MB.
3. Files are per-sequence `.npz` with keys `poses` (N,165 SMPL-X axis-angle),
   `trans` (N,3), `betas` (16), `mocap_frame_rate` (usually 120).

**Conversion**: DanceDB npz is already SMPL-X, so skip `smpl_to_smplx.py` and go straight to
`smplx_to_robot.py --smplx_file <seq>.npz --robot unitree_g1 ...`, then decimate to 30 fps
(DanceDB is typically 120 fps → take every 4th frame) and run the same LAFAN1 downstream.
`smplx_to_robot.py` reads AMASS-style npz directly via `load_smplx_file` (the format GMR was
built around), so DanceDB needs **no** adapter — only the fps decimation.

---

### Sources
- AIST++ download: <https://google.github.io/aistplusplus_dataset/download.html> ·
  facts/figures: <https://google.github.io/aistplusplus_dataset/factsfigures.html> ·
  API: <https://github.com/google/aistplusplus_api>
- AMASS: <https://amass.is.tue.mpg.de> · DanceDB source: <https://dancedb.eu/main/performances>
- Unitree retarget (B5): <https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset>
