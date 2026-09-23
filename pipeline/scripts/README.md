# scripts/ — index

These are **copies** of the load-bearing scripts (the originals still live and run
in `~/code/GMR/scripts/` and `~/code/GVHMR/_setup_logs/`). They contain **absolute
paths** into those repos and the conda envs, so run them from the original repo
locations (or with GMR/GVHMR/robot_retargeter present at `~/code/…`). Order below
follows the pipeline. Envs: `gvhmr`, `gmr` (render needs `MUJOCO_GL=egl`),
`robot_retargeter` — all under `/home/xinmiao/.conda/envs/`.

| script | purpose | in → out | external deps |
|--------|---------|----------|---------------|
| `run_clip.sh` | one-command GVHMR inference (+optional SMPL render) then headless GMR→G1 retarget | `GVHMR/inputs/dance_clips/<name>.mp4` → `GMR/outputs/g1_<name>.pkl` | GVHMR `tools/demo/demo.py` (`-s` static cam, `GVHMR_NO_RENDER` toggle); calls `gvhmr_to_robot_headless.py`; envs gvhmr+gmr |
| `gvhmr_to_robot_headless.py` | viewer-free GVHMR(SMPLX)→robot retarget; also writes facing sidecar | `--gvhmr_pred_file .../hmr4d_results.pt --robot unitree_g1 --save_path g1_<name>.pkl` → pkl + `g1_<name>.facing.txt` + merged `g1_facing.json` | GMR `general_motion_retargeting` (GMR + patched `utils/smpl.py`); SMPL-X body model in `GMR/assets/body_models/`; `MUJOCO_GL=egl` |
| `prep_web_dance.py` | FK-ground + face-camera yaw + idle-trim a G1 pkl | `--in g1_<name>.pkl --out g1_<name>_stage.pkl` `[--no_trim] [--idle_seconds]` | GMR `ROBOT_XML_DICT` (unitree_g1 model); reference pkl `GMR/outputs/g1_lafan_dance1.pkl`; `MUJOCO_GL=egl` |
| `g1_pkl_to_csv.py` | G1 pkl → ccrp source CSV (direct 36-col slice, asserts 29 dof) | `--pkl g1_<name>_stage.pkl --csv robot_retargeter/dataset/web_dance/<name>_g1.csv` | none beyond numpy. **Flags are `--pkl` / `--csv`** |
| `retarget_web_dance.sh` | ccrp retarget G1 CSV → X2 / H1 / Tienkung, then CSV→pkl | `<name>` → `GMR/outputs/{x2,h1,tienkung}_<name>.pkl` | robot_retargeter `robot_replay.py`+`robot_retarget.py`, `config/robot/*.yaml`; calls `x2_csv_to_pkl.py`; envs robot_retargeter+gmr; `MUJOCO_GL=egl` |
| `retarget_new_robots.sh` | same, for Kuavo / PM01 / Noetix N2 / H2 (v6 additions) | `[dance ...]` → `GMR/outputs/{kuavo,pm01,noetix_n2,h2}_<name>.pkl` | same as above. Run **in parallel** with `retarget_web_dance.sh` (disjoint robots) |
| `x2_csv_to_pkl.py` | ccrp motion CSV → GMR pkl (direct column split; used for ALL robots) | `--csv <robot>.csv --save_path <robot>_<name>.pkl` `[--fps 30]` | numpy only |
| `group_dance_v5.py` | the cinematic troupe render (lit stage + keyframed camera) | `--*_pkl --start_frame --num_frames --fps 30 --hold_seconds --output` `[--layout v4\|v6] [--cam_cycle_seconds] [--track_centroid] [--x2_spread]` | GMR `ROBOT_XML_DICT` (all `*_ccrp` models); imageio/ffmpeg; `MUJOCO_GL=egl` |
| `render_v6.sh` | wrapper: v6 render → `v5_post.sh` → gif → copy to export | `[dance ...]` (default miku kemusan apt shuffle) | calls `group_dance_v5.py` + `v5_post.sh`; expects `g1_<d>_stage.pkl` + all robot pkls in `GMR/outputs/` |
| `render_kemusan_full.sh` | long-form wrapper: full routine, phased 35 s camera cycle, gif skipped if >40 MB | (hardcoded `d=kemusan_full`) | same as `render_v6.sh`; auto-sizes frame count from the g1 pkl |
| `v5_post.sh` | post pass: mild vignette + 2-pass libx264 crf18 (no frame interpolation) | `<in.mp4> <out.mp4>` | ffmpeg |
| `group_dance_boyband.py` | camera-mimic render: behind-formation push-in + 180° orbit reveal; resamples pkls onto an audio time-map | `--a --b --ready_frame --blend_seconds --freeze_end --output` | imports `group_dance_v5.build_scene`; reuses `*_kemusan_full` pkls |
| `_boyband_render_inline.py` | the shipped boyband takeover render (hardcoded `A=0.978 B30=61.06`, `FREEZE_F=2362`, 56.8 s) | none (edit constants) → `group_dance_kemusan_boyband.mp4` | imports `group_dance_v5`; `*_kemusan_full` pkls |
| `_flashmob_render_inline.py` | boyband _2 variant (a=1.0 b=12.989, FREEZE_F=547) — **superseded** | none → `group_dance_kemusan_flashmob.mp4` | imports `group_dance_v5`; `*_kemusan_full` pkls |
| `_flashmob_render_v3.py` | the shipped flash-mob v3 (pan-reveal + freeze; A=1.0 B30=−5.5, FREEZE_F=0, self-extracted motion, 35.6 s) | none → `group_dance_kemusan_flashmob_v3.mp4` | imports `group_dance_v5`; `*_kemusan_flashmob` pkls |
| `_metrics_robot.py` | QA: sync best-lag (root-z, yaw-rate) + torso-tilt vs own mean + root-angle-diff vs G1 | `<robot>.pkl` (compares against `GMR/outputs/g1_lafan_dance1.pkl`) | scipy. Torso gate: mean<15° p95<35°. Root-z lag is NOISE for low-vertical dances |

Notes on the mimic scripts: `group_dance_boyband.py` is the parametrised
(argparse) version; the `_*_inline.py` files are the frozen, edit-the-constants
takeover renders actually used to ship each video. All three embed a copy of the v6
rows-of-4 layout and import `build_scene`/`load_pkl` from `group_dance_v5.py`.
| `_flashmob_render_v4.py` | **CURRENT flagship render**: 12 unique robots (3×4 tiered rows), closer camera (locked dist 10.0→9.2 push-in, el −13) | none (edit constants) → `group_dance_kemusan_flashmob_v4.mp4` | imports `group_dance_v5`; all 12 `*_kemusan_flashmob` pkls |
| `retarget_v4_robots.sh` | ccrp retarget for the 4 v4 additions (booster_t1, limx_oli, pnd_adam, h1_2) | `<dance>` → 4 pkls | same deps as `retarget_new_robots.sh` |

**Known stale bits**: `_flashmob_render_v3.py`'s docstring is the boyband header (code is actually the 35.6s flashmob pan-reveal) and its `min(mf(t), 4591)` clamp is a kemusan_full leftover (harmless for 903-frame motion; v4 uses the correct `MOT_LAST`).
