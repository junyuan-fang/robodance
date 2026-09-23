# Keypoint tracking-error metric (fidelity axis of the Pareto plot)

Date: 2026-07-21. Implements the metric flagged as "not yet implemented" in
`CLAUDE.md`'s experiment matrix. Lives in `benchmark/metrics.py`
(`tracking_error` / `tracking_main` / `resolve_body_ids` /
`list_trackable_bodies`, additive — the existing artifact metrics
(`analyze`, `detect_feet`, etc.) are unchanged). This is the standalone,
reusable version of the ad hoc tracking loss WP2's optimizer
(`curobo/wp2_prototype.py`) computed internally for its own optimization —
see "Validation against WP2's number" below for the cross-check that
confirms the two agree.

## What it computes

`tracking_error(model, data, mot_candidate, mot_reference, keypoints=None)`
loads both trajectories through the SAME `set_pose`/FK path every other
metric in `metrics.py` uses (MuJoCo, `gmr` conda env), computes per-frame
Euclidean position error (cm) for a set of tracked body keypoints, and
reports:

- `mean_cm`, `p50_cm`, `p95_cm`, `max_cm` — over the **fully flattened**
  (frame × keypoint) error array, not a per-frame average first. This
  matches exactly how WP2's own `mean_track_err_mm`/`max_track_err_mm` were
  computed (mean/max over all (link, frame) pairs), so the numbers are
  directly comparable — see the cross-check below.
- `per_keypoint_mean_cm` — per-body breakdown, useful for diagnosing which
  link is driving a bad number (e.g. WP2's round-1 report suspected the
  ankle/foot links specifically).
- p50/p95/max are reported **on purpose, not just mean**: WP2's round-1
  report flagged outlier frames with local tracking error up to ~33cm as a
  suspected contributor to its foot-skate regression — a single mean would
  hide exactly that kind of problem, which already bit a prior teammate.
- The raw `err_cm` array (`[n_frames, n_keypoints]`) is also returned for
  Python callers (e.g. a future Pareto-sweep script) that want the full
  distribution, not just summary stats. It is stripped before JSON output
  (not serializable) — use the Python API directly if you need it.

## Keypoint set: two modes

1. **Default (`keypoints=None`)**: ALL MJCF bodies except decorative
   zero-mass marker bodies (name contains `"sphere"` — the same IK/
   visualization anchor bodies `metrics.py`'s `LEG_ROOT_EXCLUDE` already
   filters out of foot detection, e.g. `hips_sphere`, `neck_sphere` on the
   ccrp-retargeted robots). This is the recommended default for the
   12-robot Pareto sweep: it needs **zero per-robot name knowledge** — FK
   already computes every body's position for free, so there's no need to
   build a "detect the wrists" heuristic analogous to `detect_feet` (which
   would be one more fragile name-matching surface, and this fleet's naming
   conventions already differ per robot/vendor). It generalizes to all 12
   robots unchanged.
2. **Explicit subset (`keypoints=[...]` / `--keypoints` / `--wp2-keypoints`)**:
   restrict to a named list of bodies. `G1_WP2_KEYPOINTS` in `metrics.py` is
   the exact 5-body set WP2's cuRobo tracking cost optimizes against
   (`curobo/spike_convergence.py::TOOL_FRAMES`): `pelvis`,
   `left_wrist_yaw_link`, `right_wrist_yaw_link`, `left_ankle_roll_link`,
   `right_ankle_roll_link`. Use this when you want a number directly
   comparable to WP2's own internal (cuRobo-FK-computed) tracking error, as
   opposed to the broader full-body number.

Both modes give similar but not identical numbers (see sanity checks below)
— pick full-body for the paper's main Pareto x-axis (most standard, no
robot-specific tuning), and the WP2-compatible subset when cross-checking
against a specific optimizer run's own reported number.

## What "reference" means — READ BEFORE PLOTTING THE PARETO X-AXIS

The function takes any two trajectory pkls for the *same robot* — there is
no single canonical "reference" baked in. The two real use cases:

1. **WP2 fidelity check** (what WP2 needs): `candidate` = the
   trajopt-optimized pkl, `reference` = the pre-optimization per-frame-IK
   pkl it was warm-started from and optimized to track (e.g.
   `GMR/outputs/g1_lafan_walk1_stage.pkl`). This answers "how much tracking
   did we trade away for the consistency terms" — exactly what the
   optimizer's own loss targets, so it's an apples-to-apples number.

2. **Baseline-vs-ground-truth check** (B1 vs B3 vs ours, eventual Pareto
   sweep): candidate = any scored pkl. **The original human mocap keypoints
   that fed GMR's IK retarget are NOT wired into this metric.** GMR
   retargets from BVH (LAFAN1) / SMPL-X (AIST++/AMASS) human keypoints via
   a human-joint → robot-body correspondence that lives inside
   `~/code/GMR/general_motion_retargeting/motion_retarget.py`'s IK config,
   not in the output pkl — reusing it here would require a second FK pass
   over a *different* (human) skeleton and a name/joint correspondence
   table, which is a real but separate piece of future work, not attempted
   in this pass.

   **Fallback used here, and what it means for the paper**: treat the B1
   (per-frame IK) pkl's own FK output as "ground truth", since B1 is the
   common ancestor every other baseline (B3, B5, ours) derives from or is
   compared against. **This means the resulting Pareto x-axis reads as
   "fidelity to the per-frame-IK baseline's rendition of the motion", NOT
   "fidelity to the original human performance."** These are different
   claims — label the axis accordingly in the paper (e.g. "tracking error
   vs. per-frame-IK reference", not "vs. ground-truth human motion"). Tracing
   through to true human-mocap fidelity is flagged as future work.

## Sanity checks (this session)

Run against G1 (`unitree_g1`), `gmr` conda env, `MUJOCO_GL=egl`.

**B1 vs itself** (plumbing check — should be exactly 0):

```
candidate = reference = GMR/outputs/g1_lafan_walk1_stage.pkl
-> mean_cm=0.0, p50_cm=0.0, p95_cm=0.0, max_cm=0.0  (every one of 38 keypoints, every frame)
```

Confirms the FK/comparison plumbing isn't silently misaligning frames or
mis-loading models.

**WP2 optimized vs its reference**, both keypoint modes, all 3 validated
LAFAN1 sequences (T = 7840 / 3944 / 7347 for walk1/dance1/fight1):

| seq | mode | mean_cm | p50_cm | p95_cm | max_cm |
|---|---|---|---|---|---|
| walk1  | wp2 5-kp (`--wp2-keypoints`) | 1.025 | 0.712 | 2.778 | 27.741 |
| walk1  | full-body (38 kp, default)   | 0.882 | 0.664 | 2.263 | 29.599 |
| dance1 | wp2 5-kp                     | 1.752 | 1.354 | 4.751 | 21.843 |
| dance1 | full-body (38 kp)            | 1.678 | 1.330 | 4.438 | 25.096 |
| fight1 | wp2 5-kp                     | 1.518 | 1.051 | 4.416 | 32.577 |
| fight1 | full-body (38 kp)            | 1.397 | 1.024 | 3.758 | 34.697 |

**Cross-check against WP2's ad hoc number**: `--wp2-keypoints` mode
reproduces WP2's own internally-reported `mean_track_err_mm` /
`max_track_err_mm` (`results/wp2_v0/opt_result_*.json`,
`notes/wp2_prototype_report.md`) to within floating-point noise, despite
being computed through a completely independent FK path (MuJoCo here vs.
cuRobo's own differentiable FK inside the optimizer):

| seq | this metric (wp2 5-kp) | WP2's own number |
|---|---|---|
| walk1  mean | 10.25 mm | 10.2467 mm |
| walk1  max  | 277.41 mm | 277.4107 mm |
| dance1 mean | 17.52 mm | 17.5213 mm |
| dance1 max  | 218.43 mm | 218.4266 mm |
| fight1 max  | 325.77 mm | ~326 mm (matches the "up to 33cm" outlier-frame figure flagged in `CLAUDE.md`'s WP2 status-log entry) |

This is a strong cross-check: two independent FK implementations
(MuJoCo vs. cuRobo) agree on the same 5-body tracking error to 4+
significant figures, confirming both the metric's implementation and (as a
side effect) that WP2's own internal number was computed correctly.

Result json files from this validation run:
`results/wp2_v0/tracking_sanity_b1_selfcheck.json`,
`results/wp2_v0/tracking_wp2check_{walk1,dance1,fight1}.json`,
`results/wp2_v0/tracking_fullbody_{walk1,dance1,fight1}.json`.

## Usage

**CLI** (standalone, like the other `metrics.py` functions):

```bash
# Full-body default (recommended for the paper's Pareto x-axis)
MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python benchmark/metrics.py tracking \
    --robot unitree_g1 \
    --candidate results/wp2_v0/g1_lafan_walk1_wp2_main_20260721_124755.pkl \
    --reference /home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl \
    --out results/wp2_v0/tracking_walk1.json

# WP2-compatible 5-keypoint subset (cross-check against the optimizer's own number)
MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python benchmark/metrics.py tracking \
    --robot unitree_g1 --wp2-keypoints \
    --candidate results/wp2_v0/g1_lafan_walk1_wp2_main_20260721_124755.pkl \
    --reference /home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl

# Explicit custom keypoint list (any robot in ROSTER)
MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python benchmark/metrics.py tracking \
    --robot unitree_h1 \
    --candidate outputs_b3/h1_walk1_b3.pkl \
    --reference /home/xinmiao/code/GMR/outputs/h1_walk1.pkl \
    --keypoints pelvis,left_ankle_link,right_ankle_link
```

**Python import** (for other scripts — WP2's future rounds, the eventual
Pareto-sweep script):

```python
import pickle
import mujoco as mj
from metrics import load_model, tracking_error, ROSTER, G1_WP2_KEYPOINTS

model_key, _ = ROSTER["unitree_g1"]
model = load_model(model_key)
data = mj.MjData(model)

mot_candidate = pickle.load(open("results/wp2_v0/g1_lafan_walk1_wp2_main_....pkl", "rb"))
mot_reference = pickle.load(open("/home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl", "rb"))

result = tracking_error(model, data, mot_candidate, mot_reference, keypoints=G1_WP2_KEYPOINTS)
print(result["mean_cm"], result["p95_cm"], result["max_cm"])
raw = result["err_cm"]  # numpy [n_frames, n_keypoints], for custom plots/stats
```

## Known limitations

- Frame-count mismatches are handled by truncating to the shared prefix
  (warns loudly, records `frame_count_mismatch` in the output) — this
  assumes both trajectories start at the same t=0, which holds for every
  current use case (WP2 optimizes in place, baselines share the same
  source-clip frame count per `robodance/CLAUDE.md`'s "frame count ==
  source" convention) but would silently misalign a genuinely re-timed
  trajectory. Not currently an issue; flag if that changes.
- Full-body default includes every named link (e.g. `head_mocap`,
  `imu_in_torso` on G1) that isn't a "sphere" marker — these are harmless
  (zero-size sensor/mocap-frame bodies rigidly attached to a real link, so
  their error tracks their parent's) but slightly pad `n_keypoints` beyond
  what a human would call "the keypoints." Not filtered further since they
  don't distort the reported stats (confirmed: full-body and 5-keypoint
  numbers above are close, not wildly different).
- True fidelity-to-human-mocap (rather than fidelity-to-B1) is not
  implemented — see the "ground truth" discussion above.
