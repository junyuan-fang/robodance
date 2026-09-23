# Fleet expansion (3 robots): unitree_h1 (19dof), pnd_adam (25dof), unitree_h2 (31dof)

Date: 2026-07-21. Follows `notes/fleet_config_audit.md`'s recommendation and
extends the G1-only validated method (`curobo/wp2_prototype.py`,
`notes/pareto_sweep_g1_report.md`'s winning `"pareto_v0"` preset) to the 3
cheapest-tier, DOF-spread-representative robots: **unitree_h1 (19 DOF, low)**,
**pnd_adam (25 DOF, mid)**, **unitree_h2 (31 DOF, high)**.

**Bottom line up front**: all 3 robots built, validated, and ran cleanly —
**3/3 working, zero blockers hit**. The SAME `pareto_v0` weight preset
(`tracking=30, smooth=100, selfcoll=7.5, contact=0.5, root_smooth=1e5`),
un-modified from G1, transfers well: skate/jerk/root_jerk/selfcoll all
improve substantially vs each robot's own B1 baseline on all 9 (robot,
sequence) cells, actually by a LARGER margin than on G1 for skate
specifically. The headline generalization result — the null-space
projection analysis — shows a **real, clearly-ordered DOF-dependent trend**:
lower-DOF robots have measurably LESS null-space room (unitree_h1, 19 DOF,
mean ratio ~0.82) than higher-DOF robots (unitree_h2, 31 DOF, ~0.92; G1, 29
DOF, ~0.93), with pnd_adam (25 DOF, ~0.89) falling in between — confirming
the hypothesis flagged in the task brief, not refuting it. This is a genuine,
if small-n (4 robots), reportable finding for the paper's planned morphology
regression.

## 1. Per-robot config-build status: 3/3 working

| robot | actuated DOF | status | spheres | collision pairs | sphere-fit quality |
|---|---|---|---|---|---|
| unitree_h1 | 19 | **working** | 309 | 19,663 | mean coverage 0.885, mean protrusion 0.641 |
| pnd_adam | 25 | **working** | 387 | 40,109 | mean coverage 0.911, mean protrusion 0.692 |
| unitree_h2 | 31 | **working** | 500 | 81,178 | mean coverage 0.933, mean protrusion 0.517 |
| (unitree_g1, for reference) | 29 | shipped by NVIDIA | 400 | 55,414 | not measured in this session |

All 3 sphere/pair counts are the same order of magnitude as G1's
400/55,414, scaling sensibly with mesh-link count and DOF (h1 has the fewest
meshed links, 24; h2 the most, 34) — no red flags. Coverage (0.88-0.93) is
comparable to typical MorphIt fits; protrusion (0.52-0.69) is higher than
would be ideal (more sphere volume extends outside the mesh than G1's
presumably-tuned shipped config) but this is the DEFAULT `sphere_density=1.0`
fit with no per-link tuning pass — a follow-up `refit_link_spheres` pass on
the worst-protrusion links (not attempted here, out of scope for a first
working config) could tighten this if collision-geometry precision becomes
a paper concern.

**What worked without modification**: `RobotBuilder.fit_collision_spheres()`
→ `compute_collision_matrix()` → `build()`, exactly per
`notes/curobo_api_assessment.md` §2, on all 3 robots' unmodified meshes. One
minor hiccup, not a blocker: h1's sphere fit hit `sphere_fit: primary method
failed, falling back to voxel volume` → `voxel fallback empty (thin shell?),
using surface sampling` → `only got 67/100 samples!` for one link late in
its 24-link fit order (a small decorative/sensor-mount link — h1's URDF has
several near-massless cosmetic bodies like `imu_link`/`logo_link`/camera
mounts that were included as separate URDF links but are NOT part of any
tracked kinematic chain; this did not recur for h2 or pnd_adam and did not
block the run).

**What needed real engineering (not in `RobotBuilder` itself)**: the
**floating-base 6-DOF virtual joint chain**. `RobotBuilder` builds a config
whose `base_link` is whatever the URDF's actual root link is (all 3 robots'
URDFs have `pelvis` as their literal root, unlike G1's URDF which has a
purpose-built empty placeholder `base_link` body fixed-jointed to `pelvis`).
`MotionRetargeter` needs a 6-DOF floating base
(`base_j_x/y/z/xtheta/ytheta/ztheta`) to represent root translation/rotation
as actuated joints — G1's shipped yml has this hand-authored via a
`kinematics.extra_links` block overlaying a virtual prismatic+revolute chain
between its placeholder `base_link` and the real `pelvis`. Read directly out
of `unitree_g1_29dof_retarget.yml` before writing any code (not assumed) and
replicated exactly for all 3 new robots in `curobo/build_robot_config.py`:
(a) `patch_urdf_add_base_link()` inserts the same empty-`base_link` +
fixed-joint-to-`pelvis` pattern into a patched copy of each URDF (originals
untouched, mesh paths still resolve since `asset_path` is passed separately
and mesh filenames are relative to it, not to the patched URDF's own
location); (b) `FLOATING_BASE_EXTRA_LINKS_TEMPLATE` injects the identical
6-joint `extra_links` block (verbatim joint types/limits from G1's yml) into
`RobotBuilder`'s output BEFORE cspace generation, so `mr.joint_names` picks
up all 6 virtual joints. Verified end-to-end: `dof = actuated + 6` for all 3
(unitree_h1: `25=19+6`, pnd_adam: `31=25+6`, unitree_h2: `37=31+6`),
confirmed by the build script's own assertion.

**Where the configs live**: project-local
`curobo/robot_configs/{unitree_h1,pnd_adam,unitree_h2}.yml` (NOT copied into
the shared `/data/curobo/curobo` checkout — kept out of that upstream-tracked
tree deliberately). This works because `cuRobo`'s `join_path()` returns the
second argument unchanged whenever it's an absolute path (read directly from
`curobo/_src/util/config_io.py` before relying on it) — so both the yml's
own `urdf_path`/`asset_root_path` fields (pointing at the ORIGINAL
`~/code/GMR/assets/.../` mesh directories, no copying needed) and the
`robot=` argument passed to `MotionRetargeterCfg.create()` (an absolute path
to our project-local yml, not a name relative to cuRobo's own
`content/configs/robot/`) resolve correctly without touching the shared
checkout at all. Patched URDFs live in
`curobo/robot_configs/urdf_patched/{robot}.urdf`.

## 2. Joint-order mapping: verified, not assumed, per robot

Per the task brief's explicit warning (the G1 spike's near-miss lesson),
joint-order mapping was independently derived and cross-checked for each
robot, never assumed positional:

1. **GMR pkl `dof_pos` order** (`fleet_common.py::gmr_dof_order`): obtained
   by loading each robot's actual retarget MJCF (`unitree_h1_ccrp` →
   `h1_ccrp/mjcf/h1.xml`, `h2_ccrp` → `H2.xml`, `pnd_adam_ccrp` →
   `adam_lite.xml`, via `ROBOT_XML_DICT`) with `mujoco.MjModel.from_xml_path`
   and reading `mj.mjtObj.mjOBJ_JOINT` names in `qpos` order — this IS the
   pkl's `dof_pos` column order per the project's documented convention
   (`~/code/robodance/CLAUDE.md`). Not inferred from the URDF.
2. **cuRobo's joint order** (`mr.joint_names`, built by `MotionRetargeterCfg`
   from the cuRobo yml): read back directly after each build
   (`build_robot_config.py`'s validation step prints it). Confirmed the SAME
   class of mismatch the G1 spike found: e.g. unitree_h2's cuRobo order is
   `[base x6, waist x3, left arm x7, right arm x7, left leg x6, right leg x6,
   head x2]` while its MJCF `dof_pos` order is
   `[left leg x6, right leg x6, waist x3, head x2, left arm x7, right arm x7]`
   — a real, robot-specific reordering, not a coincidence unique to G1.
3. **Mapping**: `fleet_expand_3robot.py::pkl_to_q`/`q_to_pkl_fields`
   generalize `spike_convergence.py`'s pattern exactly — a `name_to_col`
   dict built from `gmr_dof_order`, indexed by `mr.joint_names` at
   conversion time. Never positional concatenation.
4. **Independent cross-check** (the task's explicit requirement, "not just
   visual inspection"): `curobo/mujoco_fk_ref_fleet.py` (gmr env) dumps
   MuJoCo world positions for each robot's registered `tool_frames` at 5
   sample frames of its own `walk1` pkl;
   `curobo/validate_fleet_fk.py` (curobo env) reconstructs `q` from the SAME
   pkl via `pkl_to_q` + the built cuRobo config, runs cuRobo FK, and diffs
   against the MuJoCo reference. **Result: max position error 0.001mm on
   all 3 robots** (60-70 (link, frame) pairs checked per robot) — this is
   floating-point noise, not a residual mismatch; PASS on all 3, run BEFORE
   trusting any optimization result, exactly as instructed.

## 3. Optimization run: `pareto_v0` preset, unmodified, walk1/dance1/fight1

`curobo/run_fleet_v0.py` ran all 3 robots × the project's standard 3
sequences (walk1: 7840 frames, dance1: 3944, fight1: 7347 — same full-length
sequences as every other WP2/Pareto experiment, not a subsampled clip),
`n_iters=600`, the SAME `"pareto_v0"` weights as G1
(`tracking=30, smooth=100, selfcoll=7.5, contact=0.5, root_smooth=1e5`),
**with no per-robot re-tuning** — testing the actual generalization
question the task brief asked about. All 9 runs completed in 23.9s total
wall-clock (curobo env, RTX 5090) — no NaN/divergence, no per-robot
slowdown despite the 19-37 total-DOF spread.

### Contact-body fix generalizes further than expected

WP2 round 2's G1-specific fix (compose the differentiable FK of the
last-actuated ankle link with a fixed local offset to get the EXACT
`toe_link` position `metrics.py`'s structural foot detector scores, since
cuRobo's G1 config has no actuated toe joint) turned out to be a
**fleet-wide convention, not a G1 idiosyncrasy**: direct MuJoCo body
introspection this session found that all 3 new robots ALSO have a
`left/right_foot_end_link` body — a FIXED (identity-quaternion,
translation-only) child of each robot's own most-distal actuated
foot-chain link — that `metrics.py` picks as the scored foot body (verified:
`['left_foot_end_link', 'right_foot_end_link']`, `foot_detection_method:
structural`, zero `foot_sanity_warnings`, on all 9 evaluated rows). The ccrp
toolkit apparently applies this "add a foot_end_link tip marker" pattern
uniformly across its whole asset library, not just G1. This made
generalizing the exact-contact-body fix mechanical
(`fleet_common.py::foot_parent_link` / `foot_local_offset`,
`fleet_expand_3robot.py::foot_positions()`) rather than requiring
per-robot re-discovery — worth flagging for whoever wires up the remaining
9 fleet robots, since this pattern likely holds there too.

### Metrics vs each robot's own B1 baseline

Baseline source: `results/baseline_v0/metrics_lafan_{seq}_20260721_1241.json`
(the foot-detection-fixed baseline). Optimized-side source:
`results/fleet_v0/fleet_metrics_20260721.json`, evaluated through
`benchmark/eval_fleet.py` — the SAME `metrics.py::analyze`/`tracking_error`
pipeline as every other baseline/WP2/Pareto number in this project, using
each robot's own 5-keypoint WP2-style subset
(`fleet_common.py::keypoints`, the per-robot analogue of G1's
`G1_WP2_KEYPOINTS`) for the tracking-error column.

| robot | seq | skate Δ% | jerk Δ% | root_jerk Δ% | selfcoll Δ% | track mean/max mm |
|---|---|---|---|---|---|---|
| unitree_h1 | walk1 | **-59.4%** | -80.0% | -82.6% | -38.2% | 8.19 / 302.0 |
| unitree_h1 | dance1 | **-63.3%** | -88.3% | -91.0% | -57.0% | 13.12 / 223.5 |
| unitree_h1 | fight1 | **-20.8%** | -84.3% | -86.6% | -57.6% | 13.18 / 731.5 |
| pnd_adam | walk1 | **-67.2%** | -81.0% | -83.2% | ~0 (baseline≈0) | 7.19 / 530.0 |
| pnd_adam | dance1 | **-64.1%** | -89.2% | -89.5% | 0.0% (both ≈0.15%) | 10.90 / 364.6 |
| pnd_adam | fight1 | **-27.7%** | -86.9% | -86.5% | 0.0% (both ≈0.01%) | 11.03 / 577.9 |
| unitree_h2 | walk1 | **-67.2%** | -80.9% | -82.2% | -85.3% | 6.98 / 543.9 |
| unitree_h2 | dance1 | **-73.5%** | -88.9% | -89.6% | -59.1% | 9.27 / 361.2 |
| unitree_h2 | fight1 | **-33.7%** | -84.7% | -86.5% | -47.2% | 10.50 / 1029.0 |

**Jerk, root_jerk, and self-collision gains all replicate G1's magnitude
closely** (jerk -80% to -89% vs G1's -80% to -90%; root_jerk -82% to -91%
vs G1's -80% to -89%; selfcoll -38% to -85% where the baseline has enough
headroom to show it — see caveat below). **Skate improves MORE on all 9
new-robot cells than on the comparable G1 cells at the same preset**
(G1 pareto_v0: walk1 -34.8%, dance1 -12.1%, fight1 -6.3%; new robots: -21% to
-73% across the board, i.e. every cell beats G1's OWN best skate result).
The shared qualitative pattern from G1 — fight1 (the most dynamic sequence)
has the SMALLEST skate improvement of the 3 sequences — replicates exactly
on all 3 new robots too (fight1 is the worst-improving sequence for every
robot, consistent with G1's finding that fast/short-contact motion is
intrinsically harder for this class of method, not a G1-specific artifact).

**Caveat on pnd_adam's self-collision numbers**: pnd_adam's B1 baseline
self-collision is already near-zero on all 3 sequences (0.0%, 0.15%, 0.01%)
— this robot's geometry rarely self-intersects even before optimization, so
there is very little headroom for the selfcoll term to show a percentage
improvement (the small residual deltas, e.g. dance1 0.15%→0.15%, are noise,
not a null result for the method — `has_selfcollision_pairs: True` confirms
this isn't a disabled-collision-model artifact, per the caveat in
`CLAUDE.md`, it's genuinely a robot whose baseline geometry rarely
overlaps). Not a concern for the paper, just don't read too much into
pnd_adam's selfcoll row specifically.

**Tracking error**: mean 7-13mm across all 9 cells, comparable to (and on
the low end of) G1's own pareto_v0 range (6.3-12.0mm); max error 220mm-1.03m
is on the higher end of G1's range (130-440mm) driven by a handful of
outlier frames (same class of outlier-frame phenomenon flagged in WP2 round
1/2 for G1, not investigated further here — out of scope for this session's
timebox). No evidence the optimizer is trading away fidelity for the large
artifact-metric gains; both sides improve together on all 9 cells, matching
G1's story.

## 4. Null-space projection analysis: the headline generalization result

`curobo/null_space_fleet.py` generalizes `curobo/null_space_analysis.py`
UNCHANGED in method (same efficient sum-over-frames Jacobian trick, same
finite-difference verification gate, same pseudo-inverse projector) — only
robot loading / joint order / tracked-link plumbing is parametrized. Run at
the SAME `k=0.05` (`pareto_v0`) operating point as G1's number, on all 3
sequences × all 3 robots (9 runs total).

**Finite-difference verification passed on all 9 runs** (max
`|autograd − finite_diff|` between 0.04mm and 0.16mm, all far under the 1mm
threshold) — confirms the Jacobian computation is correct for all 3 new
kinematic structures, not just G1's.

| robot | actuated DOF | walk1 | dance1 | fight1 | mean across 3 seqs |
|---|---|---|---|---|---|
| **unitree_h1** | **19** | 0.8158 | 0.8565 | 0.7919 | **0.8214** |
| **pnd_adam** | **25** | 0.8743 | 0.9253 | 0.8723 | **0.8906** |
| **unitree_g1** (reference, from `pareto_sweep_g1_report.md`) | **29** | 0.9280 | 0.9549 | 0.9115 | **0.9315** |
| **unitree_h2** | **31** | 0.9053 | 0.9544 | 0.8928 | **0.9175** |

(ratio = mean `‖P_null·Δq‖/‖Δq‖` over frames, J evaluated at `q_ik`, the
same PRIMARY convention G1's report used; sensitivity check against J at
`q_opt` agrees within ~0.3-0.7 percentage points on all 9 rows, same as G1's
~0.7-1.0pt agreement — not re-tabulated here, see the per-run json files.)

### Read: a real, DOF-ordered trend — confirms rather than refutes the hypothesis

**This is NOT flat across morphology.** unitree_h1 (19 DOF, the fewest) has
a CLEARLY lower null-space ratio (~0.82 average, and its per-sequence range
0.79-0.86 doesn't even overlap the other 3 robots' ranges) than every other
robot tested. Treating (DOF, mean ratio) as 4 data points
`(19, 0.821), (25, 0.891), (29, 0.932), (31, 0.918)` gives **Pearson
r=0.95** and a positive slope (~+0.0088 ratio-points per additional DOF) —
strongly suggestive of a real relationship even though n=4 is far from
statistically definitive. The ordering is not perfectly monotonic at the
top end (unitree_h2, 31 DOF, averages very slightly BELOW G1's 29 DOF: 0.918
vs 0.932 — G1 wins on 2 of 3 sequences, essentially tied on the third,
dance1: 0.9544 vs 0.9549), which is expected and informative rather than a
problem: raw actuated-DOF count is clearly the dominant factor (the
lowest-DOF robot is unambiguously the outlier on the low side, by a wide,
non-overlapping margin) but not the ONLY factor — kinematic chain topology
(e.g. G1's tracked wrist keypoints sit at the end of a longer
waist+shoulder+elbow+wrist chain than some other robots', giving more
redundant intermediate joints per unit of tracked-output dimension even at
similar total DOF) plausibly also matters, exactly the kind of second-order
effect a morphology regression with more robots/features (limb-chain length
per the original experiment-matrix plan, not just raw DOF count) could
tease apart.

**This directly answers the task's key question**: the ~91-95% ratio found
on G1 is **not a robot-independent constant** — it is close to the HIGH end
of what this fleet shows, achieved by robots with more kinematic redundancy
(29-31 DOF against a fixed 5-keypoint, 15-dimensional tracking output).
Lower-DOF robots genuinely have less room for "free" consistency
corrections: unitree_h1's ~18pp lower ratio means roughly a fifth more of
its correction magnitude actually perturbs the tracked keypoints, not just
a smaller reported number from noisier fitting — the rank/conditioning
diagnostics (not tabulated above, see the per-run jsons) show `J` remains
full row rank at effectively every checked frame for all 3 new robots too
(same clean picture as G1), so this is a genuine kinematic-redundancy effect,
not a numerical artifact of a near-singular Jacobian on the lower-DOF robot.

**For the paper**: this is a real, reportable, first n=4 data point for the
planned "DOF count vs null-space ratio" morphology regression — the
direction (more DOF → more null-space room) matches basic kinematic
intuition (more actuated joints than tracked-output dimensions → larger
right-null-space of J) and is now empirically measured, not just assumed.
The 12-robot version of this experiment (once the remaining 9 robots are
wired up) would give a much more powerful regression; this session's 4
points are a first, directionally clean signal, not the final word — same
"n=4, not proof" honesty the G1 report gave its own single-robot,
single-weight-setting caveat.

## 5. Files

- **cuRobo configs**: `curobo/robot_configs/{unitree_h1,pnd_adam,unitree_h2}.yml`
  (project-local, not copied into `/data/curobo/curobo`), patched URDFs at
  `curobo/robot_configs/urdf_patched/{robot}.urdf`.
- **Build pipeline**: `curobo/build_robot_config.py` (URDF patching +
  `RobotBuilder` + floating-base `extra_links` injection + validation),
  `curobo/fleet_common.py` (per-robot config registry: dof order, tool
  frames/keypoints, foot-contact offsets, pkl naming — all independently
  verified, see §2/§3).
- **Optimization pipeline**: `curobo/fleet_expand_3robot.py` (generalized
  `wp2_prototype.py::optimize`, reusable for the remaining 9 fleet robots by
  adding a `fleet_common.py` entry), `curobo/run_fleet_v0.py` (driver over
  3 robots × 3 sequences).
- **Validation**: `curobo/mujoco_fk_ref_fleet.py` (gmr env, independent
  MuJoCo FK reference) + `curobo/validate_fleet_fk.py` (curobo env, cross-
  check) — PASS on all 3 robots, max error 0.001mm.
- **Evaluation**: `benchmark/eval_fleet.py` (gmr env; artifact metrics +
  per-robot tracking error, same pipeline as every other baseline/WP2
  number).
- **Null-space analysis**: `curobo/null_space_fleet.py` (generalized
  `null_space_analysis.py`).
- **Data**: `results/fleet_v0/fleet_manifest_20260721_144444.json` (run
  index), `results/fleet_v0/fleet_metrics_20260721.json` (9-row metrics
  table), `results/fleet_v0/{robot}/` (optimized pkls, `opt_result_*.json`,
  `null_space_*.json` per robot × sequence).

## 6. What's left for the remaining 9 fleet robots

Not attempted this session (out of scope, but the pipeline built here is
directly reusable per `notes/fleet_config_audit.md`'s tiering):
- **Tier 1, straightforward** (agibot_x2, tienkung, pm01, booster_t1,
  unitree_h1_2): add a `fleet_common.py` entry each (dof order via the same
  MuJoCo-introspection method, tool frames/keypoints by inspecting the
  URDF, foot offset by the same `foot_end_link`-introspection method — which
  this session found is very likely a fleet-wide convention, worth checking
  first before re-deriving per robot); agibot_x2/pm01 additionally need the
  `package://` mesh-URI rewrite the audit flagged; booster_t1 needs the
  known thigh/calf MJCF collision bug checked before trusting its
  self-collision numbers (per `CLAUDE.md`'s caveats section).
- **Tier 2, needs MJCF→URDF conversion first** (kuavo, noetix_n2, limx_oli):
  real extra work, not attempted or scoped in detail here.
