# Fleet expansion (2 more robots): tienkung (29dof), unitree_h1_2 (27dof)

Date: 2026-07-21. Direct continuation of `notes/fleet_expand_3robot_report.md`
(unitree_h1/pnd_adam/unitree_h2, "zero blockers") using the exact same
reusable infrastructure (`curobo/fleet_common.py`, `build_robot_config.py`,
`fleet_expand_3robot.py`, `run_fleet_v0.py`, `mujoco_fk_ref_fleet.py` /
`validate_fleet_fk.py`, `null_space_fleet.py`) — no method changes, only
2 new `RobotFleetCfg` entries plus one new gotcha-handling helper (below).
Picks per `notes/fleet_config_audit.md`'s "close alternates" call: **tienkung
(29 DOF)** and **unitree_h1_2 (27 DOF)**.

**Bottom line up front**: **2/2 working**, one real (new, not seen in the
prior 3 robots) engineering gotcha found and fixed for tienkung, zero
blockers for unitree_h1_2 (identical pattern to the prior 3). Same
`pareto_v0` preset, unmodified, transfers again: skate/jerk/root_jerk/
selfcoll all improve substantially vs each robot's own B1 baseline on all 6
(robot, sequence) cells, matching the prior 3 robots' magnitude and
qualitative pattern (fight1 = smallest skate gain, every time). Null-space
ratios: **tienkung 0.928** (29 DOF, essentially matching G1's 29-DOF 0.932),
**unitree_h1_2 0.909** (27 DOF, falls neatly between pnd_adam's 25-DOF 0.891
and the 29-DOF cluster) — both land exactly where the DOF trend predicts.
**Pearson r at n=6 is 0.953**, statistically indistinguishable from the
n=4 value of 0.955 — the 2 new points fit the line, they don't just
coexist with it.

## 1. Per-robot config-build status: 2/2 working

| robot | actuated DOF | status | spheres | collision pairs | sphere-fit quality |
|---|---|---|---|---|---|
| tienkung | 29 | **working** | 510 | 81,854 | mean coverage 0.808, mean protrusion 0.688 |
| unitree_h1_2 | 27 | **working** | 505 | 66,362 | mean coverage 0.889, mean protrusion 0.517 |
| (unitree_g1, ref) | 29 | shipped by NVIDIA | 400 | 55,414 | not measured |
| (prior 3-robot range, ref) | 19-31 | — | 309-500 | 19,663-81,178 | cov 0.885-0.933, prot 0.517-0.692 |

Both counts are in-family: tienkung's 510 spheres / 81,854 pairs is the
highest of the fleet so far, but tienkung also has the most mesh links of
any robot built to date (39, vs unitree_h2's previous high of 34) — sensible
scaling, not a red flag. unitree_h1_2's 505/66,362 sits between pnd_adam
(387/40,109) and unitree_h2 (500/81,178), consistent with its 29 mesh links.
Both fits used the DEFAULT `sphere_density=1.0`, no per-link tuning, same as
the prior 3 — protrusion (0.517-0.688) spans the same range already seen.

### NEW gotcha found: tienkung's URDF has a `<joint type="floating">` root

Unlike ALL 5 previously-built fleet robots (G1's shipped config, h1, h2,
pnd_adam — all either ship a placeholder `base_link` or have a literal
`pelvis` root), tienkung's raw URDF
(`~/code/robot_retargeter/asset/robot/dex_evt/urdf/tiangong2dex_29.urdf`)
already has an extra empty `world` link connected to `pelvis` via
`<joint name="floating_base_joint" type="floating">`. Read directly out of
`curobo/_src/robot/parser/parser_urdf.py` before writing any patch code
(not assumed): the joint-type dispatch there only handles `fixed`,
`revolute`/`continuous`, and `prismatic` — no `floating` case at all. Naively
applying the prior 3 robots' `patch_urdf_add_base_link()` on top of this
(inserting a NEW `base_link` + fixed joint to `pelvis`) would leave `pelvis`
with two incoming joints (the URDF's own unsupported `floating` one AND the
new fixed one) — broken either way.

**Fix**: added `RobotFleetCfg.strip_link` (a dummy-link name to remove,
default `None`) and `build_robot_config.py::strip_dummy_link()`, which
deletes the named `<link>` element and any `<joint>` referencing it (as
parent or child) from a parsed copy of the URDF tree, run BEFORE
`patch_urdf_add_base_link()`. For tienkung, `strip_link="world"` removes the
empty `world` link + `floating_base_joint`, after which tienkung's URDF has
a literal `pelvis` root — identical situation to h1/h2/pnd_adam/h1_2 from
that point on, so the existing base_link-patch + `extra_links` overlay logic
applies unmodified. `unitree_h1_2` needed NO new handling at all: its
`h1_2_handless.urdf` root is a literal `pelvis` (unreferenced `world` link
present but with zero joints pointing at it — a true orphan, not a parser
hazard), exactly the h1/h2/pnd_adam pattern, `strip_link=None`.

Validated end-to-end: `dof = actuated + 6` for both (tienkung: `35=29+6`,
unitree_h1_2: `33=27+6`), confirmed by the build script's own assertion, no
warnings.

### Minor non-blocking observation: a training-loop selfcoll diagnostic red herring

`run_fleet_v0.py`'s own internal `SelfCollisionTerm` counter (the
`selfcoll_frames_before/after` printed during optimization, NOT the
deliverable metric) reported near-100% of frames "colliding" for both new
robots at iteration 0 — starkly different from the prior 3 robots' baselines
(typically single-digit-to-low-double-digit %). Investigated directly (not
assumed benign) by computing raw sphere-pair penetration depths at frame 0:
found exactly ONE spurious sphere pair per robot with tiny (2-4mm)
penetration that is apparently pose-INDEPENDENT (persists across the
sampled frames) — `pelvis <-> shoulder_roll_r_link` for tienkung,
`logo_link <-> pelvis` for unitree_h1_2 — that `compute_collision_matrix`'s
default `num_samples=2000` random-pose calibration didn't classify as
"always colliding" and thus didn't add to the ignore list. This is a
training-diagnostic artifact only: `benchmark/eval_fleet.py`'s actual
MuJoCo-mesh-based `selfcoll_frame_frac` (the number that matters for the
paper, computed via the SAME pipeline as every other robot/baseline) is LOW
and normal for both robots (0.0-2.1%, matching each robot's own B1 baseline
range of 0.0-8.8% — see §3 below), so this does NOT affect any deliverable
number. Attempted a quick fix (rebuild with `num_samples=20000`, 10x) to see
if denser calibration catches the pair; killed after >40 min of GPU time
with no sign of finishing (`compute_collision_matrix` does not scale
linearly with `num_samples` for this fleet) — not worth pursuing further
given the actual eval metric is unaffected. Flagged here for whoever wires
up the remaining fleet robots: don't be alarmed by a near-100%
`selfcoll_frames_before` from the training loop alone; cross-check against
`eval_fleet.py`'s MuJoCo number before concluding anything is broken.

**Where the configs live**: `curobo/robot_configs/{tienkung,unitree_h1_2}.yml`
(project-local, same convention as the prior 3), patched URDFs at
`curobo/robot_configs/urdf_patched/{tienkung,unitree_h1_2}.urdf`.

## 2. Joint-order mapping: verified, not assumed, per robot

Same method as the prior 3 robots, repeated independently for both:

1. **GMR pkl `dof_pos` order**: obtained via `mujoco.MjModel.from_xml_path`
   on each robot's actual retarget MJCF (`tienkung_ccrp` →
   `dex_evt/urdf/tiangong2dex_29.xml`, `h1_2_ccrp` → `h1_2_handless.xml`)
   and reading joint names in `qpos` order. Confirmed 29 non-`floating_base`
   joints for tienkung, 27 for unitree_h1_2 — matches `cfg.dof` exactly (the
   URDF's own non-fixed joint count also matches, 29 and 27 respectively —
   NEITHER new robot has the "URDF joint count != MJCF joint count" subset
   mismatch `fleet_config_audit.md` flagged for h1/h1_2 generically, at
   least not for the `h1_2_handless` variant actually used by the pipeline).
2. **cuRobo's joint order**: read back after each build. Confirms the same
   class of fleet-wide reordering found before — e.g. tienkung's cuRobo order
   groups `[base x6, waist x3, arms x14, legs x12]` while its MJCF `dof_pos`
   order is `[legs x12, waist x3, arms x14]`.
3. **Mapping**: name-based, via the same `pkl_to_q`/`q_to_pkl_fields` as the
   prior 3 robots — no code changes needed, purely data-driven from the new
   `fleet_common.py` entries.
4. **Independent cross-check**: `mujoco_fk_ref_fleet.py` (gmr env) +
   `validate_fleet_fk.py` (curobo env), run across all 5 fleet-expansion
   robots together (re-validates the prior 3 too, cheap). **Result: max
   position error 0.000-0.001mm on both new robots** (70 (link, frame) pairs
   each) — PASS, same near-zero-error result as every robot checked so far.

## 3. Optimization run: `pareto_v0` preset, unmodified, walk1/dance1/fight1

`run_fleet_v0.py --robots tienkung,unitree_h1_2` ran both robots × the
standard 3 sequences (walk1 7840f, dance1 3944f, fight1 7347f), `n_iters=600`,
the SAME `pareto_v0` weights as every other robot in this project — no
per-robot re-tuning. All 6 runs completed in 18.2s total wall-clock, no
NaN/divergence.

### Metrics vs each robot's own B1 baseline

Baseline source: `results/baseline_v0/metrics_lafan_{seq}_20260721_1241.json`
(same file the prior 3-robot report used, already covers all 12 fleet
robots including these 2). Optimized-side source:
`results/fleet_v0/fleet_metrics_2more_20260721.json`, evaluated through
`benchmark/eval_fleet.py` — identical pipeline to every prior baseline/WP2/
fleet number.

| robot | seq | skate Δ% | jerk Δ% | root_jerk Δ% | selfcoll Δ% | track mean/max mm |
|---|---|---|---|---|---|---|
| tienkung | walk1 | **-71.0%** | -81.6% | -81.8% | -66.7% | 6.55 / 292.9 |
| tienkung | dance1 | **-48.2%** | -89.5% | -90.0% | -75.7% | 10.68 / 172.8 |
| tienkung | fight1 | **-18.5%** | -85.7% | -86.3% | -64.3% | 9.99 / 836.1 |
| unitree_h1_2 | walk1 | **-68.8%** | -82.7% | -82.4% | baseline≈0 (0.00%→0.00%) | 7.26 / 213.3 |
| unitree_h1_2 | dance1 | **-54.3%** | -90.4% | -91.1% | -34.9% | 11.87 / 191.3 |
| unitree_h1_2 | fight1 | **-25.3%** | -86.7% | -86.7% | 0.0% (both 0.48%) | 10.97 / 853.8 |

**All 4 artifact metrics replicate the prior 3 robots' pattern closely**:
jerk -82% to -90% (prior: -80% to -89%), root_jerk -82% to -91% (prior: -80%
to -91%), skate -19% to -71% (prior: -21% to -73%, same range), self-
collision large drops where baseline headroom exists. **The same qualitative
signature holds exactly**: fight1 (most dynamic sequence) is the
smallest-improving sequence for skate on BOTH new robots too (tienkung
-18.5%, h1_2 -25.3%, vs their own walk1 -71.0%/-68.8%) — now confirmed on
5/5 fleet-expansion robots, not just 3/3. unitree_h1_2's walk1 selfcoll is a
`0.0%→0.0%` near-zero-baseline case (same caveat class as pnd_adam's in the
prior report — no headroom to show improvement, not a null result for the
method; `has_selfcollision_pairs: True` confirms it's not a disabled-model
artifact).

**Tracking error**: mean 6.6-11.9mm across all 6 cells — on the low end of
both G1's own range (6.3-12.0mm) and the prior 3 robots' range (7-13mm); max
error 173mm-854mm, same outlier-frame phenomenon flagged (not investigated)
in every prior WP2/fleet report. Both sides (fidelity and artifact metrics)
improve together on all 6 cells — no evidence of a fidelity/artifact
trade-off being silently eaten.

## 4. Null-space projection analysis: the headline result, now n=6

`null_space_fleet.py`, run at the SAME `k=0.05` (`pareto_v0`) operating
point, unchanged method, both new robots × all 3 sequences (6 runs).

**Finite-difference verification passed on all 6 runs** (max
`|autograd − finite_diff|` between 0.044mm and 0.112mm, all far under the
1mm threshold, same order as the prior fleet's 0.04-0.16mm) — Jacobian
computation confirmed correct for both new kinematic structures too.

| robot | actuated DOF | walk1 | dance1 | fight1 | mean across 3 seqs |
|---|---|---|---|---|---|
| unitree_h1 | 19 | 0.8158 | 0.8565 | 0.7919 | 0.8214 |
| pnd_adam | 25 | 0.8743 | 0.9253 | 0.8723 | 0.8906 |
| **unitree_h1_2** | **27** | 0.9037 | 0.9445 | 0.8779 | **0.9087** |
| **tienkung** | **29** | 0.9127 | 0.9592 | 0.9126 | **0.9282** |
| unitree_g1 (ref) | 29 | 0.9280 | 0.9549 | 0.9115 | 0.9315 |
| unitree_h2 | 31 | 0.9053 | 0.9544 | 0.8928 | 0.9175 |

Rank/conditioning diagnostics clean on all 6 new runs (0.00% near-rank-
deficient frames, 0.00% high-condition frames, `min_sval` mean 0.044-0.085,
same clean picture as every prior robot) — genuine kinematic-redundancy
effect, not a numerical artifact.

### Read: n=6 strengthens, doesn't just extend, the DOF trend

`(19, 0.8214), (25, 0.8906), (27, 0.9087), (29, 0.9282), (29, 0.9315), (31, 0.9175)`

**Pearson r = 0.953** (n=6) vs **r = 0.955** (n=4, prior report) — essentially
unchanged, meaning the 2 new points don't just coexist with the trend, they
sit almost exactly ON the regression line the first 4 points implied:
- **unitree_h1_2 (27 DOF, 0.9087)** slots in cleanly between pnd_adam
  (25 DOF, 0.8906) and the 29-DOF cluster (0.928-0.932) — interpolates,
  doesn't overlap or invert either neighbor.
- **tienkung (29 DOF, 0.9282)** lands almost exactly on top of G1's own
  29-DOF result (0.9315, delta 0.0033) — the closest same-DOF agreement
  between two DIFFERENT robots seen in this whole series (compare to
  unitree_h2's 31 DOF landing slightly BELOW G1's 29 DOF, 0.9175 vs 0.9315,
  which the prior report flagged as the "topology matters too, not just raw
  DOF" second-order effect). Two robots at the identical 29 actuated-DOF
  count, different kinematic chain topology, produce null-space ratios 3
  hundredths of a point apart — DOF count is clearly still the dominant
  factor, and this specific pair is the strongest same-DOF replication yet.

slope ≈ +0.0092 ratio-points per additional DOF (n=6) vs +0.0088 (n=4,
prior) — also essentially unchanged. **This is the generalization result
the task asked for**: adding 2 more robots (chosen as "close alternates,"
not cherry-picked for a clean answer) neither inflates nor deflates the
correlation — it is now measured on 6 independent robots spanning the
fleet's full 19-31 actuated-DOF range, and the relationship holds.

## 5. Files

- **cuRobo configs**: `curobo/robot_configs/{tienkung,unitree_h1_2}.yml`,
  patched URDFs at `curobo/robot_configs/urdf_patched/{tienkung,unitree_h1_2}.urdf`.
- **Build pipeline** (extended, not replaced): `curobo/build_robot_config.py`
  gained `strip_dummy_link()` + `RobotFleetCfg.strip_link` for tienkung's
  floating-joint gotcha (see §1); `curobo/fleet_common.py` gained the 2 new
  robot entries (dof order, tool frames/keypoints, foot-contact offsets, pkl
  naming — all independently verified per §2/§3, same rigor as the prior 3).
- **Optimization/eval/null-space pipeline**: UNCHANGED — `fleet_expand_3robot.py`,
  `run_fleet_v0.py`, `mujoco_fk_ref_fleet.py`, `validate_fleet_fk.py`,
  `benchmark/eval_fleet.py`, `null_space_fleet.py` all ran against the 2 new
  robots purely via their new `fleet_common.py` entries, zero code changes.
- **Data**: `results/fleet_v0/fleet_manifest_20260721_152544.json` (6-run
  index), `results/fleet_v0/fleet_metrics_2more_20260721.json` (6-row
  metrics table), `results/fleet_v0/{tienkung,unitree_h1_2}/` (optimized
  pkls, `opt_result_*.json`, `null_space_*.json`).

## 6. What's left for the remaining 6 fleet robots

Not attempted this session (out of scope): agibot_x2, pm01 (both Tier 1,
need the `package://` mesh-URI rewrite the audit flagged), booster_t1
(Tier 1, needs the known thigh/calf MJCF collision-geometry bug checked
first), kuavo/noetix_n2/limx_oli (Tier 2, need MJCF→URDF conversion first).
With 6/12 fleet robots now done (h1, h2, pnd_adam, g1, tienkung, h1_2), the
DOF-vs-null-space trend is exactly half-populated for the paper's planned
12-robot morphology regression — the remaining 6 would roughly double n
again, but the r=0.95-at-n=4-and-n=6 stability already makes a reasonably
strong case even without them.
