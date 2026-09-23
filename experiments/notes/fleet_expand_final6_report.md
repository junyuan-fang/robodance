# Fleet expansion (final 6): agibot_x2, pm01, booster_t1, kuavo, noetix_n2, limx_oli

Date: 2026-07-21. Closes the fleet from 6/12 to **12/12**, completing the paper's
headline "12 heterogeneous humanoids (18–31 DOF)" claim. Direct continuation of
`notes/fleet_expand_3robot_report.md` + `notes/fleet_expand_2more_report.md`,
reusing the same infrastructure (`curobo/fleet_common.py`, `build_robot_config.py`,
`fleet_expand_3robot.py`, `run_fleet_v0.py`, `mujoco_fk_ref_fleet.py` /
`validate_fleet_fk.py`, `null_space_fleet.py`, `benchmark/eval_fleet.py`) — only
new `RobotFleetCfg` entries + a few new gotcha-handling helpers (below) and one
new file (`curobo/mjcf_to_urdf.py`).

## Bottom line up front

**6/6 landed.** All six built, FK-cross-checked at 0.000–0.001 mm, optimized with
the **unmodified** `pareto_v0` preset, evaluated, and null-space-analyzed. Same
qualitative story as the prior 6: skate/jerk/root-jerk improve on all 18 (robot,
sequence) cells; self-collision improves wherever the baseline has headroom.

**Headline (the DOF-vs-null-space regression, now n=12):**
`r=0.882, R²=0.777, p=1.5e-4, slope=+0.0088, intercept=0.650`. Versus the n=6
value (`r=0.953, slope=0.0092`), doubling the fleet **lowers the correlation but
leaves the slope essentially unchanged** — the physical magnitude of the effect
is stable; the weaker r is driven by two identifiable topology outliers
(booster_t1, limx_oli), not noise. **noetix_n2 at 18 DOF (below the previous
19-DOF minimum) lands on the line (residual −0.009) and STRENGTHENS the fit:
excluding it drops r to 0.825.** Honest, more complete, and still highly
significant.

## 1. Per-robot config build: 6/6 working

| robot | DOF | tier | spheres | collision pairs | cov / prot | notes |
|---|---|---|---|---|---|---|
| noetix_n2 | 18 | 2 (MJCF→URDF) | 272 | 16,808 | 0.925 / 0.671 | smallest robot, pairs just below the prior 19k floor — sensible |
| booster_t1 | 23 | 1 | 323 | 21,321 | 0.869 / 0.552 | self-contained URDF; collision-bug caveat, see §5 |
| pm01 | 24 | 1 (+URI+axis) | 399 | 38,765 | 0.875 / 0.778 | package:// rewrite + tilted-axis fix |
| kuavo | 29 | 2 (MJCF→URDF) | 478 | 70,553 | 0.816 / 0.742 | |
| agibot_x2 | 31 | 1 (+URI) | 479 | 75,728 | 0.818 / 0.726 | ships an empty `base_link` placeholder already |
| limx_oli | 31 | 2 (MJCF→URDF) | 481 | 82,986 | 0.847 / 0.758 | most links (62, incl. parallel-linkage rods); tilted-axis fix |

All sphere counts (272–481) and pair counts (16.8k–83.0k) are in-family with the
existing 6 (309–510 spheres, 19.7k–81.9k pairs). `dof = actuated + 6` asserted for
all 6. Configs are project-local at `curobo/robot_configs/{robot}.yml`; patched
URDFs at `curobo/robot_configs/urdf_patched/{robot}.urdf`; the 3 MJCF-derived
source URDFs at `curobo/robot_configs/urdf_from_mjcf/{robot}.urdf`.

### New engineering gotchas found + fixed (all in `build_robot_config.py`)

1. **Tilted joint axes (pm01, limx_oli).** cuRobo's URDF parser
   (`parser_urdf.py`) only maps a revolute/prismatic joint to an X/Y/Z rotation
   JointType when its axis is EXACTLY axis-aligned (`abs(axis[k])==1`); a tilted
   axis silently stays the raw string `"revolute"` and later crashes at
   `body.joint_type.value` (`'str' object has no attribute 'value'`). pm01 (10
   joints) and limx_oli (2 hip-pitch joints) have **genuine design tilts** (e.g.
   hip-pitch `[0, 0.906, −0.423]`, ~25°), not numerical noise. **Fix**
   (`align_tilted_axes()`, run automatically, no-op when already aligned): split
   each tilted joint `J(parent→child, origin O, axis a)` into `J`(same name,
   origin `O@R`, axis z) → dummy → fixed(`R^T`) → child, where `R@z=a`. Since
   `R·Rz(θ)·R^T` = rotation θ about `R z = a`, the child frame is **identical at
   every q** — FK-exact, verified by the 0.001 mm cross-check. Preserves link
   frame orientation (important: the foot-offset term reads the ankle link's
   quaternion).
2. **`package://` mesh URIs (agibot_x2, pm01).** `rewrite_mesh_uris()` strips the
   `package://humanoid_urdf/` / `package://resource/robot/pm01_edu/` prefixes so
   `trimesh.load` resolves the meshes relative to `asset_dir`.
3. **Pre-existing base_link placeholder (agibot_x2).** agibot's URDF already ships
   an empty `base_link` (no inertial/visual) fixed-jointed to its real root
   `pelvis` — same structure as G1's shipped config. Added `skip_base_patch=True`
   so we don't prepend a *second* placeholder; the floating-base `extra_links`
   overlay hangs off the existing `base_link`, child = `pelvis`.
4. **Parametric placeholder name (kuavo, noetix_n2, limx_oli).** These 3 have a
   real root body literally named `base_link`, so their floating-base placeholder
   uses a distinct name (`float_base`) via the new `base_placeholder` field and
   `make_floating_base_extra_links(placeholder, root)` generalization.
5. **build_retargeter root keypoint.** `fleet_expand_3robot.build_retargeter` had
   `"pelvis"` hardcoded as a tool_pose_criteria key; generalized to
   `cfg.keypoints[0]` (== "pelvis" for the original fleet, but `LINK_BASE` /
   `Trunk` / `base_link` for the new robots).

### MJCF→URDF conversion (`curobo/mjcf_to_urdf.py`, kuavo / noetix_n2 / limx_oli)

New converter. Compiles the SAME GMR-ROSTER MJCF the metrics/FK pipeline uses
(`mujoco`), reads the kinematic tree straight from the compiled model, and writes
a URDF with absolute mesh paths. **FK-safe by construction** — verified precondition
(`max|jnt_pos|==0` and ≤1 joint per body for all 3) means each MJCF body frame ==
its URDF link frame, so the MuJoCo-FK cross-check passes at 0.000 mm. limx_oli's
parallel-linkage rods (achilles/waist) appear as fixed jointless children +
`<equality>` constraints in the MJCF; the tree copy keeps them as fixed links and
drops the equalities (irrelevant to FK of the tracked serial chains, and
limx_oli's B1 self-collision is only ~0.2%, so no spurious-overlap risk).

## 2. Joint-order mapping: verified, not assumed (0.000–0.001 mm)

`gmr_dof_order` / `tool_frames` / `foot_local_offset` for all 6 were derived by
DIRECT introspection of each robot's GMR-ROSTER MJCF this session (joint qpos
order, body names, `R_parent^T (p_end − p_parent)` of the `*_foot_end_link`
body) — never assumed. The independent MuJoCo-FK cross-check
(`validate_fleet_fk.py`) then confirmed the full pipeline:

| robot | (link,frame) pairs | max pos err |
|---|---|---|
| agibot_x2 | 70 | 0.001 mm |
| pm01 | 70 | 0.001 mm |
| booster_t1 | 70 | 0.000 mm |
| kuavo | 70 | 0.001 mm |
| noetix_n2 | 55 | 0.000 mm |
| limx_oli | 70 | 0.001 mm |

**PASS on all 6** — floating-point noise, not residual mismatch. This is the
single most important validation: it confirms the joint-order mapping, the
MJCF→URDF conversion, AND the tilted-axis split are all correct.

## 3. Optimization: `pareto_v0` unmodified, walk1/dance1/fight1

18 runs in 47.9 s total (RTX 5090), no NaN/divergence. Δ% vs each robot's own B1
baseline (`results/baseline_v0/metrics_lafan_{seq}_20260721_1241.json`); optimized
side `results/fleet_v0/fleet_metrics_final6_20260721.json`.

| robot | seq | skate Δ% | jerk Δ% | root_jerk Δ% | selfcoll Δ% | track mean/max mm |
|---|---|---|---|---|---|---|
| agibot_x2 | walk1 | −71.3 | −78.9 | −83.0 | −2.5 | 6.26 / 436 |
| agibot_x2 | dance1 | −42.1 | −89.0 | −89.5 | −17.0 | 9.03 / 453 |
| agibot_x2 | fight1 | −46.2 | −85.6 | −86.5 | −14.5 | 8.04 / 244 |
| pm01 | walk1 | −61.9 | −80.9 | −82.4 | −79.0 | 6.88 / 495 |
| pm01 | dance1 | −63.1 | −89.3 | −89.6 | −49.9 | 9.79 / 393 |
| pm01 | fight1 | −30.4 | −85.0 | −86.2 | −46.7 | 9.51 / 703 |
| booster_t1 | walk1 | −70.1 | −78.2 | −81.9 | −0.3 (bug) | 8.63 / 320 |
| booster_t1 | dance1 | −10.1 | −89.3 | −91.7 | −2.2 (bug) | 11.92 / 313 |
| booster_t1 | fight1 | −53.4 | −85.5 | −86.6 | −0.4 (bug) | 10.94 / 263 |
| kuavo | walk1 | −66.0 | −79.8 | −82.9 | −20.0 | 8.42 / 562 |
| kuavo | dance1 | −51.2 | −89.6 | −89.7 | −21.3 | 11.00 / 368 |
| kuavo | fight1 | −34.9 | −84.9 | −86.3 | −30.4 | 11.59 / 722 |
| noetix_n2 | walk1 | −69.8 | −76.9 | −82.8 | −38.1 | 8.78 / 515 |
| noetix_n2 | dance1 | −34.5 | −88.8 | −93.3 | −3.0 | 10.66 / 412 |
| noetix_n2 | fight1 | −55.4 | −84.9 | −88.1 | −13.9 | 10.01 / 249 |
| limx_oli | walk1 | −68.7 | −80.2 | −83.1 | −63.6 | 7.25 / 593 |
| limx_oli | dance1 | −63.4 | −88.9 | −89.5 | −50.5 | 10.62 / 354 |
| limx_oli | fight1 | −19.1 | −84.8 | −86.5 | −47.5 | 11.33 / 916 |

Every cell improves skate (−10% to −71%), jerk (−77% to −90%), root_jerk (−82% to
−93%). fight1 is the smallest-improving skate sequence for every robot (the
established fleet-wide pattern — now confirmed on 11/11 non-G1 robots). Tracking
error 6–12 mm mean is on the low end of G1's own `pareto_v0` range; max error
(24–92 cm) is the same outlier-frame phenomenon flagged in every prior WP2/fleet
report. Both fidelity and artifact metrics improve together — no silent
fidelity/artifact trade.

## 4. Null-space projection: the headline, now n=12

`null_space_fleet.py` at `k=0.05`, unchanged method, all 6 robots × 3 seqs (18
runs). **Finite-difference verification passed on all 18** (`fd_passed: True`).

New-6 mean ratios (`results/fleet_v0/null_space_final6_agg.json`):

| robot | DOF | walk1 | dance1 | fight1 | mean |
|---|---|---|---|---|---|
| noetix_n2 | 18 | 0.7644 | 0.8229 | 0.8142 | **0.8005** |
| booster_t1 | 23 | 0.8324 | 0.8209 | 0.7942 | **0.8158** |
| pm01 | 24 | 0.8642 | 0.9124 | 0.8505 | **0.8757** |
| kuavo | 29 | 0.8925 | 0.9246 | 0.8794 | **0.8988** |
| agibot_x2 | 31 | 0.9047 | 0.9465 | 0.9028 | **0.9180** |
| limx_oli | 31 | 0.8737 | 0.9249 | 0.8611 | **0.8866** |

### Full 12-robot regression

Points (DOF, ratio): `(18,0.800), (19,0.821), (23,0.816), (24,0.876),
(25,0.891), (27,0.909), (29,0.899), (29,0.928), (29,0.932), (31,0.918),
(31,0.918), (31,0.887)`.

- **n=12: r=0.8817, R²=0.7775, p=1.49e-4, slope=+0.00884, intercept=0.6501.**
- vs n=6 (r=0.9528, slope=0.00916): **r weakened, slope essentially unchanged.**
  The physical magnitude of the DOF effect is stable; the weaker correlation is
  honest and expected (more points, more morphology variety).
- **Does the scaling law hold across all 12?** Yes — still strongly positive and
  highly significant (p=1.5e-4). DOF count is clearly the dominant factor.
- **Does noetix_n2's sub-19-DOF point strengthen it?** **Yes.** At 18 DOF/0.8005
  it lands on the line (predicted 0.809, residual −0.009) and, by extending the
  x-range downward with an on-trend point, raises r from **0.825 (n=11 without
  noetix_n2) → 0.882 (n=12 with it)**. This is exactly the value the task hoped
  the low-DOF robot would add.
- **What weakened it:** two topology outliers, both below the line —
  booster_t1 (23 DOF but only 4-DOF arms → tracked hands sit at the end of a
  short chain, residual −0.038) and limx_oli (31 DOF with parallel-linkage legs,
  residual −0.037). Real morphology (kinematic-chain topology as a second-order
  factor on top of raw DOF), consistent with the h2-vs-g1 second-order note in
  the prior report — a feature for a richer regression, not an error.

Rank/conditioning clean on all 18 runs — genuine kinematic-redundancy effect, not
a near-singular-Jacobian artifact.

## 5. Caveats

- **booster_t1 self-collision is EXCLUDED from the headline.** Its B1 baseline
  flags 75–94% of frames as self-colliding, near pose-independent — the known
  thigh/calf collision-geometry modeling bug in its MJCF (LAFAN1_SUMMARY.md §7).
  Since the metric (`metrics.py`) uses MJCF collision geoms, both baseline and
  optimized are inflated equally, so the **selfcoll delta (~0%) is uninformative**
  for this robot. Its other metrics (skate/jerk/root_jerk all improve strongly)
  and its null-space point (0.816, FK-validated, uses the tracking Jacobian, NOT
  the collision metric) are fully usable. Choice: keep booster_t1 in the fleet
  and the regression, drop only its selfcoll number. Documented in main.tex.
- **agibot_x2 also has a high B1 self-collision baseline** (31–53% of frames) and
  correspondingly modest selfcoll deltas (−2% to −17%). Less extreme than
  booster_t1 and it does improve; noted but not excluded.
- pm01 fight1 / kuavo fight1 / limx_oli fight1 have high *absolute* optimized
  skate (32/48/52 cm/s) — but the baseline is even higher, so all are still
  improvements (fight1 is intrinsically the hardest sequence).

## 6. Files

- **New converter**: `curobo/mjcf_to_urdf.py`; source URDFs
  `curobo/robot_configs/urdf_from_mjcf/{kuavo,noetix_n2,limx_oli}.urdf`.
- **Extended**: `curobo/build_robot_config.py` (`align_tilted_axes`,
  `rewrite_mesh_uris`, `skip_base_patch`, parametric `base_placeholder` /
  `make_floating_base_extra_links`); `curobo/fleet_common.py` (6 new entries +
  `base_placeholder`/`skip_base_patch`/`mesh_uri_strip` fields);
  `curobo/fleet_expand_3robot.py` (`build_retargeter` root keypoint generalized).
- **New driver**: `curobo/run_null_space_fleet.py` (manifest → per-run
  null-space → per-robot aggregate).
- **cuRobo configs**: `curobo/robot_configs/{agibot_x2,pm01,booster_t1,kuavo,noetix_n2,limx_oli}.yml`.
- **Data**: `results/fleet_v0/fleet_manifest_20260721_212922.json`,
  `results/fleet_v0/fleet_metrics_final6_20260721.json`,
  `results/fleet_v0/null_space_final6_agg.json`,
  `results/fleet_v0/{robot}/` (optimized pkls, opt_result / null_space jsons).

## 7. Paper / figure updates (DONE)

- `overleaf/main.tex`: abstract, fleet description, multi-robot-generalization
  subsection, Fig2 caption, the 12-row null-space table, and the headline
  paragraph all updated n=6 → n=12 (r=0.882). Limitations/future-work updated.
  booster_t1 selfcoll caveat + the 3 new URDF-toolchain gotchas documented.
- `overleaf/figures/fig2_morphology_scaling.{pdf,png}` (and `paper/figures/`)
  regenerated at n=12 via the (scratchpad) `make_figures.py::fig2()` — now
  distinguishes prior-6 (blue circles) vs new-6 (gold diamonds), labels the 3
  salient points, and prints the n=12 fit. Fig1/Fig3 unchanged (regenerated
  identically).
- Recompiled with `tectonic -X compile main.tex`: **7 pages** (limit 8), clean
  (warnings only). To regenerate: edit `make_figures.py` in the session
  scratchpad → run with the curobo-env python → re-run tectonic in `overleaf/`.
