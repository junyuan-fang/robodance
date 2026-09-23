# Fleet config audit — scale-up scoping (2026-07-21)

FAST recon (~35 min), not implementation. Goal: decide whether/how to scale the
G1-validated `wp2_prototype.py`/cuRobo pipeline to the other 11 fleet robots.
Per `notes/curobo_api_assessment.md` §2, a robot needs a **URDF with per-link
meshes** (for `RobotBuilder.fit_collision_spheres()` → `trimesh.load`) to reach
the "~few hours" tier; MJCF-only means conversion first.

## Method

1. Checked `/data/curobo/curobo/curobo/content/configs/robot/` (real nvlabs/curobo
   git checkout, HEAD `3fd54dc`) for pre-shipped robot YAMLs.
2. For each robot, checked `~/code/GMR/general_motion_retargeting/params.py`'s
   `ROBOT_XML_DICT` for the model file the metrics pipeline actually uses (all
   are MJCF `.xml`, confirming CLAUDE.md's convention note), then searched the
   asset tree (`~/code/GMR/assets/<name>/`) and the ccrp toolkit
   (`~/code/robot_retargeter/asset/robot/`, `config/robot/<name>.yaml`) for a
   `.urdf` file plus per-link mesh files, and spot-checked whether the URDF's
   mesh `filename=` paths are relative/self-contained vs. `package://` URIs
   that need rewriting.

## Tier table (11 robots, excl. G1)

| robot | DOF | tier | evidence | rough effort |
|---|---|---|---|---|
| unitree_h1 | 19 | 1 | No cuRobo config (only `unitree_g1*.yml` exist locally). URDF: `~/code/GMR/assets/unitree_h1/h1.urdf` (also `~/code/robot_retargeter/asset/robot/h1_description/urdf/h1.urdf`), meshes self-contained (`meshes/*.dae`, relative paths). **Caveat**: URDF has 24 `<joint>` tags vs. the pipeline MJCF (`h1_ccrp/mjcf/h1.xml`, used by `metrics.py`) has 20 — URDF includes extra joints not in the retarget pkl's `dof_pos`; needs a joint-name mapping, not just positional concat (same class of gotcha as the G1 spike's joint-order lesson). | few hours (sphere-fit + joint-map YAML) |
| agibot_x2 | 31 | 1 | No cuRobo config. URDF: `~/code/robot_retargeter/asset/robot/agibot_x2/urdf/x2_ultra.urdf`, 45 STL meshes present in the same asset tree, but mesh URIs are `package://humanoid_urdf/meshes/...` — needs a path rewrite (trivial, mechanical) before `trimesh.load` will resolve them. | few hours + small path-fixup step |
| tienkung | 29 | 1 | No cuRobo config. URDF: `~/code/robot_retargeter/asset/robot/dex_evt/urdf/tiangong2dex_29.urdf` — name matches the ccrp MJCF (`tiangong2dex_29.xml`) used by the pipeline, good sign joint sets align. Meshes: relative `../meshes/*.STL` (39 present), self-contained, no path-fixup needed. | few hours, cleanest of the mid/high-DOF options |
| kuavo | 29 | 2 | No cuRobo config. Only MJCF found anywhere in our pipeline (`biped_s53.xml`, both in GMR assets and `robot_retargeter/asset/robot/biped_s53/xml/`) — **no `.urdf` file exists** in GMR assets or robot_retargeter for this robot. 79 STL meshes ARE present (just not packaged into a URDF kinematic tree), so this is "convert MJCF→URDF reusing existing meshes," not "meshes missing" — bounded but real extra work vs. tier 1. | conversion first, then tier-1 effort |
| pm01 | 24 | 1 | No cuRobo config. URDF: `~/code/GMR/assets/pm01_ccrp/urdf/serial_pm01_edu.urdf`, meshes present (25 obj + 25 dae) but referenced via `package://resource/robot/pm01_edu/meshes/...` — same path-fixup need as agibot_x2. | few hours + small path-fixup step |
| noetix_n2 | 18 | 2 | No cuRobo config. Only MJCF (`n2_18dof.xml`) found in both GMR assets and robot_retargeter (`noetix_N2/mjcf/`) — **no `.urdf` file anywhere**. 21 STL meshes present. Same situation as kuavo: meshes exist, URDF kinematic-tree file does not. | conversion first, then tier-1 effort |
| unitree_h2 | 31 | 1 | No cuRobo config. URDF: `~/code/GMR/assets/h2_ccrp/H2.urdf` (also an `H2_dae.urdf` variant present), meshes self-contained (`meshes/*.stl`, relative paths, no fixup needed). Cleanest of the high-DOF tier-1 robots. | few hours |
| booster_t1 | 23 | 1 | No cuRobo config. URDF: `~/code/GMR/assets/booster_t1_ccrp/T1_serial.urdf` (also `T1_locomotion.urdf`), meshes self-contained relative paths, no fixup needed. **Caveat** (carried over from the LAFAN1 benchmark, `LAFAN1_SUMMARY.md` §7 / CLAUDE.md caveats section): the MJCF has a confirmed real collision-geometry bug (thigh/calf capsules 2 kinematic hops apart, overlapping even standing still) — worth checking whether the URDF's collision geoms have the same issue before trusting cuRobo's auto-fitted self-collision pairs for this robot. | few hours, but sanity-check collision geometry first |
| limx_oli | 31 | 2 | No cuRobo config. Only MJCF (`HU_D04_01.xml`) found, both in GMR assets and robot_retargeter (`HU_D04_description/xml/`) — **no `.urdf` file anywhere**. 93 STL meshes present. Same situation as kuavo/noetix_n2. | conversion first, then tier-1 effort |
| pnd_adam | 25 | 1 | No cuRobo config. URDF: `~/code/GMR/assets/pnd_adam_ccrp/adam_lite.urdf`, meshes self-contained relative paths (`meshes/*.dae`), no fixup needed. | few hours |
| unitree_h1_2 | 27 | 1 | No cuRobo config. URDF: `~/code/GMR/assets/h1_2_ccrp/h1_2_handless.urdf` (2 other variants also present: `h1_2.urdf`, `h1_2_with_FTP_hand.urdf` — handless matches the pipeline's `h1_2_handless.xml`), meshes self-contained relative paths. **Caveat**: URDF has 32 joints vs. pipeline MJCF's 28 — same joint-subset-mapping need as unitree_h1. | few hours |

## Tier summary

- **Tier 0** (already have cuRobo config): **0 of 11**. Our local cuRobo checkout
  (`/data/curobo/curobo`, a genuine current clone of nvlabs/curobo, not a stripped
  copy) only ships `unitree_g1.yml`/`unitree_g1_29dof_retarget.yml`,
  `franka.yml`, `ur10e.yml`, `dual_ur10e.yml`, `simple_mimic_robot.yml` — none of
  our fleet's humanoids are pre-packaged. (Worth noting: upstream cuRobo's GitHub
  *does* ship more robot configs on some branches/PRs than what's checked out
  here, but a grep of the actual local checkout found nothing beyond G1.)
- **Tier 1** (URDF + meshes exist, "few hours" per the API assessment memo):
  **8 of 11** — unitree_h1 (19 DOF), agibot_x2 (31), tienkung (29), pm01 (24),
  unitree_h2 (31), booster_t1 (23), pnd_adam (25), unitree_h1_2 (27).
- **Tier 2** (MJCF-only, needs conversion first): **3 of 11** — kuavo (29),
  noetix_n2 (18), limx_oli (31). All three DO already have per-link meshes
  (STL) in our asset tree, just not packaged into a URDF kinematic-tree file —
  this is a mechanical MJCF→URDF conversion (reusing existing meshes), not a
  "source new meshes from scratch" problem, so it's a lighter version of tier 2
  than the worst case, but still real extra work before `RobotBuilder` can run.
- **Tier 3** (unclear): none — got a clean verdict on all 11 within budget.

## Recommendation

**8 of 11 fleet robots are already at the "few hours" tier** (URDF + meshes on
disk today, no MJCF→URDF conversion needed) — this materially changes the
scale-up calculus from "3-5 days across 12 robots, all-or-nothing" toward "cheap
partial-fleet test now, defer the 3 MJCF-only stragglers (kuavo, noetix_n2,
limx_oli)." For a near-term partial-fleet generalization test, the cheapest
picks are the tier-1 robots whose URDFs use **self-contained relative mesh
paths** (no `package://` URI rewriting needed on top of the joint-mapping
work every robot needs): **unitree_h1 (19 DOF, low end)**, **pnd_adam (25 DOF)
or unitree_h1_2 (27 DOF, mid range)**, and **unitree_h2 (31 DOF) or tienkung
(29 DOF, high end)** — these four/five span the fleet's full 18-31 DOF range
while avoiding both the path-fixup robots (agibot_x2, pm01) and the
MJCF-only conversion robots (kuavo, noetix_n2, limx_oli). If picking exactly
3 for a first partial-fleet test spanning low/mid/high DOF: **unitree_h1 (19),
pnd_adam (25), unitree_h2 (31)** — all self-contained, no known collision-model
caveats (unlike booster_t1), and each maps onto a distinct DOF tier. Every
tier-1 robot still needs the joint-name-mapping step this audit surfaced for
unitree_h1 and unitree_h1_2 (URDF joint count ≠ pipeline MJCF joint count in
both cases) — this doesn't change the tier, it's exactly the "few hours" work
the assessment memo already priced in, just confirming it's real and not
optional per-robot busywork to budget for, not skip.
