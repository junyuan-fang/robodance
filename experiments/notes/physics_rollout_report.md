# Physics-plausibility check: does a real controller/actuators execute our
# purely-kinematic trajectories? — unitree_g1 & unitree_h1, walk1/dance1/fight1

Date: 2026-07-21. Direct response to the paper's own Limitations section
(`paper/draft_v0.md` §5, "Purely kinematic... a trajectory that scores well
on our metrics could still be dynamically infeasible") and the single most
dangerous reviewer attack the method has no defense against: the whole
optimizer (`curobo/wp2_prototype.py` / `fleet_expand_3robot.py`) never runs
inverse dynamics, never checks torque limits, never simulates contact
forces — it's smoothness/tracking/self-collision/contact cost terms
evaluated on kinematic FK only. This experiment is the first (and, per
`notes/related_work.md`'s pivoted claim, deliberately the ONLY) time this
project runs real `mj_step` physics (gravity, contact, actuator dynamics
ON) instead of the `mj_forward`-only pattern every other metric in this
project uses.

**Bottom line up front**: the honest result is a null result on the primary
ask, and a modest, real result on a secondary one. **Fall rate is 100% for
BOTH the optimized trajectory and the raw B1 baseline, on both robots, on
all 3 tested sequences (12/12 cells)** — a naive joint-space PD controller
with no active balance/CoM feedback cannot execute EITHER trajectory for
more than 1.3–2.8 seconds, including on `walk1` (plain walking, not even
the hardest sequence). This is not a bug in this experiment (see §3, a
dedicated stability-calibration pass ruled that out) — it is the expected,
well-known behavior of naive position-tracking control without an active
balance strategy, and it means fall rate cannot discriminate optimized vs.
baseline here. **The one metric that DOES show a real, fairly consistent
difference: the optimized trajectory needs less actuator torque than the
robot's rated limit less often than the baseline does, in 5 of 6 (robot,
sequence) cells (mean 22.6% relative reduction in the fraction of
simulated frames with any torque-limit violation)** — a small but genuine
signal that the optimizer's explicit smoothness/jerk penalty produces
trajectories a real controller would need to work less hard to track, even
though this check cannot show that either trajectory is balance-stable.

## 1. Setup

- **Robots**: `unitree_g1`, `unitree_h1` — per the task's pick (both already
  kinematically validated project-wide, real published joint-limit/
  actuator specs available in their own MJCFs).
- **Sequences**: `lafan_fight1` (the primary ask — confirmed the intensity
  outlier per `results/baseline_v0/LAFAN1_SUMMARY.md` §1, mean skate
  49.57 cm/s vs. 9–19 cm/s for every other sequence, and consistently the
  worst-improving sequence in every prior fleet/pareto report in this
  project) plus `lafan_walk1` and `lafan_dance1` as bonus context, added
  after fight1 alone turned out to fall in under 1.5s regardless of variant
  (see §3) — too fast a failure to tell whether this was fight1-specific or
  a controller-wide limitation without a calmer comparison point.
- **Trajectories**:
  - optimized: `results/fleet_v0/unitree_h1/unitree_h1_lafan_{seq}_pareto_v0_*.pkl`
    (h1) and `results/pareto_v0/{seq}/g1_lafan_{seq}_pareto_k0p05_*.pkl`
    (g1) — the SAME `pareto_v0` winning-weight-preset pkls
    `notes/fleet_expand_3robot_report.md` and `notes/pareto_sweep_g1_report.md`
    already validated kinematically.
  - baseline (B1, raw per-frame IK): `~/code/GMR/outputs/h1_lafan_{seq}.pkl`
    and `~/code/GMR/outputs/g1_lafan_{seq}_stage.pkl` — same files every
    other baseline number in this project reads.
- **MJCFs**: `~/code/GMR/assets/h1_ccrp/mjcf/h1.xml` (h1) and
  `~/code/GMR/assets/unitree_g1/g1_mocap_29dof.xml` (g1) — the SAME files
  `benchmark/metrics.py`'s `ROSTER`/`load_model` use for every other metric
  in this project, so joint order and DOF count are guaranteed consistent
  with every prior report. Neither ships physics-ready out of the box (see
  §2) — both needed a small, documented patch, done programmatically (not
  hand-edited) in `curobo/physics_rollout.py`, originals untouched.

## 2. MJCF patches (both robots needed one, for different reasons)

- **unitree_g1** (`build_g1_physics_xml`): the shipped MJCF is a
  mocap/visualization file — it has NO joint damping/armature anywhere,
  and its `<motor>` actuators default to `ctrlrange="-1 1"` with `gear=1`
  (i.e. a *maximum* torque of 1 N·m on a robot whose hips need up to
  139 N·m — unusable for real dynamics). It DOES already carry real,
  sensible per-joint `actuatorfrcrange` values on every joint (hip
  ±88/139, knee ±139, ankle ±50, shoulder ±25, wrist ±25/5 N·m — plausible
  genuine Unitree G1 torque specs). The patch: (a) absolute `meshdir` so
  the patched copy doesn't need to live next to the original meshes,
  (b) uniform joint `damping=1 armature=0.1` (no per-joint reference
  values exist in this file, so a single documented default was chosen,
  matching H1's own shipped order of magnitude for comparability),
  (c) each `<motor>`'s `ctrlrange` overridden to match its own joint's
  `actuatorfrcrange` (so torque is limited by the real spec, not the
  leftover "-1 1" mocap placeholder).
- **unitree_h1** (`build_h1_physics_xml`): the shipped MJCF (the SAME file
  `metrics.py` uses) already has real joint damping/armature (1/0.1) and
  real actuator torque limits via `ctrlrange` (hip ±200, knee ±300, ankle
  ±40, shoulder ±40, shoulder-yaw/elbow ±18 N·m — plausible real Unitree
  H1 specs) — BUT its `<worldbody>` has **zero ground-plane geom**
  (confirmed by direct grep: nothing between `<worldbody>` and
  `</worldbody>` but the robot's own body tree). Under real `mj_step`
  physics this means pure free-fall with nothing to land on — confirmed
  by an early smoke-test run whose pelvis-height trajectory matched
  `-0.5·g·t²` almost exactly. The patch adds one floor plane geom with the
  same friction/condim as G1's own shipped floor (`friction=0.6
  condim=3`), for identically-configured ground contact on both robots.
  Nothing else in either file is touched; both original MJCFs are
  unmodified, patched copies live in
  `curobo/robot_configs/physics_mjcf/{h1_physics,g1_mocap_29dof_physics}.xml`.

## 3. Controller: joint-space PD, tuned for STABILITY not for outcome

`tau = kp*(q_des - q) - kd*qvel`, per actuated DOF, clipped to the
actuator's own `ctrlrange` (post-patch, the real torque limit for both
robots), applied via `data.ctrl`, `mj_step` at the MJCF's native 0.002s
timestep (500 Hz). The floating base is NEVER driven directly — it's a
free joint; all base motion is a pure consequence of gravity + ground
contact + the PD-tracked limbs' reaction forces, exactly the "is this
trajectory executable" question this experiment asks.

**Two things were fixed before any optimized-vs-baseline comparison was
looked at** (both are the kind of setup bug the task's own 45-min-per-robot
timebox exists to catch, not tuning-for-outcome):

1. **Control rate.** A first version computed PD once per 30 fps
   trajectory frame and held that torque constant for all ~17 physics
   substeps. This is unrealistic (real position controllers run their
   feedback loop at 100s of Hz–kHz even when the setpoint trajectory
   updates slower) and caused catastrophic falls within 0.2–1.4s on
   EVERY combination including plain walking. Fixed: the position target
   is now linearly interpolated between trajectory keyframes and the PD
   law is re-evaluated every physics substep (~500 Hz feedback on a 30 Hz
   setpoint trajectory) — still a plain joint PD law, only the feedback
   rate changed, not a whole-body/balance controller.
2. **Gain scale.** `kp_i = ctrl_hi_i / Q_ERR_BUDGET`, `kd_i = KD_RATIO *
   kp_i` (a single global rule scaling gains to each joint's own torque
   budget, not hand-tuned per joint). A small grid
   (`Q_ERR_BUDGET ∈ {0.5,0.2,0.15,0.1,0.05}` × `KD_RATIO ∈ {0.05,0.1}`)
   was swept on ONE fixed case (`unitree_h1`/`walk1`/baseline) purely to
   find the most stable setting BEFORE looking at any optimized-vs-
   baseline numbers — `Q_ERR_BUDGET=0.5, KD_RATIO=0.1` survived longest
   (2.83s) and was fixed as the single, documented, un-tuned-per-cell
   choice used for every one of the 12 reported runs.
3. **First-frame retargeting glitch.** The B1 baseline pkls (h1
   especially) have a large single-frame discontinuity right at the very
   start — `h1_lafan_fight1.pkl` jumps 62.5° in one 1/30s frame (frame
   0→1, ~1874°/s), and the same pattern (70–100° in frame 0→1) appears on
   ALL of h1's B1 baseline sequences, decaying to <1°/frame by frame 5.
   This is the SAME "outlier frame" retargeting-glitch class already
   flagged (unexplained) in `notes/fleet_expand_3robot_report.md` and
   `notes/pareto_sweep_g1_report.md`'s max-tracking-error caveats — a data
   artifact, not real motion. All reported runs start at `start_frame=5`
   (skip the glitch, use frame 5's pose as t=0) so this artifact doesn't
   dominate the fall-time comparison; frame/time numbers below are
   reported relative to the ORIGINAL pkl's indexing (not reset to 0).

Even after both fixes, **falls still happen within 1.3–2.8s on every one
of the 12 cells, including calm walking** (§4) — this was checked
carefully (contact geometry, floor friction, a stability sweep across 10
gain settings, per-frame violation traces) and is consistent with a
well-known limitation of naive per-joint PD tracking without any active
balance/CoM/footstep-correction strategy: a free-floating biped tracking a
kinematic reference with no feedback beyond joint angle/velocity error
reliably loses balance within a couple of seconds even for essentially
any human-like locomotion trajectory, real motion or not. This is exactly
why real legged-robot controllers use whole-body/MPC/RL-based balance
rather than naive joint PD — building one was explicitly out of scope for
this validation (per the task brief) and would be a new contribution, not
a quick check.

## 4. Results — all 12 (robot, sequence, variant) cells

| robot | seq | variant | fell | frame (abs) | fall time (s) | torque-viol frame frac | pelvis err pre-fall (m) |
|---|---|---|---|---|---|---|---|
| unitree_h1 | fight1 | baseline | yes | 63 | 2.10 | 0.116 | 0.299 |
| unitree_h1 | fight1 | optimized | yes | 84 | **2.80** | 0.097 | 0.259 |
| unitree_h1 | walk1 | baseline | yes | 85 | **2.83** | 0.085 | 0.304 |
| unitree_h1 | walk1 | optimized | yes | 55 | 1.83 | 0.164 | 0.366 |
| unitree_h1 | dance1 | baseline | yes | 72 | **2.40** | 0.138 | 0.281 |
| unitree_h1 | dance1 | optimized | yes | 60 | 2.00 | 0.057 | 0.280 |
| unitree_g1 | fight1 | baseline | yes | 39 | 1.30 | 0.107 | 0.264 |
| unitree_g1 | fight1 | optimized | yes | 41 | **1.37** | 0.099 | 0.249 |
| unitree_g1 | walk1 | baseline | yes | 41 | **1.37** | 0.094 | 0.229 |
| unitree_g1 | walk1 | optimized | yes | 40 | 1.33 | 0.089 | 0.231 |
| unitree_g1 | dance1 | baseline | yes | 40 | **1.33** | 0.221 | 0.266 |
| unitree_g1 | dance1 | optimized | yes | 39 | 1.30 | 0.083 | 0.265 |

(bold = longer-surviving variant of the pair; "fall time" = absolute pkl
frame / fps, "torque-viol frame frac" and "pelvis err pre-fall" computed
over frames before the fall.)

### Fall rate: 12/12 = 100%, both variants — not discriminating

Every single cell falls, optimized and baseline alike, on every sequence
including plain walking. **This metric cannot show an optimized-vs-
baseline difference here** — both are equally "not executable" by this
deliberately simple, non-balance-aware controller. This directly confirms
(does not merely restate) the paper's own Limitations claim that kinematic
consistency does not imply dynamic feasibility — see §6 for the exact
wording this motivates.

### Fall TIME: mixed, no systematic winner, weak fight1-favors-optimized pattern

Optimized survives longer in 2/6 cells (both on `fight1`, the hardest
sequence, on BOTH robots: h1 +33% longer, g1 +5% longer) and shorter in
4/6 cells (walk1 and dance1, both robots — h1 walk1 -35%, h1 dance1 -17%,
g1 walk1 -3%, g1 dance1 -2%). Mean fall time: optimized 1.77s, baseline
1.89s — baseline slightly LONGER on average, driven by walk1/dance1.
**Read honestly**: this is a small, noisy signal from a chaotic system
(free-floating contact dynamics are sensitive to small trajectory
differences) over only 1-3 seconds of simulated time — not a claim either
variant is more "balance-stable," except the directionally-interesting
detail that fight1 (the sequence the optimizer works hardest on, and
where prior kinematic reports already show the LARGEST optimized-vs-
baseline gap in jerk/skate) is also the one sequence where optimized
outlasts baseline on both robots.

### Torque-limit violations: the one fairly consistent finding

Optimized has a LOWER fraction of frames with any actuator torque
exceeding its rated limit in **5 of 6 cells** (all except `h1/walk1`,
where optimized is worse: 0.164 vs 0.085). Mean torque-violation frame
fraction: optimized 0.098, baseline 0.127 — a **22.6% relative reduction**.
The clearest single win is `g1/dance1` (0.083 vs 0.221, a 62% relative
reduction). This is consistent with the optimizer's explicit smoothness/
jerk cost term (already shown project-wide to cut kinematic jerk 80–90%,
see `notes/fleet_expand_3robot_report.md`) directly reducing the joint
accelerations — and hence commanded PD torques — a tracking controller
needs, independent of whether the robot can stay upright while doing it.

### Bonus: tracking deviation pre-fall

Pelvis position error (sim vs. reference) in the frames before falling is
similar across variants (0.23–0.37m, no consistent direction) — not a
useful discriminator at this short a horizon; not pursued further, exactly
the "bonus context, not required" scope the task set for this metric.

## 5. Supplementary video

`results/physics_v0/sidebyside_unitree_{h1,g1}_fight1.mp4` (baseline left,
optimized right, both physics-simulated, 3.5s, same PD controller/gains) —
generated by `curobo/physics_rollout_render.py`, which reuses
`physics_rollout.py`'s exact model-build/control code path so the video
matches the numbers above. Individual single-variant clips also saved as
`video_{robot}_fight1_{variant}.mp4`. Rendered with `MUJOCO_GL=egl`.

## 6. Draft sentence(s) for the paper

For the existing Limitations subsection (§5 of `paper/draft_v0.md`),
strengthening the existing "purely kinematic... could still be dynamically
infeasible" claim from an assertion to an empirically-checked one:

> We verified this empirically with a physics-enabled (MuJoCo `mj_step`,
> gravity and contact forces on) PD-tracking rollout of both our optimized
> trajectories and the raw B1 baseline on unitree_g1 and unitree_h1's
> hardest sequences: a naive, non-balance-aware position controller loses
> balance within 1.3–2.8 seconds of either trajectory on every one of 12
> (robot, sequence) combinations tested, including plain walking —
> confirming that kinematic-consistency improvements do not confer dynamic
> feasibility, and that closing this gap requires an active balance
> controller, out of this paper's scope.

As a possible new short "Physical Plausibility Check" subsection (adds the
one modest positive result, stated honestly alongside the null result):

> Fall rate under this controller is 100% for both the optimized and raw
> baseline trajectory on every tested (robot, sequence) pair, so it cannot
> discriminate between them; however, the optimized trajectory requires
> commanding actuator torque above the robot's rated limit less often than
> the raw baseline in 5 of 6 cells (22.6% mean relative reduction in the
> fraction of simulated frames with any torque violation), consistent with
> its explicit smoothness objective reducing the torque a real controller
> would need to track it, even though this check does not show either
> trajectory to be balance-stable beyond a few seconds.

## 7. Files

- `curobo/physics_rollout.py` — main rollout (MJCF patching, PD control,
  fall/torque-violation/tracking-deviation logging), gmr env,
  `python physics_rollout.py --all --start-frame 5` reproduces all 12 rows.
- `curobo/physics_rollout_render.py` — offscreen mp4 render of one
  (robot, seq, variant) rollout, same control code path.
- `curobo/robot_configs/physics_mjcf/{h1_physics,g1_mocap_29dof_physics}.xml`
  — patched MJCFs (originals in `~/code/GMR/assets/` untouched).
- `results/physics_v0/rollout_{robot}_{seq}_{variant}.json` (12 files, full
  per-run detail incl. per-actuator violation fractions) +
  `physics_rollout_summary.json` (all 12 rows) + `run_log.txt`.
- `results/physics_v0/video_{robot}_{seq}_{variant}.mp4` (4 clips, fight1
  only) + `sidebyside_unitree_{h1,g1}_fight1.mp4` (2 comparison videos).

## 8. What this does NOT show (scope, read before citing)

- Not a claim about balance-controller-equipped executability — only about
  a naive joint-PD baseline, deliberately the simplest defensible choice
  per the task's own scope (not a new whole-body-control contribution).
- Only 2 of the fleet's now-6 validated robots, only 3 of 10 LAFAN1
  sequences — a cheap, decisive spot-check, not an exhaustive physics
  benchmark of every (robot, sequence) cell in the project.
- The torque-violation reduction (5/6 cells) is a real signal but n=6 is
  small; treat as a modest, reportable finding, not a strong claim, exactly
  matching the task brief's own guidance for a not-fully-clean result.
- The first-frame-glitch finding for h1's B1 baseline (§3.3) is itself
  worth a follow-up look at the retargeting pipeline (`GMR`'s per-frame IK
  for h1 specifically) — flagged here, not investigated further, out of
  scope for this session's timebox.
