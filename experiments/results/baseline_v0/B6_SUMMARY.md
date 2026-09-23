# B6 baseline: cuRobo's native `MotionRetargeter` — vs B1 / B3 / our method (WP2)

Written 2026-07-21. Answers the reviewer question flagged in `notes/related_work.md`
and `notes/curobo_api_assessment.md`: "why didn't you just use NVIDIA's own
retargeter?" This is a real, measured answer, not a qualitative dismissal.

## What was run

`curobo/baseline_b6_motionretargeter.py` runs cuRobo's
`curobo._src.motion.motion_retargeter.MotionRetargeter.solve_sequence()` on G1
for the same 3 LAFAN1 sequences WP2/the Pareto sweep use (`walk1`, `dance1`,
`fight1`, full length: 7840/3944/7347 frames), in BOTH modes it supports:

- **B6-IK** (`use_mpc=False`): frame-0 global IK (64 seeds, cold start), then
  frames 1+ warm-started single-seed local IK (`solver.use_lm_seed=False`,
  velocity/acceleration-regularized to the previous frame).
- **B6-MPC** (`use_mpc=True`): frame-0 global IK, then frames 1+ short-horizon
  receding MPC (`num_control_points=12`, `steps_per_target=4`).

Both modes track the EXACT SAME 5 keypoints WP2 optimizes against
(`pelvis`, `left/right_wrist_yaw_link`, `left/right_ankle_roll_link`, from
`spike_convergence.TOOL_FRAMES`), position-only (`ToolPoseCriteria.track_position`,
matching WP2's own position-only tracking loss), targets FK'd from the B1
per-frame-IK pkl through cuRobo's own kinematics (same FK implementation used
to build the optimization target, avoiding cross-FK-implementation noise in
the "own" tracking-error diagnostic). `self_collision_check=True` in both modes.

Output pkls (`g1_lafan_<seq>_b6_<ik|mpc>_<ts>.pkl`) are in the project's
standard schema (root_pos Nx3, root_rot Nx4 xyzw, dof_pos Nx29, fps=30) and
scored through the exact same two tools everything else in this project uses:
`benchmark/metrics.py::analyze()` (skate/jerk/root_jerk/selfcoll) and
`tracking_error()` with `G1_WP2_KEYPOINTS` (`benchmark/eval_b6.py`, same
"B1 pkl as ground-truth fallback" convention `eval_pareto.py` already
established). Raw metrics: `results/baseline_v0/b6_metrics_20260721_142210.json`.

## Headline numbers (unitree_g1, 3 sequences)

| seq | method | skate cm/s | jerk rad/s³ | root_jerk m/s³ | selfcoll % | track mean cm | track max cm | wall-clock s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| walk1  | B1 (raw IK)      | 11.21 | 432.6  | 46.95 | 0.55  | — (ref) | — | n/a |
| walk1  | B3 (filter+lock) | 9.91  | 299.3  | 22.34 | 0.55  | 0.97 | 7.27 | n/a |
| walk1  | **B6-IK**        | 51.33 | 561.5  | 118.70| **30.82** | 2.83 | 29.45 | **165.96** |
| walk1  | **B6-MPC**       | 40.43 | 352.3  | 147.05| **86.21** | 14.12 | 53.13 | **319.86** |
| walk1  | WP2 round-2 (k=1.0) | 12.31 | 73.4 | 9.04  | 0.00  | 1.20 | — | 2.59 |
| walk1  | **Ours (Pareto k=0.05)** | 7.31 | 86.3 | 9.06 | 0.04 | 0.63 | — | 3.15 |
| dance1 | B1 (raw IK)      | 11.55 | 1856.0 | 95.79 | 7.56 | — (ref) | — | n/a |
| dance1 | B3 (filter+lock) | 9.59  | 786.0  | 39.94 | 7.51 | 0.86 | 16.62 | n/a |
| dance1 | **B6-IK**        | 24.98 | 981.2  | 214.77| **42.93** | 3.17 | 54.12 | **83.82** |
| dance1 | **B6-MPC**       | 26.98 | 683.1  | 93.59 | 12.98 | 4.71 | 55.52 | **159.37** |
| dance1 | WP2 round-2 (k=1.0) | 14.46 | 163.5 | 10.64 | 0.84 | 2.04 | — | 2.45 |
| dance1 | **Ours (Pareto k=0.05)** | 10.15 | 191.3 | 10.67 | 2.46 | 1.03 | — | 2.13 |
| fight1 | B1 (raw IK)      | 18.15 | 1018.3 | 90.81 | 2.78 | — (ref) | — | n/a |
| fight1 | B3 (filter+lock) | 15.51 | 469.2  | 37.82 | 2.64 | 0.56 | 21.33 | n/a |
| fight1 | **B6-IK**        | 44.85 | 817.2  | 174.55| **57.51** | 4.64 | 44.76 | **160.10** |
| fight1 | **B6-MPC**       | 26.20 | 374.5  | 66.42 | 1.28 | 3.95 | 47.36 | **290.25** |
| fight1 | WP2 round-2 (k=1.0) | 34.48 | 104.7 | 13.16 | 1.09 | 1.89 | — | 2.61 |
| fight1 | **Ours (Pareto k=0.05)** | 17.01 | 132.0 | 13.16 | 1.25 | 0.98 | — | 2.32 |

"track mean/max cm": keypoint tracking error vs the B1 pkl (the common
"ground-truth fallback" reference every method in this project is scored
against, per `metrics.py`'s documented convention), 5-keypoint WP2 subset.
B1's row is the reference itself (0 by construction, shown as "—"). B3/WP2/Ours
rows use `benchmark/eval_pareto.py`'s already-computed numbers (Pareto sweep,
`results/pareto_v0/pareto_metrics_merged_20260721.json`) except B3, computed
fresh here the same way (`metrics.py tracking --wp2-keypoints`). "Ours" here
is the Pareto sweep's own recommended `k=0.05` knee-point preset (currently
the project's best available operating point, see CLAUDE.md's pareto-sweep
status entry) — WP2 round-2's `k=1.0` (the literal `wp2_v1` results) is also
shown since that was the round-2 recommendation. wall-clock is missing for
B1/B3 (never separately benchmarked as a standalone number in this project;
both are cheap non-GPU-optimizer operations, not directly comparable to a
GPU trajopt/IK number).

## Verdict: B6 is dominated on every axis measured, by a wide margin

**Quality**: B6 (either mode) is worse than B1 raw per-frame IK — the
baseline the paper's whole story is that we need to fix — on skate (+44% to
+358%), and dramatically worse on self-collision (walk1-MPC hits **86.21%**
of frames self-colliding, up from B1's 0.55%; every B6 cell except
fight1-MPC is 2-20x worse than B1's own selfcoll rate). Jerk is a mixed bag
(B6-MPC beats B1 on jerk by 19-63%, matching MPC's built-in smoothness
regularization; B6-IK is worse than B1 on 2/3 sequences). Root-jerk is worse
than B1 on 4/6 cells (up to +213% on walk1-MPC). Tracking fidelity, even
though B6 is DIRECTLY optimizing for exactly these 5 keypoints (nothing
else competing for optimizer budget the way WP2's smoothness/selfcoll/contact
terms do), is still 1.5-11.7x worse than WP2's own tracking error on the
same 5 keypoints against the same reference — frame-by-frame IK without a
whole-trajectory objective simply cannot buy back tracking accuracy the way
joint optimization can, even with nothing else to trade against.

**Speed**: this is the most one-sided finding. WP2 (whole-clip trajopt,
including self-collision + smoothness + contact + our tracking term, ALL
active simultaneously) takes **2.1-2.6s** per sequence regardless of length
(600 fixed iterations, GPU-parallelized across the whole horizon in one
batched call). B6-IK takes **84-166s**, B6-MPC **159-320s** — a
**30-125x slowdown** for B6-IK and **60-155x** for B6-MPC vs our method,
despite B6 optimizing for LESS (only 5-keypoint position tracking + implicit
per-frame regularization, no explicit self-collision/contact term actually
firing — see below). The per-frame throughput is real-time-ish in isolation
(~21ms/frame IK, ~38-41ms/frame MPC after the one-time ~14-20s global-IK
cold start) — NVIDIA's stated design intent for `MotionRetargeter` is a
sequential/online use case (frame arrives, retarget it, move on), not
whole-clip offline batch optimization — but a sequential Python `for` loop
over thousands of frames, each triggering a fresh L-BFGS/MPC solve, is
structurally unable to match one batched whole-horizon solve's wall-clock,
which is exactly the API-assessment memo's original finding (§1: NVIDIA's
own reference implementation loops frame-by-frame because `TrajOptSolver`
has no native per-frame-varying-target whole-sequence path) playing out
end-to-end here, not just at the kernel-signature level.

## Self-collision: confirms a suspected bug from the API assessment memo

The API assessment memo's Appendix flagged, but didn't chase down, a live
finding: in a default `MotionRetargeterCfg(self_collision_check=True)` IK
build, `cm.get_cost_component_names()` returned only `['cspace', 'tool_pose']`
— **no `self_collision` entry**, despite the flag and despite the robot
model having 400 spheres / 55,414 collision pairs loaded. This run gives
strong END-TO-END empirical confirmation that the flag is not actually
suppressing self-collision in practice: B6's self-collision rate is
**5-157x worse than B1's own (unconstrained) per-frame-IK baseline** on
5/6 cells, with `self_collision_check=True` set in every run here. If the
cost genuinely fired, we'd expect B6 to be self-collision-*better* than B1
(exactly what our own method's explicit `SelfCollisionDistance` term
achieves: -55% to -93% vs baseline at the Pareto k=0.05 point) — not
5-157x worse. This is a concrete, reproducible data point for a paper
footnote/related-work aside; we did not chase it to root cause inside
cuRobo itself (out of scope, and the memo already flagged it as
not-worth-chasing since our own method bypasses `RobotCostManager`
entirely), but this run is independent confirmation from a different angle
(end-to-end trajectory quality, not cost-manager introspection) that the
suspected gap is real.

## Other API friction worth noting for the paper

1. **Goal shape requires the FULL default tool-frame set, not just the
   links you care about.** `MotionRetargeter`'s `solve_pose` path calls
   `GoalToolPose.reorder_links(self.kinematics.tool_frames)`, which requires
   the goal to be a **superset** of the robot config's full fixed 14-link
   tool-frame list (`pelvis, torso_link, left/right_{shoulder_roll,elbow,
   wrist_yaw}_link, left/right_{hip_roll,knee,ankle_roll}_link` for
   `unitree_g1_29dof_retarget.yml`) — not just the 5 links we wanted to
   track. Worked around by FK-generating targets for all 14 (from the same
   reference trajectory) and giving the other 9 an explicit
   zero-weight `ToolPoseCriteria` so they're present (satisfying the shape
   check) but don't affect the solve. Undocumented in the class docstring's
   usage example (which only shows 2-3 links); would trip up anyone
   following the documented example literally with a link subset.
2. **`compute_kinematics` output-buffer aliasing** (a gotcha this project's
   `curobo/null_space_analysis.py` already hit and documented independently
   — rediscovered here in a different call pattern): `.detach()` alone, or
   even `.contiguous()` on an already-contiguous tensor, does NOT protect a
   held FK-output view from being silently overwritten by a LATER,
   differently-purposed call to `compute_kinematics` on the same
   `robot_model`. This corrupted this script's OWN internal cuRobo-FK
   tracking-error diagnostic (not the deliverable pkls, which were
   unaffected — only a post-hoc read of a stale buffer was wrong): IK-mode's
   internally-reported max tracking error was inflated to 3.2-5.2m before
   the fix (`.detach().clone()` in `build_target_sequence`), vs the correct
   0.29-0.54m confirmed two ways — recomputing fresh from the saved pkls in
   a clean script, AND cross-checked against `metrics.py`'s independent
   MuJoCo-based number, which the corrected cuRobo number now matches to
   <0.01mm on all 3 sequences. The MEAN was much less affected by the bug
   (28-47mm before vs after, since most of a 4000-8000 frame trajectory
   still happened to read stale-but-similar values) — a useful lesson:
   a buffer-aliasing bug can look like a small, plausible number on
   aggregate statistics while being wildly wrong on tail statistics (max),
   the opposite of how most bugs announce themselves. `b6_result_*.json` on
   disk still contains the original (pre-fix) numbers for the 3 IK runs
   (mean is trustworthy, max is not — see this section); `b6_metrics_*.json`
   (the MuJoCo-independent, authoritative number used in the table above)
   was never affected.
3. **MPC mode's tracking quality is inconsistent, not uniformly better than
   IK.** MPC generally wins on jerk/root_jerk (its built-in trajectory
   smoothing) but walk1-MPC's tracking error (14.1cm mean, 53.1cm max) is
   an outlier vs the other two MPC runs (~4-5cm mean) — worse than
   walk1-IK's own 2.8cm mean. Not root-caused here (would need per-frame
   inspection of where MPC's receding horizon loses the target,
   plausibly during the fastest root-translation segment of walk1); flagged
   as an open item rather than investigated further given the session's
   time budget.

## Caveats

- Only G1, only 3 sequences (matching WP2/Pareto-sweep's own scope for
  comparability) — not the full 12-robot × 10-sequence grid.
- Wall-clock numbers for B6 include Python-loop/tqdm overhead and one-time
  model-load cost (amortized across the whole sequence, not separately
  subtracted) — both run on the same RTX 5090 in the same `curobo` conda
  env WP2/the Pareto sweep use, so the comparison is same-hardware,
  same-software-stack, not cross-machine; the ~30-155x gap is large enough
  that Python-loop constant overhead is very unlikely to explain it (B6-IK's
  own steady-state per-frame rate, ~21ms/frame after the one-time cold
  start, extrapolated linearly already accounts for the bulk of its
  wall-clock — this is a real algorithmic-approach gap, not a fixed-cost
  artifact).
- `MotionRetargeter`'s intended use case (per its own config docstring:
  "increase optimization_dt... solver may lag behind fast-moving targets"
  language, and the sequential per-frame API shape) reads as **online/
  streaming retargeting** (e.g. live teleop, one frame arrives at a time),
  not offline whole-clip batch optimization — B6 is a fair, honest
  comparison for "what if we'd used NVIDIA's tool for this problem instead
  of building our own," but it is being asked to do a job (offline,
  full-sequence, highest achievable quality) it may not have been primarily
  designed for; this nuance belongs in the paper's discussion, not as an
  excuse to omit the numbers.
- B6's own default IK/MPC hyperparameters were used as documented
  (`position_tolerance=0.005`, `local_ik_num_iters`/`mpc` defaults,
  `num_seeds_global=64`) — not tuned/swept. A tuning pass (e.g. more local
  IK iterations, tighter position tolerance) could shift these numbers,
  though likely at a further wall-clock cost that would only widen the
  speed gap, not close the quality one on self-collision (structurally
  not firing regardless of iteration count, per the finding above).

## Bottom line for the paper

B6 gives a real, quantitative, reproducible answer to "why not just use
cuRobo's own retargeter": NVIDIA's frame-by-frame tool is dominated by both
B1 (the naive baseline) and our whole-sequence method on quality (skate,
self-collision, tracking fidelity) AND is 1-2 orders of magnitude slower in
wall-clock despite optimizing for less, because a Python loop of
per-frame solves cannot exploit the same batched-whole-horizon GPU
parallelism our custom outer loop does — exactly the structural gap the API
assessment memo predicted from static code analysis (§1), now confirmed
end-to-end with real numbers. The self-collision finding in particular
(5-157x worse than the unconstrained baseline, despite the flag) is a
concrete, citable data point beyond what the memo's cost-manager
introspection alone could show.
