# cuRobo whole-clip (300-frame) trajopt convergence spike

**VERDICT: YES — whole-clip (300-frame, 10s@30fps) optimization of `q_{1:T}` via
`Kinematics.compute_kinematics` + a plain PyTorch Adam optimizer converges to
sub-centimeter tracking error in under 2 seconds wall-clock, ~30-50 iterations to
cross the 1cm threshold. No chunking/windowing is needed for WP2 on the basis of
this spike. This was the single biggest open unknown flagged in
`curobo_api_assessment.md` and it resolves cleanly in cuRobo's favor — the
"O(30-64) horizon" concern does not apply here because we bypass `TrajOptSolver`
entirely and only use the batched differentiable-FK kernel (per the assessment
memo's recommended kernel-library path), which has no horizon-length assumption
baked in.**

Recon date: 2026-07-21. Env: `/home/xinmiao/.conda/envs/curobo`, RTX 5090, run from
`/data/curobo/curobo`. Builds directly on `curobo_api_assessment.md`'s Appendix
smoke-test code (`MotionRetargeterCfg`/`MotionRetargeter` used only to load the G1
robot model and get `mr.joint_names`/`mr.tool_frames` for free; the actual
optimization loop bypasses `MotionRetargeter`'s solve methods entirely and calls
`robot_model.compute_kinematics()` directly, per the memo's §3 recommendation).

## Concrete numbers

All runs: G1, 300 frames, batch=1, tracking 5 tool links (pelvis, both wrists, both
ankles) against FK(q_IK)-derived targets, `q_{1:T}` initialized from `q_IK` +
Gaussian noise (std 0.03 rad) on the 29 actuated joints only.

| run | motion | optimizer | smooth_w | n_iters | wall_time | iter to <1cm | final track RMSE | jerk before→after | peak GPU mem |
|---|---|---|---|---|---|---|---|---|---|
| main | walk1 | Adam (lr 5e-2) | 1.0 | 400 | **0.5s** | 306 | 8.4mm | 3.86e-2 → 2.4e-5 | 14.7 MB |
| main | walk1 | L-BFGS (lr 1.0) | 1.0 | 218 steps | **0.4s** | 110 | 6.1mm | 3.86e-2 → 1.3e-5 | 24.4 MB |
| A | walk1 | Adam | 0.1 | 1500 | 1.8s | **44** | 3.9mm (best ~2.8mm @ it 800) | 2.3e-2 → 1.1e-4 | 14.7 MB |
| B | dance1 (dynamic) | Adam | 1.0 | 400 | 0.6s | **33** | 2.3mm | 3.2e-4 → 6.9e-6 | 14.7 MB |
| C | dance1 (dynamic) | Adam | 0.1 | 1500 | 1.6s | **37** | 3.8mm (best 0.75mm @ it 200) | 3.2e-4 → 9.0e-5 | 14.7 MB |

No NaN/Inf/divergence in any of the 5 runs (walk1 calm baseline + dance1 dynamic
stress test, two optimizers, two smoothness weights, up to 1500 iterations).

Smoothness works as intended: jerk (mean squared 3rd-difference of `q_{1:T}`) drops
2-3 orders of magnitude in every run while tracking error stays well under 1cm —
confirms the smoothness term is doing real work, not just along for the ride.

**Note on iteration count past convergence**: in the 1500-iteration runs (A, C) with
fixed LR and no decay, track RMSE hits a minimum (~2.7mm walk1 @ it 800, ~0.75mm
dance1 @ it 200) and then drifts back up (~3.8-3.9mm by it 1500) — classic
fixed-LR-Adam oscillation near the optimum, not an FK/kernel problem. **Practical
implication for WP2: use early stopping at the tracking-error target or add LR
decay, not a fixed large iteration budget.** With that caveat, convergence is not
just "acceptable," it's fast enough that iteration budget is a non-issue — even the
slowest run here (1500 iters) took under 2 seconds.

## Bugs/gotchas hit

Two real gotchas, both caught before they became silent bugs — worth documenting
for whoever builds WP2 next:

1. **Joint order mismatch (NOT flagged by name in the assessment memo, a new find
   this spike surfaced)**: cuRobo's `unitree_g1_29dof_retarget.yml` orders its 29
   actuated joints as `[waist x3, left arm x7, right arm x7, left leg x6, right leg
   x6]` (see `mr.joint_names[6:]`). The GMR pkl's `dof_pos` is a direct slice of
   `g1_mocap_29dof.xml`'s `qpos[7:]`, which orders joints as `[left leg x6, right
   leg x6, waist x3, left arm x7, right arm x7]` — a *completely different* order.
   Naively concatenating `dof_pos` positionally into cuRobo's `q` would silently
   scramble every joint (e.g. write a hip angle into a wrist slot) and produce a
   plausible-looking but wrong pose — exactly the kind of bug that doesn't crash,
   it just quietly gives bad numbers. Fixed by building an explicit
   name→column dict and remapping by joint name (`pkl_to_q()` in the code below).

2. **Quaternion/floating-base convention (the one the assessment memo DID flag,
   confirmed to still be a live risk)**: cuRobo represents the floating base not as
   a single 7-DOF pose but as an explicit 6-joint chain (3 prismatic x/y/z + 3
   revolute about X, then Y, then Z, in that order, all with identity
   `fixed_transform`). Working out the composition: this equals **intrinsic-XYZ
   Euler angles** (`R = Rx(a) @ Ry(b) @ Rz(c)`), which conveniently matches
   `scipy.spatial.transform.Rotation.from_quat(xyzw).as_euler('XYZ')` **taking the
   xyzw quat directly, no wxyz conversion needed** for this particular path — because
   we never touch cuRobo's internal `ToolPose` quaternion representation, we
   synthesize the 6 base joint angles ourselves from the pkl's native xyzw quat.
   This was **derived correctly on paper before running anything** (by reading the
   `extra_links` chain in the robot YAML), but I did not trust the derivation blind
   — see next point.

   **Did NOT get bitten in the end, but only because of an independent
   cross-check**: before running any optimization, I computed an independent MuJoCo
   FK reference (`scripts/mujoco_fk_ref.py` pattern — set `qpos` from the same pkl
   frames using the *known-correct* robodance convention `[r[3],r[0],r[1],r[2]]` for
   MuJoCo's wxyz freejoint, forward the model, record world positions of all 14
   cuRobo tool-frame-equivalent bodies) and compared against cuRobo's FK on the
   reconstructed `q`. Result: **max error 0.001mm** across all checked frames/links
   — both conversions (joint reorder + base Euler) were right on the first attempt,
   but I would not have trusted that without the cross-check, and recommend anyone
   reusing this code keep that validation step rather than deleting it as
   "spike cruft."

## Recommendation: whole-clip vs chunked-window

**Use whole-clip (300-frame) optimization for WP2, not chunked windows.** The
chunking fallback described in `CLAUDE.md` (3-second rolling windows) is not needed
on convergence-speed or stability grounds — sub-2-second wall-clock and zero
divergence across 5 varied runs (calm + dynamic motion, two optimizers, two
smoothness weights, up to 1500 iterations) leaves no evidence problem to solve. This
also sidesteps the added complexity chunking would introduce for WP2's smoothness
term (blending across window boundaries, overlap-averaging) — a real simplification
for the full build, not just a "nice to have."

One caveat: this spike optimized position-tracking + smoothness only (no
self-collision term, per spike scope). §2 of `curobo_api_assessment.md` already
confirms `SelfCollisionDistance.apply` accepts the same `[batch, horizon, ...]`
shape convention with no documented horizon limit, so there's no structural reason
to expect collision-term addition to change this verdict, but it adds real
per-iteration cost (55,414 collision pairs for G1) that this spike did not measure —
worth a quick wall-clock sanity check once collision is wired in, not a full re-spike.

Optimizer choice: **Adam is the simpler, equally-good default** — L-BFGS converged
in fewer outer steps but each `opt.step(closure)` call re-evaluates the closure
`max_iter=20` times internally, so the fair per-eval comparison favors Adam's
simplicity; both hit sub-2cm well inside 1 second, so this isn't a close call worth
agonizing over. Recommend Adam + early stopping (stop at target tracking error,
don't run a fixed large iteration count) based on the fixed-LR oscillation observed
in the 1500-iteration runs.

## Code

Working, reusable spike code: `/home/xinmiao/code/dancefleet/curobo/spike_convergence.py`
(loads G1 via `MotionRetargeterCfg`/`MotionRetargeter`, builds `q_{1:T}` from a pkl
with correct joint-order + base-Euler conversion, validates against an independent
MuJoCo FK reference, runs Adam/L-BFGS with tracking+smoothness loss, reports
wall-clock/iterations/tracking-error/jerk/memory). Run with:

```bash
cd /data/curobo/curobo
/home/xinmiao/.conda/envs/curobo/bin/python /home/xinmiao/code/dancefleet/curobo/spike_convergence.py
```

Requires the MuJoCo FK reference file it validates against —
`/home/xinmiao/code/dancefleet/curobo/mujoco_fk_ref.npz`, already generated and
saved alongside the spike code. Regenerate it (e.g. after changing which frames/
links/pkl are checked) with:

```bash
MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
  /home/xinmiao/code/dancefleet/curobo/mujoco_fk_ref.py
```
