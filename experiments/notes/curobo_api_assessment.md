# cuRobo API assessment — can TrajOptSolver host our 4 cost terms?

Recon date: 2026-07-20. Source: `/data/curobo/curobo` — a real, current clone of
`github.com/nvlabs/curobo` (`origin` remote confirmed, HEAD = `3fd54dc "improve batched
planning (#697)"`, working tree clean). Cross-checked with live introspection in the
pre-existing `curobo` conda env (`/home/xinmiao/.conda/envs/curobo`) against a real RTX
5090 D v2 GPU on this machine — this is not doc-reading alone, several claims below are
verified by actually instantiating cuRobo objects and printing their internals.

## VERDICT: PARTIAL. cuRobo's native `TrajOptSolver` cost stack is a goal-reaching
architecture (single target per problem, broadcast across the whole horizon,
differentiated only by terminal/non-terminal *weight factors*, not per-frame *different*
targets) — confirmed at the CUDA-kernel level, not just from docs. cuRobo does **not**
natively support dense per-frame keypoint tracking against a time-varying reference
sequence within one solve. However, the surrounding infrastructure (batched
differentiable FK, self-collision distance kernel, joint-limit/vel/accel/jerk bound
costs, L-BFGS optimizer, warm-starting) is real, mature, and directly reusable — so the
right move is the **kernel-library fallback**, not "cuRobo can't help us" and not "just
subclass the cost manager."

Bonus finding: NVIDIA has, in this checkout, already shipped a purpose-built
`curobo._src.motion.motion_retargeter.MotionRetargeter` API for exactly our human→humanoid
retargeting problem (BVH→G1 IK/MPC retargeting, `examples/getting_started/
humanoid_retargeting.py`). Its existence is itself evidence for the verdict above: it
works around the goal-reaching limitation by looping **frame-by-frame in Python**
(`solve_sequence` → per-`t` `solve_frame`, warm-started IK or short-horizon receding-MPC),
not by handing the whole clip to `TrajOptSolver` as one batched problem. If native
per-frame tracking across a full sequence were supported, NVIDIA's own reference
implementation would use it instead of a Python `for t in trange(...)` loop. This also
means part of our claimed contribution ("reformulate per-frame IK into whole-sequence
GPU-batched trajopt") is a **real, still-open gap even in the newest cuRobo** — good for
novelty, but we should explicitly cite/compare against `MotionRetargeter` in the paper
since a reviewer familiar with cuRobo will ask "why not just use their retargeter."

---

## 1. Evidence for the verdict

### 1.1 The cost kernel broadcasts one goal per problem across the whole horizon

`curobo/_src/cost/wp_tool_pose.py`, `create_goalset_pose_distance_kernel_with_constants`
(the warp kernel `ToolPoseCost` launches every optimizer iteration), lines ~493–583:

```
tid = wp.tid()                     # batch_size * horizon * num_links threads
b_idx = tid / (horizon * num_links)
h_idx = (tid - b_idx*horizon*num_links) / num_links
...
goal_idx = idxs_goal[b_idx]        # <-- indexed by BATCH only, no h_idx term
g_goal_position = goal_position[goal_idx*num_links*num_goalset + link_idx*num_goalset + g_idx]
```

`goal_position` itself has shape `[batch_goals, num_links, num_goalset, 3]` — **no
horizon dimension at all**. Every waypoint `h_idx` in a trajectory reads the *same*
per-problem goal; the only per-`h_idx` branching (lines 510–539) selects between
`terminal_pose_axes_weight_factor` (applied at `h_idx == horizon-1`) and
`non_terminal_pose_axes_weight_factor` (applied at all earlier waypoints, default
`[0,0,0,0,0,0]` — i.e. **off** by default, pure terminal-goal reaching). This is
confirmed end-to-end by `ToolPoseDistance.forward` (`curobo/_src/cost/wp_tool_pose.py`
~L769-780), which hard-requires `goal_position.ndim == 4` (`(-1, num_links, num_goalset,
3)`) — a `GoalToolPose` with `horizon > 1` (the type's docstring calls this "per-timestep
targets") would fail this shape check when fed through `ToolPoseCost.forward`
(`curobo/_src/cost/cost_tool_pose.py` L119: `goal_pos = goal_tool_poses.position.squeeze(1)`,
a no-op when horizon>1, so the 5D tensor reaches `ToolPoseDistance` and errors). So the
`GoalToolPose(horizon>1)` "per-timestep" affordance documented on the type is not
actually exercised by the `TrajOptSolver.solve_pose` → `ToolPoseCost` path used by
`solve_pose`/`solve_cspace`; nothing today constructs it with `horizon>1`.

### 1.2 NVIDIA's own humanoid retargeter avoids TrajOptSolver's whole-sequence path

`curobo/_src/motion/motion_retargeter.py` — `MotionRetargeter.solve_sequence()` (L153-222):
loops `for t in trange(tool_poses.num_frames): result = self.solve_frame(frame_tool_pose)`.
`solve_frame` (L122-151) dispatches to one of:
- `_solve_global_ik` — frame 0 only, `IKSolver.solve_pose` with many seeds (cold start).
- `_solve_local_ik` — frames 1+, warm-started single-seed IK (`solver.use_lm_seed=False`,
  velocity/acceleration regularization to previous frame — this *is* smoothness, but
  frame-to-frame, not a jointly-optimized whole trajectory).
- `_solve_mpc_frame` — frames 1+ in MPC mode: `MPCSolver.optimize_action_sequence` over a
  short receding horizon (`num_control_points`, B-spline, default 12 control points,
  `steps_per_target=4` execution steps per new target) — smoother than per-frame IK but
  still sequential/receding, not a single batched T-frame solve.

Both modes warm-start from `self._prev_solution` — this is the same "warm start from
previous IK" pattern we already have from GMR/ccrp; cuRobo doesn't do anything qualitatively
different from per-frame IK here, it just does it faster/on GPU with better regularization.

### 1.3 The extension point exists but is not a clean drop-in for our formulation

`curobo/_src/rollout/cost_manager/cost_manager_robot.py`, `RobotCostManager`:
- `register_cost(name: str, component: BaseCost)` (L60) and `BaseCost`
  (`curobo/_src/cost/cost_base.py`) are genuinely clean: `forward(**kwargs) -> Tensor`
  shaped `(batch, horizon, 1)`, `setup_batch_tensors(batch_size, horizon)`,
  weight/enable/disable — a textbook extension point.
- BUT `RobotCostManager.compute_costs()` (L195-286) does **not** generically iterate
  `self.costs`; it hardcodes four branches (`"tool_pose"`, `"cspace"`, `"self_collision"`,
  `"scene_collision"`). A cost registered under a new name (e.g. `"frame_tracking"`) is
  stored but **never evaluated** unless `compute_costs` is patched/subclassed to add a
  branch for it. That's maybe 20-30 lines, not hard, but it's not "just call
  `register_cost` and go."
- Above that sits `SolverCore`/`TrajOptSolver.solve_pose` with a lot of goal-reaching-specific
  machinery that has no obvious use for a fixed-length whole-clip tracking problem:
  batch padding to `config.max_batch_size`, `num_seeds`-way multi-seed ranking
  (`get_topk_seeds`), iterative `dt` time-optimal finetuning passes
  (`finetune_attempts`, `finetune_dt_scale`), `GoalRegistry`/`idxs_goal` indirection for
  goal-set lookups. None of this is *wrong*, it's just built for "reach one goal
  quickly," and routing a 300-frame dense-tracking problem through it means either
  disabling/no-opping most of these mechanisms or fighting them.

## 2. Self-collision: confirmed capable, and the "biggest engineering lift" estimate should be revised down

Live introspection (script run against `unitree_g1_29dof_retarget.yml` in the `curobo`
conda env, on the RTX 5090):

```
total_spheres: 400
self_collision num collision pairs: torch.Size([55414, 2])
optimizer type(s): ['LBFGSOpt']
```

So G1 already ships with a fitted 400-sphere self-collision model and a precomputed
55,414-pair collision matrix — this exists *today*, not hypothetically.

- **Auto sphere-fitting tool exists and is public API**: `curobo/sphere_fit.py` exposes
  `fit_spheres_to_mesh(mesh, n_spheres=None, fit_type=SphereFitType.MORPHIT,
  compute_metrics=True)` and `estimate_sphere_count(mesh)`, backed by
  `curobo/_src/geom/sphere_fit/{fit_morphit.py, fit_voxel.py, fit_spheres.py}`. Returns
  `SphereFitResult` (centers, radii) + `SphereFitMetrics` (coverage, protrusion) for
  fit-quality inspection. Algorithms: MORPHIT (iterative refinement, default, 50 iters),
  VOXEL, SURFACE.
- **Higher-level automation**: `curobo/_src/robot/builder/builder_robot.py`,
  `RobotBuilder` class — `fit_collision_spheres()`, `refit_link_spheres()` (per-link
  re-fit if coverage is bad), `compute_collision_matrix()` (auto-generates a
  neighbor-ignore matrix via `_create_neighbor_ignore_matrix` and prunes redundant pairs
  via `_prune_collision_pairs`), `add_collision_ignore`/`remove_collision_ignore` for
  manual overrides, `save()`/`save_xrdf()` to emit a ready-to-load robot YAML,
  `visualize()`. `CHANGELOG.md` "Latest Commit" section confirms this is actively
  maintained: `build_robot_model --test` now round-trips through `Kinematics` + FK.

**Revised estimate**: this is a *semi-automated, per-robot, half-day-to-a-day* task
(load URDF → `RobotBuilder.from_config` → `fit_collision_spheres()` → inspect
coverage/protrusion metrics → tune a handful of `collision_ignore` pairs near
problematic joints → `save()`), not the open-ended manual sphere-authoring implied by
"biggest engineering lift" in `CLAUDE.md`. For 12 robots the real risk is **URDF
availability/quality**, not sphere fitting per se: any robot that only has an MJCF (no
per-link convex/visual meshes suitable for `trimesh.load`) needs a URDF (or at least
clean per-link meshes) first — dancefleet's GMR pipeline already deals with MJCF-only
assets for some robots, so this conversion step is a known, bounded problem, not new
risk. Rough revised total: **3-5 working days across 12 robots** for sphere-fitting +
validation, assuming URDFs/meshes are available or convertible; add time per robot that
needs MJCF→URDF/mesh cleanup first (unknown count — worth a quick asset audit before WP3).

## 3. Recommended integration path: cuRobo as kernel library + custom outer loop

Given §1.3 (the goal-reaching machinery is deeply embedded above the cost-manager level),
I recommend building on the **low-level, stable, autograd-compatible primitives**
directly rather than fighting `TrajOptSolver`/`RobotCostManager`'s goal-reaching
assumptions. Concretely:

- **Batched differentiable FK** — `curobo/_src/robot/kinematics/kinematics.py`,
  `Kinematics.compute_kinematics(joint_state: JointState, idxs_env=None) ->
  KinematicsState`. Explicitly documented as "the single public API for forward
  kinematics." Accepts `q` of shape `[batch, horizon, dof]` (auto-unsqueezed from 1D/2D)
  and returns `KinematicsState` (`curobo/_src/robot/kinematics/kinematics_state.py`)
  with, preserved end-to-end at `[batch, horizon, ...]`:
  - `.tool_poses: ToolPose` — link positions/quaternions, `[batch, horizon, num_links, 3/4]`
    — feed directly into our own per-frame keypoint-tracking loss (this is capability
    (a), for free: the expensive batched-autodiff-FK part is exactly what we needed).
  - `.robot_spheres: Tensor` — `[batch, horizon, num_spheres, 4]` (x,y,z,r) — feed
    directly into the self-collision kernel below (capability (c), for free).
  - `.robot_com` — `[batch, horizon, 4]`, useful if we also want the native
    `CostSupportPolygon` balance term (`curobo/_src/cost/cost_support_polygon.py` — CoM
    inside the convex hull of foot spheres; note this is a **static balance** cost, not
    contact-consistency; see below).
- **Self-collision distance kernel** —
  `curobo/_src/curobolib/cuda_ops/geometry.py`, `SelfCollisionDistance.apply(
  robot_spheres, out_distance, out_vec, pair_distance, sparse_idx, weight,
  sphere_padding, pair_locations, block_batch_max_value, block_batch_max_index,
  num_blocks_per_batch, max_threads_per_block, store_pair_distance, return_loss)` — a
  `torch.autograd.Function`, takes `robot_spheres` shaped `[batch, horizon, num_spheres,
  4]` straight from `KinematicsState.robot_spheres`, differentiable. The
  `pair_locations`/collision-matrix setup is exactly what `RobotBuilder.
  compute_collision_matrix()` (§2) produces — reuse that offline artifact, call this
  kernel directly at runtime. This is the single most valuable piece of cuRobo for us:
  a real batched CUDA self-collision distance+gradient kernel, decoupled from the
  goal-reaching solver stack.
- **Joint limit / velocity / acceleration / jerk bound costs** — reusable as-is from the
  `cspace`/bound-cost family (`curobo/_src/cost/cost_cspace_*.py`); these are already
  per-`(batch,horizon)` and not goal-reaching-specific, so they plug into a custom loop
  without modification, same pattern as self-collision.
- **What we write ourselves** (the actual custom code for WP2):
  1. Per-frame keypoint-tracking cost: trivial — squared error between
     `KinematicsState.tool_poses.position[:, t, link_idx, :]` and our reference target
     `[T, num_links, 3]` tensor (from the existing GMR/ccrp pkl), vectorized over
     `(batch=1 or 12, horizon=T)`. No new kernel needed, pure torch, autograd flows
     through cuRobo's FK.
  2. Temporal smoothness (accel/jerk): either reuse `velocity_regularization_weight`/
     `acceleration_regularization_weight` patterns from `MotionRetargeterCfg`
     (`curobo/_src/motion/motion_retargeter_cfg.py` L100-107, penalizing `(q-q_prev)/dt`
     and `(v-v_prev)/dt`) as a template, or just finite-difference `q_{1:T}` directly
     in the outer loop (simplest — we own `q_{1:T}` as the optimization variable).
  3. Foot-contact consistency: **not native**. `CostSupportPolygon` (§ above) is a
     static CoM-within-support-polygon balance term, not a stance no-slip velocity
     penalty. We write our own: finite-difference `KinematicsState.tool_poses` (or
     `.robot_spheres` for foot spheres specifically) horizontal velocity, mask by a
     per-frame contact boolean (we already compute foot-contact windows for the
     `benchmark/metrics.py` foot-skate metric in step 0 — same signal, reused). ~50-100
     lines, no new kernels.
  4. The optimizer itself: a plain PyTorch Adam or L-BFGS (`torch.optim.LBFGS`) loop
     over `q_{1:T}` (shape `[1, T, dof]` or `[num_robots, T, dof]` to batch across
     robots of the *same* DOF count — see §4), calling `compute_kinematics` +
     `SelfCollisionDistance.apply` + our 3 custom terms each iteration. This is
     genuinely simpler than wiring through `SolverCore`/`GoalRegistry`/`SolveState`,
     because we sidestep all the multi-seed/dt-finetuning/goal-broadcast machinery that
     doesn't apply to our fixed-horizon dense-tracking formulation.
  - Warm start (capability (f)): trivial either way — just initialize `q_{1:T}` from
    the existing GMR/ccrp per-frame IK pkl before the first Adam/L-BFGS step. Free.

## 4. Batching across the 12 robot morphologies (capability (e))

Not supported in one call, in either the native or the kernel-library approach.
`SolveState.multi_env` / `SolveMode.MULTI_ENV` (`curobo/_src/solver/solve_state.py`,
`solve_mode.py`) batches multiple *scene environments* (obstacle sets) for **one fixed
robot model** — same DOF count, same kinematic tree, all instances share one
`Kinematics`/`RobotCostManager`. There is no mechanism anywhere in `_src/` for a single
tensor-batched call spanning robots of different DOF (18-31 across our 12 morphologies).
Practically: instantiate one `Kinematics`/optimization problem per robot (or per
unique-DOF group), run them concurrently via separate CUDA streams or processes for
wall-clock throughput — this matches what `CLAUDE.md`'s metric plan already assumes
("throughput fps, single & 12-batch"), so it's not a new risk, just confirmation that
"12-batch" means 12 concurrent single-robot solves, not one heterogeneous batched op.

## 5. Time estimate for WP2 (G1, 10s clip) — revise "1.5 weeks" upward to ~2.5-3 weeks

What's genuinely free (real, load-bearing infra, not boilerplate): robot loading from
URDF/YAML, differentiable batched FK, the self-collision CUDA kernel + G1's already-fitted
400-sphere model, joint-limit/vel/accel/jerk bound costs, warm-start plumbing pattern
(copy, don't even need to reuse code). This is a lot, and it's why "cuRobo helps" is still
true despite the PARTIAL verdict — the fallback path is a thin custom loop over solid
NVIDIA-maintained kernels, not a from-scratch reimplementation.

What ate most of my recon time and will likely eat the most implementation time:
understanding `SolverCore`/`RobotRollout`/`GoalRegistry`/`SolveState` deeply enough to
conclude they *don't* fit and confidently bypass them for the lower-level
`Kinematics.compute_kinematics` + `SelfCollisionDistance` path instead — that
archaeology is now done (this memo), so the implementer doesn't have to repeat it, but
should expect:
- ~2-3 days: get a bare Adam/L-BFGS loop over `q_{1:T}` converging on G1 with just FK +
  tracking cost (no collision/contact yet) — includes fighting tensor-shape conventions
  (`[batch,horizon,...]` throughout, quaternion convention is wxyz not xyzw in several
  places — `ToolPose`/`GoalToolPose` docstrings say wxyz, double-check against GMR's xyzw
  convention noted in `~/code/robodance/CLAUDE.md`, this is an easy silent-bug source).
- ~1-2 days: wire in `SelfCollisionDistance` against G1's existing sphere model +
  collision matrix; validate against `benchmark/metrics.py`'s existing self-collision
  metric from step 0 for a sanity cross-check.
- ~2-3 days: smoothness + contact-consistency custom terms, including hooking up the
  same contact-window detection already used for the step-0 foot-skate metric.
- ~2-3 days: tuning (loss weights, optimizer choice/LR/L-BFGS history size, whether 300
  frames @ 30fps as one optimization problem converges in reasonable wall-clock time or
  needs chunking/overlap-blending across sub-windows — cuRobo's own trajopt horizons are
  typically O(30-64) waypoints, not O(300); this is genuinely untested territory and the
  single biggest *remaining* unknown after this recon, worth a tiny standalone spike
  before committing to whole-10s-clip-as-one-problem).
- ~1 day buffer for the self-collision wiring quirk found during the smoke test (see
  Appendix): in a default `MotionRetargeterCfg(self_collision_check=True)` IK build, the
  `self_collision` cost did not actually get registered in the cost manager
  (`cm.get_cost_component_names()` returned only `['cspace', 'tool_pose']`) despite the
  flag and despite the robot model having spheres+pairs available. Not investigated to
  ground truth (out of scope for recon), but since we're bypassing `RobotCostManager`
  entirely in the recommended path (§3), this only matters as a "don't assume the flag
  alone is sufficient" warning if anyone later touches the native retargeter path.

**Net: ~2.5-3 weeks, not 1.5**, mostly because "1.5 weeks" reads like it assumed
`TrajOptSolver.solve_pose` could just be handed per-frame targets directly (it can't,
§1), while the actual path — thin custom loop on solid kernels — is more work than "call
the API" but meaningfully less than "reimplement everything," which is why it's not a
4+ week estimate either.

---

## Appendix: smoke-test commands (for reproducibility)

Run in `/data/curobo/curobo` with `/home/xinmiao/.conda/envs/curobo/bin/python`
(pre-existing env, cuRobo importable, RTX 5090 D v2 visible via `torch.cuda.is_available()`):

```python
from curobo._src.motion.motion_retargeter_cfg import MotionRetargeterCfg
from curobo._src.motion.motion_retargeter import MotionRetargeter
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria

cfg = MotionRetargeterCfg.create(
    robot="unitree_g1_29dof_retarget.yml",
    tool_pose_criteria={
        "pelvis": ToolPoseCriteria.track_position_and_orientation(xyz=[1,1,1], rpy=[0.3]*3),
        "left_wrist_yaw_link": ToolPoseCriteria.track_position_and_orientation(xyz=[1,1,1], rpy=[0.2]*3),
    },
    num_envs=1, use_mpc=False, self_collision_check=True,
)
mr = MotionRetargeter(cfg)
# mr.joint_names -> 35 entries (29 actuated G1 joints + 6 virtual floating-base DOF)
# mr.tool_frames -> 14 default tool links (pelvis, torso, shoulders/elbows/wrists, hip/knee/ankle L+R)
ik = mr._global_ik_solver
robot_model = ik.core.transition_model.robot_model
robot_model.total_spheres            # -> 400
robot_model.get_self_collision_config().collision_pairs.shape  # -> torch.Size([55414, 2])
[type(o).__name__ for o in ik.optimizer.optimizers]  # -> ['LBFGSOpt']
for r in ik.get_all_rollout_instances(include_optimizer_rollouts=True):
    if r.cost_manager is not None:
        print(r.cost_manager.get_cost_component_names())  # -> ['cspace', 'tool_pose']  (self_collision absent, see §5 caveat)
```

No install needed for WP2 prototyping — the `curobo` conda env at
`/home/xinmiao/.conda/envs/curobo` already has a working cuRobo + CUDA/warp toolchain
against this machine's RTX 5090. (Per `CLAUDE.md` conventions, keep this separate from
`gmr`.)
