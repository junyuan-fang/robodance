"""WP2 prototype: the real dancefleet method -- whole-sequence trajopt with
4 loss terms (tracking + smoothness + self-collision + foot-contact
consistency), built directly on curobo/spike_convergence.py (which already
proved whole-clip Adam/L-BFGS convergence and solved the joint-order /
quaternion gotchas -- reused here unchanged, see imports below).

See notes/wp2_prototype_report.md for the validation writeup and
notes/curobo_api_assessment.md §2-3 for the API recon this builds on.

New pieces added here:

1. Self-collision term: `SelfCollisionTerm` wraps
   `curobo._src.curobolib.cuda_ops.geometry.SelfCollisionDistance.apply`
   against `KinematicsState.robot_spheres` from the same `compute_kinematics`
   call already used for tracking. GOTCHA FOUND (not in the assessment memo,
   new this session): curobo's own `cost_self_collision.py` allocates the
   `out_distance` buffer as shape (batch, horizon, 1) -- this is BROKEN for
   autograd: the kernel's backward does `g_vec * grad_out_distance` where
   `g_vec` is (B,H,num_spheres,4); a 3-D (B,H,1) grad broadcasts against a
   4-D tensor by LEFT-padding a 1, producing (B,H,1)->(1,B,H,1), which then
   mismatches on the sphere-count dim instead of the intended sphere/coord
   dims. Confirmed by direct reproduction (RuntimeError: size mismatch at
   dim 2). Fix: allocate `out_distance` as (batch, horizon, 1, 1) instead --
   same flat memory layout (same numel, contiguous), so the CUDA kernel
   (which is told b/h/num_spheres/num_pairs explicitly as separate args, not
   inferred from out_distance's ndim) is unaffected, but now broadcasts
   correctly in backward. This likely explains the assessment memo's
   Appendix finding that `self_collision` never actually got registered in
   `RobtCostManager` in a real `MotionRetargeterCfg` build -- plausibly this
   path is not exercised end-to-end anywhere in this cuRobo checkout.
   Sign convention (confirmed empirically, brute-force cross-checked against
   raw sphere-pair distances): the kernel returns POSITIVE values for
   penetrating configurations (magnitude ~ penetration depth in meters,
   already netting out `sphere_padding`), <=0 for clear/safe configurations.
   So the loss is a hinge: `dist.clamp(min=0)`.

2. Foot-contact consistency term.

   ROUND 2 (2026-07-21, see notes/wp2_round2_report.md): FIXED to track the
   literal SAME body `benchmark/metrics.py`'s structural detector scores for
   G1 -- `left/right_toe_link`, not `left/right_ankle_roll_link` (round 1's
   choice, flagged there as a "known mismatch" and confirmed here as the
   leading suspect for the +68%..+113% skate regression). cuRobo's G1 URDF
   (`g1_29dof_rev_1_0.urdf`) has NO toe_link body at all (checked directly:
   zero "toe" hits in the URDF and in the retarget yml's `tool_frames` list)
   so toe_link cannot be added as a cuRobo tool_frame/tracked link the way
   ankle_roll_link is. Fix: toe_link is a FIXED (non-actuated) child of
   ankle_roll_link in GMR's MJCF (`g1_mocap_29dof.xml`) -- confirmed via
   direct MuJoCo model introspection this session: `body_pos=[0.1, 0, -0.02]`,
   `body_quat=identity` relative to its parent, same offset for both sides.
   Composing cuRobo's differentiable ankle_roll_link FK (position +
   quaternion, both available on `state.tool_poses`) with this constant
   local offset gives the EXACT toe_link world position -- not an
   approximation. Empirically validated against an independent MuJoCo FK
   reference (`mujoco_fk_ref.py`, extended this session to also dump
   left/right_toe_link) before trusting it: max position error across 4
   sample frames of a 300-frame clip was 0.000mm (see
   `notes/wp2_round2_report.md` "Validation" section). GOTCHA hunted for and
   ruled out: cuRobo's `tool_poses.quaternion` convention is wxyz (per the
   module docstring's existing note and the API assessment memo) -- the
   quat-rotate helper below (`quat_rotate`) assumes wxyz; this was exactly
   what the 0.000mm validation confirmed, not assumed.

   Contact windows are (still) computed once from the REFERENCE
   (pre-optimization) trajectory using the same percentile-based rule
   metrics.py uses (below the per-foot 5th-percentile height + 2cm margin)
   -- this part of round 1's design already matched metrics.py's rule, it
   was only WHICH body's z-height fed into it that was wrong; round 2 keeps
   the percentile rule but now runs it on the (reference) toe z-height,
   toggle via `LossWeights.use_toe_contact` (default True; False reproduces
   round 1's ankle-based behavior, kept for the A/B isolation test in
   notes/wp2_round2_report.md). Windows remain frozen from the reference
   trajectory (not recomputed every iteration) -- deliberately unchanged
   from round 1, since metrics.py itself only ever scores the FINAL
   trajectory once (not per-iteration), so freezing the window definition
   from a fixed reference is not itself a source of the round-1 mismatch;
   the mismatch was the body, not the freezing.

3. Robust (Huber) tracking loss (round 2, problem 1's secondary suspect):
   round 1's report flagged a handful of outlier frames with large (up to
   33cm) local tracking error creating brief high-velocity spikes that may
   dominate metrics.py's mean-over-contact-frames skate statistic. Toggle
   via `LossWeights.tracking_huber_delta` (meters; 0.0 = original squared-L2
   behavior, matches round 1 exactly). When > 0, each tracked link's
   per-frame position error becomes Huber-shaped in the raw Euclidean
   distance (quadratic below delta, linear above) -- identical to round 1's
   squared-error behavior for typical frames (below delta) but with a
   BOUNDED gradient magnitude for outlier frames above delta, instead of a
   gradient that grows linearly with the error (as squared-L2's does),
   intended to stop a few bad frames from dominating the optimization.

4. Root/base smoothness term (round 2, problem 2 -- CONFIRMED root cause,
   not a suspect): round 1's smoothness term only regularized the 29
   actuated joint columns (`ACTUATED_SLICE`); the 6 floating-base columns
   (x/y/z translation + XYZ Euler) were completely unregularized, causing
   root_jerk_m_s3 to regress +101%..+144%. Fix: `LossWeights.root_smooth`
   adds a separately-weighted 3rd-difference smoothness term on the base
   TRANSLATION columns only (`q[:, :, 0:3]`), matching exactly the
   `root_jerk_m_s3` metric metrics.py actually measures (its jerk is
   computed from `mot["root_pos"]` only -- no root-ROTATION jerk metric
   exists in metrics.py, checked directly). Root ROTATION smoothness was
   investigated and DELIBERATELY left out of the default loss (see
   `notes/wp2_round2_report.md` "Root rotation: investigated, not
   regularized" for the full reasoning) -- a diagnostic this session found
   the raw Euler yaw column wraps through +-pi on all 3 tested sequences,
   producing spurious 3rd-difference spikes up to 18.85 rad (vs ~1.4 rad
   max on the other two rotation axes and ~0.001-0.03 rad^2 typical
   mean-squared 3rd-diff on actuated joints) purely from angle wraparound,
   not real motion. Naively regularizing raw-Euler 3rd-difference would
   fight these wrap artifacts, not real jerk -- unwrapping first would fix
   it but is real added scope for a quantity metrics.py doesn't even score;
   flagged as follow-up work, not implemented here.

Run with (from /data/curobo/curobo, curobo conda env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/wp2_prototype.py \
      --dance walk1 --preset full --n-iters 400 --out-dir ../results/wp2_v1

Round-1 (pre-fix) script frozen at wp2_prototype_v0.py for reproducibility;
round-1 results untouched at results/wp2_v0/.
"""
import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spike_convergence import (  # noqa: E402  (reuse, don't re-derive)
    build_retargeter, pkl_to_q, jerk_metric, GMR_DOF_ORDER, TOOL_FRAMES, DEVICE,
)
from curobo._src.state.state_joint import JointState  # noqa: E402
from curobo._src.curobolib.cuda_ops.geometry import SelfCollisionDistance  # noqa: E402

GMR_OUT = "/home/xinmiao/code/GMR/outputs"
LEFT_ANKLE = "left_ankle_roll_link"
RIGHT_ANKLE = "right_ankle_roll_link"
# Fixed (non-actuated) local offset of left/right_toe_link relative to its
# parent ankle_roll_link in GMR's G1 MJCF (g1_mocap_29dof.xml) -- confirmed
# via direct MuJoCo model introspection this session (both sides identical):
# body_pos=[0.1, 0, -0.02], body_quat=identity. Used to compute an EXACT
# virtual toe_link world pose from cuRobo's ankle FK (see module docstring
# point 2 and `toe_positions()` below); validated to 0.000mm against an
# independent MuJoCo FK reference, see notes/wp2_round2_report.md.
TOE_LOCAL_OFFSET = torch.tensor([0.1, 0.0, -0.02], dtype=torch.float32)
CONTACT_SIDES = ("left", "right")
# cuRobo's q layout (per mr.joint_names / spike_convergence.py): columns 0:6
# are the floating-base virtual joints (x,y,z translation + XYZ Euler), 6:35
# are the 29 actuated joints in cuRobo's own order. Reused from the same
# convention spike_convergence.py's noise-injection already relies on
# (`q0[:, 6:] += noise`) -- not re-derived here.
ACTUATED_SLICE = slice(6, None)
ROOT_POS_SLICE = slice(0, 3)  # base x,y,z translation columns
FPS = 30.0
DT = 1.0 / FPS
CONTACT_MARGIN = 0.02  # m, same convention as benchmark/metrics.py


def quat_rotate(q_wxyz, v):
    """Rotate vector(s) v [...,3] by quaternion(s) q_wxyz [...,4] (w,x,y,z) --
    cuRobo's `tool_poses.quaternion` convention (per the module docstring's
    existing xyzw/wxyz note). Differentiable, broadcastable. Validated
    (round 2) against an independent MuJoCo FK reference via the ankle ->
    toe offset composition, see module docstring point 2."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    rx = (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - w * z) * vy + 2 * (x * z + w * y) * vz
    ry = 2 * (x * y + w * z) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - w * x) * vz
    rz = 2 * (x * z - w * y) * vx + 2 * (y * z + w * x) * vy + (1 - 2 * (x * x + y * y)) * vz
    return torch.stack([rx, ry, rz], dim=-1)


# --------------------------------------------------------------------------
# Weights config -- deliberately a plain dataclass, not inline magic numbers,
# so a Pareto sweep later is just "construct N of these and loop."
# --------------------------------------------------------------------------
@dataclass
class LossWeights:
    # Defaults picked via a short manual tuning pass on a 300-frame dance1
    # subset (see notes/wp2_prototype_report.md "weight tuning" section) --
    # NOT a rigorously swept optimum, just a point that keeps tracking error
    # in single-digit mm while giving the other 3 terms real room to act.
    # `smooth` is large because it multiplies a *squared 3rd-difference of
    # joint angle* (rad^2, values ~1e-5 range) not a position error, so it
    # needs a much bigger weight than `tracking` (m^2, ~1e-4..1e-6 range) to
    # matter at all -- this is exactly why these need to be a config, not
    # inline constants: the natural magnitudes of the 4 terms differ by
    # orders of magnitude and any Pareto sweep has to account for that.
    tracking: float = 30.0
    smooth: float = 2000.0
    selfcoll: float = 150.0
    contact: float = 10.0
    # --- round 2 additions (notes/wp2_round2_report.md) ---
    # Problem 2 fix (confirmed root cause): base-translation smoothness,
    # separately weighted since root_pos's natural 3rd-diff^2 magnitude
    # (~1e-6..1e-5, measured empirically this session) is smaller than the
    # actuated joints' (~1e-3..2.5e-2) -- see the report for the tuning pass
    # that picked this default. Empirical sweep (1e5/3e5/1e6/3e6, dance1,
    # measured through metrics.py) found root_jerk_m_s3 saturates at the
    # SMALLEST tested value already (10.63, vs baseline 95.79 and round-1's
    # 210.34) with no further gain at higher weights -- but skate got
    # slightly WORSE as this weight increased (14.85 @ 1e5 -> 15.47 @ 3e6),
    # a real trade-off (over-constraining root translation costs foot-
    # placement precision) -- picked the smallest saturating value, 1e5, to
    # get the root-jerk fix "for free" without paying more skate than
    # necessary.
    root_smooth: float = 100000.0
    # Problem 1 fix A: contact term tracks left/right_toe_link (via ankle FK
    # + fixed offset) instead of round 1's left/right_ankle_roll_link, i.e.
    # the SAME body benchmark/metrics.py scores for G1. False reproduces
    # round 1's ankle-based contact term (kept for the A/B isolation test).
    use_toe_contact: bool = True
    # Problem 1 fix B: Huber-shaped (robust) tracking loss on each tracked
    # link's raw Euclidean position error, in meters; 0.0 = original
    # squared-L2 behavior (matches round 1 exactly). See module docstring
    # point 3. DEFAULT OFF (0.0): an A/B isolation test (dance1 + fight1,
    # delta=0.03, measured through metrics.py) found this fix does NOT move
    # the needle on skate -- with the toe-contact fix (below) already on,
    # adding Huber changed skate from 14.46->14.85 cm/s on dance1 (+2.7%)
    # and 34.48->37.05 cm/s on fight1 (+7.4%), i.e. neutral-to-slightly-
    # WORSE, not an improvement. Kept as a toggle (not deleted) since the
    # task explicitly asked both candidate fixes to be tried and reported;
    # see notes/wp2_round2_report.md for the full isolation-test numbers.
    tracking_huber_delta: float = 0.0

    def zeroed(self, *names):
        d = asdict(self)
        for n in names:
            d[n] = 0.0
        return LossWeights(**d)


PRESETS = {
    # Round-2 recommended configuration: toe-contact fix (problem 1 fix A,
    # confirmed effective) + root-smoothness fix (problem 2, confirmed
    # effective) ON; Huber tracking loss (problem 1 fix B, confirmed NOT
    # effective, see the field docstring above) OFF by default. See
    # notes/wp2_round2_report.md for the 3-way comparison against baseline
    # and round-1's "full".
    "full": LossWeights(),
    "no_collision": LossWeights().zeroed("selfcoll"),
    "no_smooth": LossWeights().zeroed("smooth"),
    "no_contact": LossWeights().zeroed("contact"),
    "tracking_only": LossWeights(tracking=1.0, smooth=0.0, selfcoll=0.0, contact=0.0,
                                  root_smooth=0.0, use_toe_contact=False,
                                  tracking_huber_delta=0.0),
    # --- round 2 A/B isolation presets (problem 1's two candidate fixes,
    # tested independently; root_smooth stays ON in all of them since it's
    # an orthogonal, already-confirmed fix for problem 2, not part of the
    # skate A/B test) ---
    "v1_neither": LossWeights(use_toe_contact=False, tracking_huber_delta=0.0),
    "v1_contact_fix_only": LossWeights(use_toe_contact=True, tracking_huber_delta=0.0),
    "v1_huber_only": LossWeights(use_toe_contact=False, tracking_huber_delta=0.03),
    "v1_full": LossWeights(use_toe_contact=True, tracking_huber_delta=0.03),
    # Pareto sweep v0 knee point (notes/pareto_sweep_g1_report.md,
    # curobo/pareto_sweep_g1.py): "full"'s smooth/selfcoll/contact scaled
    # down by 20x (k=0.05 in the sweep's notation) relative to tracking.
    # Found by a systematic sweep (k in {0,0.05,0.1,0.2,0.3,1,3,10}) across
    # walk1/dance1/fight1 to be the minimum-skate point on ALL THREE
    # sequences (a U-shaped frontier, not monotonic) -- gets skate to
    # AT-OR-BELOW baseline on every tested sequence including fight1
    # (previously +90.0% at "full"'s k=1.0, now -6.3% at this preset), while
    # retaining large jerk/root_jerk/selfcoll gains (though selfcoll gains
    # are somewhat smaller here than at "full" -- see the report's "Residual
    # trade-off" section, skate-optimal is not exactly selfcoll-optimal).
    # Kept as a NEW preset rather than overwriting "full" so round 2's exact
    # point stays reproducible.
    "pareto_v0": LossWeights(tracking=30.0, smooth=100.0, selfcoll=7.5, contact=0.5,
                              root_smooth=100000.0, use_toe_contact=True,
                              tracking_huber_delta=0.0),
}


# --------------------------------------------------------------------------
# Self-collision term
# --------------------------------------------------------------------------
class SelfCollisionTerm:
    """Wraps SelfCollisionDistance.apply against a fixed (batch, horizon).
    See module docstring for the out_distance-shape gotcha this works around.
    """

    def __init__(self, robot_model, batch_size, horizon, device=DEVICE):
        self.cfg = robot_model.get_self_collision_config()
        self.device = device
        B, H = batch_size, horizon
        num_spheres = self.cfg.num_spheres
        # NOTE: (B,H,1,1) not (B,H,1) -- see module docstring gotcha.
        self.out_distance = torch.zeros((B, H, 1, 1), device=device, dtype=torch.float32)
        self.out_grad = torch.zeros((B, H, num_spheres, 4), device=device, dtype=torch.float32)
        self.pair_distance = torch.zeros((1,), device=device, dtype=torch.float32)
        self.sparse_idx = torch.zeros((B, H, num_spheres), device=device, dtype=torch.uint8)
        self.weight = torch.ones((1,), device=device, dtype=torch.float32)
        self.block_batch_max_index = torch.zeros(
            (B, H, self.cfg.num_blocks_per_batch, 2), device=device, dtype=torch.int16)
        self.block_batch_max_value = torch.zeros(
            (B, H, self.cfg.num_blocks_per_batch), device=device, dtype=torch.float32)

    def compute(self, robot_spheres):
        """robot_spheres: [B,H,num_spheres,4] from KinematicsState.robot_spheres.
        Returns raw penetration distance [B,H,1,1]; positive = penetrating."""
        return SelfCollisionDistance.apply(
            robot_spheres, self.out_distance, self.out_grad, self.pair_distance,
            self.sparse_idx, self.weight, self.cfg.sphere_padding, self.cfg.collision_pairs,
            self.block_batch_max_value, self.block_batch_max_index,
            self.cfg.num_blocks_per_batch, self.cfg.max_threads_per_block,
            False, True,
        )

    def loss(self, robot_spheres):
        dist = self.compute(robot_spheres)
        return dist.clamp(min=0).mean(), dist


# --------------------------------------------------------------------------
# Kinematics helpers (single compute_kinematics call per iter, shared by
# tracking + self-collision + contact terms -- avoids the redundant second
# FK pass spike_convergence.py's get_fk_positions() would otherwise cause)
# --------------------------------------------------------------------------
def compute_state(robot_model, joint_names, q_t):
    js = JointState(position=q_t, joint_names=joint_names)
    return robot_model.compute_kinematics(js)


def tool_positions(state, robot_model, link_names):
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    return {n: state.tool_poses.position[:, :, idx[n], :] for n in link_names}


def toe_positions(state, robot_model):
    """EXACT left/right_toe_link world position, computed by composing
    cuRobo's ankle_roll_link FK (position + quaternion) with the fixed local
    offset TOE_LOCAL_OFFSET -- see module docstring point 2 and the
    quat_rotate() docstring. Returns dict{"left"/"right": [B,T,3]}."""
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    offset = TOE_LOCAL_OFFSET.to(state.tool_poses.position.device)
    out = {}
    for side, ankle in (("left", LEFT_ANKLE), ("right", RIGHT_ANKLE)):
        pos = state.tool_poses.position[:, :, idx[ankle], :]
        quat = state.tool_poses.quaternion[:, :, idx[ankle], :]
        out[side] = pos + quat_rotate(quat, offset)
    return out


def ankle_positions(state, robot_model):
    """Round-1-compatible ankle_roll_link position, keyed "left"/"right" like
    toe_positions() so contact_loss/compute_contact_masks don't need to know
    which body they're operating on -- used when use_toe_contact=False."""
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    return {"left": state.tool_poses.position[:, :, idx[LEFT_ANKLE], :],
            "right": state.tool_poses.position[:, :, idx[RIGHT_ANKLE], :]}


def contact_frame_positions(state, robot_model, use_toe_contact):
    """Dispatch to toe_positions() (round-2 fix, problem 1 fix A) or
    ankle_positions() (round-1 behavior, kept for the A/B isolation test)."""
    return toe_positions(state, robot_model) if use_toe_contact else ankle_positions(state, robot_model)


# --------------------------------------------------------------------------
# Contact windows (self-contained heuristic, see module docstring). Keyed by
# generic "left"/"right" (not link name) so the same code path works for
# either the round-2 toe fix or round-1's ankle behavior.
# --------------------------------------------------------------------------
def compute_contact_masks(ref_contact_pos):
    """ref_contact_pos: dict{"left"/"right": [1,T,3]} from the reference
    (pre-optimization) trajectory, already resolved to the body
    use_toe_contact selects (toe or ankle). Returns dict{side: bool [T]}."""
    masks = {}
    for side in CONTACT_SIDES:
        z = ref_contact_pos[side][0, :, 2].detach().cpu().numpy()
        thresh = np.percentile(z, 5) + CONTACT_MARGIN
        masks[side] = torch.tensor(z < thresh, device=DEVICE)
    return masks


def contact_loss(state, robot_model, contact_masks, use_toe_contact):
    pos = contact_frame_positions(state, robot_model, use_toe_contact)
    total, n = 0.0, 0
    for side in CONTACT_SIDES:
        xy = pos[side][0, :, :2]  # [T,2]
        vxy = (xy[1:] - xy[:-1]) / DT  # [T-1,2]
        m = contact_masks[side]
        in_contact = m[:-1] & m[1:]
        if in_contact.any():
            v2 = (vxy[in_contact] ** 2).sum(-1)
            total = total + v2.sum()
            n += int(in_contact.sum().item())
    if n == 0:
        return torch.tensor(0.0, device=DEVICE)
    return total / n


# --------------------------------------------------------------------------
# pkl <-> q conversion (inverse of spike_convergence.pkl_to_q)
# --------------------------------------------------------------------------
def q_to_pkl_fields(q_np, joint_names):
    name_idx = {n: i for i, n in enumerate(joint_names)}
    T = q_np.shape[0]
    root_pos = np.stack([
        q_np[:, name_idx["base_j_x"]],
        q_np[:, name_idx["base_j_y"]],
        q_np[:, name_idx["base_j_z"]],
    ], axis=1)
    euler_xyz = np.stack([
        q_np[:, name_idx["base_j_xtheta"]],
        q_np[:, name_idx["base_j_ytheta"]],
        q_np[:, name_idx["base_j_ztheta"]],
    ], axis=1)
    root_rot = Rotation.from_euler("XYZ", euler_xyz, degrees=False).as_quat()  # xyzw
    dof_pos = np.zeros((T, len(GMR_DOF_ORDER)), dtype=np.float32)
    for j, name in enumerate(GMR_DOF_ORDER):
        dof_pos[:, j] = q_np[:, name_idx[name]]
    return {
        "root_pos": root_pos.astype(np.float32),
        "root_rot": root_rot.astype(np.float32),
        "dof_pos": dof_pos,
        "fps": int(FPS),
    }


# --------------------------------------------------------------------------
# Main optimizer
# --------------------------------------------------------------------------
def optimize(mr, pkl_path, weights: LossWeights, n_iters=600, lr=1.5e-2,
             max_frames=None, log_every=100, lr_decay_every=150, lr_decay_gamma=0.6):
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    q_ik_np, T = pkl_to_q(pkl_path, max_frames or 10**9, joint_names)
    q_ik = torch.tensor(q_ik_np[None], device=DEVICE, dtype=torch.float32)

    with torch.no_grad():
        ref_state = compute_state(robot_model, joint_names, q_ik)
        targets = {k: v.detach().clone() for k, v in
                   tool_positions(ref_state, robot_model, TOOL_FRAMES).items()}
        # Round 2 fix (problem 1, fix A): contact windows now computed from
        # the SAME body (toe, via ankle FK + fixed offset) metrics.py scores
        # -- see module docstring point 2. weights.use_toe_contact=False
        # reproduces round 1's ankle-based windows (A/B isolation presets).
        ref_contact = {k: v.detach().clone() for k, v in
                       contact_frame_positions(ref_state, robot_model, weights.use_toe_contact).items()}
    contact_masks = compute_contact_masks(ref_contact)

    # jerk on actuated joints only -- see ACTUATED_SLICE comment; this is the
    # quantity that's actually comparable to benchmark/metrics.py's
    # jerk_mean_rad_s3 (up to the dt^3/abs-vs-squared normalization
    # difference, which is a monotonic rescaling for before/after ratios).
    jerk_before = jerk_metric(q_ik[:, :, ACTUATED_SLICE])

    selfcoll_term = SelfCollisionTerm(robot_model, batch_size=1, horizon=T)

    # Warm start = the baseline IK trajectory itself (no noise injection --
    # this is the real method, not a convergence-robustness test; we start
    # AT the reference and see how far the 3 consistency terms pull us away
    # while the tracking term fights to stay close).
    q_var = q_ik.clone().detach().requires_grad_(True)

    opt = torch.optim.Adam([q_var], lr=lr)
    # Simple step decay: the spike memo noted fixed-LR Adam oscillates near
    # the optimum on long runs rather than settling; this prototype's own
    # tuning (see wp2_prototype_report.md) hit the same thing once the
    # contact term was in the loop (contact_loss visibly climbs back up
    # after ~iter 200-300 at a fixed LR) -- decay instead of relying on a
    # fixed iteration budget landing exactly at the minimum.
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_decay_every, gamma=lr_decay_gamma)

    torch.cuda.synchronize()
    t0 = time.time()
    history = []
    n_selfcoll_frames_before = None

    for it in range(n_iters):
        opt.zero_grad()
        state = compute_state(robot_model, joint_names, q_var)
        pos = tool_positions(state, robot_model, TOOL_FRAMES)
        # Round 2 fix (problem 1, fix B): Huber-shaped tracking loss on the
        # raw per-frame Euclidean position error, quadratic below
        # tracking_huber_delta (identical to round 1's squared-L2) and
        # linear above it (bounded gradient for outlier frames) -- see
        # module docstring point 3. tracking_huber_delta=0.0 reproduces
        # round 1's ((pos-target)**2).sum(-1).mean() exactly.
        def _link_term(k):
            dist2 = ((pos[k] - targets[k]) ** 2).sum(-1)  # [B,T], squared distance
            delta = weights.tracking_huber_delta
            if delta <= 0:
                return dist2
            dist = dist2.clamp(min=1e-12).sqrt()
            lin = delta * (2 * dist - delta)
            return torch.where(dist <= delta, dist2, lin)
        track_loss = sum(_link_term(k).mean() for k in TOOL_FRAMES) / len(TOOL_FRAMES)

        # Jerk-style (3rd-difference) smoothness, matching benchmark/metrics.py's
        # jerk definition directly -- deliberately NOT the spike's 2nd-difference
        # (acceleration) term: tuning showed acceleration-smoothness does not
        # reliably suppress 3rd-difference jerk once the contact/selfcoll terms
        # are pulling on individual frames (see wp2_prototype_report.md).
        # ACTUATED_SLICE only (cols 6:, the 29 actuated joints) -- NOT the
        # floating-base columns 0:6. Bug found during tuning: q's first 6
        # columns are base x/y/z position (meters) + Euler angles, and for a
        # locomoting sequence (walk1) the translation columns have much
        # larger absolute 3rd-differences than joint angles do, so an
        # unsliced smooth_loss ends up almost entirely optimizing base-path
        # smoothness rather than joint-angle jerk -- exactly the quantity
        # metrics.py actually reports (its jerk is computed from `dof_pos`
        # only, root jerk is a separate metric). Restricting here keeps the
        # loss aligned with what's being validated.
        q_act = q_var[:, :, ACTUATED_SLICE]
        d3 = q_act[:, 3:, :] - 3 * q_act[:, 2:-1, :] + 3 * q_act[:, 1:-2, :] - q_act[:, :-3, :]
        smooth_loss = (d3 ** 2).mean()

        # Round 2 fix (problem 2, CONFIRMED root cause): separately-weighted
        # 3rd-difference smoothness on base TRANSLATION only (cols 0:3) --
        # matches exactly the root_jerk_m_s3 metric metrics.py measures
        # (computed from mot["root_pos"] only). Root ROTATION deliberately
        # NOT regularized here -- see module docstring point 4 for why (raw
        # Euler yaw wraparound produces spurious 18+ rad 3rd-difference
        # spikes that would fight the optimizer, not real jerk).
        q_root = q_var[:, :, ROOT_POS_SLICE]
        d3_root = q_root[:, 3:, :] - 3 * q_root[:, 2:-1, :] + 3 * q_root[:, 1:-2, :] - q_root[:, :-3, :]
        root_smooth_loss = (d3_root ** 2).mean()

        sc_loss, sc_dist = selfcoll_term.loss(state.robot_spheres)
        if it == 0:
            n_selfcoll_frames_before = int((sc_dist.reshape(-1) > 0).sum().item())

        c_loss = contact_loss(state, robot_model, contact_masks, weights.use_toe_contact)

        loss = (weights.tracking * track_loss + weights.smooth * smooth_loss
                + weights.root_smooth * root_smooth_loss
                + weights.selfcoll * sc_loss + weights.contact * c_loss)

        if not torch.isfinite(loss):
            print(f"[iter {it}] NaN/Inf loss, stopping")
            break
        loss.backward()
        opt.step()
        scheduler.step()

        track_rmse = track_loss.sqrt().item()
        history.append({
            "iter": it, "loss": loss.item(), "track_rmse_m": track_rmse,
            "smooth": smooth_loss.item(), "root_smooth": root_smooth_loss.item(),
            "selfcoll": sc_loss.item(), "contact": c_loss.item(),
        })
        if it % log_every == 0 or it == n_iters - 1:
            print(f"[iter {it:4d}] loss={loss.item():.4e} track={track_rmse*1000:.2f}mm "
                  f"smooth={smooth_loss.item():.3e} root_smooth={root_smooth_loss.item():.3e} "
                  f"selfcoll={sc_loss.item():.3e} contact={c_loss.item():.3e}", flush=True)

    torch.cuda.synchronize()
    wall_time = time.time() - t0

    q_final = q_var.detach()
    jerk_after = jerk_metric(q_final[:, :, ACTUATED_SLICE])
    # internal (not metrics.py) root-pos jerk diagnostic, same jerk_metric
    # helper applied to the root-translation columns -- lets opt_result_*
    # json show the problem-2 fix's before/after without needing metrics.py.
    jerk_root_before = jerk_metric(q_ik[:, :, ROOT_POS_SLICE])
    jerk_root_after = jerk_metric(q_final[:, :, ROOT_POS_SLICE])
    with torch.no_grad():
        final_state = compute_state(robot_model, joint_names, q_final)
        final_pos = tool_positions(final_state, robot_model, TOOL_FRAMES)
        per_link_err = {k: ((final_pos[k] - targets[k]) ** 2).sum(-1).sqrt() for k in TOOL_FRAMES}
        mean_track_err_mm = float(np.mean([v.mean().item() for v in per_link_err.values()]) * 1000)
        max_track_err_mm = float(np.max([v.max().item() for v in per_link_err.values()]) * 1000)
        _, sc_dist_final = selfcoll_term.loss(final_state.robot_spheres)
        n_selfcoll_frames_after = int((sc_dist_final.reshape(-1) > 0).sum().item())

    q_final_np = q_final[0].cpu().numpy()
    pkl_fields = q_to_pkl_fields(q_final_np, joint_names)

    result = {
        "T": T, "n_iters": len(history), "wall_time_s": wall_time,
        "mean_track_err_mm": mean_track_err_mm, "max_track_err_mm": max_track_err_mm,
        "jerk_q_before": jerk_before, "jerk_q_after": jerk_after,
        "jerk_root_before": jerk_root_before, "jerk_root_after": jerk_root_after,
        "selfcoll_frames_before": n_selfcoll_frames_before,
        "selfcoll_frames_after": n_selfcoll_frames_after,
        "weights": asdict(weights),
        "history_tail": history[-5:] if history else [],
    }
    return pkl_fields, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dance", required=True, help="e.g. walk1, dance1, fight1")
    ap.add_argument("--preset", default="full", choices=list(PRESETS.keys()))
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "wp2_v1"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    pkl_path = os.path.join(GMR_OUT, f"g1_lafan_{args.dance}_stage.pkl")
    weights = PRESETS[args.preset]

    print(f"Loading G1 retargeter...")
    mr = build_retargeter()

    print(f"Optimizing {args.dance} (preset={args.preset}, n_iters={args.n_iters}) ...")
    pkl_fields, result = optimize(mr, pkl_path, weights, n_iters=args.n_iters,
                                   lr=args.lr, max_frames=args.max_frames)

    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = args.tag or args.preset
    os.makedirs(args.out_dir, exist_ok=True)
    out_pkl = os.path.join(args.out_dir, f"g1_lafan_{args.dance}_wp2_{tag}_{ts}.pkl")
    out_json = os.path.join(args.out_dir, f"opt_result_{args.dance}_{tag}_{ts}.json")

    with open(out_pkl, "wb") as f:
        pickle.dump(pkl_fields, f)
    with open(out_json, "w") as f:
        json.dump({"dance": args.dance, "preset": args.preset, "pkl_out": out_pkl,
                    **result}, f, indent=1)

    print(f"\n[done] wall_time={result['wall_time_s']:.1f}s "
          f"mean_track_err={result['mean_track_err_mm']:.2f}mm "
          f"jerk {result['jerk_q_before']:.3e} -> {result['jerk_q_after']:.3e} "
          f"root_jerk {result['jerk_root_before']:.3e} -> {result['jerk_root_after']:.3e} "
          f"selfcoll_frames {result['selfcoll_frames_before']} -> {result['selfcoll_frames_after']}")
    print(f"[done] saved pkl -> {out_pkl}")
    print(f"[done] saved result json -> {out_json}")


if __name__ == "__main__":
    main()
