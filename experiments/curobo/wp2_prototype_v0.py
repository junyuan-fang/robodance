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

2. Foot-contact consistency term: self-contained, NOT wired to
   `benchmark/metrics.py`'s new kinematic-tree foot detector. That detector
   operates on MJCF body trees (different domain -- it needs a `mj.MjModel`,
   whereas this optimizer only has cuRobo's URDF-derived tool_frames) and,
   per the task brief, unifying the two is out of scope for this prototype.
   Instead: contact windows are computed once from the REFERENCE (pre-
   optimization) trajectory's ankle-link FK z-height, using the same
   percentile-based rule metrics.py uses (below the per-foot 5th-percentile
   height + 2cm margin), on `left_ankle_roll_link` / `right_ankle_roll_link`
   (cuRobo's tracked tool frames -- note metrics.py's structural detector
   actually picks `left/right_toe_link` for G1, a few cm further out on the
   same foot; using ankle-roll here is a reasonable proxy since it's the
   terminal frame available in `TOOL_FRAMES`, but it is NOT the identical
   link, and this note should be read before treating the two skate numbers
   as measuring literally the same body). Contact windows are frozen from
   the reference trajectory (not recomputed during optimization), matching
   the intuition "the reference motion tells you when a foot should be
   planted"; the loss then penalizes horizontal foot velocity of the
   OPTIMIZATION VARIABLE during those frozen windows.

Run with (from /data/curobo/curobo, curobo conda env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/wp2_prototype.py \
      --dance walk1 --preset full --n-iters 400 --out-dir ../results/wp2_v0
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
# cuRobo's q layout (per mr.joint_names / spike_convergence.py): columns 0:6
# are the floating-base virtual joints (x,y,z translation + XYZ Euler), 6:35
# are the 29 actuated joints in cuRobo's own order. Reused from the same
# convention spike_convergence.py's noise-injection already relies on
# (`q0[:, 6:] += noise`) -- not re-derived here.
ACTUATED_SLICE = slice(6, None)
FPS = 30.0
DT = 1.0 / FPS
CONTACT_MARGIN = 0.02  # m, same convention as benchmark/metrics.py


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

    def zeroed(self, *names):
        d = asdict(self)
        for n in names:
            d[n] = 0.0
        return LossWeights(**d)


PRESETS = {
    "full": LossWeights(),
    "no_collision": LossWeights().zeroed("selfcoll"),
    "no_smooth": LossWeights().zeroed("smooth"),
    "no_contact": LossWeights().zeroed("contact"),
    "tracking_only": LossWeights(tracking=1.0, smooth=0.0, selfcoll=0.0, contact=0.0),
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


# --------------------------------------------------------------------------
# Contact windows (self-contained heuristic, see module docstring)
# --------------------------------------------------------------------------
def compute_contact_masks(ref_positions):
    """ref_positions: dict{LEFT_ANKLE/RIGHT_ANKLE: [1,T,3]} from the reference
    (pre-optimization) trajectory. Returns dict{name: bool tensor [T]}."""
    masks = {}
    for name in (LEFT_ANKLE, RIGHT_ANKLE):
        z = ref_positions[name][0, :, 2].detach().cpu().numpy()
        thresh = np.percentile(z, 5) + CONTACT_MARGIN
        masks[name] = torch.tensor(z < thresh, device=DEVICE)
    return masks


def contact_loss(state, robot_model, contact_masks):
    pos = tool_positions(state, robot_model, [LEFT_ANKLE, RIGHT_ANKLE])
    total, n = 0.0, 0
    for name in (LEFT_ANKLE, RIGHT_ANKLE):
        xy = pos[name][0, :, :2]  # [T,2]
        vxy = (xy[1:] - xy[:-1]) / DT  # [T-1,2]
        m = contact_masks[name]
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
        ref_ankle = {k: v.detach().clone() for k, v in
                     tool_positions(ref_state, robot_model, [LEFT_ANKLE, RIGHT_ANKLE]).items()}
    contact_masks = compute_contact_masks(ref_ankle)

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
        track_loss = sum(((pos[k] - targets[k]) ** 2).sum(-1).mean() for k in TOOL_FRAMES) / len(TOOL_FRAMES)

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

        sc_loss, sc_dist = selfcoll_term.loss(state.robot_spheres)
        if it == 0:
            n_selfcoll_frames_before = int((sc_dist.reshape(-1) > 0).sum().item())

        c_loss = contact_loss(state, robot_model, contact_masks)

        loss = (weights.tracking * track_loss + weights.smooth * smooth_loss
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
            "smooth": smooth_loss.item(), "selfcoll": sc_loss.item(), "contact": c_loss.item(),
        })
        if it % log_every == 0 or it == n_iters - 1:
            print(f"[iter {it:4d}] loss={loss.item():.4e} track={track_rmse*1000:.2f}mm "
                  f"smooth={smooth_loss.item():.3e} selfcoll={sc_loss.item():.3e} "
                  f"contact={c_loss.item():.3e}", flush=True)

    torch.cuda.synchronize()
    wall_time = time.time() - t0

    q_final = q_var.detach()
    jerk_after = jerk_metric(q_final[:, :, ACTUATED_SLICE])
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
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "wp2_v0"))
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
          f"selfcoll_frames {result['selfcoll_frames_before']} -> {result['selfcoll_frames_after']}")
    print(f"[done] saved pkl -> {out_pkl}")
    print(f"[done] saved result json -> {out_json}")


if __name__ == "__main__":
    main()
