"""Fleet expansion: run the G1-validated WP2 method (curobo/wp2_prototype.py)
on 3 new robots (unitree_h1 19dof, pnd_adam 25dof, unitree_h2 31dof) --
the DOF-spread picks from notes/fleet_config_audit.md. See
notes/fleet_expand_3robot_report.md for the full writeup.

REUSES, DOES NOT RE-DERIVE:
  - `LossWeights` / `PRESETS` (incl. the winning `"pareto_v0"` preset,
    k=0.05 knee point from notes/pareto_sweep_g1_report.md) from
    wp2_prototype.py, unchanged.
  - The exact self-collision kernel wiring (`SelfCollisionDistance.apply`
    + the (B,H,1,1) out_distance shape fix) from wp2_prototype.py's
    `SelfCollisionTerm`, unchanged.
  - The exact joint-order-mapping PATTERN from spike_convergence.py's
    `pkl_to_q` docstring (map cuRobo's `mr.joint_names` to the GMR pkl's
    `dof_pos` columns BY NAME, never positionally -- this is the "same class
    of gotcha" the task brief called out, now generalized via
    `fleet_common.RobotFleetCfg.gmr_dof_order`, itself independently
    VERIFIED per robot via direct `mujoco.MjModel` introspection of each
    robot's actual retarget MJCF, not assumed from the URDF).
  - The exact "compose FK of the last ACTUATED foot-chain link with a fixed
    local offset to get the metrics.py-scored foot body" pattern from WP2
    round 2's G1 toe-link fix (`wp2_prototype.py::toe_positions`) --
    generalized here via `fleet_common.RobotFleetCfg.foot_parent_link` /
    `foot_local_offset`, which were VERIFIED (not assumed) to hold for all 3
    new robots too via the same direct MuJoCo body introspection that found
    G1's toe_link offset (see fleet_common.py module docstring): every robot
    in this fleet has a `left/right_foot_end_link` MJCF body that is a FIXED
    child of the most-distal actuated foot-chain link, with an
    identity-quaternion translation-only offset -- the ccrp toolkit applies
    this convention fleet-wide, not just to G1.

WHAT'S NEW HERE (cannot be reused verbatim from wp2_prototype.py since it's
hardcoded to G1's joint names / tool frames / dof order):
  - `build_retargeter(robot_key)`: loads the cuRobo yml built by
    `build_robot_config.py` for the given robot (instead of G1's
    pre-shipped `unitree_g1_29dof_retarget.yml`).
  - `pkl_to_q` / `q_to_pkl_fields`: same conversion logic as
    spike_convergence.py, parametrized by `RobotFleetCfg.gmr_dof_order`
    instead of the hardcoded G1 `GMR_DOF_ORDER` constant.
  - `foot_positions()`: generalizes `wp2_prototype.py::toe_positions` to an
    arbitrary per-side (parent_link, offset) pair instead of the hardcoded
    G1 ankle->toe composition.

Run with (from /data/curobo/curobo, curobo env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/fleet_expand_3robot.py \
      --robot unitree_h1 --dance walk1 --preset pareto_v0 \
      --out-dir /home/xinmiao/code/dancefleet/results/fleet_v0
"""
import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS, RobotFleetCfg  # noqa: E402
from wp2_prototype import (  # noqa: E402  (reuse, don't re-derive)
    LossWeights, PRESETS, SelfCollisionTerm, quat_rotate,
    ROOT_POS_SLICE, CONTACT_MARGIN, CONTACT_SIDES, FPS, DT,
)

from curobo._src.motion.motion_retargeter_cfg import MotionRetargeterCfg  # noqa: E402
from curobo._src.motion.motion_retargeter import MotionRetargeter  # noqa: E402
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria  # noqa: E402
from curobo._src.state.state_joint import JointState  # noqa: E402

DEVICE = "cuda:0"
ACTUATED_SLICE = slice(6, None)  # verified identical to G1's convention for all 3
                                   # new configs (base_j_* always occupy cols 0:6,
                                   # see build_robot_config.py's extra_links overlay)


def build_retargeter(robot_key):
    cfg = ROBOTS[robot_key]
    mr = MotionRetargeter(MotionRetargeterCfg.create(
        robot=cfg.curobo_yml_path,
        tool_pose_criteria={
            # keypoints[0] is the pelvis/root-equivalent tracked link (== "pelvis" for
            # the original fleet, but "LINK_BASE"/"Trunk"/"base_link" for the final-6
            # robots whose root link isn't literally named "pelvis") -- must be a
            # registered tool_frame, so use the per-robot name, not a hardcoded "pelvis".
            cfg.keypoints[0]: ToolPoseCriteria.track_position_and_orientation(xyz=[1, 1, 1], rpy=[0.3] * 3),
            cfg.keypoints[1]: ToolPoseCriteria.track_position_and_orientation(xyz=[1, 1, 1], rpy=[0.2] * 3),
        },
        num_envs=1, use_mpc=False, self_collision_check=True,
    ))
    return mr


def pkl_to_q(pkl_path, n_frames, joint_names, gmr_dof_order):
    """Same conversion as spike_convergence.py::pkl_to_q, parametrized by
    per-robot dof order (verified via MuJoCo introspection, see
    fleet_common.py) instead of the hardcoded G1 constant. See that
    function's docstring for the two gotchas (name-based joint mapping,
    floating-base intrinsic-XYZ-Euler convention) -- unchanged here."""
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    root_pos = d["root_pos"][:n_frames]
    root_rot_xyzw = d["root_rot"][:n_frames]
    dof_pos = d["dof_pos"][:n_frames]

    euler_xyz = Rotation.from_quat(root_rot_xyzw).as_euler("XYZ", degrees=False)

    T = root_pos.shape[0]
    name_to_col = {n: i for i, n in enumerate(gmr_dof_order)}

    q = np.zeros((T, len(joint_names)), dtype=np.float32)
    for j, name in enumerate(joint_names):
        if name == "base_j_x":
            q[:, j] = root_pos[:, 0]
        elif name == "base_j_y":
            q[:, j] = root_pos[:, 1]
        elif name == "base_j_z":
            q[:, j] = root_pos[:, 2]
        elif name == "base_j_xtheta":
            q[:, j] = euler_xyz[:, 0]
        elif name == "base_j_ytheta":
            q[:, j] = euler_xyz[:, 1]
        elif name == "base_j_ztheta":
            q[:, j] = euler_xyz[:, 2]
        else:
            q[:, j] = dof_pos[:, name_to_col[name]]
    return q, T


def q_to_pkl_fields(q_np, joint_names, gmr_dof_order):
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
    root_rot = Rotation.from_euler("XYZ", euler_xyz, degrees=False).as_quat()
    dof_pos = np.zeros((T, len(gmr_dof_order)), dtype=np.float32)
    for j, name in enumerate(gmr_dof_order):
        dof_pos[:, j] = q_np[:, name_idx[name]]
    return {
        "root_pos": root_pos.astype(np.float32),
        "root_rot": root_rot.astype(np.float32),
        "dof_pos": dof_pos,
        "fps": int(FPS),
    }


def jerk_metric(q_t):
    d3 = q_t[:, 3:, :] - 3 * q_t[:, 2:-1, :] + 3 * q_t[:, 1:-2, :] - q_t[:, :-3, :]
    return (d3 ** 2).mean().item()


def compute_state(robot_model, joint_names, q_t):
    js = JointState(position=q_t, joint_names=joint_names)
    return robot_model.compute_kinematics(js)


def tool_positions(state, robot_model, link_names):
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    return {n: state.tool_poses.position[:, :, idx[n], :] for n in link_names}


def foot_positions(state, robot_model, cfg: RobotFleetCfg):
    """Generalizes wp2_prototype.py::toe_positions -- EXACT world position of
    the metrics.py-scored `*_foot_end_link` body, computed by composing
    cuRobo's differentiable FK of the most-distal ACTUATED foot-chain link
    (`cfg.foot_parent_link[side]`) with the fixed local offset
    (`cfg.foot_local_offset[side]`) verified via direct MuJoCo introspection
    (see fleet_common.py docstring). Returns dict{"left"/"right": [B,T,3]}."""
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    out = {}
    for side in CONTACT_SIDES:
        parent = cfg.foot_parent_link[side]
        offset = torch.tensor(cfg.foot_local_offset[side], dtype=torch.float32,
                               device=state.tool_poses.position.device)
        pos = state.tool_poses.position[:, :, idx[parent], :]
        quat = state.tool_poses.quaternion[:, :, idx[parent], :]
        out[side] = pos + quat_rotate(quat, offset)
    return out


def compute_contact_masks(ref_contact_pos):
    masks = {}
    for side in CONTACT_SIDES:
        z = ref_contact_pos[side][0, :, 2].detach().cpu().numpy()
        thresh = np.percentile(z, 5) + CONTACT_MARGIN
        masks[side] = torch.tensor(z < thresh, device=DEVICE)
    return masks


def contact_loss(state, robot_model, cfg, contact_masks):
    pos = foot_positions(state, robot_model, cfg)
    total, n = 0.0, 0
    for side in CONTACT_SIDES:
        xy = pos[side][0, :, :2]
        vxy = (xy[1:] - xy[:-1]) / DT
        m = contact_masks[side]
        in_contact = m[:-1] & m[1:]
        if in_contact.any():
            v2 = (vxy[in_contact] ** 2).sum(-1)
            total = total + v2.sum()
            n += int(in_contact.sum().item())
    if n == 0:
        return torch.tensor(0.0, device=DEVICE)
    return total / n


def optimize(mr, cfg: RobotFleetCfg, pkl_path, weights: LossWeights, n_iters=600, lr=1.5e-2,
             max_frames=None, log_every=100, lr_decay_every=150, lr_decay_gamma=0.6):
    """Same structure/logic as wp2_prototype.py::optimize, generalized to an
    arbitrary robot via `cfg`. See that function for term-by-term rationale
    (unchanged here) -- this is a parametrization, not a redesign."""
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    q_ik_np, T = pkl_to_q(pkl_path, max_frames or 10 ** 9, joint_names, cfg.gmr_dof_order)
    q_ik = torch.tensor(q_ik_np[None], device=DEVICE, dtype=torch.float32)

    with torch.no_grad():
        ref_state = compute_state(robot_model, joint_names, q_ik)
        targets = {k: v.detach().clone() for k, v in
                   tool_positions(ref_state, robot_model, cfg.keypoints).items()}
        ref_contact = {k: v.detach().clone() for k, v in
                       foot_positions(ref_state, robot_model, cfg).items()}
    contact_masks = compute_contact_masks(ref_contact)

    jerk_before = jerk_metric(q_ik[:, :, ACTUATED_SLICE])

    selfcoll_term = SelfCollisionTerm(robot_model, batch_size=1, horizon=T)

    q_var = q_ik.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q_var], lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_decay_every, gamma=lr_decay_gamma)

    torch.cuda.synchronize()
    t0 = time.time()
    history = []
    n_selfcoll_frames_before = None

    for it in range(n_iters):
        opt.zero_grad()
        state = compute_state(robot_model, joint_names, q_var)
        pos = tool_positions(state, robot_model, cfg.keypoints)

        def _link_term(k):
            dist2 = ((pos[k] - targets[k]) ** 2).sum(-1)
            delta = weights.tracking_huber_delta
            if delta <= 0:
                return dist2
            dist = dist2.clamp(min=1e-12).sqrt()
            lin = delta * (2 * dist - delta)
            return torch.where(dist <= delta, dist2, lin)
        track_loss = sum(_link_term(k).mean() for k in cfg.keypoints) / len(cfg.keypoints)

        q_act = q_var[:, :, ACTUATED_SLICE]
        d3 = q_act[:, 3:, :] - 3 * q_act[:, 2:-1, :] + 3 * q_act[:, 1:-2, :] - q_act[:, :-3, :]
        smooth_loss = (d3 ** 2).mean()

        q_root = q_var[:, :, ROOT_POS_SLICE]
        d3_root = q_root[:, 3:, :] - 3 * q_root[:, 2:-1, :] + 3 * q_root[:, 1:-2, :] - q_root[:, :-3, :]
        root_smooth_loss = (d3_root ** 2).mean()

        sc_loss, sc_dist = selfcoll_term.loss(state.robot_spheres)
        if it == 0:
            n_selfcoll_frames_before = int((sc_dist.reshape(-1) > 0).sum().item())

        c_loss = contact_loss(state, robot_model, cfg, contact_masks)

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
    jerk_root_before = jerk_metric(q_ik[:, :, ROOT_POS_SLICE])
    jerk_root_after = jerk_metric(q_final[:, :, ROOT_POS_SLICE])
    with torch.no_grad():
        final_state = compute_state(robot_model, joint_names, q_final)
        final_pos = tool_positions(final_state, robot_model, cfg.keypoints)
        per_link_err = {k: ((final_pos[k] - targets[k]) ** 2).sum(-1).sqrt() for k in cfg.keypoints}
        mean_track_err_mm = float(np.mean([v.mean().item() for v in per_link_err.values()]) * 1000)
        max_track_err_mm = float(np.max([v.max().item() for v in per_link_err.values()]) * 1000)
        _, sc_dist_final = selfcoll_term.loss(final_state.robot_spheres)
        n_selfcoll_frames_after = int((sc_dist_final.reshape(-1) > 0).sum().item())

    q_final_np = q_final[0].cpu().numpy()
    pkl_fields = q_to_pkl_fields(q_final_np, joint_names, cfg.gmr_dof_order)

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
    ap.add_argument("--robot", required=True, choices=list(ROBOTS.keys()))
    ap.add_argument("--dance", required=True, help="e.g. walk1, dance1, fight1")
    ap.add_argument("--preset", default="pareto_v0", choices=list(PRESETS.keys()))
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "fleet_v0"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    cfg = ROBOTS[args.robot]
    pkl_path = cfg.pkl_path(args.dance)
    weights = PRESETS[args.preset]

    print(f"Loading {args.robot} retargeter ({cfg.curobo_yml_path}) ...")
    mr = build_retargeter(args.robot)
    print(f"joint_names ({len(mr.joint_names)}): {mr.joint_names}")

    print(f"Optimizing {args.robot}/{args.dance} (preset={args.preset}, n_iters={args.n_iters}) ...")
    pkl_fields, result = optimize(mr, cfg, pkl_path, weights, n_iters=args.n_iters,
                                   lr=args.lr, max_frames=args.max_frames)

    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = args.tag or args.preset
    out_dir = os.path.join(args.out_dir, args.robot)
    os.makedirs(out_dir, exist_ok=True)
    out_pkl = os.path.join(out_dir, f"{args.robot}_lafan_{args.dance}_{tag}_{ts}.pkl")
    out_json = os.path.join(out_dir, f"opt_result_{args.robot}_{args.dance}_{tag}_{ts}.json")

    with open(out_pkl, "wb") as f:
        pickle.dump(pkl_fields, f)
    with open(out_json, "w") as f:
        json.dump({"robot": args.robot, "dance": args.dance, "preset": args.preset,
                    "pkl_out": out_pkl, "reference_pkl": pkl_path, **result}, f, indent=1)

    print(f"\n[done] wall_time={result['wall_time_s']:.1f}s "
          f"mean_track_err={result['mean_track_err_mm']:.2f}mm "
          f"jerk {result['jerk_q_before']:.3e} -> {result['jerk_q_after']:.3e} "
          f"root_jerk {result['jerk_root_before']:.3e} -> {result['jerk_root_after']:.3e} "
          f"selfcoll_frames {result['selfcoll_frames_before']} -> {result['selfcoll_frames_after']}")
    print(f"[done] saved pkl -> {out_pkl}")
    print(f"[done] saved result json -> {out_json}")


if __name__ == "__main__":
    main()
