"""Spike: does whole-clip (300-frame) trajectory optimization over q_{1:T} converge
in reasonable wall-clock time using cuRobo's batched differentiable FK
(Kinematics.compute_kinematics) + a plain PyTorch Adam/L-BFGS outer loop?

See /home/xinmiao/code/dancefleet/notes/curobo_convergence_spike.md for the writeup
and /home/xinmiao/code/dancefleet/notes/curobo_api_assessment.md for the API recon
this builds on.

Run with: /home/xinmiao/.conda/envs/curobo/bin/python spike_convergence.py
(must run from /data/curobo/curobo, or have it on PYTHONPATH, for the robot config
name lookup to resolve)
"""
import os
import pickle
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo._src.motion.motion_retargeter_cfg import MotionRetargeterCfg
from curobo._src.motion.motion_retargeter import MotionRetargeter
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
from curobo._src.state.state_joint import JointState

PKL = "/home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl"
N_FRAMES = 300
DEVICE = "cuda:0"

# GMR G1 MJCF (g1_mocap_29dof.xml) qpos[7:] order -- ground truth for dof_pos columns.
# (verified via mujoco introspection, see robodance/CLAUDE.md conventions)
GMR_DOF_ORDER = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

TOOL_FRAMES = [
    "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
]


def build_retargeter():
    cfg = MotionRetargeterCfg.create(
        robot="unitree_g1_29dof_retarget.yml",
        tool_pose_criteria={
            "pelvis": ToolPoseCriteria.track_position_and_orientation(xyz=[1, 1, 1], rpy=[0.3] * 3),
            "left_wrist_yaw_link": ToolPoseCriteria.track_position_and_orientation(xyz=[1, 1, 1], rpy=[0.2] * 3),
        },
        num_envs=1, use_mpc=False, self_collision_check=True,
    )
    mr = MotionRetargeter(cfg)
    return mr


def pkl_to_q(pkl_path, n_frames, joint_names):
    """Convert pkl root_pos/root_rot(xyzw)/dof_pos into cuRobo's [1, T, 35] q,
    ordered per `joint_names` (mr.joint_names): 6 floating-base DOF
    (base_j_x/y/z/xtheta/ytheta/ztheta) + 29 actuated joints.

    GOTCHA #1 (joint order): cuRobo's yml lists actuated joints as
    [waist x3, left arm x7, right arm x7, left leg x6, right leg x6] -- NOT the
    same order as the GMR MJCF's qpos[7:] ([left leg, right leg, waist, left arm,
    right arm]). Must remap by NAME, not concatenate positionally.

    GOTCHA #2 (floating base): cuRobo represents the floating base as an explicit
    6-DOF joint chain: 3 prismatic (x,y,z) then 3 revolute about X,Y,Z in sequence
    (base_link -> ...x -> ...y -> ...z -> ...xtheta -> ...ytheta -> ...ztheta ->
    pelvis, all fixed_transforms identity). This composes to intrinsic-XYZ Euler
    angles applied AFTER the translation, i.e. R = Rx(xtheta) @ Ry(ytheta) @ Rz(ztheta).
    scipy's Rotation.as_euler('XYZ', ...) (capital = intrinsic) with a *xyzw* quat
    input (scipy's native quat convention, matching the pkl) gives exactly this --
    so this one conversion needs NO xyzw->wxyz flip. (cuRobo's tool_pose quaternion
    convention is wxyz internally, per the API assessment memo, but we never touch
    that here since we only track link *positions*, not orientations.)
    """
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    root_pos = d["root_pos"][:n_frames]          # (T, 3)
    root_rot_xyzw = d["root_rot"][:n_frames]      # (T, 4) xyzw
    dof_pos = d["dof_pos"][:n_frames]             # (T, 29), GMR_DOF_ORDER

    euler_xyz = Rotation.from_quat(root_rot_xyzw).as_euler("XYZ", degrees=False)  # (T, 3)

    T = root_pos.shape[0]
    name_to_col = {n: i for i, n in enumerate(GMR_DOF_ORDER)}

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


def validate_against_mujoco_ref(mr, q_np, ref_npz_path):
    """Cross-check FK(q_reconstructed) against an independently-computed MuJoCo
    FK reference (same pkl, same frames, same link names) -- catches both gotchas
    above simultaneously (joint reorder AND base euler convention)."""
    ref = np.load(ref_npz_path)
    frames = ref["frames"]
    ref_tool_frames = list(ref["tool_frames"])

    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names
    tool_frame_idx = {n: i for i, n in enumerate(robot_model.tool_frames)}

    q_t = torch.tensor(q_np[None], device=DEVICE, dtype=torch.float32)  # [1,T,35]
    js = JointState(position=q_t, joint_names=joint_names)
    state = robot_model.compute_kinematics(js)
    positions = state.tool_poses.position[0]  # [T, num_links, 3]

    max_err = 0.0
    for fi in frames:
        ref_pos = ref[f"f{fi}"]  # [len(ref_tool_frames), 3]
        for li, link in enumerate(ref_tool_frames):
            if link not in tool_frame_idx:
                continue
            curobo_pos = positions[int(fi), tool_frame_idx[link]].detach().cpu().numpy()
            err = np.linalg.norm(curobo_pos - ref_pos[li])
            max_err = max(max_err, err)
            if err > 0.01:
                print(f"  MISMATCH frame={fi} link={link}: curobo={curobo_pos} mujoco={ref_pos[li]} err={err:.4f}")
    print(f"[validate] max position error across checked frames/links: {max_err*1000:.3f} mm")
    return max_err


def get_fk_positions(robot_model, joint_names, q_t, link_names):
    """q_t: [B,T,35] tensor (requires_grad ok). Returns dict link->[B,T,3]."""
    js = JointState(position=q_t, joint_names=joint_names)
    state = robot_model.compute_kinematics(js)
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    out = {}
    for link in link_names:
        out[link] = state.tool_poses.position[:, :, idx[link], :]
    return out


def jerk_metric(q_t):
    """Mean squared third-difference of q over time (excluding base-x/y translation
    which drifts freely during locomotion -- jerk on those two is not meaningful the
    way it is for joint angles; keep it simple and just compute over all 35 dims,
    it's a relative before/after comparison anyway)."""
    d3 = q_t[:, 3:, :] - 3 * q_t[:, 2:-1, :] + 3 * q_t[:, 1:-2, :] - q_t[:, :-3, :]
    return (d3 ** 2).mean().item()


def run_optimization(mr, q_ik_np, optimizer_name="adam", lr=1e-2, n_iters=300,
                      noise_std=0.03, smooth_weight=1.0, log_every=20):
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names
    T = q_ik_np.shape[0]
    DOF = q_ik_np.shape[1]

    q_ik = torch.tensor(q_ik_np[None], device=DEVICE, dtype=torch.float32)  # [1,T,35], target-generating

    with torch.no_grad():
        targets = get_fk_positions(robot_model, joint_names, q_ik, TOOL_FRAMES)
        targets = {k: v.detach().clone() for k, v in targets.items()}

    jerk_before = jerk_metric(q_ik)

    # Perturb: additive gaussian noise on the 29 actuated joints only (index 6:35),
    # leave floating base clean so we're testing "smooth out per-frame IK noise",
    # a realistic warm-start scenario (per-frame IK jitter, not gross error).
    rng = np.random.default_rng(0)
    q0 = q_ik_np.copy()
    q0[:, 6:] += rng.normal(0, noise_std, size=q0[:, 6:].shape).astype(np.float32)
    q_var = torch.tensor(q0[None], device=DEVICE, dtype=torch.float32, requires_grad=True)

    err0 = mean_tracking_error(robot_model, joint_names, q_var, targets)
    jerk0 = jerk_metric(q_var)
    print(f"[init] tracking err = {err0*1000:.2f} mm, jerk = {jerk0:.6e} (clean q_IK jerk = {jerk_before:.6e})")

    if optimizer_name == "adam":
        opt = torch.optim.Adam([q_var], lr=lr)
    elif optimizer_name == "lbfgs":
        opt = torch.optim.LBFGS([q_var], lr=lr, max_iter=20, history_size=10,
                                 line_search_fn="strong_wolfe")
    else:
        raise ValueError(optimizer_name)

    torch.cuda.synchronize()
    t0 = time.time()
    history = []
    converged_iter = None
    nan_hit = False

    def compute_loss():
        pos = get_fk_positions(robot_model, joint_names, q_var, TOOL_FRAMES)
        track_loss = sum(((pos[k] - targets[k]) ** 2).sum(-1).mean() for k in TOOL_FRAMES) / len(TOOL_FRAMES)
        d2 = q_var[:, 2:, :] - 2 * q_var[:, 1:-1, :] + q_var[:, :-2, :]
        smooth_loss = (d2 ** 2).mean()
        loss = track_loss + smooth_weight * smooth_loss
        return loss, track_loss, smooth_loss

    if optimizer_name == "adam":
        for it in range(n_iters):
            opt.zero_grad()
            loss, track_loss, smooth_loss = compute_loss()
            loss.backward()
            if not torch.isfinite(loss):
                nan_hit = True
                print(f"[iter {it}] NaN/Inf loss detected, stopping")
                break
            opt.step()
            track_rmse = track_loss.sqrt().item()
            history.append((it, loss.item(), track_rmse, smooth_loss.item()))
            if it % log_every == 0 or it == n_iters - 1:
                print(f"[iter {it:4d}] loss={loss.item():.6e} track_rmse={track_rmse*1000:.3f}mm smooth={smooth_loss.item():.3e}")
            if converged_iter is None and track_rmse < 0.01:
                converged_iter = it
    else:  # lbfgs
        it_counter = {"n": 0}

        def closure():
            opt.zero_grad()
            loss, track_loss, smooth_loss = compute_loss()
            loss.backward()
            track_rmse = track_loss.sqrt().item()
            history.append((it_counter["n"], loss.item(), track_rmse, smooth_loss.item()))
            if it_counter["n"] % 2 == 0:
                print(f"[lbfgs step {it_counter['n']:4d}] loss={loss.item():.6e} track_rmse={track_rmse*1000:.3f}mm smooth={smooth_loss.item():.3e}")
            it_counter["n"] += 1
            return loss

        n_steps = max(1, n_iters // 20)
        for _ in range(n_steps):
            opt.step(closure)
            if history and history[-1][2] < 0.01 and converged_iter is None:
                converged_iter = history[-1][0]

    torch.cuda.synchronize()
    wall_time = time.time() - t0

    final_track_rmse = history[-1][2] if history else float("nan")
    jerk_after = jerk_metric(q_var.detach())
    peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e6

    print(f"\n[result:{optimizer_name}] wall_time={wall_time:.1f}s iters={len(history)} "
          f"final_track_rmse={final_track_rmse*1000:.3f}mm converged_at_iter={converged_iter} "
          f"jerk_before={jerk_before:.4e} jerk_after={jerk_after:.4e} peak_mem={peak_mem:.1f}MB "
          f"nan_hit={nan_hit}")

    return {
        "optimizer": optimizer_name, "wall_time": wall_time, "n_iters": len(history),
        "final_track_rmse_mm": final_track_rmse * 1000, "converged_iter": converged_iter,
        "jerk_before": jerk_before, "jerk_after": jerk_after, "peak_mem_MB": peak_mem,
        "nan_hit": nan_hit, "history": history,
    }


def mean_tracking_error(robot_model, joint_names, q_t, targets):
    with torch.no_grad():
        pos = get_fk_positions(robot_model, joint_names, q_t, TOOL_FRAMES)
        errs = [((pos[k] - targets[k]) ** 2).sum(-1).sqrt().mean().item() for k in TOOL_FRAMES]
    return float(np.mean(errs))


if __name__ == "__main__":
    print("Building MotionRetargeter / loading G1 kinematics...")
    mr = build_retargeter()
    print("joint_names:", len(mr.joint_names), mr.joint_names)
    print("tool_frames:", mr.tool_frames)

    q_ik_np, T = pkl_to_q(PKL, N_FRAMES, mr.joint_names)
    print(f"Loaded {T} frames from {PKL}")

    print("\n--- Validating quaternion/joint-order conversion against independent MuJoCo FK ---")
    ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mujoco_fk_ref.npz")
    max_err = validate_against_mujoco_ref(mr, q_ik_np, ref_path)
    assert max_err < 0.005, f"FK validation failed, max_err={max_err}"
    print("Validation PASSED (max err < 5mm)\n")

    print("=== Adam, whole 300-frame clip ===")
    result_adam = run_optimization(mr, q_ik_np, optimizer_name="adam", lr=5e-2, n_iters=400,
                                    noise_std=0.03, smooth_weight=1.0)

    print("\n=== L-BFGS, whole 300-frame clip ===")
    torch.cuda.reset_peak_memory_stats(DEVICE)
    result_lbfgs = run_optimization(mr, q_ik_np, optimizer_name="lbfgs", lr=1.0, n_iters=200,
                                     noise_std=0.03, smooth_weight=1.0)

    import json
    results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spike_results.json")
    with open(results_path, "w") as f:
        json.dump({"adam": {k: v for k, v in result_adam.items() if k != "history"},
                   "lbfgs": {k: v for k, v in result_lbfgs.items() if k != "history"}}, f, indent=2)
    print("\nSaved summary to spike_results.json")
