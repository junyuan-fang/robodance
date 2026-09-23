"""Baseline B6: cuRobo's own native `MotionRetargeter` (frame-by-frame
warm-started IK, or short-horizon receding MPC), run on G1 for the SAME
LAFAN1 sequences WP2/pareto-sweep use, for a direct, quantitative
"why not just use NVIDIA's retargeter" comparison.

Built directly on curobo/spike_convergence.py (pkl<->q conversion, joint
order / quaternion gotchas already solved there, reused unchanged) and
curobo/wp2_prototype.py (`q_to_pkl_fields`, the validated inverse
conversion back to our pkl schema). See notes/curobo_api_assessment.md
Appendix for the smoke-test this is built from.

Key design choices (documented here, not just in code):

1. Tracked links: the EXACT SAME 5-keypoint set WP2 optimizes against
   (`spike_convergence.TOOL_FRAMES` = pelvis, left/right_wrist_yaw_link,
   left/right_ankle_roll_link) via `ToolPoseCriteria.track_position()`
   (position-only, matching WP2's tracking loss which is also
   position-only -- no orientation term). This is the most defensible
   correspondence available: it's not MotionRetargeter's own default
   14-link set (pelvis/torso/shoulders/elbows/wrists/hip/knee/ankle),
   it's WP2's set, chosen specifically so `metrics.py tracking
   --wp2-keypoints` gives a number directly comparable to WP2's own.
2. Targets are FK'd from the reference (B1 per-frame-IK) trajectory
   through cuRobo's OWN kinematics (`robot_model.compute_kinematics`,
   the same call WP2/spike use) rather than round-tripped through MuJoCo,
   so both the reference target and the candidate solution live on the
   same FK implementation -- avoids conflating "MotionRetargeter's own
   solve quality" with "cross-FK-implementation discrepancy" the way a
   MuJoCo-FK'd target would.
3. use_mpc=False and use_mpc=True are both run and reported -- NVIDIA's
   own two documented operating points on the quality/speed spectrum.

Run (curobo conda env, from /data/curobo/curobo so the robot config name
resolves):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/baseline_b6_motionretargeter.py \
      --dance walk1 --mode ik --out-dir ../results/baseline_v0
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/baseline_b6_motionretargeter.py \
      --dance walk1 --mode mpc --out-dir ../results/baseline_v0
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spike_convergence import (  # noqa: E402  (reuse, don't re-derive)
    pkl_to_q, jerk_metric, GMR_DOF_ORDER, TOOL_FRAMES, DEVICE,
)
from wp2_prototype import q_to_pkl_fields  # noqa: E402  (reuse validated inverse conversion)

from curobo._src.motion.motion_retargeter_cfg import MotionRetargeterCfg  # noqa: E402
from curobo._src.motion.motion_retargeter import MotionRetargeter  # noqa: E402
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria  # noqa: E402
from curobo._src.types.sequence_tool_pose import SequenceGoalToolPose  # noqa: E402
from curobo._src.state.state_joint import JointState  # noqa: E402

GMR_OUT = "/home/xinmiao/code/GMR/outputs"
ACTUATED_SLICE = slice(6, None)
ROOT_POS_SLICE = slice(0, 3)

# FULL default tool-frame set for "unitree_g1_29dof_retarget.yml" -- fixed by
# the robot config's kinematics, NOT something we choose. Discovered
# empirically (a `solve_pose` call raises a ValueError enumerating exactly
# this list when the goal doesn't cover the full set --
# `IKSolver.tool_frames`/`kinematics.tool_frames` requires a target for
# EVERY one of these 14 links, not just the ones we care about, because
# `GoalToolPose.reorder_links` requires our goal's link set to be a superset
# of the solver's fixed tool-frame list). We therefore must FK-generate
# targets for all 14 (module docstring point 2), but only 5 of them (WP2's
# TOOL_FRAMES, see spike_convergence.py) get non-zero tracking weight -- the
# other 9 get an explicit ZERO-weight criteria so they're present in the
# goal (satisfying the shape requirement) but contribute nothing to the
# solve, preserving the "track exactly WP2's 5 keypoints" correspondence
# from module docstring point 1.
ALL_TOOL_FRAMES = [
    "pelvis", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
]
assert set(TOOL_FRAMES).issubset(ALL_TOOL_FRAMES), "WP2 TOOL_FRAMES must be a subset of the robot's default tool frames"

ZERO_CRITERIA = ToolPoseCriteria(
    terminal_pose_axes_weight_factor=[0.0] * 6,
    non_terminal_pose_axes_weight_factor=[0.0] * 6,
)


def build_retargeter(use_mpc: bool) -> MotionRetargeter:
    """Same robot config as spike_convergence.py/wp2_prototype.py
    ("unitree_g1_29dof_retarget.yml"). Criteria dict covers ALL 14 of the
    robot's default tool frames (required by the API, see ALL_TOOL_FRAMES
    comment) but only WP2's 5 TOOL_FRAMES get non-zero (position-only)
    weight -- the other 9 are explicit zero-weight so they don't affect the
    solve. See module docstring point 1 for why this correspondence (WP2's
    set, not MotionRetargeter's own full default set) was chosen."""
    criteria = {name: ZERO_CRITERIA for name in ALL_TOOL_FRAMES}
    for name in TOOL_FRAMES:
        criteria[name] = ToolPoseCriteria.track_position(xyz=[1.0, 1.0, 1.0])
    cfg = MotionRetargeterCfg.create(
        robot="unitree_g1_29dof_retarget.yml",
        tool_pose_criteria=criteria,
        num_envs=1,
        use_mpc=use_mpc,
        self_collision_check=True,
    )
    return MotionRetargeter(cfg)


def build_target_sequence(mr: MotionRetargeter, q_ref_t: torch.Tensor) -> SequenceGoalToolPose:
    """FK the reference trajectory through cuRobo's own kinematics (module
    docstring point 2) and package it as a time-first SequenceGoalToolPose
    over ALL 14 default tool frames (API shape requirement -- see
    ALL_TOOL_FRAMES comment); only the 5 WP2 links actually get non-zero
    tracking weight (set in build_retargeter), so feeding real (not
    zero/garbage) FK targets for the other 9 is just good hygiene, not
    load-bearing. q_ref_t: [1,T,35]."""
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names
    js = JointState(position=q_ref_t, joint_names=joint_names)
    with torch.no_grad():
        state = robot_model.compute_kinematics(js)
    idx = {n: i for i, n in enumerate(robot_model.tool_frames)}
    link_idx = [idx[n] for n in ALL_TOOL_FRAMES]
    # GOTCHA (rediscovered here independently; same one documented in
    # curobo/null_space_analysis.py per CLAUDE.md's pareto-sweep status
    # entry): `compute_kinematics` reuses a FIXED output buffer across
    # calls (same data_ptr()), so a view that is merely `.detach()`ed (not
    # copied) silently goes stale the next time ANYTHING calls
    # `compute_kinematics` on this robot_model -- including a later,
    # differently-shaped call elsewhere in this same script (e.g. the
    # final-trajectory FK computed after `solve_sequence()` returns).
    # `.contiguous()` does NOT protect against this: it is a no-op (no
    # copy) whenever the tensor is already contiguous, which a freshly
    # unsqueezed slice of a detached FK output typically is. MUST use
    # `.clone()` for a true, independent copy. This originally corrupted
    # this script's own internal tracking-error diagnostic (a wildly
    # inflated ~3.2-5.2m "max error" for IK-mode runs, vs the correct
    # ~0.3-0.5m confirmed independently via metrics.py's MuJoCo-based
    # cross-check) -- see B6_SUMMARY.md for the full story; the deliverable
    # pkls themselves were NEVER affected (this buffer is only read here,
    # for building solve targets and the post-hoc diagnostic, not written).
    pos = state.tool_poses.position[:, :, link_idx, :].detach().clone()      # [1,T,14,3]
    quat = state.tool_poses.quaternion[:, :, link_idx, :].detach().clone()  # [1,T,14,4] wxyz
    # time-first + goalset dim: [T,1,14,1,3/4]
    pos_tf = pos[0].unsqueeze(1).unsqueeze(3).contiguous()
    quat_tf = quat[0].unsqueeze(1).unsqueeze(3).contiguous()
    return SequenceGoalToolPose(tool_frames=list(ALL_TOOL_FRAMES), position=pos_tf, quaternion=quat_tf)


def run_one(dance: str, use_mpc: bool, max_frames=None):
    pkl_path = os.path.join(GMR_OUT, f"g1_lafan_{dance}_stage.pkl")

    print(f"[b6] building MotionRetargeter (use_mpc={use_mpc}) ...", flush=True)
    mr = build_retargeter(use_mpc)

    q_ref_np, T = pkl_to_q(pkl_path, max_frames or 10 ** 9, mr.joint_names)
    q_ref_t = torch.tensor(q_ref_np[None], device=DEVICE, dtype=torch.float32)
    print(f"[b6] {dance}: {T} frames loaded", flush=True)

    target_seq = build_target_sequence(mr, q_ref_t)
    jerk_before = jerk_metric(q_ref_t[:, :, ACTUATED_SLICE])
    jerk_root_before = jerk_metric(q_ref_t[:, :, ROOT_POS_SLICE])

    torch.cuda.synchronize()
    t0 = time.time()
    result = mr.solve_sequence(target_seq)
    torch.cuda.synchronize()
    wall_time = time.time() - t0

    q_final = result.joint_state.position  # [1, T_out, 35]
    T_out = q_final.shape[1]
    if T_out != T:
        print(f"[b6][WARN] output frame count {T_out} != input {T} "
              f"(mode={'mpc' if use_mpc else 'ik'}) -- MPC's steps_per_target "
              f"execution granularity can change frame count; truncating to min", flush=True)
    n = min(T, T_out)
    q_final = q_final[:, :n, :]
    q_ref_t_cmp = q_ref_t[:, :n, :]

    jerk_after = jerk_metric(q_final[:, :, ACTUATED_SLICE])
    jerk_root_after = jerk_metric(q_final[:, :, ROOT_POS_SLICE])

    # Own (cuRobo-FK) tracking error on the 5 tracked links, for a same-FK
    # sanity number before the independent MuJoCo-based cross-check via
    # benchmark/metrics.py's tracking CLI (--wp2-keypoints) is run separately.
    # NOTE: this call to compute_kinematics reuses the SAME robot_model as
    # build_target_sequence() above -- relies on build_target_sequence
    # having `.clone()`d (not just `.detach()`/`.contiguous()`'d) its output
    # so that `target_seq.position` read below is unaffected by this call
    # overwriting cuRobo's internal FK output buffer (see the gotcha
    # documented in build_target_sequence).
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names
    with torch.no_grad():
        final_js = JointState(position=q_final, joint_names=joint_names)
        final_state = robot_model.compute_kinematics(final_js)
        idx = {nm: i for i, nm in enumerate(robot_model.tool_frames)}
        link_idx = [idx[nm] for nm in TOOL_FRAMES]
        final_pos = final_state.tool_poses.position[:, :, link_idx, :].clone()
        # target_seq covers ALL_TOOL_FRAMES (14 links, API shape requirement,
        # see build_target_sequence) -- select just the 5 WP2 links we
        # actually care about here, by their position in ALL_TOOL_FRAMES.
        tgt_idx = [ALL_TOOL_FRAMES.index(nm) for nm in TOOL_FRAMES]
        target_pos = target_seq.position[:n, 0, tgt_idx, 0, :].unsqueeze(0)  # [1,n,5,3]
        err = (final_pos - target_pos).norm(dim=-1)  # [1,n,5]
        mean_track_err_mm = float(err.mean().item() * 1000)
        max_track_err_mm = float(err.max().item() * 1000)

    q_final_np = q_final[0].detach().cpu().numpy()
    pkl_fields = q_to_pkl_fields(q_final_np, joint_names)

    result_summary = {
        "dance": dance,
        "mode": "mpc" if use_mpc else "ik",
        "T_in": T,
        "T_out": T_out,
        "n_compared": n,
        "wall_time_s": wall_time,
        "wall_time_ms_per_frame": wall_time / T * 1000,
        "mean_track_err_mm_curobo_fk": mean_track_err_mm,
        "max_track_err_mm_curobo_fk": max_track_err_mm,
        "jerk_q_before": jerk_before,
        "jerk_q_after": jerk_after,
        "jerk_root_before": jerk_root_before,
        "jerk_root_after": jerk_root_after,
        "tool_frames_tracked": list(TOOL_FRAMES),
    }
    return pkl_fields, result_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dance", required=True, help="e.g. walk1, dance1, fight1")
    ap.add_argument("--mode", required=True, choices=["ik", "mpc"])
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "baseline_v0"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    use_mpc = args.mode == "mpc"
    pkl_fields, result = run_one(args.dance, use_mpc, max_frames=args.max_frames)

    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = args.tag or args.mode
    os.makedirs(args.out_dir, exist_ok=True)
    out_pkl = os.path.join(args.out_dir, f"g1_lafan_{args.dance}_b6_{tag}_{ts}.pkl")
    out_json = os.path.join(args.out_dir, f"b6_result_{args.dance}_{tag}_{ts}.json")

    with open(out_pkl, "wb") as f:
        pickle.dump(pkl_fields, f)
    with open(out_json, "w") as f:
        json.dump({**result, "pkl_out": out_pkl}, f, indent=1)

    print(f"\n[done] mode={result['mode']} dance={args.dance} "
          f"wall_time={result['wall_time_s']:.2f}s "
          f"({result['wall_time_ms_per_frame']:.2f} ms/frame) "
          f"track_err(curobo-fk)={result['mean_track_err_mm_curobo_fk']:.2f}mm "
          f"jerk {result['jerk_q_after']:.3e} (was {result['jerk_q_before']:.3e}) "
          f"root_jerk {result['jerk_root_after']:.3e} (was {result['jerk_root_before']:.3e})")
    print(f"[done] saved pkl -> {out_pkl}")
    print(f"[done] saved result json -> {out_json}")


if __name__ == "__main__":
    main()
