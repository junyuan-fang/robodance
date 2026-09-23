"""Cross-check cuRobo FK (via the new per-robot config + name-based joint
mapping in fleet_expand_3robot.py) against an INDEPENDENT MuJoCo FK
reference (curobo/mujoco_fk_ref_fleet.py, run in the gmr env separately)
-- the same "independent MuJoCo FK cross-check, not just visual inspection"
validation the G1 spike did (spike_convergence.py::validate_against_mujoco_ref),
generalized to all 3 fleet-expansion robots. MUST pass before trusting any
optimization result for a robot (per the task brief).

Run in the curobo env:
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/validate_fleet_fk.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS  # noqa: E402
from fleet_expand_3robot import build_retargeter, pkl_to_q, compute_state, DEVICE  # noqa: E402

DANCE = "walk1"
REF_DIR = os.path.dirname(os.path.abspath(__file__))
TOL_M = 0.005  # 5mm, same threshold spike_convergence.py used


def validate(robot_key):
    cfg = ROBOTS[robot_key]
    ref_path = os.path.join(REF_DIR, f"mujoco_fk_ref_{robot_key}.npz")
    ref = np.load(ref_path)
    frames = ref["frames"]
    ref_tool_frames = list(ref["tool_frames"])

    mr = build_retargeter(robot_key)
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    pkl_path = cfg.pkl_path(DANCE)
    q_np, T = pkl_to_q(pkl_path, int(frames.max()) + 1, joint_names, cfg.gmr_dof_order)
    q_t = torch.tensor(q_np[None], device=DEVICE, dtype=torch.float32)

    state = compute_state(robot_model, joint_names, q_t)
    positions = state.tool_poses.position[0]  # [T, num_links, 3]
    tool_frame_idx = {n: i for i, n in enumerate(robot_model.tool_frames)}

    max_err = 0.0
    n_checked = 0
    for fi in frames:
        ref_pos = ref[f"f{fi}"]
        for li, link in enumerate(ref_tool_frames):
            if link not in tool_frame_idx:
                continue
            curobo_pos = positions[int(fi), tool_frame_idx[link]].detach().cpu().numpy()
            err = np.linalg.norm(curobo_pos - ref_pos[li])
            n_checked += 1
            max_err = max(max_err, err)
            if err > TOL_M:
                print(f"  [{robot_key}] MISMATCH frame={fi} link={link}: "
                      f"curobo={curobo_pos} mujoco={ref_pos[li]} err={err*1000:.2f}mm")
    passed = max_err < TOL_M
    print(f"[{robot_key}] checked {n_checked} (link,frame) pairs, "
          f"max position error = {max_err*1000:.3f}mm -- "
          f"{'PASS' if passed else 'FAIL'} (threshold {TOL_M*1000:.0f}mm)")
    return passed, max_err


def main():
    results = {}
    for robot_key in ROBOTS:
        print(f"\n=== validating {robot_key} ===")
        passed, max_err = validate(robot_key)
        results[robot_key] = (passed, max_err)

    print("\n=== SUMMARY ===")
    all_pass = True
    for robot_key, (passed, max_err) in results.items():
        print(f"{robot_key}: {'PASS' if passed else 'FAIL'} (max_err={max_err*1000:.3f}mm)")
        all_pass = all_pass and passed
    if not all_pass:
        print("\n[FATAL] at least one robot FAILED FK validation -- "
              "DO NOT trust optimization results for the failing robot(s) "
              "until this is root-caused.")
        sys.exit(1)
    print("\nAll robots PASSED independent MuJoCo FK cross-check.")


if __name__ == "__main__":
    main()
