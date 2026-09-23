"""Null-space projection analysis (curobo/null_space_analysis.py, the
paper's core mechanism claim) generalized to the 3 fleet-expansion robots --
THE key generalization question the task brief asks: does the ~91-95%
null-space ratio found on G1 (29 actuated DOF) hold across 19/25/31 DOF, or
does it vary systematically with DOF (more/less kinematic redundancy)?

Method is UNCHANGED from null_space_analysis.py (same efficient
sum-over-frames Jacobian trick, same FD verification gate, same pseudo-
inverse projector) -- only the robot loading / joint-order / tracking-link
plumbing is parametrized via fleet_common.RobotFleetCfg, exactly mirroring
how fleet_expand_3robot.py generalizes wp2_prototype.py.

Run with (curobo env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/null_space_fleet.py \
      --robot unitree_h1 --seq walk1 --opt-pkl <path to pareto_v0 pkl>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS  # noqa: E402
from fleet_expand_3robot import build_retargeter, pkl_to_q, compute_state, tool_positions, DEVICE  # noqa: E402
from null_space_analysis import compute_jacobian, verify_jacobian_fd, null_space_ratio  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=list(ROBOTS.keys()))
    ap.add_argument("--seq", required=True)
    ap.add_argument("--opt-pkl", required=True)
    ap.add_argument("--ref-pkl", default=None,
                    help="Override the reference (pre-opt) pkl. Default: "
                         "cfg.pkl_path(seq) (LAFAN pattern). Set this for AMASS "
                         "/ any non-LAFAN reference so the seq slug isn't forced "
                         "into the _lafan_ filename convention.")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--dq-norm-eps", type=float, default=1e-6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = ROBOTS[args.robot]
    print(f"Building {args.robot} retargeter...", flush=True)
    mr = build_retargeter(args.robot)
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    ref_pkl = args.ref_pkl or cfg.pkl_path(args.seq)
    q_ik_np, T_ref = pkl_to_q(ref_pkl, args.max_frames or 10**9, joint_names, cfg.gmr_dof_order)
    q_opt_np, T_opt = pkl_to_q(args.opt_pkl, args.max_frames or 10**9, joint_names, cfg.gmr_dof_order)
    T = min(T_ref, T_opt)
    if T_ref != T_opt:
        print(f"[WARN] frame count mismatch ref={T_ref} opt={T_opt}, truncating to {T}")
    q_ik = torch.tensor(q_ik_np[None, :T], device=DEVICE, dtype=torch.float32)
    q_opt = torch.tensor(q_opt_np[None, :T], device=DEVICE, dtype=torch.float32)

    print(f"[info] robot={args.robot} seq={args.seq} T={T} dof={q_ik.shape[2]} "
          f"keypoints={cfg.keypoints} opt_pkl={args.opt_pkl}")

    print("[verify] finite-difference cross-check of the Jacobian trick...", flush=True)
    fd_err, n_frames_checked, n_dofs_checked = verify_jacobian_fd(
        robot_model, joint_names, q_ik, cfg.keypoints)
    print(f"[verify] max |autograd - finite_diff| = {fd_err:.3e} "
          f"(checked {n_frames_checked} frames x {n_dofs_checked} dofs, eps=3e-3)")
    fd_ok = fd_err < 1e-3
    print(f"[verify] {'PASS' if fd_ok else 'FAIL -- DO NOT TRUST RESULTS BELOW'} (threshold 1e-3 m)")

    dq = (q_opt - q_ik)[0]

    print("[compute] Jacobian at q_ik (primary)...", flush=True)
    t0 = time.time()
    J_ik = compute_jacobian(robot_model, joint_names, q_ik, cfg.keypoints)
    res_ik = null_space_ratio(J_ik, dq)
    print(f"[compute] done in {time.time()-t0:.2f}s")

    print("[compute] Jacobian at q_opt (sensitivity check)...", flush=True)
    t0 = time.time()
    J_opt = compute_jacobian(robot_model, joint_names, q_opt, cfg.keypoints)
    res_opt = null_space_ratio(J_opt, dq)
    print(f"[compute] done in {time.time()-t0:.2f}s")

    def summarize(res, label):
        dq_norm, proj_norm = res["dq_norm"], res["proj_norm"]
        valid = dq_norm > args.dq_norm_eps
        n_valid = int(valid.sum())
        ratio = proj_norm[valid] / dq_norm[valid]
        min_sval = res["min_sval"]
        cond = res["cond"]
        rank_deficient_frac = float((min_sval < 1e-6).mean())
        high_cond_frac = float((cond > 1e6).mean())
        print(f"\n=== {label} ===")
        print(f"  frames with ||dq||>{args.dq_norm_eps}m: {n_valid}/{len(dq_norm)}")
        print(f"  null-space ratio ||P_null dq||/||dq||: mean={ratio.mean():.4f} "
              f"median={np.median(ratio):.4f} p10={np.percentile(ratio,10):.4f} "
              f"p90={np.percentile(ratio,90):.4f} min={ratio.min():.4f} max={ratio.max():.4f}")
        print(f"  J rank diagnostics: min_sval mean={min_sval.mean():.4e} "
              f"(near-rank-deficient <1e-6: {rank_deficient_frac*100:.2f}% of frames), "
              f"cond mean={cond.mean():.2e} (cond>1e6: {high_cond_frac*100:.2f}% of frames)")
        return {
            "n_frames_total": len(dq_norm), "n_frames_valid": n_valid,
            "ratio_mean": float(ratio.mean()), "ratio_median": float(np.median(ratio)),
            "ratio_p10": float(np.percentile(ratio, 10)), "ratio_p90": float(np.percentile(ratio, 90)),
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
            "min_sval_mean": float(min_sval.mean()),
            "rank_deficient_frame_frac": rank_deficient_frac,
            "cond_mean": float(cond.mean()), "high_cond_frame_frac": high_cond_frac,
        }

    summary_ik = summarize(res_ik, f"J evaluated at q_ik (PRIMARY) [{args.robot}/{args.seq}]")
    summary_opt = summarize(res_opt, f"J evaluated at q_opt (sensitivity check) [{args.robot}/{args.seq}]")

    out = {
        "robot": args.robot, "dof_actuated": cfg.dof, "dof_total_incl_floating_base": q_ik.shape[2],
        "seq": args.seq, "opt_pkl": args.opt_pkl, "T": T,
        "fd_verification": {"max_abs_err_m": fd_err, "n_frames_checked": n_frames_checked,
                             "n_dofs_checked": n_dofs_checked, "passed": fd_ok},
        "at_q_ik": summary_ik, "at_q_opt": summary_opt,
        "tool_frames_used_for_J": cfg.keypoints,
    }
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "fleet_v0",
        args.robot, f"null_space_{args.robot}_{args.seq}_{args.tag or 'run'}_{ts}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\n[done] -> {out_path}")


if __name__ == "__main__":
    main()
