"""G1 (29 DOF) on AMASS -- the fleet's DOF anchor, run through its OWN hardcoded
pipeline (wp2_prototype / null_space_analysis) rather than the fleet_common
path (G1 is not a fleet_common ROBOTS entry). Adds G1 to the AMASS cross-dataset
experiment for n=12 parity with the LAFAN1 published regression.

Reference (B1) pkl for G1 = the prepped g1_amass_<slug>_stage.pkl (the ccrp
SOURCE that every fleet robot was retargeted from -- the common ancestor,
exactly as g1_lafan_<seq>_stage.pkl is G1's reference in the LAFAN pipeline).

optimize/null-space computation are IMPORTED unchanged; only the ref-pkl path
differs. Writes into results/amass_v0/unitree_g1/ + appends a manifest and a
null-space aggregate row.

Run (curobo env) for opt+nullspace, then metrics separately (gmr env).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from wp2_prototype import (build_retargeter, optimize, q_to_pkl_fields,  # noqa: E402
                           PRESETS, GMR_OUT)
from spike_convergence import TOOL_FRAMES  # noqa: E402
from null_space_analysis import (pkl_to_q, compute_jacobian, verify_jacobian_fd,  # noqa: E402
                                 null_space_ratio, DEVICE)


def read_seqs(path):
    slugs = []
    for line in open(path):
        if line.strip():
            slugs.append(line.split("\t")[0])
    return slugs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs-file", default=os.path.join(HERE, "amass_seqs.txt"))
    ap.add_argument("--preset", default="pareto_v0")
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "amass_v0"))
    args = ap.parse_args()

    slugs = read_seqs(args.seqs_file)
    weights = PRESETS[args.preset]
    out_dir = os.path.join(args.out_dir, "unitree_g1")
    os.makedirs(out_dir, exist_ok=True)

    print("Building G1 retargeter...", flush=True)
    mr = build_retargeter()
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    manifest, ns_rows = [], []
    for slug in slugs:
        ref_pkl = os.path.join(GMR_OUT, f"g1_amass_{slug}_stage.pkl")
        if not os.path.exists(ref_pkl):
            print(f"[skip] {slug}: missing {ref_pkl}"); continue
        ts = time.strftime("%Y%m%d_%H%M%S")

        # --- optimize ---
        t0 = time.time()
        pkl_fields, result = optimize(mr, ref_pkl, weights,
                                      n_iters=args.n_iters, lr=args.lr)
        dt = time.time() - t0
        opt_pkl = os.path.join(out_dir, f"unitree_g1_amass_{slug}_{args.preset}_{ts}.pkl")
        pickle.dump(pkl_fields, open(opt_pkl, "wb"))
        json.dump({"robot": "unitree_g1", "seq": slug, "preset": args.preset,
                   "pkl_out": opt_pkl, "reference_pkl": ref_pkl, **result},
                  open(os.path.join(out_dir, f"opt_result_unitree_g1_{slug}_{ts}.json"), "w"), indent=1)
        manifest.append({"robot": "unitree_g1", "seq": slug, "preset": args.preset,
                         "pkl_out": opt_pkl, "reference_pkl": ref_pkl, "wall_time_s": dt})
        print(f"[opt] g1/{slug} wall={dt:.1f}s track={result['mean_track_err_mm']:.2f}mm", flush=True)

        # --- null-space ---
        q_ik_np, T_ref = pkl_to_q(ref_pkl, 10**9, joint_names)
        q_opt_np, T_opt = pkl_to_q(opt_pkl, 10**9, joint_names)
        T = min(T_ref, T_opt)
        q_ik = torch.tensor(q_ik_np[None, :T], device=DEVICE, dtype=torch.float32)
        q_opt = torch.tensor(q_opt_np[None, :T], device=DEVICE, dtype=torch.float32)
        fd_err, nf, nd = verify_jacobian_fd(robot_model, joint_names, q_ik, TOOL_FRAMES)
        fd_ok = fd_err < 1e-3
        dq = (q_opt - q_ik)[0]
        J_ik = compute_jacobian(robot_model, joint_names, q_ik, TOOL_FRAMES)
        res_ik = null_space_ratio(J_ik, dq)
        valid = res_ik["dq_norm"] > 1e-6
        ratio = (res_ik["proj_norm"][valid] / res_ik["dq_norm"][valid])
        ratio_mean = float(ratio.mean())
        nsj = os.path.join(out_dir, f"null_space_unitree_g1_{slug}_{ts}.json")
        json.dump({"robot": "unitree_g1", "dof_actuated": 29, "seq": slug, "T": T,
                   "fd_verification": {"max_abs_err_m": fd_err, "passed": fd_ok},
                   "at_q_ik": {"ratio_mean": ratio_mean,
                               "ratio_median": float(np.median(ratio.cpu().numpy() if hasattr(ratio,'cpu') else ratio))}},
                  open(nsj, "w"), indent=1)
        ns_rows.append({"robot": "unitree_g1", "dof": 29, "seq": slug,
                        "ratio_mean": ratio_mean, "fd_passed": fd_ok, "json": nsj})
        print(f"[ns]  g1/{slug} ratio_mean={ratio_mean:.4f} fd={fd_ok}", flush=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    man_path = os.path.join(args.out_dir, f"amass_manifest_g1_{ts}.json")
    json.dump({"robots": ["unitree_g1"], "seqs": slugs, "preset": args.preset,
               "runs": manifest}, open(man_path, "w"), indent=1)
    ns_path = os.path.join(args.out_dir, f"null_space_amass_g1_{ts}.json")
    ratios = [r["ratio_mean"] for r in ns_rows]
    json.dump({"rows": ns_rows,
               "per_robot": [{"robot": "unitree_g1", "dof": 29,
                              "mean_ratio": sum(ratios)/len(ratios), "n_seq": len(ratios),
                              "per_seq": ratios}]}, open(ns_path, "w"), indent=1)
    print(f"\n[g1 done] manifest -> {man_path}")
    print(f"[g1 done] null-space -> {ns_path}   mean_ratio={sum(ratios)/len(ratios):.4f} (n={len(ratios)})")


if __name__ == "__main__":
    main()
