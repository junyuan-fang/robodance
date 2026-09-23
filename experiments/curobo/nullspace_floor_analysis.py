"""Dimensional-floor control for the null-space "morphological scaling law"
(review Attack #1 in notes/review_adversarial.md).

THE OBJECTION
-------------
The paper reports null-space ratio  r_obs = ||P_null . dq|| / ||dq||
(dq = q_opt - q_ik), and shows it rises with actuated DOF (0.80 -> 0.93),
Pearson r=0.882 at n=12, framed as a "morphological scaling law."

The tracking Jacobian J maps the full config space
(dim = actuated_DOF + 6 floating base) to a FIXED 15-dim tracked output
(5 keypoints x 3). Generically rank(J)=15, so the null space has dimension
(DOF_total - 15) = (actuated - 9), a fraction (actuated-9)/(actuated+6) of
config space that GROWS WITH DOF BY CONSTRUCTION. An isotropic-random unit
correction would ALREADY project into the null space with expected ratio
  floor = sqrt(dim(null)/dim(total)) = sqrt((DOF_total - rank(J))/DOF_total).
If the observed ratio's DOF-trend is just this floor's DOF-trend, the
"scaling law" is a dimensional-counting artifact.

WHAT THIS SCRIPT COMPUTES (per robot, per sequence, all 12 robots)
------------------------------------------------------------------
1. r_obs : reproduce the paper's observed ratio with our own code (validation
   that our P_null matches the paper's before we trust the floor).
2. floor_analytic : the isotropic-random expectation. Defined self-consistently
   as sqrt(trace(P_null_t)/DOF_total), averaged over frames the SAME way r_obs
   is (mean of per-frame values). trace(P_null_t) is EXACTLY the expected
   ||P_null.x||^2 for an isotropic unit x, and uses the SAME pinv projector as
   r_obs -- so floor and observed are apples-to-apples and the rank tolerance
   is whatever pinv actually used (no arbitrary threshold). We ALSO report the
   effective rank = DOF_total - trace(P_null) per frame to confirm rank(J)=15
   (i.e. NOT rank deficient -- the reviewer asked us to check, not assume).
3. floor_mc : empirical Monte-Carlo cross-check. Draw K isotropic unit vectors
   per frame, project through the REAL per-frame P_null, average the ratio.
   Must match floor_analytic closely; if not, something is wrong.
4. excess = r_obs - floor.
5. ||dq|| magnitudes (noise-domination sanity check: warm start is at q_ik).

Then (in the driver / re-analysis section) regress r_obs~DOF, floor~DOF, and
excess~DOF and report all three slopes / r / R^2 / p.

Env: /home/xinmiao/.conda/envs/curobo/bin/python
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from null_space_analysis import compute_jacobian, verify_jacobian_fd  # noqa: E402

DEVICE = "cuda"

# actuated DOF per robot (paper's Fig2 x-axis)
DOF_ACTUATED = {
    "noetix_n2": 18, "unitree_h1": 19, "booster_t1": 23, "pm01": 24,
    "pnd_adam": 25, "unitree_h1_2": 27, "kuavo": 29, "tienkung": 29,
    "unitree_g1": 29, "agibot_x2": 31, "limx_oli": 31, "unitree_h2": 31,
}
SEQS = ["walk1", "dance1", "fight1"]


def floor_and_ratios(J, dq, mc_K=64, dq_eps=1e-6, seed=0):
    """J: [T, M, DOF] (M=15), dq: [T, DOF]. Returns per-frame arrays:
    r_obs, floor_analytic, floor_mc, eff_rank, dq_norm, plus min_sval/cond.
    Uses ONE pinv-based projector P_null for all three, so observed & floor
    share the exact same linear algebra."""
    T, M, DOF = J.shape
    Jp = torch.linalg.pinv(J)                 # [T, DOF, M]
    JpJ = torch.bmm(Jp, J)                    # [T, DOF, DOF], projector onto row space
    I = torch.eye(DOF, device=J.device).unsqueeze(0).expand(T, -1, -1)
    P = I - JpJ                               # null-space projector

    # --- observed ---
    proj_dq = torch.bmm(P, dq.unsqueeze(-1)).squeeze(-1)   # [T, DOF]
    dq_norm = dq.norm(dim=-1)                              # [T]
    r_obs = proj_dq.norm(dim=-1) / dq_norm.clamp(min=1e-30)

    # --- analytic floor: sqrt(trace(P)/DOF) per frame ---
    trace_P = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)  # [T] = dim(null) effective
    floor_analytic = torch.sqrt(trace_P.clamp(min=0) / DOF)
    eff_rank = DOF - trace_P                               # ~15

    # --- Monte-Carlo floor through the REAL per-frame P ---
    g = torch.Generator(device=J.device).manual_seed(seed)
    X = torch.randn(T, DOF, mc_K, generator=g, device=J.device)   # [T, DOF, K]
    X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-30)          # unit columns
    PX = torch.bmm(P, X)                                          # [T, DOF, K]
    mc_ratio = PX.norm(dim=1)                                     # [T, K] (x is unit)
    floor_mc = mc_ratio.mean(dim=1)                              # [T] mean over draws
    floor_mc_rms = torch.sqrt((mc_ratio**2).mean(dim=1))        # rms over draws

    # --- diagnostics ---
    svals = torch.linalg.svdvals(J)          # [T, M]
    min_sval = svals[:, -1]
    cond = svals[:, 0] / min_sval.clamp(min=1e-12)

    valid = dq_norm > dq_eps
    return {
        "valid": valid.cpu().numpy(),
        "r_obs": r_obs.cpu().numpy(),
        "floor_analytic": floor_analytic.cpu().numpy(),
        "floor_mc": floor_mc.cpu().numpy(),
        "floor_mc_rms": floor_mc_rms.cpu().numpy(),
        "eff_rank": eff_rank.cpu().numpy(),
        "dq_norm": dq_norm.cpu().numpy(),
        "min_sval": min_sval.cpu().numpy(),
        "cond": cond.cpu().numpy(),
        "DOF_total": DOF,
    }


def build_for(robot):
    """Return (mr, robot_model, joint_names, keypoints, pkl_to_q, ref_path_fn,
    opt_glob_fn) for either G1 or a fleet robot."""
    if robot == "unitree_g1":
        from spike_convergence import build_retargeter, pkl_to_q, TOOL_FRAMES  # noqa
        from wp2_prototype import GMR_OUT  # noqa
        mr = build_retargeter()
        keypoints = TOOL_FRAMES

        def ref_fn(seq):
            return os.path.join(GMR_OUT, f"g1_lafan_{seq}_stage.pkl")

        def opt_fn(seq):
            g = sorted(glob.glob(f"results/pareto_v0/{seq}/g1_lafan_{seq}_pareto_k0p05_*.pkl"))
            return g[-1]

        def p2q(path, jn, seq):
            arr, T = pkl_to_q(path, 10**9, jn)
            return arr, T
        gmr_order = None
    else:
        from fleet_common import ROBOTS  # noqa
        from fleet_expand_3robot import build_retargeter, pkl_to_q  # noqa
        cfg = ROBOTS[robot]
        mr = build_retargeter(robot)
        keypoints = cfg.keypoints
        gmr_order = cfg.gmr_dof_order

        def ref_fn(seq):
            return cfg.pkl_path(seq)

        def opt_fn(seq):
            g = sorted(glob.glob(f"results/fleet_v0/{robot}/{robot}_lafan_{seq}_pareto_v0_*.pkl"))
            return g[-1]

        def p2q(path, jn, seq):
            arr, T = pkl_to_q(path, 10**9, jn, gmr_order)
            return arr, T

    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names
    return mr, robot_model, joint_names, keypoints, p2q, ref_fn, opt_fn


def run_robot(robot, out_dir, mc_K=64):
    print(f"\n########## {robot} (actuated DOF={DOF_ACTUATED[robot]}) ##########", flush=True)
    mr, robot_model, joint_names, keypoints, p2q, ref_fn, opt_fn = build_for(robot)
    rows = []
    for seq in SEQS:
        ref = ref_fn(seq)
        opt = opt_fn(seq)
        q_ik_np, T_ref = p2q(ref, joint_names, seq)
        q_opt_np, T_opt = p2q(opt, joint_names, seq)
        T = min(T_ref, T_opt)
        q_ik = torch.tensor(q_ik_np[None, :T], device=DEVICE, dtype=torch.float32)
        q_opt = torch.tensor(q_opt_np[None, :T], device=DEVICE, dtype=torch.float32)
        DOF = q_ik.shape[2]
        assert DOF == DOF_ACTUATED[robot] + 6, (robot, DOF, DOF_ACTUATED[robot])
        dq = (q_opt - q_ik)[0]

        # FD verify Jacobian once per (robot,seq) -- matches the paper's gate
        fd_err, nf, nd = verify_jacobian_fd(robot_model, joint_names, q_ik, keypoints)
        fd_ok = fd_err < 1e-3

        J = compute_jacobian(robot_model, joint_names, q_ik, keypoints)
        R = floor_and_ratios(J, dq, mc_K=mc_K)
        v = R["valid"]

        def m(a):
            return float(np.mean(a[v]))

        row = {
            "robot": robot, "seq": seq, "actuated_dof": DOF_ACTUATED[robot],
            "dof_total": R["DOF_total"], "T": int(T), "n_valid": int(v.sum()),
            "fd_max_err_m": float(fd_err), "fd_passed": bool(fd_ok),
            "r_obs_mean": m(R["r_obs"]),
            "floor_analytic_mean": m(R["floor_analytic"]),
            "floor_mc_mean": m(R["floor_mc"]),
            "floor_mc_rms_mean": m(R["floor_mc_rms"]),
            "excess_mean": m(R["r_obs"]) - m(R["floor_analytic"]),
            "eff_rank_mean": m(R["eff_rank"]),
            "eff_rank_min": float(np.min(R["eff_rank"][v])),
            "eff_rank_max": float(np.max(R["eff_rank"][v])),
            "dq_norm_mean": m(R["dq_norm"]),
            "dq_norm_median": float(np.median(R["dq_norm"][v])),
            "dq_norm_p10": float(np.percentile(R["dq_norm"][v], 10)),
            "min_sval_mean": m(R["min_sval"]),
            "cond_mean": m(R["cond"]),
            "analytic_floor_closedform": float(np.sqrt(
                (R["DOF_total"] - 15) / R["DOF_total"])),
        }
        rows.append(row)
        print(f"  {seq:7} r_obs={row['r_obs_mean']:.4f} floor={row['floor_analytic_mean']:.4f} "
              f"floor_mc={row['floor_mc_mean']:.4f} excess={row['excess_mean']:+.4f} "
              f"effrank[{row['eff_rank_min']:.2f},{row['eff_rank_max']:.2f}] "
              f"||dq||med={row['dq_norm_median']:.4f} fd={'OK' if fd_ok else 'FAIL'}",
              flush=True)
        del J, q_ik, q_opt, dq
        torch.cuda.empty_cache()

    # per-robot aggregate = mean over the 3 sequences (matches the paper)
    agg = {"robot": robot, "actuated_dof": DOF_ACTUATED[robot],
           "dof_total": rows[0]["dof_total"]}
    for key in ["r_obs_mean", "floor_analytic_mean", "floor_mc_mean",
                "floor_mc_rms_mean", "excess_mean", "eff_rank_mean",
                "dq_norm_mean", "dq_norm_median", "min_sval_mean", "cond_mean",
                "analytic_floor_closedform"]:
        agg[key.replace("_mean", "")] = float(np.mean([r[key] for r in rows]))
    agg["fd_all_passed"] = all(r["fd_passed"] for r in rows)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"per_seq": rows, "agg": agg},
              open(os.path.join(out_dir, f"floor_{robot}.json"), "w"), indent=1)
    print(f"  AGG r_obs={agg['r_obs']:.4f} floor={agg['floor_analytic']:.4f} "
          f"floor_mc={agg['floor_mc']:.4f} excess={agg['excess']:+.4f}", flush=True)
    return agg


def regress(x, y):
    from scipy import stats
    x = np.asarray(x, float); y = np.asarray(y, float)
    lr = stats.linregress(x, y)
    return {"slope": float(lr.slope), "intercept": float(lr.intercept),
            "r": float(lr.rvalue), "R2": float(lr.rvalue**2),
            "p": float(lr.pvalue), "stderr": float(lr.stderr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="*", default=list(DOF_ACTUATED.keys()))
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "nullspace_floor"))
    ap.add_argument("--mc-K", type=int, default=64)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)

    t0 = time.time()
    aggs = []
    for robot in args.robots:
        aggs.append(run_robot(robot, out_dir, mc_K=args.mc_K))

    # ---- re-analysis: three regressions vs actuated DOF ----
    aggs.sort(key=lambda a: a["actuated_dof"])
    dof = [a["actuated_dof"] for a in aggs]
    obs = [a["r_obs"] for a in aggs]
    flr = [a["floor_analytic"] for a in aggs]
    exc = [a["excess"] for a in aggs]
    reg = {
        "observed_vs_DOF": regress(dof, obs),
        "floor_vs_DOF": regress(dof, flr),
        "excess_vs_DOF": regress(dof, exc),
        "floor_mc_vs_DOF": regress(dof, [a["floor_mc"] for a in aggs]),
    }
    summary = {"n": len(aggs), "robots": aggs, "regressions": reg,
               "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(summary, open(os.path.join(out_dir, "floor_summary.json"), "w"), indent=1)

    print("\n\n================ RE-ANALYSIS (n={}) ================".format(len(aggs)))
    print(f"{'robot':13}{'DOF':>4}{'obs':>8}{'floor':>8}{'flr_mc':>8}{'excess':>9}"
          f"{'|dq|med':>9}")
    for a in aggs:
        print(f"{a['robot']:13}{a['actuated_dof']:>4}{a['r_obs']:>8.4f}"
              f"{a['floor_analytic']:>8.4f}{a['floor_mc']:>8.4f}{a['excess']:>+9.4f}"
              f"{a['dq_norm_median']:>9.4f}")
    print("\n-- regressions vs actuated DOF --")
    for name, r in reg.items():
        print(f"{name:20} slope={r['slope']:+.5f}  r={r['r']:+.4f}  "
              f"R2={r['R2']:.4f}  p={r['p']:.3e}  intercept={r['intercept']:.4f}")
    print(f"\n[done] {time.time()-t0:.1f}s -> {out_dir}/floor_summary.json")


if __name__ == "__main__":
    main()
