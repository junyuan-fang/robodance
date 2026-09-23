"""Phase-2 evaluation: baseline (raw IK) vs kinematic (ours) vs kinodynamic ORACLE
on the dynamics-feasibility suite + fidelity + smoothness, and the headline
"% of the achievable dynamics-feasibility gain captured by the cheap kinematic
method" per metric per sequence.

% captured = (baseline - kinematic) / (baseline - oracle)   [for a "lower is better"
metric]: the fraction of the total baseline->oracle improvement that the purely
kinematic method already achieved for free.

Env: /home/xinmiao/.conda/envs/gmr/bin/python
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import mujoco as mj

DANCEFLEET = "/home/xinmiao/code/dancefleet"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"
sys.path.insert(0, os.path.join(DANCEFLEET, "curobo"))
from physics_rollout import build_g1_physics_xml, build_h1_physics_xml  # noqa
from kinodynamic_oracle_solve import KEYPOINTS, build_qpos, kin_pkl  # noqa
from kinodynamic_oracle import (load_traj, finite_diff_vel_acc, inverse_dynamics,  # noqa
                                friction_and_grf, zmp_support)

XML = {"unitree_g1": build_g1_physics_xml, "unitree_h1": build_h1_physics_xml}


def baseline_pkl(robot, seq):
    if robot == "unitree_g1":
        return os.path.join(GMR_OUT, f"g1_lafan_{seq}_stage.pkl")
    return os.path.join(GMR_OUT, f"h1_lafan_{seq}.pkl")


def oracle_pkl(robot, seq):
    tag = "g1" if robot == "unitree_g1" else robot
    return os.path.join(DANCEFLEET, f"results/oracle_v0/{tag}_lafan_{seq}_oracle.pkl")


def jerk_proxy(rp, dp, fps):
    """3rd-difference RMS: joint jerk (rad/s^3) + root jerk (m/s^3), the same
    quantities benchmark/metrics.py scores, for a not-wrecked smoothness check."""
    dt = 1.0 / fps
    d3 = np.diff(dp, n=3, axis=0) / dt ** 3
    r3 = np.diff(rp, n=3, axis=0) / dt ** 3
    return float(np.sqrt((d3 ** 2).mean())), float(np.sqrt((r3 ** 2).mean()))


def score_traj(model, data, rp, rr, dp, fps, weight):
    qpos = build_qpos(rp, rr, dp)
    dt = 1.0 / fps
    qv, qa = finite_diff_vel_acc(model, qpos, dt)
    qfrc, _ = inverse_dynamics(model, data, qpos, qv, qa)
    fr = friction_and_grf(qfrc, weight)
    ba = zmp_support(model, data, qpos, dt)
    jj, rj = jerk_proxy(rp, dp, fps)
    return {
        "friction_slip_frac": fr["friction_slip_frac"],
        "mu_req_p95": fr["mu_req_p95"],
        "reqGRF_over_BW_p95": fr["reqGRF_over_BW_p95"],
        "unilaterality_violation_frac": fr["unilaterality_violation_frac"],
        "zmp_out_of_support_frac": ba["zmp_out_of_support_frac"],
        "zmp_dist_out_p95_cm": ba["zmp_dist_out_p95_cm"],
        "joint_jerk_rms": jj, "root_jerk_rms": rj,
    }


def keypoint_dev_cm(model, data, rp, rr, dp, kp_ids, ref_kp):
    qpos = build_qpos(rp, rr, dp)
    T = qpos.shape[0]
    dev = np.zeros((T, len(kp_ids)))
    for t in range(T):
        data.qpos[:] = qpos[t]
        mj.mj_forward(model, data)
        for i, bid in enumerate(kp_ids):
            dev[t, i] = np.linalg.norm(data.xpos[bid] - ref_kp[t, i])
    return dev


def pct_captured(base, kin, orc):
    tot = base - orc
    if abs(tot) < 1e-9:
        return None
    return (base - kin) / tot


def run(robot, seq):
    model = mj.MjModel.from_xml_path(XML[robot]())
    data = mj.MjData(model)
    weight = mj.mj_getTotalmass(model) * float(-model.opt.gravity[2])
    kp_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in KEYPOINTS[robot]]

    variants = {"baseline": baseline_pkl(robot, seq),
                "kinematic": kin_pkl(robot, seq),
                "oracle": oracle_pkl(robot, seq)}
    scored = {}
    trajs = {}
    for name, p in variants.items():
        rp, rr, dp, fps = load_traj(p)
        scored[name] = score_traj(model, data, rp, rr, dp, fps, weight)
        trajs[name] = (rp, rr, dp, fps)

    # fidelity: oracle keypoint deviation vs the kinematic solution's keypoints
    rpk, rrk, dpk, fpsk = trajs["kinematic"]
    ref_kp = np.zeros((len(dpk), len(kp_ids), 3))
    qk = build_qpos(rpk, rrk, dpk)
    for t in range(len(dpk)):
        data.qpos[:] = qk[t]; mj.mj_forward(model, data)
        for i, bid in enumerate(kp_ids):
            ref_kp[t, i] = data.xpos[bid]
    rp, rr, dp, fps = trajs["oracle"]
    dev = keypoint_dev_cm(model, data, rp, rr, dp, kp_ids, ref_kp[:len(dp)])
    fidelity = {"oracle_kp_dev_mean_cm": float(dev.mean() * 100),
                "oracle_pelvis_dev_mean_cm": float(dev[:, 0].mean() * 100),
                "oracle_kp_dev_p95_cm": float(np.percentile(dev, 95) * 100)}

    # % captured, for the lower-is-better feasibility metrics
    captured = {}
    for k in ["friction_slip_frac", "zmp_out_of_support_frac", "mu_req_p95",
              "zmp_dist_out_p95_cm", "reqGRF_over_BW_p95"]:
        captured[k] = pct_captured(scored["baseline"][k], scored["kinematic"][k],
                                   scored["oracle"][k])
    return {"robot": robot, "seq": seq, "scored": scored,
            "fidelity": fidelity, "pct_captured_kinematically": captured}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["unitree_g1", "unitree_h1"])
    ap.add_argument("--seqs", nargs="+", default=["walk1", "dance1", "fight1"])
    ap.add_argument("--out", default=os.path.join(DANCEFLEET, "results/oracle_v0"))
    args = ap.parse_args()

    rows = []
    for robot in args.robots:
        for seq in args.seqs:
            r = run(robot, seq)
            rows.append(r)
            s = r["scored"]
            c = r["pct_captured_kinematically"]
            print(f"\n[{robot}/{seq}]  friction_slip  base={s['baseline']['friction_slip_frac']:.3f} "
                  f"kin={s['kinematic']['friction_slip_frac']:.3f} orc={s['oracle']['friction_slip_frac']:.3f} "
                  f"-> kin captured {100*c['friction_slip_frac']:.0f}%" if c['friction_slip_frac'] else "")
            print(f"           zmp_out       base={s['baseline']['zmp_out_of_support_frac']:.3f} "
                  f"kin={s['kinematic']['zmp_out_of_support_frac']:.3f} orc={s['oracle']['zmp_out_of_support_frac']:.3f} "
                  f"-> kin captured {100*c['zmp_out_of_support_frac']:.0f}%" if c['zmp_out_of_support_frac'] else "")
            print(f"           jerk(joint/root) base=({s['baseline']['joint_jerk_rms']:.0f}/{s['baseline']['root_jerk_rms']:.1f}) "
                  f"kin=({s['kinematic']['joint_jerk_rms']:.0f}/{s['kinematic']['root_jerk_rms']:.1f}) "
                  f"orc=({s['oracle']['joint_jerk_rms']:.0f}/{s['oracle']['root_jerk_rms']:.1f})")
            print(f"           oracle fidelity cost: kp_dev={r['fidelity']['oracle_kp_dev_mean_cm']:.2f}cm "
                  f"(pelvis {r['fidelity']['oracle_pelvis_dev_mean_cm']:.2f}cm)")
    json.dump(rows, open(os.path.join(args.out, "comparison.json"), "w"), indent=2)
    print(f"\nwrote {args.out}/comparison.json")


if __name__ == "__main__":
    main()
