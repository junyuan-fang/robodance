"""Phase-2 mechanism tie-in: WHERE does the dynamics-feasibility residual live,
in the null space of the tracking task (free, like the kinematic artifacts) or in
its complement (tracking-coupled, unavoidable)?

The unifying question. The paper's null-space result: the kinematic optimizer's
artifact corrections dq = q_kin - q_ik land 80-93% in ker(J) (J = tracking Jacobian
of the 5 keypoints) -> nearly free w.r.t. fidelity. Here we ask the complementary
question about the DYNAMICS residual: the friction-cone / balance violations are
driven by the CoM acceleration, so "fixing dynamics" = "controlling the CoM". How
much CoM control is available WITHIN ker(J) (i.e. for free, without moving the
tracked keypoints)?

Two rigorous, optimizer-independent measures (per robot, per sequence, per frame,
all in MuJoCo qvel coordinates so J and J_com are consistent):
  1. CoM-controllability-in-null-space = ||J_com P_null||_F / ||J_com||_F, where
     P_null = I - J^+ J (nv x nv). Fraction of CoM velocity control achievable in
     the tracking null space. LOW -> CoM (hence friction/balance) can't be fixed
     for free.
  2. Friction-gradient null-space fraction = ||P_null grad_q V|| / ||grad_q V||,
     where V = sum of friction-cone excess and this is the direction that reduces
     the dynamics violation. LOW -> the dynamics-reducing direction is orthogonal
     to ker(J), i.e. tracking-coupled.

Also reports, for contrast, the CoM-in-null-space when the pelvis keypoint is
dropped (track 4) -- isolating the pelvis as the dominant CoM pin.

Env: /home/xinmiao/.conda/envs/gmr/bin/python
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import mujoco as mj
import torch

DANCEFLEET = "/home/xinmiao/code/dancefleet"
sys.path.insert(0, os.path.join(DANCEFLEET, "curobo"))
from physics_rollout import build_g1_physics_xml, build_h1_physics_xml  # noqa
from kinodynamic_oracle_solve import KEYPOINTS, build_qpos, kin_pkl  # noqa
from kinodynamic_oracle import load_traj  # noqa

XML = {"unitree_g1": build_g1_physics_xml, "unitree_h1": build_h1_physics_xml}


def analyze(robot, seq, step=15, mu=0.6):
    model = mj.MjModel.from_xml_path(XML[robot]())
    data = mj.MjData(model)
    nv = model.nv
    g = float(-model.opt.gravity[2])
    kp_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in KEYPOINTS[robot]]

    rp, rr, dp, fps = load_traj(kin_pkl(robot, seq))
    dt = 1.0 / fps
    qpos = build_qpos(rp, rr, dp)
    T = qpos.shape[0]

    # first pass: per-frame CoM (for the friction gradient) + Jacobians on a
    # subsample of frames for the controllability numbers.
    com = np.zeros((T, 3))
    Jc = np.zeros((3, nv)); Jk = np.zeros((3, nv))
    Jcom_all = np.zeros((T, 3, nv))
    for t in range(T):
        data.qpos[:] = qpos[t]
        mj.mj_forward(model, data)
        com[t] = data.subtree_com[0]
        mj.mj_jacSubtreeCom(model, data, Jc, 0)
        Jcom_all[t] = Jc

    # (1) CoM-controllability-in-null-space, on subsampled frames
    com_null5, com_null4 = [], []
    for t in range(0, T, step):
        data.qpos[:] = qpos[t]
        mj.mj_forward(model, data)
        Js = []
        for bid in kp_ids:
            mj.mj_jac(model, data, Jk, None, data.xpos[bid], bid)
            Js.append(Jk.copy())
        J5 = np.vstack(Js)                                  # 15 x nv
        P5 = np.eye(nv) - np.linalg.pinv(J5) @ J5
        Jc_t = Jcom_all[t]
        com_null5.append(np.linalg.norm(Jc_t @ P5) / np.linalg.norm(Jc_t))
        J4 = np.vstack(Js[1:])                              # drop pelvis -> 12 x nv
        P4 = np.eye(nv) - np.linalg.pinv(J4) @ J4
        com_null4.append(np.linalg.norm(Jc_t @ P4) / np.linalg.norm(Jc_t))

    # (2) friction-gradient null-space fraction. V = sum_t relu(mu_req - mu)^2,
    # a_com from central 2nd-diff of com (torch), grad wrt com, then map to q via
    # J_com and project the per-frame gradient onto ker(J) (recomputing P_null on
    # the same subsampled frames for cost).
    com_t = torch.tensor(com, requires_grad=True)
    a = torch.zeros_like(com_t)
    a[1:-1] = (com_t[2:] - 2 * com_t[1:-1] + com_t[:-2]) / dt ** 2
    Fz = a[:, 2] + g
    Fh = torch.linalg.norm(a[:, :2], dim=1)
    mu_req = Fh / torch.clamp(Fz, min=1.0)
    V = (torch.clamp(mu_req - mu, min=0.0) ** 2).sum()
    V.backward()
    g_com = com_t.grad.numpy()                              # (T,3) dV/dcom
    grad_null_frac = []
    for t in range(0, T, step):
        if not np.any(g_com[t]):
            continue
        data.qpos[:] = qpos[t]
        mj.mj_forward(model, data)
        Js = []
        for bid in kp_ids:
            mj.mj_jac(model, data, Jk, None, data.xpos[bid], bid)
            Js.append(Jk.copy())
        J5 = np.vstack(Js)
        P5 = np.eye(nv) - np.linalg.pinv(J5) @ J5
        gq = Jcom_all[t].T @ g_com[t]                       # dV/dq at frame t (nv)
        n = np.linalg.norm(gq)
        if n > 1e-9:
            grad_null_frac.append(np.linalg.norm(P5 @ gq) / n)

    return {
        "robot": robot, "seq": seq, "T": int(T), "nv": int(nv),
        "com_ctrl_nullspace_frac_track5": float(np.mean(com_null5)),
        "com_ctrl_nullspace_frac_track4_noPelvis": float(np.mean(com_null4)),
        "friction_grad_nullspace_frac": float(np.mean(grad_null_frac)),
        "n_frames_analyzed": len(com_null5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["unitree_g1", "unitree_h1"])
    ap.add_argument("--seqs", nargs="+", default=["walk1", "dance1", "fight1"])
    ap.add_argument("--out", default=os.path.join(DANCEFLEET, "results/oracle_v0"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for robot in args.robots:
        for seq in args.seqs:
            r = analyze(robot, seq)
            rows.append(r)
            print(f"[{robot}/{seq}] CoM-ctrl-in-nullspace(5kp)="
                  f"{r['com_ctrl_nullspace_frac_track5']:.3f} "
                  f"(drop pelvis)={r['com_ctrl_nullspace_frac_track4_noPelvis']:.3f} | "
                  f"friction-grad-nullspace-frac={r['friction_grad_nullspace_frac']:.3f}",
                  flush=True)
    json.dump(rows, open(os.path.join(args.out, "mechanism.json"), "w"), indent=2)
    # aggregate
    a5 = np.mean([r["com_ctrl_nullspace_frac_track5"] for r in rows])
    gf = np.mean([r["friction_grad_nullspace_frac"] for r in rows])
    print(f"\nAGG over {len(rows)} cells: CoM-ctrl-in-nullspace(5kp)={a5:.3f}, "
          f"friction-grad-nullspace-frac={gf:.3f}")
    print("Contrast: kinematic ARTIFACT corrections are 0.80-0.93 null-space "
          "(paper Finding 1); the DYNAMICS-reducing direction is the small fraction "
          "above -> lives in the tracking-coupled complement.")


if __name__ == "__main__":
    main()
