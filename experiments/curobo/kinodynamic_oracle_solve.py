"""Phase-2 kinodynamic ORACLE: a post-hoc dynamics-aware re-solve.

Starts from the purely-KINEMATIC solution (pareto_v0) and re-optimizes the
trajectory to reduce CONTACT-MODEL-FREE dynamics-feasibility violations (friction
cone + ground-force unilaterality + point-mass ZMP-in-support), while preserving
the kinematic solution's tracking of its 5 keypoints and its temporal smoothness.
Used as an UPPER BOUND: how much physical plausibility is achievable if the trajopt
is dynamics-aware, vs how much the cheap kinematic method already got for free.

Why this is a valid "kinodynamic" term without threading inverse dynamics through
autograd (Phase-1 finding): the base-residual friction cone and point-mass ZMP are
functions of the CoM TRAJECTORY only —
    F_ground = m (a_com + g ẑ)   ⇒   |F_h|/F_z = |a_com,h| / (a_com,z + g),
    zmp = com_xy − com_z · a_com_xy / (a_com,z + g),
and MuJoCo gives com (subtree_com[0]) and its analytic Jacobian (mj_jacSubtreeCom,
validated to 3e-8 vs finite difference). So the whole dynamics term is differentiable
CoM kinematics — no mj_inverse in the loop. Feasibility is scored INDEPENDENTLY,
post-hoc, by the mj_inverse-based metric in kinodynamic_oracle.py (a genuine
cross-check: optimize via CoM kinematics, measure via full inverse dynamics).

Design choices (documented, deliberate):
  * Variables = root translation (3, Euclidean) + actuated joints (ndof, Euclidean)
    per frame. Root ORIENTATION is held fixed at the kinematic solution to keep the
    optimization in clean Euclidean space (no quaternion-tangent bookkeeping); the
    oracle still has root-translation + every joint (incl. hips/waist that lean the
    torso) to shift the CoM, so CoM controllability is largely preserved. Limitation
    noted in the report.
  * Tracking is anchored to the KINEMATIC solution's 5 keypoints (pelvis, 2 arms,
    2 ankles) — the SAME keypoints that define the tracking Jacobian J whose null
    space the mechanism analysis uses. So the oracle is free precisely in ker(J);
    where its correction lands (ker J vs row space) is then a clean, unbiased test
    of whether the dynamics fix is "free" (null-space) or tracking-coupled.
  * Smoothness (temporal 2nd-difference of the variables) is kept so null-space
    reconfigurations are temporally coherent; it does not bias the spatial
    null/row-space decomposition.

Env: /home/xinmiao/.conda/envs/gmr/bin/python
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import mujoco as mj
import torch

DANCEFLEET = "/home/xinmiao/code/dancefleet"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"
sys.path.insert(0, os.path.join(DANCEFLEET, "curobo"))
from physics_rollout import build_g1_physics_xml, build_h1_physics_xml  # noqa

# 5 tracked keypoints per robot (pelvis + 2 upper-limb tips + 2 ankles), matching
# the tracking Jacobian used by the null-space analysis.
KEYPOINTS = {
    "unitree_g1": ["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                   "left_ankle_roll_link", "right_ankle_roll_link"],
    "unitree_h1": ["pelvis", "left_elbow_link", "right_elbow_link",
                   "left_ankle_link", "right_ankle_link"],
}
FOOT_BODIES = {
    "unitree_g1": ["left_ankle_roll_link", "right_ankle_roll_link"],
    "unitree_h1": ["left_ankle_link", "right_ankle_link"],
}
XML_BUILDER = {"unitree_g1": build_g1_physics_xml, "unitree_h1": build_h1_physics_xml}


def kin_pkl(robot, seq):
    if robot == "unitree_g1":
        g = sorted(glob.glob(f"{DANCEFLEET}/results/pareto_v0/{seq}/g1_lafan_{seq}_pareto_k0p05_*.pkl"))
    else:
        g = sorted(glob.glob(f"{DANCEFLEET}/results/fleet_v0/{robot}/{robot}_lafan_{seq}_pareto_v0_*.pkl"))
    return g[-1]


def load_pkl(p):
    d = pickle.load(open(p, "rb"))
    return (np.asarray(d["root_pos"], np.float64), np.asarray(d["root_rot"], np.float64),
            np.asarray(d["dof_pos"], np.float64), float(d["fps"]))


def build_qpos(root_pos, root_rot_xyzw, dof_pos):
    T, nd = dof_pos.shape
    q = np.zeros((T, 7 + nd))
    q[:, :3] = root_pos
    q[:, 3] = root_rot_xyzw[:, 3]
    q[:, 4:7] = root_rot_xyzw[:, :3]
    q[:, 7:] = dof_pos
    return q


def _huber(e, delta=0.1):
    """Smooth, outlier-robust: quadratic near 0, linear beyond delta."""
    a = torch.abs(e)
    return torch.where(a < delta, 0.5 * e ** 2, delta * (a - 0.5 * delta))


def dyn_loss_from_com(com, a_com, foot_lo, foot_hi, mu, g, w_fric, w_uni, w_zmp,
                      w_comacc=0.0, fz_floor=1.0, zmp_cap=0.6):
    """Dynamics-feasibility loss on the CoM trajectory. Friction penalised in the
    DIMENSIONLESS excess (mu_req - mu)+ with mu_req = |a_h| / max(Fz, fz_floor)
    (O(1), not the O(100 m/s^2) raw force). NO gating mask (a gate lets the
    optimizer escape the penalty by driving Fz down, which is itself bad) -- Fz is
    only floored in the denominator to avoid blow-up, so a low vertical load with
    horizontal accel correctly yields a LARGE mu_req and a large penalty. Squared
    (not huber) so the worst frames -- the ones that set the slip% / p95 metric --
    get the strongest gradient. ZMP excursion capped so a lone free-flight frame
    can't dominate. Returns per-frame-mean scalar."""
    T = com.shape[0]
    Fz = a_com[:, 2] + g
    Fh = torch.linalg.norm(a_com[:, :2], dim=1)
    Fz_safe = torch.clamp(Fz, min=fz_floor)
    mu_req = Fh / Fz_safe
    fric_e = torch.clamp(mu_req - mu, min=0.0)
    uni = torch.clamp(-Fz, min=0.0)                 # ground would pull down (rare)
    zx = com[:, 0] - com[:, 2] * a_com[:, 0] / Fz_safe
    zy = com[:, 1] - com[:, 2] * a_com[:, 1] / Fz_safe
    dx = torch.clamp(foot_lo[:, 0] - zx, min=0.0) + torch.clamp(zx - foot_hi[:, 0], min=0.0)
    dy = torch.clamp(foot_lo[:, 1] - zy, min=0.0) + torch.clamp(zy - foot_hi[:, 1], min=0.0)
    zmp_out = torch.clamp(torch.sqrt(dx ** 2 + dy ** 2 + 1e-9), max=zmp_cap)
    # direct centroidal horizontal-acceleration damping: the physical driver of the
    # required GRF / friction (|F_h| = m|a_h|). Reducing it reduces friction demand
    # at its source, but requires moving the CoM (see mechanism analysis).
    comacc = (a_com[:, 0] ** 2 + a_com[:, 1] ** 2)
    return (w_fric * (fric_e ** 2).sum()
            + w_uni * (uni ** 2).sum()
            + w_zmp * (zmp_out ** 2).sum()
            + w_comacc * comacc.sum()) / T


def optimize(robot, seq, n_iter=120, lr=3e-3, w_track=50.0, w_smooth=5.0,
             w_fric=1.0, w_uni=1.0, w_zmp=0.5, w_comacc=0.0, mu=0.6,
             support_margin=0.10, track_kp=None, verbose=True):
    xml = XML_BUILDER[robot]()
    model = mj.MjModel.from_xml_path(xml)
    data = mj.MjData(model)
    nv, nd = model.nv, model.nu
    g = float(-model.opt.gravity[2])

    rp, rr, dp, fps = load_pkl(kin_pkl(robot, seq))
    dt = 1.0 / fps
    qpos_kin = build_qpos(rp, rr, dp)
    T = qpos_kin.shape[0]
    kp_names = KEYPOINTS[robot] if track_kp is None else track_kp
    kp_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in kp_names]
    foot_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in FOOT_BODIES[robot]]
    nkp = len(kp_ids)

    # kinematic-solution keypoint targets (fixed)
    kp_target = np.zeros((T, nkp, 3))
    for t in range(T):
        data.qpos[:] = qpos_kin[t]
        mj.mj_forward(model, data)
        for i, bid in enumerate(kp_ids):
            kp_target[t, i] = data.xpos[bid]

    # variables: x = [root_pos(3), dof(nd)] per frame, init at kinematic solution
    x = np.concatenate([qpos_kin[:, :3], qpos_kin[:, 7:]], axis=1).copy()   # (T, 3+nd)
    root_rot_fixed = qpos_kin[:, 3:7].copy()
    m_adam = np.zeros_like(x); v_adam = np.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8

    # 2nd-difference smoothness operator applied analytically as grad = w*D^T D x
    def smooth_grad(x):
        gsm = np.zeros_like(x)
        d2 = x[:-2] - 2 * x[1:-1] + x[2:]             # (T-2, .)
        gsm[:-2] += d2
        gsm[1:-1] += -2 * d2
        gsm[2:] += d2
        return 2.0 * gsm

    Jc = np.zeros((3, nv)); Jk = np.zeros((3, nv))
    hist = []
    for it in range(n_iter):
        qpos = np.concatenate([x[:, :3], root_rot_fixed, x[:, 3:]], axis=1)
        com = np.zeros((T, 3))
        kp_pos = np.zeros((T, nkp, 3))
        foot_pos = np.zeros((T, len(foot_ids), 3))
        Jcom_tr = np.zeros((T, 3, 3)); Jcom_df = np.zeros((T, 3, nd))
        Jkp_tr = np.zeros((T, nkp, 3, 3)); Jkp_df = np.zeros((T, nkp, 3, nd))
        for t in range(T):
            data.qpos[:] = qpos[t]
            mj.mj_forward(model, data)
            com[t] = data.subtree_com[0]
            mj.mj_jacSubtreeCom(model, data, Jc, 0)
            Jcom_tr[t] = Jc[:, :3]; Jcom_df[t] = Jc[:, 6:6 + nd]
            for i, bid in enumerate(kp_ids):
                kp_pos[t, i] = data.xpos[bid]
                mj.mj_jac(model, data, Jk, None, data.xpos[bid], bid)
                Jkp_tr[t, i] = Jk[:, :3]; Jkp_df[t, i] = Jk[:, 6:6 + nd]
            for i, bid in enumerate(foot_ids):
                foot_pos[t, i] = data.xpos[bid]

        # --- dynamics grad via torch on the com trajectory ---
        com_t = torch.tensor(com, requires_grad=True)
        a_com = (com_t[2:] - 2 * com_t[1:-1] + com_t[:-2]) / dt ** 2   # (T-2,3)
        # align a_com to frames 1..T-2; pad ends by clamping to nearest valid
        a_full = torch.zeros_like(com_t)
        a_full[1:-1] = a_com
        flo = np.stack([foot_pos[:, :, 0].min(1) - support_margin,
                        foot_pos[:, :, 1].min(1) - support_margin], axis=1)
        fhi = np.stack([foot_pos[:, :, 0].max(1) + support_margin,
                        foot_pos[:, :, 1].max(1) + support_margin], axis=1)
        Ldyn = dyn_loss_from_com(com_t, a_full, torch.tensor(flo), torch.tensor(fhi),
                                 mu, g, w_fric, w_uni, w_zmp, w_comacc=w_comacc)
        Ldyn.backward()
        g_com = com_t.grad.numpy()                     # (T,3)

        # --- assemble gradient wrt x ---
        grad = np.zeros_like(x)
        # dyn part
        grad[:, :3] += np.einsum('tij,ti->tj', Jcom_tr, g_com)
        grad[:, 3:] += np.einsum('tij,ti->tj', Jcom_df, g_com)
        # tracking part (analytic): 2 w_track (kp_pos - target) . Jkp
        r = kp_pos - kp_target                          # (T,nkp,3)
        gtr = 2.0 * w_track * r
        grad[:, :3] += np.einsum('tkij,tki->tj', Jkp_tr, gtr)
        grad[:, 3:] += np.einsum('tkij,tki->tj', Jkp_df, gtr)
        # smoothness part
        grad += w_smooth * smooth_grad(x)

        # --- Adam step ---
        m_adam = b1 * m_adam + (1 - b1) * grad
        v_adam = b2 * v_adam + (1 - b2) * grad ** 2
        mh = m_adam / (1 - b1 ** (it + 1)); vh = v_adam / (1 - b2 ** (it + 1))
        x = x - lr * mh / (np.sqrt(vh) + eps)

        if verbose and (it % 20 == 0 or it == n_iter - 1):
            trk = np.sqrt((r ** 2).sum(-1)).mean() * 100  # cm
            print(f"  it{it:3d} Ldyn={float(Ldyn.detach()):.5f} track={trk:.2f}cm "
                  f"|grad|={np.linalg.norm(grad):.3f}", flush=True)
        hist.append(float(Ldyn.detach()))

    qpos_out = np.concatenate([x[:, :3], root_rot_fixed, x[:, 3:]], axis=1)
    # final tracking
    r = kp_pos - kp_target
    track_cm = float(np.sqrt((r ** 2).sum(-1)).mean() * 100)
    out = {
        "root_pos": qpos_out[:, :3].astype(np.float32),
        "root_rot": np.concatenate([qpos_out[:, 4:7], qpos_out[:, 3:4]], axis=1).astype(np.float32),  # back to xyzw
        "dof_pos": qpos_out[:, 7:].astype(np.float32),
        "fps": fps,
    }
    meta = {"robot": robot, "seq": seq, "n_iter": n_iter, "lr": lr,
            "w_track": w_track, "w_smooth": w_smooth, "w_fric": w_fric,
            "w_uni": w_uni, "w_zmp": w_zmp, "mu": mu, "T": T,
            "final_Ldyn": hist[-1], "init_Ldyn": hist[0],
            "track_vs_kin_cm": track_cm}
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--seq", default="dance1")
    ap.add_argument("--n-iter", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--w-track", type=float, default=20.0)
    ap.add_argument("--w-smooth", type=float, default=5.0)
    ap.add_argument("--w-fric", type=float, default=0.0)
    ap.add_argument("--w-uni", type=float, default=1.0)
    ap.add_argument("--w-zmp", type=float, default=0.3)
    ap.add_argument("--w-comacc", type=float, default=40.0)
    ap.add_argument("--out", default=os.path.join(DANCEFLEET, "results/oracle_v0"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    print(f"[oracle] {args.robot}/{args.seq}", flush=True)
    out, meta = optimize(args.robot, args.seq, n_iter=args.n_iter, lr=args.lr,
                         w_track=args.w_track, w_smooth=args.w_smooth,
                         w_fric=args.w_fric, w_uni=args.w_uni, w_zmp=args.w_zmp,
                         w_comacc=args.w_comacc)
    meta["wall_s"] = time.time() - t0
    tag = "g1" if args.robot == "unitree_g1" else args.robot
    pkl_path = os.path.join(args.out, f"{tag}_lafan_{args.seq}_oracle.pkl")
    pickle.dump(out, open(pkl_path, "wb"))
    json.dump(meta, open(pkl_path.replace(".pkl", "_meta.json"), "w"), indent=2)
    print(f"[oracle] done {meta['wall_s']:.1f}s  init_Ldyn={meta['init_Ldyn']:.3f} "
          f"final_Ldyn={meta['final_Ldyn']:.3f} track_vs_kin={meta['track_vs_kin_cm']:.2f}cm "
          f"-> {pkl_path}", flush=True)


if __name__ == "__main__":
    main()
