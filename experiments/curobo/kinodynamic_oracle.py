"""Phase-1 feasibility spike for the kinodynamic "oracle" upper bound.

GOAL (spike): establish that a *dynamics-feasibility* metric -- inverse-dynamics
joint torque vs the robot's real actuator torque limits -- is (a) computable
cleanly per-frame on any trajectory via MuJoCo `mj_inverse`, (b) validated on a
trivial case (static float -> torques == gravity compensation, base residual ==
total weight), and (c) discriminates our kinematic-optimized trajectory from the
raw B1 baseline in a sensible direction. If clean -> GO for Phase 2 (build the
oracle optimizer). If contact/dynamics modelling is a mess -> report the blocker
and fall back to torque feasibility as an evaluation-only metric.

Inverse dynamics done carefully
-------------------------------
Given a qpos trajectory q_{1:T} at fps=30 (dt=1/30):
  * qvel_t : central difference via `mj_differentiatePos` (the ONLY correct way to
    difference a qpos containing a quaternion -- it returns the velocity in
    MuJoCo's own tangent-space representation, incl. the free-joint angular part).
        qvel_t = differentiatePos(q_{t-1}, q_{t+1}) / (2*dt)
  * qacc_t : plain central difference of qvel (qvel already lives in R^nv):
        qacc_t = (qvel_{t+1} - qvel_{t-1}) / (2*dt)
  * mj_inverse: set data.qpos/qvel/qacc, call mj_inverse, read data.qfrc_inverse
    (length nv=35). qfrc_inverse[:6] = the net wrench the ENVIRONMENT must supply
    to the free base (the required net contact wrench -- a balance signal);
    qfrc_inverse[6:6+nd] = the ACTUATED joint torques (compare to actuatorfrcrange).

mj_inverse runs mj_invConstraint, which computes contact/constraint forces from
the acceleration, so ground contact IS accounted for *when the feet are actually
in contact* (ncon>0 at that frame) -- we measure the contact-active fraction and
report it, since a floating/penetrating retargeted foot (ncon==0) makes the
stance-leg torque an underestimate.

Env: /home/xinmiao/.conda/envs/gmr/bin/python  (MuJoCo). No rendering needed.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import mujoco as mj

DANCEFLEET = "/home/xinmiao/code/dancefleet"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"
sys.path.insert(0, os.path.join(DANCEFLEET, "curobo"))
from physics_rollout import build_g1_physics_xml  # real actuatorfrcrange + floor

# G1 trajectories: kinematic-optimized (pareto_v0 k=0.05) vs raw B1 baseline
PKLS = {
    ("walk1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/walk1/g1_lafan_walk1_pareto_k0p05_20260721_133804.pkl"),
    ("walk1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_walk1_stage.pkl"),
    ("dance1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/dance1/g1_lafan_dance1_pareto_k0p05_20260721_133808.pkl"),
    ("dance1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_dance1_stage.pkl"),
    ("fight1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/fight1/g1_lafan_fight1_pareto_k0p05_20260721_133813.pkl"),
    ("fight1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_fight1_stage.pkl"),
}


def load_traj(pkl):
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    return (np.asarray(d["root_pos"], np.float64),
            np.asarray(d["root_rot"], np.float64),   # xyzw
            np.asarray(d["dof_pos"], np.float64),
            float(d["fps"]))


def build_qpos(root_pos, root_rot_xyzw, dof_pos):
    """[x,y,z, qw,qx,qy,qz, dof...] -- MuJoCo free joint uses wxyz."""
    T, nd = dof_pos.shape
    qpos = np.zeros((T, 7 + nd))
    qpos[:, :3] = root_pos
    q = root_rot_xyzw
    qpos[:, 3] = q[:, 3]  # w
    qpos[:, 4:7] = q[:, :3]  # xyz
    qpos[:, 7:] = dof_pos
    return qpos


def finite_diff_vel_acc(model, qpos, dt):
    """qvel via mj_differentiatePos (central), qacc via central diff of qvel.
    Returns qvel, qacc of shape (T, nv); endpoints (0 and T-1) left as NaN."""
    T = qpos.shape[0]
    nv = model.nv
    qvel = np.full((T, nv), np.nan)
    qacc = np.full((T, nv), np.nan)
    # central velocity: (q_{t+1} ominus q_{t-1}) / (2 dt)
    for t in range(1, T - 1):
        v = np.zeros(nv)
        mj.mj_differentiatePos(model, v, 2.0 * dt, qpos[t - 1], qpos[t + 1])
        qvel[t] = v
    # central acceleration of qvel (valid where t-1 and t+1 velocities exist)
    for t in range(2, T - 2):
        qacc[t] = (qvel[t + 1] - qvel[t - 1]) / (2.0 * dt)
    return qvel, qacc


def inverse_dynamics(model, data, qpos, qvel, qacc):
    """Per-frame mj_inverse. Returns qfrc_inverse (T,nv) and ncon (T,)."""
    T = qpos.shape[0]
    nv = model.nv
    qfrc = np.full((T, nv), np.nan)
    ncon = np.zeros(T, dtype=np.int64)
    for t in range(T):
        if not np.isfinite(qacc[t]).all():
            continue
        data.qpos[:] = qpos[t]
        data.qvel[:] = qvel[t]
        data.qacc[:] = qacc[t]
        mj.mj_inverse(model, data)
        qfrc[t] = data.qfrc_inverse
        ncon[t] = data.ncon
    return qfrc, ncon


def validate_gravity_comp(model):
    """Trivial-case validation: robot floating high (no ground contact), a fixed
    pose, zero vel & acc. mj_inverse must give base residual == total-weight
    upward, and joint torques == static gravity-compensation torques."""
    data = mj.MjData(model)
    # neutral pose, lifted 5 m so the feet cannot touch the floor
    data.qpos[:] = 0.0
    data.qpos[2] = 5.0
    data.qpos[3] = 1.0  # wxyz identity
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    # NB: do NOT call mj_forward here -- it overwrites data.qacc with the
    # forward-dynamics (free-fall) acceleration, which would make mj_inverse
    # correctly report ~0 force for that consistent free-fall trajectory.
    # mj_inverse runs its own position/velocity stages internally.
    mj.mj_inverse(model, data)
    ncon = int(data.ncon)
    qfrc = data.qfrc_inverse.copy()
    total_mass = mj.mj_getTotalmass(model)
    g = float(-model.opt.gravity[2])
    expected_fz = total_mass * g
    nd = model.nu
    joint_tau = qfrc[6:6 + nd]
    return {
        "ncon_when_floating": ncon,
        "total_mass_kg": total_mass,
        "gravity": g,
        "expected_base_Fz_N": expected_fz,
        "measured_base_Fz_N": float(qfrc[2]),
        "base_Fz_rel_err": float(abs(qfrc[2] - expected_fz) / expected_fz),
        "base_wrench_xy_N": [float(qfrc[0]), float(qfrc[1])],
        "max_abs_joint_tau_Nm": float(np.max(np.abs(joint_tau))),
        "joint_tau_Nm": joint_tau.tolist(),
    }


# Upper-body (arm/waist) joints never touch the ground, so their inverse-dynamics
# torque is contact-independent and clean; LEG joints (hip/knee/ankle) are
# contaminated because the retargeted feet float above the sim floor (ncon~0), so
# free-floating ID attributes stance foot-swings to the ankle actuator -> spurious
# "violations" at foot-plant frames. We report both but headline only the clean set.
LEG_KEYS = ("hip", "knee", "ankle")


def torque_feasibility(qfrc, ncon, ctrl_hi, nd, names):
    valid = np.isfinite(qfrc[:, 0])
    tau = np.abs(qfrc[valid, 6:6 + nd])
    over = tau > ctrl_hi[None, :]
    is_leg = np.array([any(k in n for k in LEG_KEYS) for n in names])
    upper = ~is_leg
    per_joint_viol = np.mean(over, axis=0)
    return {
        "contact_active_frame_frac": float(np.mean(ncon[valid] > 0)),
        "any_joint_violation_frac": float(np.mean(over.any(1))),
        "upperbody_violation_frac": float(np.mean(over[:, upper].any(1))),
        "leg_violation_frac_CONTAMINATED": float(np.mean(over[:, is_leg].any(1))),
        "upperbody_max_util_p95": float(np.percentile(
            (tau[:, upper] / ctrl_hi[None, upper]).max(1), 95)),
        "worst_joints": sorted(
            [(names[j], float(per_joint_viol[j])) for j in range(nd)],
            key=lambda x: -x[1])[:6],
    }


def friction_and_grf(qfrc, weight_N, mu=0.6):
    """Contact-MODEL-FREE dynamics feasibility from the base residual wrench
    (whole-body Newton-Euler momentum rate). qfrc[:, :3] = required net GROUND
    force in world frame. Fz>0 unilaterality + |F_h|/Fz<=mu friction cone are
    necessary conditions any real contact set must satisfy, independent of where
    the sim feet are -> not contaminated by the foot-float problem."""
    valid = np.isfinite(qfrc[:, 0])
    F = qfrc[valid, :3]
    Fz = F[:, 2]
    Fh = np.hypot(F[:, 0], F[:, 1])
    pos = Fz > 10.0
    mureq = Fh[pos] / Fz[pos]
    grf = Fz / weight_N
    return {
        "reqGRF_over_BW_p50": float(np.percentile(grf, 50)),
        "reqGRF_over_BW_p95": float(np.percentile(grf, 95)),
        "unilaterality_violation_frac": float(np.mean(Fz < 0)),  # ground would pull
        "mu_req_p50": float(np.percentile(mureq, 50)),
        "mu_req_p95": float(np.percentile(mureq, 95)),
        "friction_slip_frac": float(np.mean(mureq > mu)),  # infeasible on this floor
        "mu_floor": mu,
    }


def zmp_support(model, data, qpos, dt, foot_bodies=("left_ankle_roll_link",
                                                    "right_ankle_roll_link"),
                margin=0.10, g=9.81):
    """Point-mass ZMP (task-permitted simpler balance proxy) vs a support region
    = bounding box of the two foot bodies + margin. Ignores angular-momentum rate,
    so absolute out-of-support rates are an OVER-estimate; the opt-vs-base ordering
    and the excursion-distance reduction are the robust readings."""
    T = qpos.shape[0]
    fids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in foot_bodies]
    com = np.zeros((T, 3)); fp = np.zeros((T, len(fids), 3))
    for t in range(T):
        data.qpos[:] = qpos[t]
        mj.mj_forward(model, data)
        com[t] = data.subtree_com[0]
        for i, fi in enumerate(fids):
            fp[t, i] = data.xpos[fi]
    acc = np.full_like(com, np.nan)
    acc[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt ** 2
    zx = com[:, 0] - com[:, 2] * acc[:, 0] / (acc[:, 2] + g)
    zy = com[:, 1] - com[:, 2] * acc[:, 1] / (acc[:, 2] + g)
    lox = fp[:, :, 0].min(1) - margin; hix = fp[:, :, 0].max(1) + margin
    loy = fp[:, :, 1].min(1) - margin; hiy = fp[:, :, 1].max(1) + margin
    dxo = np.maximum(0, np.maximum(lox - zx, zx - hix))
    dyo = np.maximum(0, np.maximum(loy - zy, zy - hiy))
    dout = np.hypot(dxo, dyo)
    inside = (dout == 0)
    v = np.isfinite(acc[:, 0])
    return {
        "zmp_out_of_support_frac": float(np.mean(~inside[v])),
        "zmp_dist_out_p95_cm": float(np.percentile(dout[v], 95) * 100),
        "zmp_support_margin_m": margin,
    }


def run_case(model, seq, variant):
    data = mj.MjData(model)
    root_pos, root_rot, dof_pos, fps = load_traj(PKLS[(seq, variant)])
    dt = 1.0 / fps
    qpos = build_qpos(root_pos, root_rot, dof_pos)
    qvel, qacc = finite_diff_vel_acc(model, qpos, dt)
    qfrc, ncon = inverse_dynamics(model, data, qpos, qvel, qacc)
    nd = model.nu
    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(nd)]
    weight = mj.mj_getTotalmass(model) * float(-model.opt.gravity[2])
    out = {"seq": seq, "variant": variant, "fps": fps, "T": qpos.shape[0]}
    out["torque"] = torque_feasibility(qfrc, ncon, ctrl_hi, nd, names)
    out["friction"] = friction_and_grf(qfrc, weight)
    out["balance"] = zmp_support(model, data, qpos, dt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["walk1", "dance1", "fight1"])
    ap.add_argument("--out", default=os.path.join(DANCEFLEET, "results/oracle_v0"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    xml = build_g1_physics_xml()
    model = mj.MjModel.from_xml_path(xml)

    print("=== VALIDATION: static float -> gravity compensation ===")
    val = validate_gravity_comp(model)
    print(f"  base Fz measured {val['measured_base_Fz_N']:.1f} N vs expected "
          f"{val['expected_base_Fz_N']:.1f} N (rel err {val['base_Fz_rel_err']:.4f}); "
          f"max|joint tau| {val['max_abs_joint_tau_Nm']:.2f} Nm; ncon {val['ncon_when_floating']}")
    with open(os.path.join(args.out, "validation_gravity_comp.json"), "w") as f:
        json.dump(val, f, indent=2)

    print("\n=== DYNAMICS-FEASIBILITY SUITE: baseline (raw IK) vs kinematic-optimized ===")
    results = []
    for seq in args.seqs:
        for variant in ["baseline", "optimized"]:
            r = run_case(model, seq, variant)
            results.append(r)
            fr, ba, tq = r["friction"], r["balance"], r["torque"]
            print(f"[{seq}/{variant:9s}] slip%={fr['friction_slip_frac']:.3f} "
                  f"reqGRF/BW.p95={fr['reqGRF_over_BW_p95']:.2f} "
                  f"Fz<0={fr['unilaterality_violation_frac']:.3f} | "
                  f"ZMP-out={ba['zmp_out_of_support_frac']:.3f} "
                  f"dist.p95={ba['zmp_dist_out_p95_cm']:.0f}cm | "
                  f"upperTQ-viol={tq['upperbody_violation_frac']:.3f}")
    with open(os.path.join(args.out, "feasibility_suite_spike.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}/feasibility_suite_spike.json")


if __name__ == "__main__":
    main()
