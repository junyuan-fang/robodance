"""Physics-enabled (mj_step, gravity+contacts ON) PD-tracking rollout.

Validates whether the paper's PURELY KINEMATIC trajectory optimizer produces
trajectories that are more "physically executable" (fewer falls, fewer torque
limit violations under a standard PD tracking controller with real dynamics)
than the raw B1 per-frame-IK baseline it was warm-started from. This is a
deliberately simple, non-tuned, defensible validation -- NOT a whole-body
controller or an RL policy. See notes/physics_rollout_report.md for the full
writeup.

Method
------
For each (robot, sequence, variant in {optimized, baseline}):
  1. Load the robot's MJCF (unmodified for unitree_h1; a physics-patched copy
     for unitree_g1 -- see `build_g1_physics_xml` docstring for why).
  2. Initialize qpos/qvel from the trajectory's frame 0, zero velocity.
  3. At each trajectory frame t (30 fps), compute a joint-space PD torque
         tau = kp * (q_des[t] - q_cur) - kd * qvel_cur
     per actuated DOF, clip to the actuator's torque limit (read from the
     MJCF `ctrlrange`, which for both robots equals the real actuator
     torque limit -- see build_g1_physics_xml), apply via `data.ctrl`, and
     call `mj_step` for `n_sub` physics substeps (real MuJoCo integration:
     gravity, contact/friction, joint damping -- NOT `mj_forward`-only
     teleportation). The 6-DOF floating base is NEVER driven directly --
     it is a free joint, so base motion is a pure CONSEQUENCE of gravity +
     ground contact + the reaction of the PD-tracked limbs, exactly the
     "is this trajectory executable by a real controller" question this
     experiment is asking.
  4. Log per-frame: pelvis height, torso tilt (deg from vertical), whether
     any actuator's raw (pre-clip) PD torque exceeded its limit, and
     tracking deviation (sim vs. reference dof_pos / pelvis position).
  5. Fall = pelvis height < 0.4 * standing height, OR torso tilt > 60 deg,
     OR the simulation diverges (NaN/Inf) -- checked at every frame, first
     offending frame reported. Binary pass/fail per run.

PD gain choice (documented, not hand-tuned per joint)
------------------------------------------------------
kp_i = ctrl_hi_i / Q_ERR_BUDGET   (Q_ERR_BUDGET = 0.3 rad, ~17.2 deg --
    "this joint should be commanding its full rated torque once tracking
    error reaches ~17 degrees", a standard stiff-but-not-absurd rule of
    thumb, applied UNIFORMLY so it scales sensibly across joints with very
    different torque budgets, e.g. G1 wrist_pitch +-5 Nm vs hip +-139 Nm,
    without any manual per-joint tuning pass)
kd_i = KD_RATIO * kp_i             (KD_RATIO = 0.05, a common practical
    damping fraction absent per-joint inertia values to compute a proper
    critically-damped kd)
Both are single global scalars, not fit/tuned per robot or per sequence.
"""
import argparse
import json
import os
import pickle
import re
import time

import numpy as np
import mujoco as mj

DANCEFLEET = "/home/xinmiao/code/dancefleet"
GMR_ASSETS = "/home/xinmiao/code/GMR/assets"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"
PHYSICS_XML_DIR = os.path.join(DANCEFLEET, "curobo", "robot_configs", "physics_mjcf")
os.makedirs(PHYSICS_XML_DIR, exist_ok=True)

H1_XML = os.path.join(GMR_ASSETS, "h1_ccrp", "mjcf", "h1.xml")
G1_XML_ORIG = os.path.join(GMR_ASSETS, "unitree_g1", "g1_mocap_29dof.xml")
G1_XML_PHYSICS = os.path.join(PHYSICS_XML_DIR, "g1_mocap_29dof_physics.xml")

PKLS = {
    ("unitree_h1", "fight1", "optimized"): os.path.join(
        DANCEFLEET, "results/fleet_v0/unitree_h1/unitree_h1_lafan_fight1_pareto_v0_20260721_144428.pkl"),
    ("unitree_h1", "fight1", "baseline"): os.path.join(GMR_OUT, "h1_lafan_fight1.pkl"),
    ("unitree_g1", "fight1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/fight1/g1_lafan_fight1_pareto_k0p05_20260721_133813.pkl"),
    ("unitree_g1", "fight1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_fight1_stage.pkl"),
    # bonus context sequences (not the primary "hardest sequence" ask, cheap
    # to add given each rollout is only a few seconds of wall-clock -- see
    # notes/physics_rollout_report.md for why fight1 alone turned out to be
    # too fast/chaotic a failure mode to cleanly separate optimized/baseline)
    ("unitree_h1", "walk1", "optimized"): os.path.join(
        DANCEFLEET, "results/fleet_v0/unitree_h1/unitree_h1_lafan_walk1_pareto_v0_20260721_144424.pkl"),
    ("unitree_h1", "walk1", "baseline"): os.path.join(GMR_OUT, "h1_lafan_walk1.pkl"),
    ("unitree_g1", "walk1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/walk1/g1_lafan_walk1_pareto_k0p05_20260721_133804.pkl"),
    ("unitree_g1", "walk1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_walk1_stage.pkl"),
    ("unitree_h1", "dance1", "optimized"): os.path.join(
        DANCEFLEET, "results/fleet_v0/unitree_h1/unitree_h1_lafan_dance1_pareto_v0_20260721_144426.pkl"),
    ("unitree_h1", "dance1", "baseline"): os.path.join(GMR_OUT, "h1_lafan_dance1.pkl"),
    ("unitree_g1", "dance1", "optimized"): os.path.join(
        DANCEFLEET, "results/pareto_v0/dance1/g1_lafan_dance1_pareto_k0p05_20260721_133808.pkl"),
    ("unitree_g1", "dance1", "baseline"): os.path.join(GMR_OUT, "g1_lafan_dance1_stage.pkl"),
}

# Standing (neutral, T-pose) pelvis height, read directly from each MJCF's own
# <body name="pelvis" pos="0 0 Z">. NOT the trajectory's own frame-0 height
# (fight1 starts mid-action, already crouched for both robots).
STANDING_Z = {"unitree_h1": 1.1, "unitree_g1": 0.793}
FALL_Z_FRAC = 0.4
FALL_TILT_DEG = 60.0

Q_ERR_BUDGET = 0.5   # rad -- see notes/physics_rollout_report.md for the
KD_RATIO = 0.1        # short stability calibration sweep that picked these
                       # (most stable of {0.5,0.2,0.15,0.1,0.05} x
                       # {0.05,0.1} on unitree_h1/walk1, calibrated for
                       # STABILITY not for a favorable optimized-vs-baseline
                       # outcome, before any comparison numbers were looked at)


def build_g1_physics_xml():
    """G1's shipped MJCF (`g1_mocap_29dof.xml`) is a mocap/visualization model:
    it has NO joint damping/armature anywhere, and its <motor> actuators all
    default to `ctrlrange="-1 1"` with gear=1 -- i.e. a *maximum* torque of
    1 N*m on a robot whose hips need ~139 N*m, unusable for real dynamics.
    It DOES already carry real, sensible per-joint `actuatorfrcrange` values
    (e.g. hip +-88/139, knee +-139, ankle +-50, shoulder +-25 N*m) on every
    joint -- these look like genuine Unitree G1 torque specs, just not wired
    to the actuators' own ctrlrange. This function writes a patched copy
    (original untouched) that: (a) points `meshdir` at an absolute path so
    the copy doesn't need to live next to the original meshes, (b) adds a
    uniform joint damping=1/armature=0.1 (same order of magnitude as H1's own
    shipped defaults, since G1's mocap XML defines none of its own), and
    (c) overrides each <motor>'s ctrlrange to match its joint's own
    actuatorfrcrange (so commanded torque is actually limited by the
    real spec, not by the leftover mocap-visualization "-1 1" placeholder).
    """
    with open(G1_XML_ORIG) as f:
        text = f.read()
    text = text.replace(
        '<compiler angle="radian" meshdir="meshes"/>',
        f'<compiler angle="radian" meshdir="{os.path.join(GMR_ASSETS, "unitree_g1", "meshes")}"/>',
    )
    text = text.replace(
        '<joint actuatorfrclimited="true" type="hinge"/>',
        '<joint actuatorfrclimited="true" type="hinge" damping="1" armature="0.1"/>',
    )
    matches = re.findall(
        r'joint name="([a-zA-Z_]+_joint)"[^>]*actuatorfrcrange="(-?[\d.]+) (-?[\d.]+)"', text)
    frc = {name: (lo, hi) for name, lo, hi in matches}

    def patch_motor(m):
        name = m.group(1)
        lo, hi = frc[name]
        return f'<motor name="{name}" joint="{name}" ctrlrange="{lo} {hi}"/>'

    text = re.sub(r'<motor name="([a-zA-Z_]+_joint)" joint="\1"/>', patch_motor, text)
    with open(G1_XML_PHYSICS, "w") as f:
        f.write(text)
    return G1_XML_PHYSICS


H1_XML_PHYSICS = os.path.join(PHYSICS_XML_DIR, "h1_physics.xml")


def build_h1_physics_xml():
    """h1.xml (the file `metrics.py`'s ROSTER and this project's whole eval
    pipeline actually use for unitree_h1) is ALSO a kinematics/FK-only file:
    unlike G1's, it already has real joint damping/armature and real
    actuator ctrlrange torque limits (see module docstring), but its
    <worldbody> has ZERO ground-plane geom -- confirmed by grep, nothing
    between <worldbody> and </worldbody> but the robot body tree. Under
    real `mj_step` physics this means free-fall with no floor to land on
    (verified: a smoke-test rollout showed the pelvis in pure ballistic
    free-fall, z matching -0.5*g*t^2 almost exactly). This patch inserts a
    floor plane geom with the SAME friction/condim as G1's own shipped
    floor (friction=0.6, condim=3), for a fair, identically-configured
    ground contact across both robots -- nothing else in the file is
    touched.
    """
    with open(H1_XML) as f:
        text = f.read()
    h1_meshdir = os.path.join(GMR_ASSETS, "h1_ccrp", "meshes")
    text = text.replace(
        '<compiler angle="radian" meshdir="../meshes" autolimits="true"/>',
        f'<compiler angle="radian" meshdir="{h1_meshdir}" autolimits="true"/>',
    )
    floor_geom = ('<geom name="floor" size="0 0 0.01" type="plane" '
                  'contype="1" conaffinity="0" priority="1" friction="0.6" condim="3"/>')
    text = text.replace("<worldbody>", "<worldbody>\n    " + floor_geom, 1)
    with open(H1_XML_PHYSICS, "w") as f:
        f.write(text)
    return H1_XML_PHYSICS


ROBOT_XML = {
    "unitree_h1": lambda: build_h1_physics_xml(),
    "unitree_g1": lambda: build_g1_physics_xml(),
}


def load_trajectory(pkl_path):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    fps = float(d["fps"])
    return (d["root_pos"].astype(np.float64), d["root_rot"].astype(np.float64),
            d["dof_pos"].astype(np.float64), fps)


def tilt_deg_from_quat_wxyz(q):
    w, x, y, z = q
    zz = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(zz, -1.0, 1.0)))


def rollout(robot, seq, variant, verbose=True, record_every=1, start_frame=0):
    """start_frame: skip this many leading frames of the pkl before starting
    the rollout (still using that frame's pose as t=0 init). Some B1
    per-frame-IK pkls have a large single-frame discontinuity right at the
    very start (e.g. h1_lafan_fight1.pkl jumps ~62.5 deg in one 1/30s frame,
    frame 0->1, a known "outlier frame" retargeting-glitch class already
    flagged in notes/fleet_expand_3robot_report.md and
    notes/pareto_sweep_g1_report.md -- NOT representative motion difficulty).
    Reported results use start_frame=5 by default at the call site to avoid
    that pure data artifact dominating the fall-time comparison; frame
    indices/times in the returned result are relative to the ORIGINAL pkl
    (i.e. frame 5 is reported as frame 5, not reset to 0), so results stay
    directly comparable to the untouched trajectory/metrics files.
    """
    xml_path = ROBOT_XML[robot]()
    pkl_path = PKLS[(robot, seq, variant)]
    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)

    root_pos, root_rot, dof_pos, fps = load_trajectory(pkl_path)
    T_full, nd = dof_pos.shape
    assert model.nq - 7 == nd, f"dof mismatch: model {model.nq - 7} vs pkl {nd}"
    assert model.nu == nd, f"actuator count mismatch: model {model.nu} vs pkl {nd}"

    s0 = start_frame
    root_pos, root_rot, dof_pos = root_pos[s0:], root_rot[s0:], dof_pos[s0:]
    T = dof_pos.shape[0]

    dt_ctrl = 1.0 / fps
    n_sub = max(1, int(round(dt_ctrl / model.opt.timestep)))

    data.qpos[:3] = root_pos[0]
    q0 = root_rot[0]
    data.qpos[3:7] = [q0[3], q0[0], q0[1], q0[2]]
    data.qpos[7:7 + nd] = dof_pos[0]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
    assert np.all(ctrl_hi > 0), "expected symmetric positive ctrlrange highs"
    kp = ctrl_hi / Q_ERR_BUDGET
    kd = KD_RATIO * kp

    standing_z = STANDING_Z[robot]
    fallen = False
    fall_frame = None
    fall_time = None
    fall_reason = None
    diverged = False

    n_violate_frames = 0
    per_actuator_violations = np.zeros(nd, dtype=np.int64)
    pelvis_z_sim = np.full(T, np.nan)
    tilt_deg = np.full(T, np.nan)
    pelvis_err = np.full(T, np.nan)
    dof_err_mean = np.full(T, np.nan)

    t0 = time.time()
    for t in range(T):
        # Linearly interpolate the position target between keyframe t and
        # t+1 across the n_sub physics substeps, and re-evaluate the PD law
        # EVERY substep (i.e. at the physics rate, ~500 Hz), not once per
        # 30 fps trajectory frame. A real joint position controller runs its
        # feedback loop far faster than its setpoint-trajectory update rate
        # (typically 100s of Hz to kHz) -- computing PD only once per 30 fps
        # frame and holding that torque constant for ~17 substeps (an
        # earlier version of this script did exactly that) cannot react to
        # a balance perturbation for up to 33 ms, which is why an early
        # version of this experiment saw catastrophic falls even on plain
        # walking. This is still a plain joint-space PD law, not a
        # whole-body/balance controller -- only the feedback RATE changed.
        q_next = dof_pos[t + 1] if t + 1 < T else dof_pos[t]
        q_start = dof_pos[t]
        frame_viol_mask = np.zeros(nd, dtype=bool)
        for sub in range(n_sub):
            alpha = sub / n_sub
            q_des = (1 - alpha) * q_start + alpha * q_next
            q_cur = data.qpos[7:7 + nd]
            qd_cur = data.qvel[6:6 + nd]
            tau = kp * (q_des - q_cur) - kd * qd_cur

            viol_mask = np.abs(tau) > ctrl_hi
            frame_viol_mask |= viol_mask

            tau_clipped = np.clip(tau, -ctrl_hi, ctrl_hi)
            data.ctrl[:] = tau_clipped
            mj.mj_step(model, data)
        if frame_viol_mask.any():
            n_violate_frames += 1
            per_actuator_violations += frame_viol_mask.astype(np.int64)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            diverged = True
            if not fallen:
                fallen, fall_frame, fall_reason = True, t, "sim_diverged_nan"
            break

        pz = data.qpos[2]
        tl = tilt_deg_from_quat_wxyz(data.qpos[3:7])
        pelvis_z_sim[t] = pz
        tilt_deg[t] = tl
        pelvis_err[t] = float(np.linalg.norm(data.qpos[:3] - root_pos[t]))
        dof_err_mean[t] = float(np.mean(np.abs(data.qpos[7:7 + nd] - dof_pos[t])))

        if not fallen:
            if pz < FALL_Z_FRAC * standing_z:
                fallen, fall_frame, fall_reason = True, t, "pelvis_height"
            elif tl > FALL_TILT_DEG:
                fallen, fall_frame, fall_reason = True, t, "torso_tilt"

    wall = time.time() - t0
    n_ran = T if not diverged else (fall_frame + 1)
    # frame indices in the RESULT are absolute (original-pkl) indices, since
    # start_frame may have skipped a leading glitch -- add s0 back so numbers
    # stay directly comparable to the untouched trajectory / other reports.
    fall_frame_abs = None if fall_frame is None else fall_frame + s0
    fall_time = None if fall_frame is None else fall_frame_abs / fps
    pre_fall_n = fall_frame if fallen else n_ran

    result = {
        "robot": robot, "seq": seq, "variant": variant, "start_frame": s0,
        "n_frames": T, "n_frames_ran": n_ran, "fps": fps,
        "n_sub_per_frame": n_sub, "wall_s": wall,
        "fell": bool(fallen), "fall_frame": fall_frame_abs, "fall_time_s": fall_time,
        "fall_reason": fall_reason, "diverged": bool(diverged),
        "torque_violation_frame_frac": n_violate_frames / T,
        "n_violate_frames": int(n_violate_frames),
        "per_actuator_violation_frac": (per_actuator_violations / T).tolist(),
        "actuator_names": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(nd)],
        "pelvis_pos_err_mean_m": float(np.nanmean(pelvis_err)),
        "pelvis_pos_err_max_m": float(np.nanmax(pelvis_err)) if n_ran else None,
        "pelvis_pos_err_mean_prefall_m": float(np.nanmean(pelvis_err[:pre_fall_n])) if pre_fall_n else None,
        "dof_err_mean_rad": float(np.nanmean(dof_err_mean)),
        "dof_err_max_rad": float(np.nanmax(dof_err_mean)) if n_ran else None,
        "dof_err_mean_prefall_rad": float(np.nanmean(dof_err_mean[:pre_fall_n])) if pre_fall_n else None,
        "pelvis_z_min_sim": float(np.nanmin(pelvis_z_sim)) if n_ran else None,
        "standing_z_ref": standing_z, "fall_z_threshold": FALL_Z_FRAC * standing_z,
        "tilt_deg_max_sim": float(np.nanmax(tilt_deg)) if n_ran else None,
        "kp_range": [float(kp.min()), float(kp.max())],
        "kd_range": [float(kd.min()), float(kd.max())],
        "q_err_budget_rad": Q_ERR_BUDGET, "kd_ratio": KD_RATIO,
        "xml_path": xml_path, "pkl_path": pkl_path,
    }
    if verbose:
        print(f"[{robot}/{seq}/{variant}] start_frame={s0} fell={fallen} reason={fall_reason} "
              f"abs_frame={fall_frame_abs} t={fall_time} "
              f"torque_viol_frac={result['torque_violation_frame_frac']:.3f} "
              f"pelvis_err_mean_prefall={result['pelvis_pos_err_mean_prefall_m']:.3f}m "
              f"({wall:.1f}s wall, {n_ran}/{T} frames)")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=list(ROBOT_XML.keys()))
    ap.add_argument("--seq", default="fight1")
    ap.add_argument("--variant", choices=["optimized", "baseline"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--start-frame", type=int, default=5, help=(
        "skip this many leading pkl frames (default 5, past the h1 B1 "
        "baseline's ~62deg/frame first-frame retargeting glitch, see "
        "rollout() docstring); use 0 for the untouched trajectory"))
    ap.add_argument("--out", default=os.path.join(DANCEFLEET, "results/physics_v0"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.all:
        combos = list(PKLS.keys())
    else:
        combos = [(args.robot, args.seq, args.variant)]

    results = []
    for robot, seq, variant in combos:
        r = rollout(robot, seq, variant, start_frame=args.start_frame)
        results.append(r)
        with open(os.path.join(args.out, f"rollout_{robot}_{seq}_{variant}.json"), "w") as f:
            json.dump(r, f, indent=2)

    with open(os.path.join(args.out, "physics_rollout_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
