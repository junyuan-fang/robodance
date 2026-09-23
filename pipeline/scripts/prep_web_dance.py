"""Prep a GVHMR-derived G1 web-dance pkl for the v5 group render.

Three corrections, all measured from the motion itself (nothing hardcoded):

  1. GROUNDING: FK the clip through the GMR unitree_g1 model, find the lowest
     foot-geom *vertex* z over the whole clip, and shift root_pos z so that
     clip-minimum kisses the floor (target +0.005 m). The upstream g1 pkls turn
     out to be grounded already (foot clip-min within a few cm of 0), so this is
     a small correction -- we do NOT assume the rumored -0.25 m GVHMR offset.

  2. FACING: rotate the whole clip about the world z-axis so the clip's circular
     mean root yaw matches the reference LAFAN dance's mean yaw (the direction
     the working v4/v5 troupe faced -- toward the camera). Pre-multiplies
     root_rot and rotates root_pos XY about the origin.

  3. TRIM: drop a leading/trailing run of near-static "standing" frames longer
     than --idle_seconds (default 1.0 s), if one clearly exists.

Usage:
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python scripts/prep_web_dance.py \
      --in outputs/g1_miku.pkl --out outputs/g1_miku_stage.pkl
"""
import argparse
import pickle
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting import ROBOT_XML_DICT

REF_PKL = "/home/xinmiao/code/GMR/outputs/g1_lafan_dance1.pkl"
GROUND_TARGET = 0.005  # lowest foot vertex over the clip lands here (m)


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def circular_mean_yaw(rot_xyzw):
    yaw = R.from_quat(rot_xyzw).as_euler("zyx")[:, 0]
    return np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())


def foot_geom_ids(m):
    fb = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b)
          for b in ["left_ankle_roll_link", "right_ankle_roll_link"]]
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in fb]


def geom_low_z(m, d, g):
    t = m.geom_type[g]
    c = d.geom_xpos[g]
    if t == mj.mjtGeom.mjGEOM_SPHERE:
        return c[2] - m.geom_size[g, 0]
    if t == mj.mjtGeom.mjGEOM_MESH:
        Rm = d.geom_xmat[g].reshape(3, 3)
        did = m.geom_dataid[g]
        vadr, vnum = m.mesh_vertadr[did], m.mesh_vertnum[did]
        V = m.mesh_vert[vadr:vadr + vnum]
        return ((V @ Rm.T) + c)[:, 2].min()
    return c[2] - m.geom_rbound[g]


def min_foot_z_series(motion, m, d, foot_g):
    N = len(motion["dof_pos"])
    ndof = motion["dof_pos"].shape[1]
    zs = np.empty(N)
    for i in range(N):
        r = motion["root_rot"][i]
        d.qpos[:3] = motion["root_pos"][i]
        d.qpos[3:7] = [r[3], r[0], r[1], r[2]]
        d.qpos[7:7 + ndof] = motion["dof_pos"][i]
        mj.mj_forward(m, d)
        zs[i] = min(geom_low_z(m, d, g) for g in foot_g)
    return zs


def detect_idle_trim(motion, fps, idle_seconds):
    """Return (start, end) frame bounds after trimming leading/trailing idle."""
    rp = motion["root_pos"]
    dof = motion["dof_pos"]
    # per-frame motion energy: root xy speed + mean abs joint speed
    v_root = np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1)
    v_dof = np.abs(np.diff(dof, axis=0)).mean(axis=1)
    e = np.concatenate([[0], v_root + v_dof])
    thr = 0.25 * np.median(e[e > 0]) if np.any(e > 0) else 0.0
    active = e > thr
    N = len(e)
    win = int(round(idle_seconds * fps))
    start = 0
    while start < N and not active[start:start + max(1, win // 2)].any():
        start += 1
    end = N
    while end > start and not active[max(start, end - max(1, win // 2)):end].any():
        end -= 1
    # only trim if the removed run is at least `win` frames on that side
    if start < win:
        start = 0
    if N - end < win:
        end = N
    return start, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--idle_seconds", type=float, default=1.0)
    ap.add_argument("--no_trim", action="store_true")
    args = ap.parse_args()

    motion = load(args.inp)
    fps = int(motion.get("fps", 30))
    root_pos = motion["root_pos"].astype(np.float64).copy()
    root_rot = motion["root_rot"].astype(np.float64).copy()
    dof = motion["dof_pos"].astype(np.float64).copy()
    N0 = len(dof)
    print(f"[prep] {args.inp}: {N0} frames, {dof.shape[1]} dof, fps {fps}")

    # --- trim ---
    if not args.no_trim:
        s, e = detect_idle_trim(
            {"root_pos": root_pos, "root_rot": root_rot, "dof_pos": dof},
            fps, args.idle_seconds)
        if s > 0 or e < N0:
            print(f"[prep] trim idle: [{s}:{e}]  (dropped {s} lead + {N0 - e} tail)")
        root_pos, root_rot, dof = root_pos[s:e], root_rot[s:e], dof[s:e]
    N = len(dof)

    # --- facing ---
    ref_yaw = circular_mean_yaw(load(REF_PKL)["root_rot"])
    cur_yaw = circular_mean_yaw(root_rot)
    corr = ref_yaw - cur_yaw
    print(f"[prep] facing: ref {np.degrees(ref_yaw):.1f} deg, clip {np.degrees(cur_yaw):.1f} deg -> "
          f"rotate {np.degrees(corr):.1f} deg")
    Rz = R.from_euler("z", corr)
    root_rot = (Rz * R.from_quat(root_rot)).as_quat()  # xyzw
    c, s_ = np.cos(corr), np.sin(corr)
    xy = root_pos[:, :2].copy()
    root_pos[:, 0] = c * xy[:, 0] - s_ * xy[:, 1]
    root_pos[:, 1] = s_ * xy[:, 0] + c * xy[:, 1]
    new_yaw = circular_mean_yaw(root_rot)
    print(f"[prep] facing check: new clip mean yaw {np.degrees(new_yaw):.1f} deg")

    # --- grounding (after facing; facing about z doesn't change foot z) ---
    m = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT["unitree_g1"]))
    d = mj.MjData(m)
    foot_g = foot_geom_ids(m)
    zs = min_foot_z_series({"root_pos": root_pos, "root_rot": root_rot, "dof_pos": dof},
                           m, d, foot_g)
    shift = GROUND_TARGET - zs.min()
    root_pos[:, 2] += shift
    print(f"[prep] grounding: foot clip-min {zs.min():.4f} -> shift z {shift:+.4f} "
          f"(target {GROUND_TARGET}); new root_z mean {root_pos[:,2].mean():.3f}")

    out = {"fps": fps,
           "root_pos": root_pos.astype(np.float32),
           "root_rot": root_rot.astype(np.float32),
           "dof_pos": dof.astype(np.float32)}
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print(f"[prep] saved {args.out}: {N} frames")


if __name__ == "__main__":
    main()
