"""B3 baseline: Butterworth low-pass filtering + foot-lock reprojection,
applied on top of the existing per-frame-IK (B1) pkls.

This is the "dumb but strong" animation-industry-standard baseline: smooth
the joint/root trajectory to kill high-frequency jerk, then patch up the
foot-slip that smoothing alone introduces by snapping each foot to a single
locked point during its detected ground-contact window and re-solving that
leg's joint angles with a small local (damped-least-squares) Jacobian IK
correction. It does NOT know about robot geometry, so it should do nothing
for self-collision by construction -- verified empirically, not assumed, in
B3_SUMMARY.md.

Pipeline per (robot, seq):
  1. Load the B1 pkl (root_pos Nx3, root_rot Nx4 xyzw, dof_pos Nx(nq-7)).
  2. Detect per-foot ground-contact windows from the ORIGINAL (unfiltered)
     trajectory, using the same structural foot detector + contact
     heuristic as `metrics.py` (foot z < that foot's 5th-percentile z + 2cm).
     This must run on the ORIGINAL trajectory, not the filtered one --
     filtering can shift a foot's height enough to change contact timing,
     and we want to lock to the source motion's real footwork intent.
  3. Butterworth low-pass filter (scipy.signal.butter + filtfilt, zero-phase):
       - dof_pos: per-dof, after np.unwrap (safety against wrap-around,
         cheap and a no-op for normally-bounded joint ranges).
       - root_pos: per-component, directly.
       - root_rot: NOT naive per-component quaternion filtering (that
         breaks the unit-norm constraint / can flip sign discontinuously).
         Instead: convert to the frame-to-frame relative-rotation rotvec
         (angular "velocity" in axis-angle form, well-defined and small at
         30fps so no branch-cut issues), filter THAT with butter+filtfilt,
         then reintegrate via cumulative quaternion composition from the
         first frame.
  4. Foot-lock reprojection: for each detected contact window, the locked
     target is the foot's OWN (filtered) position at the window's first
     frame -- i.e. "freeze wherever contact begins," the standard
     industry pattern -- not a windowed mean and NOT a feathered ramp-in.
     An earlier version of this script ramped the target in linearly over
     the first few frames of each window (to avoid a positional "pop");
     that was empirically WRONG for this metric: the ramp itself moves the
     foot horizontally during frames the skate metric counts as
     "in-contact," directly inflating skate instead of reducing it
     (measured on unitree_g1/walk1: ramped version had 14.45 cm/s vs the
     B1 baseline's 11.21 cm/s -- foot-lock made skate WORSE). Freezing at
     the first-contact position has ~zero correction at frame 0 by
     construction (target == current position there), so there is no pop
     to feather in the first place. A short linear feather-OUT after
     window release (default 5 frames) is kept to avoid a jerk spike on
     lock release, since those frames are swing-phase and not scored by
     the skate metric anyway. Each frame's target is hit via a
     damped-least-squares Jacobian IK correction restricted to that leg's
     own dofs (identified via the same kinematic-tree leg-chain walk
     `metrics.py` uses for foot detection); final leg dof values are
     clipped to the MJCF's declared joint ranges.

Usage:
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python build_b3_baseline.py \
      --seqs lafan_walk1 lafan_dance1 lafan_fight1 \
      --cutoff-hz 6.0 --out-dir /home/xinmiao/code/GMR/outputs_b3
"""
import argparse
import json
import os
import pickle
import sys
import time

import mujoco as mj
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402  (reuse ROSTER, load_model, detect_feet, find_leg_chains, ...)

OUT_DIR_DEFAULT = "/home/xinmiao/code/GMR/outputs_b3"
FEATHER_FRAMES_DEFAULT = 5
MIN_WINDOW_FRAMES = 3
MAX_WINDOW_FRAMES_DEFAULT = 45  # 1.5s @ 30fps; see windows_from_mask docstring


# --------------------------------------------------------------------------
# Butterworth filtering
# --------------------------------------------------------------------------

def butter_lowpass_filtfilt(x, cutoff_hz, fps, order=4, axis=0):
    nyq = 0.5 * fps
    wn = cutoff_hz / nyq
    b, a = butter(order, wn, btype="low")
    # filtfilt needs enough samples for the default padlen; fall back to a
    # shorter padlen for very short clips (shouldn't happen for LAFAN1, but
    # keep it robust).
    n = x.shape[axis]
    padlen = 3 * (max(len(a), len(b)) - 1)
    if n <= padlen:
        padlen = max(0, n - 1)
    return filtfilt(b, a, x, axis=axis, padlen=padlen)


def filter_dof_pos(dof_pos, cutoff_hz, fps, order=4):
    x = np.unwrap(np.asarray(dof_pos, dtype=np.float64), axis=0)
    return butter_lowpass_filtfilt(x, cutoff_hz, fps, order=order, axis=0)


def filter_root_pos(root_pos, cutoff_hz, fps, order=4):
    x = np.asarray(root_pos, dtype=np.float64)
    return butter_lowpass_filtfilt(x, cutoff_hz, fps, order=order, axis=0)


def filter_root_rot(root_rot_xyzw, cutoff_hz, fps, order=4):
    """Slerp/angular-velocity-consistent smoothing: filter the frame-to-frame
    relative-rotation rotvec (NOT the raw quaternion components), then
    reintegrate. Avoids the unit-norm / sign-discontinuity failure mode of
    naive per-component quaternion filtering."""
    q = np.asarray(root_rot_xyzw, dtype=np.float64)
    rots = Rot.from_quat(q)
    n = len(rots)
    rel = rots[:-1].inv() * rots[1:]
    rotvecs = rel.as_rotvec()  # (n-1, 3), small per-frame angles at 30fps
    filt = butter_lowpass_filtfilt(rotvecs, cutoff_hz, fps, order=order, axis=0)
    out = [rots[0]]
    for i in range(n - 1):
        out.append(out[-1] * Rot.from_rotvec(filt[i]))
    out_q = Rot.concatenate(out).as_quat()  # xyzw
    return out_q


# --------------------------------------------------------------------------
# Contact-window detection (on the ORIGINAL trajectory)
# --------------------------------------------------------------------------

def detect_original_contacts(model, data, mot, feet_ids, vel_thresh_m_s=0.2):
    """Height threshold ANDed with a horizontal-velocity threshold. Height
    alone (what `metrics.py`'s skate metric itself uses, deliberately kept
    identical there for apples-to-apples scoring) is not sufficient here: a
    robot whose swing foot never clears much above the stance-height band
    (a low/shuffling gait, or exactly the kind of B1 per-frame-IK foot-skate
    artifact this baseline exists to fix) can have a foot that is height-wise
    "in contact" while still sliding tens of cm horizontally -- confirmed on
    unitree_g1/walk1 frames 3196-3213, where the foot moves ~47cm laterally
    while staying within the height band the whole time. Locking such a
    foot to its first-frame position is asking the IK to solve a target that
    is not just kinematically hard but actively wrong (the "real" motion at
    frame s+15 is 47cm away, not near the lock point) -- it degrades
    gracefully (see leg_ik_correct) rather than exploding, but it is better
    to not attempt the lock on these frames at all. This is also standard
    practice: real animation/robotics foot-lock systems commonly combine a
    height AND a velocity gate for exactly this reason."""
    traj, _ = M.body_world_traj(model, data, mot, feet_ids, stride=1)
    contacts = []
    for j in range(len(feet_ids)):
        z = traj[:, j, 2]
        thresh = np.percentile(z, 5) + M.CONTACT_MARGIN
        height_ok = z < thresh
        vxy = np.zeros(len(z))
        vxy[:-1] = np.linalg.norm(np.diff(traj[:, j, :2], axis=0), axis=1) * M.FPS
        if len(vxy) > 1:
            vxy[-1] = vxy[-2]
        vel_ok = vxy < vel_thresh_m_s
        contacts.append(height_ok & vel_ok)
    return traj, contacts


def windows_from_mask(mask, min_len=MIN_WINDOW_FRAMES, max_len=None):
    """Contiguous True-runs of `mask`, min_len frames or longer. Runs longer
    than `max_len` are split into consecutive sub-windows, each re-anchored
    at its own first frame -- a single rigid lock point held for a very long
    real-world "contact" (seen in practice: >2s runs near a clip's tail,
    where the subject is slowing to a stop and the root still drifts several
    cm) can become kinematically infeasible for the leg to satisfy exactly,
    causing large IK residuals late in the window (see leg_ik_correct's
    docstring). Splitting bounds how much root drift any single lock has to
    absorb, at the cost of a small re-anchor "pop" at each split point --
    real stance phases in human/humanoid gait are well under max_len anyway
    (~1-1.5s), so this should rarely fire outside genuine standing-still
    segments."""
    windows = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                if max_len is not None and (j - i + 1) > max_len:
                    k = i
                    while k <= j:
                        k2 = min(k + max_len - 1, j)
                        if k2 - k + 1 >= min_len:
                            windows.append((k, k2))
                        k = k2 + 1
                else:
                    windows.append((i, j))
            i = j + 1
        else:
            i += 1
    return windows


# --------------------------------------------------------------------------
# Leg dof mapping + local Jacobian IK
# --------------------------------------------------------------------------

def leg_dof_map(model, chains, foot_body_id):
    """Return (qpos_idx, nv_idx) arrays (indices into dof_pos / into the
    nv-space Jacobian columns) for the leg chain containing foot_body_id, or
    (None, None) if the foot isn't inside either detected leg chain (can
    happen if the fallback z-height foot detector fired)."""
    for _, subtree in chains:
        if foot_body_id not in subtree:
            continue
        qpos_idx, nv_idx = [], []
        for b in subtree:
            for ji in range(model.body_jntnum[b]):
                j = model.body_jntadr[b] + ji
                qadr = int(model.jnt_qposadr[j])
                if qadr < 7:
                    continue  # ignore the floating-base free joint
                qpos_idx.append(qadr - 7)
                nv_idx.append(int(model.jnt_dofadr[j]))
        return np.array(qpos_idx, dtype=int), np.array(nv_idx, dtype=int)
    return None, None


def joint_range_map(model):
    """qpos-array-index (dof_pos column) -> (lo, hi) for limited joints."""
    ranges = {}
    for j in range(model.njnt):
        qadr = int(model.jnt_qposadr[j])
        if qadr >= 7 and model.jnt_limited[j]:
            ranges[qadr - 7] = (float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1]))
    return ranges


def fk_body_pos(model, data, root_pos_f, root_rot_f_xyzw, dof_f, body_id):
    nd = model.nq - 7
    data.qpos[:3] = root_pos_f
    q = root_rot_f_xyzw
    data.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    data.qpos[7:7 + nd] = dof_f
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    return data.xpos[body_id].copy()


def leg_ik_correct(model, data, dof_f, root_pos_f, root_rot_f_xyzw, body_id,
                    leg_qpos_idx, leg_nv_idx, target,
                    n_iters=15, damping0=1e-2, step_clip=0.15, tol=1e-4,
                    max_total_delta=0.35):
    """Damped-least-squares (Levenberg-Marquardt) local IK restricted to one
    leg's dofs. An earlier fixed-damping version of this function had a real
    bug: a per-iteration step clip alone does NOT bound total drift -- near
    end-of-stance (leg close to full extension, Jacobian ill-conditioned)
    the naive DLS step kept getting clipped to the same magnitude every
    iteration without the residual actually shrinking, so 8 iterations of an
    0.08 rad clipped step could walk the leg 0.6+ rad away in the wrong
    direction (confirmed on unitree_g1/walk1 frame 7645: residual error
    reached 8.4cm, hip/ankle dofs moved by up to 0.64 rad, and the foot
    height ballooned to 0.33m vs a 0.20m max in the source clip -- this
    single-frame divergence was enough to make the whole-clip skate number
    WORSE than no foot-lock at all). Fixed here with: (1) a proper
    monotonic-descent check -- a candidate step is only accepted if it
    actually reduces the position error, otherwise damping is increased and
    the step is retried; (2) a hard cap on total displacement from the
    frame's own (pre-lock) pose, so a pathological frame can degrade
    gracefully (partial correction) instead of diverging. Returns
    (leg_dof_values, final_residual_error_norm) so callers can log/audit
    convergence quality instead of trusting it silently."""
    nd = model.nq - 7

    def fk_err(qf):
        data.qpos[:3] = root_pos_f
        q = root_rot_f_xyzw
        data.qpos[3:7] = [q[3], q[0], q[1], q[2]]
        data.qpos[7:7 + nd] = qf
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        cur = data.xpos[body_id].copy()
        return target - cur

    q_start = dof_f.copy()
    q_full = dof_f.copy()
    err = fk_err(q_full)
    err_norm = float(np.linalg.norm(err))
    damping = damping0

    for _ in range(n_iters):
        if err_norm < tol:
            break
        jacp = np.zeros((3, model.nv))
        mj.mj_jacBody(model, data, jacp, None, body_id)
        J = jacp[:, leg_nv_idx]
        improved = False
        for _sub in range(6):  # inner LM retries: raise damping until a step helps
            jjt = J @ J.T + (damping ** 2) * np.eye(3)
            dq = J.T @ np.linalg.solve(jjt, err)
            dq = np.clip(dq, -step_clip, step_clip)
            cand = q_full.copy()
            cand[leg_qpos_idx] += dq
            total_delta = cand[leg_qpos_idx] - q_start[leg_qpos_idx]
            tdn = float(np.linalg.norm(total_delta))
            if tdn > max_total_delta:
                cand[leg_qpos_idx] = q_start[leg_qpos_idx] + total_delta * (max_total_delta / tdn)
            cand_err = fk_err(cand)
            cand_norm = float(np.linalg.norm(cand_err))
            if cand_norm < err_norm:
                q_full, err, err_norm = cand, cand_err, cand_norm
                damping = max(damping * 0.7, 1e-4)
                improved = True
                break
            damping *= 2.0
        if not improved:
            break  # no improving step found even at high damping -- stop, keep best so far
    return q_full[leg_qpos_idx], err_norm


# --------------------------------------------------------------------------
# Per (robot, seq) driver
# --------------------------------------------------------------------------

def process(robot, model_key, pat, seq, pkl_dir, out_dir, cutoff_hz, order,
            feather_frames, min_window, max_window=MAX_WINDOW_FRAMES_DEFAULT):
    pkl_in = os.path.join(pkl_dir, pat.format(d=seq) + ".pkl")
    if not os.path.exists(pkl_in):
        print(f"[skip] {robot}/{seq}: {pkl_in} missing", flush=True)
        return None

    mot = pickle.load(open(pkl_in, "rb"))
    model = M.load_model(model_key)
    data = mj.MjData(model)
    label = f"{robot}:{seq}"

    feet_ids, feet_names, method = M.detect_feet(model, data, mot, label=label)
    chains = M.find_leg_chains(model)
    orig_traj, contacts = detect_original_contacts(model, data, mot, feet_ids)

    dof_f = filter_dof_pos(mot["dof_pos"], cutoff_hz, M.FPS, order)
    rp_f = filter_root_pos(mot["root_pos"], cutoff_hz, M.FPS, order)
    rr_f = filter_root_rot(mot["root_rot"], cutoff_hz, M.FPS, order)

    filtered = {
        "fps": mot["fps"],
        "root_pos": rp_f.astype(np.float32),
        "root_rot": rr_f.astype(np.float32),
        "dof_pos": dof_f.astype(np.float32),
    }

    jranges = joint_range_map(model)
    lock_meta = []
    n_locked_frames = 0

    for foot_idx, body_id in enumerate(feet_ids):
        leg_qpos_idx, leg_nv_idx = leg_dof_map(model, chains, body_id)
        if leg_qpos_idx is None or len(leg_qpos_idx) == 0:
            print(f"[WARN] {label}: no leg-chain dof mapping for foot "
                  f"'{feet_names[foot_idx]}' -- skipping foot-lock for this "
                  f"foot (structural detector/leg-chain mismatch)", flush=True)
            continue
        wins = windows_from_mask(contacts[foot_idx], min_len=min_window, max_len=max_window)
        for wi, (s, e) in enumerate(wins):
            next_start = wins[wi + 1][0] if wi + 1 < len(wins) else len(filtered["dof_pos"])
            # Lock target = this foot's own (filtered) position at the FIRST
            # contact frame -- zero correction at k=0 by construction, so no
            # ramp-in is needed (see module docstring for why a feathered
            # ramp-in was tried and reverted).
            locked_pt = fk_body_pos(model, data, filtered["root_pos"][s],
                                     filtered["root_rot"][s],
                                     filtered["dof_pos"][s], body_id)
            length = e - s + 1
            dqs, residuals = [], []
            for f in range(s, e + 1):
                new_leg, resid = leg_ik_correct(
                    model, data, filtered["dof_pos"][f], filtered["root_pos"][f],
                    filtered["root_rot"][f], body_id, leg_qpos_idx, leg_nv_idx, locked_pt)
                for kk, qi in enumerate(leg_qpos_idx):
                    if qi in jranges:
                        lo, hi = jranges[qi]
                        new_leg[kk] = np.clip(new_leg[kk], lo, hi)
                dqs.append(float(np.linalg.norm(new_leg - filtered["dof_pos"][f, leg_qpos_idx])))
                residuals.append(resid)
                filtered["dof_pos"][f, leg_qpos_idx] = new_leg
                n_locked_frames += 1

            # Short feather-OUT after release: blend the next few post-window
            # frames' targets from the locked point back toward whatever the
            # (unlocked) filtered trajectory already has there, to avoid a
            # jerk spike on release. These frames are swing-phase and are not
            # scored by the skate metric, so this only affects jerk.
            feather_n = min(feather_frames, length, next_start - e - 1)
            for k in range(1, feather_n + 1):
                f = e + k
                if f >= len(filtered["dof_pos"]):
                    break
                w = 1.0 - k / (feather_n + 1)  # 1 -> ~0 moving away from release
                free_pos = fk_body_pos(model, data, filtered["root_pos"][f],
                                        filtered["root_rot"][f],
                                        filtered["dof_pos"][f], body_id)
                target = w * locked_pt + (1 - w) * free_pos
                new_leg, _ = leg_ik_correct(
                    model, data, filtered["dof_pos"][f], filtered["root_pos"][f],
                    filtered["root_rot"][f], body_id, leg_qpos_idx, leg_nv_idx, target)
                for kk, qi in enumerate(leg_qpos_idx):
                    if qi in jranges:
                        lo, hi = jranges[qi]
                        new_leg[kk] = np.clip(new_leg[kk], lo, hi)
                filtered["dof_pos"][f, leg_qpos_idx] = new_leg

            max_resid = max(residuals) if residuals else 0.0
            if max_resid > 0.01:  # >1cm residual = IK couldn't fully reach the lock
                print(f"[WARN] {label}: foot-lock IK did not fully converge on "
                      f"window {s}-{e} ({feet_names[foot_idx]}), max residual "
                      f"{max_resid*100:.1f}cm -- likely a near-full-extension "
                      f"frame close to end-of-stance; partial correction applied.",
                      flush=True)
            lock_meta.append({"foot": feet_names[foot_idx], "window": [int(s), int(e)],
                               "mean_dq_norm_rad": float(np.mean(dqs)),
                               "max_residual_m": float(max_resid)})

    out_path = os.path.join(out_dir, f"{robot}_{seq}_b3.pkl")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(filtered, fh)

    meta = {
        "robot": robot, "seq": seq, "frames": len(filtered["dof_pos"]),
        "foot_bodies": feet_names, "foot_detection_method": method,
        "cutoff_hz": cutoff_hz, "order": order, "feather_frames": feather_frames,
        "n_lock_windows": len(lock_meta), "n_locked_frames": n_locked_frames,
        "out_path": out_path,
    }
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["lafan_walk1", "lafan_dance1", "lafan_fight1"])
    ap.add_argument("--robots", nargs="+", default=None, help="subset of ROSTER keys; default all 12")
    ap.add_argument("--cutoff-hz", type=float, default=6.0)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--feather-frames", type=int, default=FEATHER_FRAMES_DEFAULT)
    ap.add_argument("--min-window", type=int, default=MIN_WINDOW_FRAMES)
    ap.add_argument("--max-window", type=int, default=MAX_WINDOW_FRAMES_DEFAULT)
    ap.add_argument("--pkl-dir", default=os.path.join(M.GMR, "outputs"))
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args()

    robots = args.robots or list(M.ROSTER.keys())
    all_meta = []
    t0 = time.time()
    for seq in args.seqs:
        for robot in robots:
            model_key, pat = M.ROSTER[robot]
            tt = time.time()
            meta = process(robot, model_key, pat, seq, args.pkl_dir, args.out_dir,
                            args.cutoff_hz, args.order, args.feather_frames, args.min_window,
                            args.max_window)
            if meta is not None:
                meta["wall_s"] = round(time.time() - tt, 2)
                all_meta.append(meta)
                print(f"[ok] {robot}/{seq}: {meta['n_lock_windows']} lock windows, "
                      f"{meta['n_locked_frames']} locked frames, {meta['wall_s']}s "
                      f"-> {meta['out_path']}", flush=True)

    print(f"[done] {len(all_meta)} (robot,seq) pairs in {time.time()-t0:.0f}s", flush=True)
    if args.meta_out:
        os.makedirs(os.path.dirname(args.meta_out), exist_ok=True)
        json.dump({"config": vars(args), "runs": all_meta}, open(args.meta_out, "w"), indent=1)


if __name__ == "__main__":
    main()
