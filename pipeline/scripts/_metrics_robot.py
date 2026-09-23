"""Sync + quality metrics for the X2 motion vs the reference G1 motion.

- Temporal sync: normalized cross-correlation (best lag) of root height (z) and
  root heading (yaw), X2 vs G1. Best lag should be ~0 -> they dance in step.
- Torso quality: per-frame tilt of the torso away from its own average, measured
  convention-free as the angle of the gravity vector expressed in the root frame
  relative to that signal's median. Detects the "drunken torso" swing.
"""
import sys, pickle
import numpy as np
from scipy.spatial.transform import Rotation as R


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def best_lag(a, b, max_lag=60):
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    lags = range(-max_lag, max_lag + 1)
    best, bestc = 0, -2
    for L in lags:
        if L >= 0:
            x, y = a[L:], b[: n - L]
        else:
            x, y = a[: n + L], b[-L:]
        if len(x) < 100:
            continue
        c = np.corrcoef(x, y)[0, 1]
        if c > bestc:
            bestc, best = c, L
    return best, bestc


def yaw_of(rot_xyzw):
    return R.from_quat(rot_xyzw).as_euler("zyx")[:, 0]


def torso_tilt_deg(rot_xyzw):
    # gravity (world down) expressed in the root/body frame
    Rmats = R.from_quat(rot_xyzw)
    g_world = np.array([0.0, 0.0, -1.0])
    g_body = Rmats.inv().apply(g_world)          # (N,3)
    ref = np.median(g_body, axis=0)
    ref = ref / (np.linalg.norm(ref) + 1e-9)
    gb = g_body / (np.linalg.norm(g_body, axis=1, keepdims=True) + 1e-9)
    cos = np.clip(gb @ ref, -1, 1)
    return np.degrees(np.arccos(cos))


def rel_root_angle_deg(a_xyzw, b_xyzw):
    n = min(len(a_xyzw), len(b_xyzw))
    Ra = R.from_quat(a_xyzw[:n])
    Rb = R.from_quat(b_xyzw[:n])
    rel = Ra.inv() * Rb
    ang = rel.magnitude() * 180 / np.pi
    # offset-removed residual: relative to the median relative rotation
    rmats = rel.as_matrix()
    # mean rotation via SVD of summed matrices
    M = rmats.mean(axis=0)
    U, _, Vt = np.linalg.svd(M)
    Rmean = U @ Vt
    if np.linalg.det(Rmean) < 0:
        U[:, -1] *= -1
        Rmean = U @ Vt
    resid = (R.from_matrix(Rmean).inv() * rel).magnitude() * 180 / np.pi
    return ang, resid


x2 = load(sys.argv[1])
g1 = load("/home/xinmiao/code/GMR/outputs/g1_lafan_dance1.pkl")
n = min(len(x2["root_pos"]), len(g1["root_pos"]))
print(f"frames: x2={len(x2['root_pos'])} g1={len(g1['root_pos'])} overlap={n}")

# --- sync ---
lz, cz = best_lag(x2["root_pos"][:, 2], g1["root_pos"][:, 2])
yaw_x2 = np.unwrap(yaw_of(x2["root_rot"]))
yaw_g1 = np.unwrap(yaw_of(g1["root_rot"]))
ly, cy = best_lag(np.gradient(yaw_x2), np.gradient(yaw_g1))
print(f"[sync] root_z  best_lag={lz:+d} frames  corr={cz:.3f}")
print(f"[sync] yaw-rate best_lag={ly:+d} frames  corr={cy:.3f}")

# --- torso quality ---
t_x2 = torso_tilt_deg(x2["root_rot"])
t_g1 = torso_tilt_deg(g1["root_rot"])
print(f"[torso tilt vs own mean, deg]  X2: mean={t_x2.mean():.1f} p95={np.percentile(t_x2,95):.1f} max={t_x2.max():.1f}")
print(f"[torso tilt vs own mean, deg]  G1: mean={t_g1.mean():.1f} p95={np.percentile(t_g1,95):.1f} max={t_g1.max():.1f}")

ang, resid = rel_root_angle_deg(x2["root_rot"], g1["root_rot"])
print(f"[root angle diff X2 vs G1, deg] raw mean={ang.mean():.1f}  offset-removed residual mean={resid.mean():.1f} p95={np.percentile(resid,95):.1f}")

# --- height sanity ---
print(f"[height] x2 root_z mean={x2['root_pos'][:,2].mean():.3f} min={x2['root_pos'][:,2].min():.3f} max={x2['root_pos'][:,2].max():.3f}")
