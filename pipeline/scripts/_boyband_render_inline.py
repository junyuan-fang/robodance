"""Inline takeover render: boyband (wedding groomsmen) camera-mimic video.

Timeline (56.8s = 1704 frames @30fps), mimicking dance_videos/kemusan_boyband_4.mp4:
  [0,14)s   camera BEHIND frozen formation (az 270), slow push-in/crane-down
  [14,17)s  180-degree orbit az 270 -> 90 ("the troupe turns to face us")
  [17,56.8] locked frontal wide az 90 el -6 dist 13.5, subtle handheld drift

Motion: reuse *_kemusan_full pkls. Freeze on mapped dance-start frame for [0,17)s,
then mf(t) = round((0.978*t + 61.06)*30)  [video-editor's motion-based alignment].
"""
import importlib.util
import numpy as np
import mujoco as mj
import imageio

spec = importlib.util.spec_from_file_location(
    "gd5", "/home/xinmiao/code/GMR/scripts/group_dance_v5.py")
gd5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd5)

OUT = "/home/xinmiao/code/GMR/outputs/group_dance_kemusan_boyband.mp4"
FPS = 30
N = 1704                      # 56.8 s
T_ORBIT0, T_ORBIT1 = 14.0, 17.0
A, B30 = 0.978, 61.06         # mf(t) = round((A*t + B30)*30)

def mf(t):
    return int(round((A * t + B30) * FPS))

# Freeze pose: most static, upright, both-feet-planted frame near the dance
# start (frame scan over root/dof velocity + height). mf(17)=2331 is mid-step
# (one leg raised) — bad to hold for 17 s. We freeze on 2362 and morph into the
# mapped timeline over BLEND_S seconds at t=17 instead.
FREEZE_F = 2362
BLEND_S = 0.3

# --- v6 rows-of-4 layout (copied from group_dance_v5 v6 branch) -------------
back_row =   ["h2_ccrp", "kuavo_ccrp", "tienkung_ccrp", "unitree_h1_ccrp"]
middle_row = ["unitree_g1", "pm01_ccrp", "noetix_n2_ccrp", "unitree_g1"]
xs = [-3.6, -1.2, 1.2, 3.6]
layout = []
for col, rt in enumerate(back_row):
    layout.append({"robot_type": rt, "prefix": f"b{col}_",
                   "pos": np.array([xs[col], 0.0, 0.0]), "col": col})
for col, rt in enumerate(middle_row):
    layout.append({"robot_type": rt, "prefix": f"m{col}_",
                   "pos": np.array([xs[col], -2.4, 0.0]), "col": col})
for i, x in enumerate([-1.0, 1.0]):
    layout.append({"robot_type": "agibot_x2", "prefix": f"x2{i}_",
                   "pos": np.array([x, -4.4, 0.0]), "col": 1 + i})

pkl_for = {
    "unitree_g1":      "outputs/g1_kemusan_full_stage.pkl",
    "agibot_x2":       "outputs/x2_kemusan_full.pkl",
    "unitree_h1_ccrp": "outputs/h1_kemusan_full.pkl",
    "tienkung_ccrp":   "outputs/tienkung_kemusan_full.pkl",
    "kuavo_ccrp":      "outputs/kuavo_kemusan_full.pkl",
    "pm01_ccrp":       "outputs/pm01_kemusan_full.pkl",
    "noetix_n2_ccrp":  "outputs/noetix_n2_kemusan_full.pkl",
    "h2_ccrp":         "outputs/h2_kemusan_full.pkl",
}
motions = {t: gd5.load_pkl(p) for t, p in pkl_for.items()}

model, data, slices = gd5.build_scene(layout)
print(f"[boyband] scene nq={model.nq}, freeze frame={FREEZE_F}, "
      f"dance frames {mf(T_ORBIT1)}..{mf((N - 1) / FPS)}")

# Troupe centroid drift relative to the dance-start frame (smoothed), so the
# locked wide keeps the wandering troupe framed.
disp = np.zeros((N, 2))
for i in range(N):
    t = i / FPS
    f = FREEZE_F if t < T_ORBIT1 else mf(t)
    d = np.zeros(2)
    for cfg in layout:
        m = motions[cfg["robot_type"]]
        d += m["root_pos"][f][:2] - m["root_pos"][FREEZE_F][:2]
    disp[i] = d / len(layout)
k = 21
pad = k // 2
dp = np.pad(disp, ((pad, pad), (0, 0)), mode="edge")
disp = np.stack([np.convolve(dp[:, j], np.ones(k) / k, "valid") for j in (0, 1)], 1)

def smoothstep(a):
    return a * a * (3.0 - 2.0 * a)

BASE_LOOKAT = np.array([0.0, -2.2, 0.95])

def camera_at(i):
    t = i / FPS
    la = BASE_LOOKAT.copy()
    la[:2] += disp[i]
    if t < T_ORBIT0:                       # behind push-in / crane-down
        u = smoothstep(t / T_ORBIT0)
        dist = 13.0 - 2.0 * u              # 13 -> 11
        az = 270.0
        el = -14.0 + 7.0 * u               # -14 -> -7
    elif t < T_ORBIT1:                     # 180-degree orbit
        u = smoothstep((t - T_ORBIT0) / (T_ORBIT1 - T_ORBIT0))
        az = 270.0 - 180.0 * u             # 270 -> 90
        dist = 11.0 + 1.5 * u              # ease out to 12.5
        el = -7.0 + 1.0 * u
    else:                                  # locked frontal wide + drift
        td = t - T_ORBIT1
        az = 90.0 + 0.8 * np.sin(2 * np.pi * td / 12.0)
        dist = 13.5
        el = -6.0
        la[0] += 0.12 * np.sin(2 * np.pi * td / 9.0)
    return la, dist, az, el

renderer = mj.Renderer(model, height=1080, width=1920)
writer = imageio.get_writer(OUT, fps=FPS, quality=8)
cam = mj.MjvCamera()
def slerp(q0, q1, w):
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + w * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - w) * th) * q0 + np.sin(w * th) * q1) / np.sin(th)

for i in range(N):
    t = i / FPS
    f = FREEZE_F if t < T_ORBIT1 else min(mf(t), 4591)
    # short morph from the freeze pose into the mapped timeline at t=17
    w = 1.0
    if T_ORBIT1 <= t < T_ORBIT1 + BLEND_S:
        w = smoothstep((t - T_ORBIT1) / BLEND_S)
    for cfg, (qs, qe) in zip(layout, slices):
        m = motions[cfg["robot_type"]]
        origin = m["root_pos"][FREEZE_F].copy(); origin[2] = 0.0
        nd = qe - qs - 7
        if t < T_ORBIT1 or w >= 1.0:
            root = m["root_pos"][f] - origin + cfg["pos"]
            r = m["root_rot"][f]
            d_ = m["dof_pos"][f][:nd]
        else:
            root = (1 - w) * m["root_pos"][FREEZE_F] + w * m["root_pos"][f] - origin + cfg["pos"]
            r = slerp(np.asarray(m["root_rot"][FREEZE_F], float),
                      np.asarray(m["root_rot"][f], float), w)
            d_ = (1 - w) * m["dof_pos"][FREEZE_F][:nd] + w * m["dof_pos"][f][:nd]
        data.qpos[qs:qs + 3] = root
        data.qpos[qs + 3:qs + 7] = [r[3], r[0], r[1], r[2]]
        data.qpos[qs + 7:qs + 7 + nd] = d_
    mj.mj_forward(model, data)
    la, dist, az, el = camera_at(i)
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = la, dist, az, el
    renderer.update_scene(data, camera=cam)
    writer.append_data(renderer.render())
    if (i + 1) % 120 == 0:
        print(f"[boyband] {i + 1}/{N}", flush=True)
writer.close()
print(f"[boyband] DONE {OUT}")
