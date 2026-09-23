"""Inline takeover render: flash-mob 科目三 v4 — 12 UNIQUE robots, closer camera.

Upgrades the shipped v3 (_flashmob_render_v3.py):
  * Roster: 12 distinct humanoids in 3 rows x 4 (was 10 with 2xG1 + 2xX2).
    tallest in back, shortest in front, one Lingxi X2 front-centre as the lead.
  * Camera: meaningfully closer than v3's locked dist 13.5. Locked ~10.5 with a
    slow push-in to 9.0 over the dance, elevation -8. Keeps the mimic structure:
    crowd-POV pan-reveal [0,5)s -> locked wide suspense [5,5.5)s -> locked front
    + slow push-in + handheld drift [5.5,end], with troupe-centroid lookat drift.

Timeline (35.6s = 1068 frames @30fps), self-extracted kemusan_flashmob motion:
  A=1.0 B30=-5.5  ->  mf(t)=round((t-5.5)*30), dance starts t=5.5. FREEZE_F=0.
"""
import importlib.util
import numpy as np
import mujoco as mj
import imageio

spec = importlib.util.spec_from_file_location(
    "gd5", "/home/xinmiao/code/GMR/scripts/group_dance_v5.py")
gd5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd5)

OUT = "/home/xinmiao/code/GMR/outputs/group_dance_kemusan_flashmob_v4.mp4"
FPS = 30
N = 1068                       # 35.6 s
T_ORBIT0, T_ORBIT1 = 5.0, 5.5  # pan-reveal end, dance start
A, B30 = 1.0, -5.5
MOT_LAST = 902                 # last valid motion frame (903-frame clip)

# Closer-camera params (v4). Front locked distance + slow push-in over the dance.
import os
# Chosen empirically: dist 10.0 is the closest the 7.2m-wide, limb-spreading 12-bot
# formation can sit without the outer FRONT robots (reach |x|~4.2m at y=-4.8)
# clipping the frame edges on the wide 科目三 stances; push-in to 9.2 keeps ~a robot-
# width of side margin at the worst beat (verified frames 615/963). Elevation -13
# is a 3/4-high hero angle that spreads the 3 rows vertically (fills the frame
# better than a flat -6/-8) while keeping a frontal read; glossy-floor reflections
# roughly double the troupe's visual mass.
DIST_LOCK = float(os.environ.get("V4_DIST_LOCK", 10.0))  # locked distance at dance start
DIST_END = float(os.environ.get("V4_DIST_END", 9.2))     # push-in target by end of clip
ELEV = float(os.environ.get("V4_ELEV", -13.0))
LOOKZ = float(os.environ.get("V4_LOOKZ", 1.05))
PAN_START_DIST = DIST_LOCK + 1.5

def mf(t):
    return int(round((A * t + B30) * FPS))

FREEZE_F = 0
BLEND_S = 0.3

# --- v4 12-robot rows-of-4 layout ------------------------------------------
# Rows tiered tallest->shortest back->front; every column is front<middle<back.
# The two near-black Unitrees (H2, H1) sit at the BACK-row ends (x=-3.6/+3.6),
# matching the scene's h2_fill/h1_fill spots. The third near-black (H1-2) sits
# at middle x=-3.6 (in the h2_fill column) and gets a dedicated h1_2_fill.
# One Lingxi X2 leads front-centre.
SPACING = 2.4
xs = [-3.6, -1.2, 1.2, 3.6]
back_row =   ["h2_ccrp",      "tienkung_ccrp", "limx_oli_ccrp",   "unitree_h1_ccrp"]  # y=0
middle_row = ["h1_2_ccrp",    "kuavo_ccrp",    "pnd_adam_ccrp",   "pm01_ccrp"]         # y=-2.4
front_row =  ["booster_t1_ccrp", "agibot_x2",  "unitree_g1",      "noetix_n2_ccrp"]    # y=-4.8
rows = [(back_row, 0.0), (middle_row, -2.4), (front_row, -4.8)]
layout = []
for ri, (row, y) in enumerate(rows):
    for col, rt in enumerate(row):
        layout.append({"robot_type": rt, "prefix": f"r{ri}c{col}_",
                       "pos": np.array([xs[col], y, 0.0]), "col": col})

pkl_for = {
    "unitree_g1":       "outputs/g1_kemusan_flashmob_stage.pkl",
    "agibot_x2":        "outputs/x2_kemusan_flashmob.pkl",
    "unitree_h1_ccrp":  "outputs/h1_kemusan_flashmob.pkl",
    "tienkung_ccrp":    "outputs/tienkung_kemusan_flashmob.pkl",
    "kuavo_ccrp":       "outputs/kuavo_kemusan_flashmob.pkl",
    "pm01_ccrp":        "outputs/pm01_kemusan_flashmob.pkl",
    "noetix_n2_ccrp":   "outputs/noetix_n2_kemusan_flashmob.pkl",
    "h2_ccrp":          "outputs/h2_kemusan_flashmob.pkl",
    "booster_t1_ccrp":  "outputs/booster_t1_kemusan_flashmob.pkl",
    "limx_oli_ccrp":    "outputs/limx_oli_kemusan_flashmob.pkl",
    "pnd_adam_ccrp":    "outputs/pnd_adam_kemusan_flashmob.pkl",
    "h1_2_ccrp":        "outputs/h1_2_kemusan_flashmob.pkl",
}

# --- Scene: reuse the verified v5 rig, add a dedicated fill for the middle-left
# H1-2 (near-black, stacked behind the back-left H2) and widen the two back fills
# slightly to cover the deeper 3-row formation (front row now at y=-4.8). ---
V4_SCENE_XML = gd5.BASE_SCENE_XML.replace(
    '<light name="h1_fill" pos="3.6 -5.5 4.6" dir="0 0.82 -0.57" directional="false"\n'
    '           cutoff="44" exponent="5" diffuse="0.9 0.94 1.05" specular="0.35 0.38 0.45"\n'
    '           attenuation="1 0 0"/>',
    '<light name="h1_fill" pos="3.6 -6.0 4.8" dir="0 0.80 -0.58" directional="false"\n'
    '           cutoff="48" exponent="5" diffuse="0.95 0.99 1.10" specular="0.35 0.38 0.45"\n'
    '           attenuation="1 0 0"/>\n'
    '    <light name="h1_2_fill" pos="-3.6 -6.2 4.4" dir="0 0.86 -0.51" directional="false"\n'
    '           cutoff="40" exponent="6" diffuse="0.9 0.94 1.05" specular="0.3 0.33 0.4"\n'
    '           attenuation="1 0 0"/>',
).replace(
    '<light name="h2_fill" pos="-3.6 -5.5 4.6" dir="0 0.82 -0.57" directional="false"\n'
    '           cutoff="44" exponent="5" diffuse="0.9 0.94 1.05" specular="0.35 0.38 0.45"\n'
    '           attenuation="1 0 0"/>',
    '<light name="h2_fill" pos="-3.6 -6.0 4.8" dir="0 0.80 -0.58" directional="false"\n'
    '           cutoff="48" exponent="5" diffuse="0.95 0.99 1.10" specular="0.35 0.38 0.45"\n'
    '           attenuation="1 0 0"/>',
)
assert "h1_2_fill" in V4_SCENE_XML, "scene patch failed"
gd5.BASE_SCENE_XML = V4_SCENE_XML

motions = {t: gd5.load_pkl(p) for t, p in pkl_for.items()}
model, data, slices = gd5.build_scene(layout)
print(f"[v4] scene nq={model.nq}, {len(layout)} robots, freeze={FREEZE_F}, "
      f"dance frames {mf(T_ORBIT1)}..{min(mf((N-1)/FPS), MOT_LAST)}")

# Troupe centroid drift (smoothed) so the closer locked wide keeps the wandering
# troupe framed.
disp = np.zeros((N, 2))
for i in range(N):
    t = i / FPS
    f = FREEZE_F if t < T_ORBIT1 else min(mf(t), MOT_LAST)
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

BASE_LOOKAT = np.array([0.0, -2.4, LOOKZ])   # depth centre of the 3-row troupe

def camera_at(i):
    t = i / FPS
    la = BASE_LOOKAT.copy()
    la[:2] += disp[i]
    if t < T_ORBIT0:                       # crowd-POV pan reveal: off-axis -> frontal
        u = smoothstep(t / T_ORBIT0)
        az = 140.0 - 50.0 * u              # 140 -> 90
        dist = PAN_START_DIST - (PAN_START_DIST - DIST_LOCK) * u  # settle to the closer lock
        el = (ELEV - 3.0) + 3.0 * u        # start 3deg lower, settle to ELEV
    elif t < T_ORBIT1:                     # locked wide, suspense beat (frozen)
        az, dist, el = 90.0, DIST_LOCK, ELEV
    else:                                  # locked front + slow push-in + handheld drift
        td = t - T_ORBIT1
        span = (N - 1) / FPS - T_ORBIT1
        p = smoothstep(min(td / span, 1.0))
        dist = DIST_LOCK + (DIST_END - DIST_LOCK) * p   # 10.5 -> 9.0 push-in
        az = 90.0 + 0.8 * np.sin(2 * np.pi * td / 12.0)
        el = ELEV + 0.4 * np.sin(2 * np.pi * td / 17.0)
        la[0] += 0.12 * np.sin(2 * np.pi * td / 9.0)
    return la, dist, az, el

import os
PROBE = os.environ.get("PROBE_FRAMES")   # e.g. "0,75,165,615,963,1067" -> PNGs, no video

renderer = mj.Renderer(model, height=1080, width=1920)
writer = None if PROBE else imageio.get_writer(OUT, fps=FPS, quality=8, macro_block_size=None)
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

frame_iter = ([int(x) for x in PROBE.split(",")] if PROBE else range(N))
probe_dir = "/tmp/claude-1001/-home-xinmiao-code/bfaa2f9b-373b-49e8-b721-9e5c23f002a6/scratchpad"
for i in frame_iter:
    t = i / FPS
    f = FREEZE_F if t < T_ORBIT1 else min(mf(t), MOT_LAST)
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
    img = renderer.render()
    if PROBE:
        imageio.imwrite(f"{probe_dir}/v4_probe_{i:04d}.png", img)
        print(f"[v4-probe] wrote frame {i} (t={t:.1f}s dist={dist:.2f})", flush=True)
    else:
        writer.append_data(img)
        if (i + 1) % 120 == 0:
            print(f"[v4] {i + 1}/{N}", flush=True)
if writer:
    writer.close()
print(f"[v4] DONE {OUT if not PROBE else 'PROBE'}")
