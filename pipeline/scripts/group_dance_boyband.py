"""Boy-group ("boyband") camera-mimic render of the Kemusan routine.

Stage-2 of the remake: REUSE the existing *_kemusan_full pkls (no retarget). The
reference boy-group video (dance_videos/kemusan_boyband_2.mp4, 35.6s @30 = 1068
frames, one continuous take) defines the TIMELINE and CAMERA; we mimic its shot
structure in the v6 stage world (10-robot rows-of-4 troupe), not its crowd.

Shot structure (mimicked):
  [0-5s]     pan-reveal: camera starts low/off-axis (az ~140, close, looking past
             empty floor) and swings right->left onto the formation, ending wide.
             Robots stand FROZEN in the ready pose the whole time.
  [5-8s]     locked WIDE, robots still frozen (suspense beat).
  [8-35.6s]  static locked-off wide (az 90, chest-height el ~-6, dist ~13.5), all
             10 in frame; robots dance the audio-aligned motion segment. A barely
             perceptible drift fakes handheld life. No camera cycles here.
  Ends at 35.6s (1068 frames), no extra hold.

Audio->motion time mapping (from the video-editor): motion source time in seconds
= a*t + b - AUDIO_OFFSET, so source frame = (a*t + b - AUDIO_OFFSET)*fps. The
[8,35.6s] dancing segment is sampled from the source pkls at those (fractional)
frames -- integer indexing when a~=1, else lerp(pos/dof)+slerp(quat) resample.
Frames [0,8s) hold the single --ready_frame pose.

Render headless:
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python scripts/group_dance_boyband.py \
      --a <a> --b <b> --ready_frame <F> --output outputs/group_dance_kemusan_boyband.mp4
"""
import argparse
import importlib.util
import pickle
import numpy as np
import mujoco as mj
import imageio
from scipy.spatial.transform import Rotation as R, Slerp

# Reuse the v5 scene builder / loader (identical lit stage + robot attach logic).
_spec = importlib.util.spec_from_file_location(
    "group_dance_v5", "/home/xinmiao/code/GMR/scripts/group_dance_v5.py")
gd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gd)

O = "/home/xinmiao/code/GMR/outputs"

# v6 rows-of-4 layout (same as group_dance_v5 --layout v6).
BACK_ROW = ["h2_ccrp", "kuavo_ccrp", "tienkung_ccrp", "unitree_h1_ccrp"]
MID_ROW = ["unitree_g1", "pm01_ccrp", "noetix_n2_ccrp", "unitree_g1"]
XS = [-3.6, -1.2, 1.2, 3.6]

PKL_FOR = {
    "unitree_g1":      f"{O}/g1_kemusan_full_stage.pkl",
    "agibot_x2":       f"{O}/x2_kemusan_full.pkl",
    "unitree_h1_ccrp": f"{O}/h1_kemusan_full.pkl",
    "tienkung_ccrp":   f"{O}/tienkung_kemusan_full.pkl",
    "kuavo_ccrp":      f"{O}/kuavo_kemusan_full.pkl",
    "pm01_ccrp":       f"{O}/pm01_kemusan_full.pkl",
    "noetix_n2_ccrp":  f"{O}/noetix_n2_kemusan_full.pkl",
    "h2_ccrp":         f"{O}/h2_kemusan_full.pkl",
}


def build_layout():
    layout = []
    for col, rt in enumerate(BACK_ROW):
        layout.append({"robot_type": rt, "prefix": f"b{col}_",
                       "pos": np.array([XS[col], 0.0, 0.0])})
    for col, rt in enumerate(MID_ROW):
        layout.append({"robot_type": rt, "prefix": f"m{col}_",
                       "pos": np.array([XS[col], -2.4, 0.0])})
    for i, x in enumerate([-1.0, 1.0]):
        layout.append({"robot_type": "agibot_x2", "prefix": f"x2{i}_",
                       "pos": np.array([x, -4.4, 0.0])})
    return layout


def resample(motion, src_frames):
    """Sample a motion pkl at fractional source-frame indices.

    lerp on root_pos/dof, slerp on root_rot (xyzw). src_frames is a float array;
    values are clamped to [0, N-1]. Integer values return exact frames.
    """
    N = len(motion["dof_pos"])
    rp = np.asarray(motion["root_pos"], dtype=np.float64)
    rr = np.asarray(motion["root_rot"], dtype=np.float64)  # xyzw
    dof = np.asarray(motion["dof_pos"], dtype=np.float64)
    f = np.clip(np.asarray(src_frames, dtype=np.float64), 0.0, N - 1)
    i0 = np.floor(f).astype(int)
    i1 = np.minimum(i0 + 1, N - 1)
    w = (f - i0)[:, None]
    pos = rp[i0] * (1 - w) + rp[i1] * w
    d = dof[i0] * (1 - w) + dof[i1] * w
    # slerp per-sample between i0 and i1
    quat = np.empty((len(f), 4))
    uniq = np.unique(np.stack([i0, i1], 1), axis=0)
    # vectorised-ish: handle equal endpoints, else slerp
    for k in range(len(f)):
        a, bb = i0[k], i1[k]
        if a == bb:
            quat[k] = rr[a]
        else:
            key = Slerp([0, 1], R.from_quat([rr[a], rr[bb]]))
            quat[k] = key([f[k] - a]).as_quat()[0]
    return pos, quat, d


# --- Camera: time-keyed (seconds), mimics kemusan_boyband_4 (wedding reveal) ---
# Robots can't walk in, so the "group enters with backs to camera, then turns"
# becomes camera language: open BEHIND the frozen formation (az 270) with a slow
# push-in + crane-down on their backs, then a smooth 180deg orbit (270->90) that
# reads as the troupe turning to face us, then a locked guest-eye-level front wide
# while they dance. (t_sec, lookat(x,y,z), distance, azimuth, elevation)
CAM_KEYS_T = [
    (0.0,  (0.0, -1.8, 1.05), 12.5, 270.0, -19.0),  # behind, medium, looking down on backs
    (14.0, (0.0, -2.0, 0.98), 11.5, 270.0,  -8.0),  # slow push-in + crane-down on backs
    (17.0, (0.0, -2.0, 0.96), 12.0,  90.0,  -6.0),  # 180deg orbit 270->90 lands front
    (20.0, (0.0, -2.0, 0.95), 13.5,  90.0,  -6.0),  # settle to guest-eye-level wide
    (56.8, (0.0, -2.0, 0.95), 13.5,  90.0,  -6.0),  # static front hold (handheld drift added)
]


def _smooth(a):
    return a * a * (3.0 - 2.0 * a)


def sample_cam_t(t):
    keys = CAM_KEYS_T
    t = min(max(t, keys[0][0]), keys[-1][0])
    for i in range(len(keys) - 1):
        t0, l0, d0, a0, e0 = keys[i]
        t1, l1, d1, a1, e1 = keys[i + 1]
        if t <= t1 or i == len(keys) - 2:
            u = 0.0 if t1 == t0 else _smooth((t - t0) / (t1 - t0))
            lookat = [l0[k] + (l1[k] - l0[k]) * u for k in range(3)]
            return (np.array(lookat), d0 + (d1 - d0) * u,
                    a0 + (a1 - a0) * u, e0 + (e1 - e0) * u)
    l = keys[-1]
    return np.array(l[1]), l[2], l[3], l[4]


def handheld_drift(t, static_start):
    """Subtle handheld life during the static front hold: <1deg az/el plus a small
    lookat sway. All terms are zero at t=static_start so it doesn't step off the
    locked orbit landing. Returns (d_az, d_el, d_lookat_x, d_lookat_y)."""
    if t < static_start:
        return 0.0, 0.0, 0.0, 0.0
    dt = t - static_start
    az = 0.6 * np.sin(2 * np.pi * dt / 17.0)    # +-0.6 deg
    el = 0.3 * np.sin(2 * np.pi * dt / 23.0)    # +-0.3 deg
    dx = 0.12 * np.sin(2 * np.pi * dt / 19.0)   # +-0.12 m lateral sway
    dy = 0.08 * np.sin(2 * np.pi * dt / 29.0)   # +-0.08 m
    return az, el, dx, dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, required=True, help="audio time-map slope")
    ap.add_argument("--b", type=float, required=True, help="audio time-map intercept (s)")
    ap.add_argument("--audio_offset", type=float, default=1.0,
                    help="source audio trim start (s); source_time = a*t+b-offset")
    ap.add_argument("--ready_frame", type=int, default=-1,
                    help="motion frame held frozen during [0,freeze_end]. If <0, "
                         "computed from --ready_t via the mapping. NOTE: the "
                         "mapped dance-start frame is often a mid-step pose; pass "
                         "the nearest planted/upright frame here instead and use "
                         "--blend_seconds to morph smoothly into the synced timeline.")
    ap.add_argument("--blend_seconds", type=float, default=0.0,
                    help="morph the held ready pose into the audio-mapped timeline "
                         "over this many seconds at freeze_end, so a non-dance-start "
                         "freeze frame still enters the dance without a pop. Sync is "
                         "exact again once the blend completes.")
    ap.add_argument("--ready_t", type=float, default=15.5,
                    help="boyband time whose mapped frame is the ready pose")
    ap.add_argument("--freeze_end", type=float, default=17.0,
                    help="s: robots frozen until here (through the orbit); dance starts here")
    ap.add_argument("--total_seconds", type=float, default=56.8)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--track_gain", type=float, default=0.0,
                    help="0 = fully locked cam (authentic). >0 blends in that "
                         "fraction of troupe XY drift so nobody exits frame.")
    ap.add_argument("--output", default=f"{O}/group_dance_kemusan_boyband.mp4")
    args = ap.parse_args()

    def src_frame(t):
        return (args.a * t + args.b - args.audio_offset) * args.fps

    ready_frame = args.ready_frame
    if ready_frame < 0:
        ready_frame = int(round(src_frame(args.ready_t)))

    n_total = int(round(args.total_seconds * args.fps))
    n_freeze = int(round(args.freeze_end * args.fps))
    n_dance = n_total - n_freeze
    a_near_1 = abs(args.a - 1.0) < 0.01
    print(f"[bb] a={args.a} b={args.b} offset={args.audio_offset} "
          f"(a~=1: {a_near_1}), ready_frame={ready_frame}")
    print(f"[bb] frames: {n_freeze} freeze + {n_dance} dance = {n_total} "
          f"({args.total_seconds}s @ {args.fps})")

    layout = build_layout()
    model, data, slices = gd.build_scene(layout)
    print(f"[bb] scene nq={model.nq} nv={model.nv}, {len(layout)} robots")

    used = {c["robot_type"] for c in layout}
    motions = {t: gd.load_pkl(PKL_FOR[t]) for t in used}

    # Per output frame -> source frame index (float). Freeze holds ready_frame.
    dance_t = args.freeze_end + np.arange(n_dance) / args.fps
    dance_src = src_frame(dance_t)
    if a_near_1:
        dance_src = np.round(dance_src)  # exact integer indexing when a~=1
    src_idx = np.concatenate([np.full(n_freeze, ready_frame, float), dance_src])
    for t in used:
        N = len(motions[t]["dof_pos"])
        if src_idx.max() > N - 1 or src_idx.min() < 0:
            print(f"[bb] WARN {t}: src frames {src_idx.min():.0f}..{src_idx.max():.0f} "
                  f"vs pkl len {N} -> clamped")

    # Pre-resample every robot onto the boyband timeline.
    timeline = {t: resample(motions[t], src_idx) for t in used}  # (pos, quat_xyzw, dof)

    # Morph the held ready pose into the mapped timeline over blend_seconds at the
    # dance start, so a planted (non-dance-start) freeze frame enters the dance
    # smoothly. After the blend, poses == the exact mapped timeline (sync intact).
    blend_n = int(round(args.blend_seconds * args.fps))
    if blend_n > 0:
        for t in used:
            pos, quat, dof = timeline[t]
            fp, fq, fd = pos[n_freeze - 1].copy(), quat[n_freeze - 1].copy(), dof[n_freeze - 1].copy()
            for j in range(min(blend_n, n_dance)):
                w = _smooth((j + 1) / blend_n)
                i = n_freeze + j
                pos[i] = (1 - w) * fp + w * pos[i]
                dof[i] = (1 - w) * fd + w * dof[i]
                key = Slerp([0, 1], R.from_quat([fq, quat[i]]))
                quat[i] = key([w]).as_quat()[0]
        print(f"[bb] morph: {blend_n}-frame blend from ready pose into timeline at t={args.freeze_end}s")

    # Origin per robot = its XY at the dance-start source frame, so the formation
    # is on-grid the instant dancing begins (and the freeze, holding an earlier
    # frame, sits at most a fraction of a second of wander off-grid).
    ref_idx = n_freeze  # first dance frame
    origins = {}
    for t in used:
        p = timeline[t][0][ref_idx].copy()
        p[2] = 0.0
        origins[t] = p

    # Optional gentle tracking of troupe XY drift (0 = locked).
    drift_xy = np.zeros((n_total, 2))
    if args.track_gain > 0:
        acc = np.zeros((n_total, 2))
        for cfg in layout:
            pos = timeline[cfg["robot_type"]][0][:, :2]
            acc += pos - origins[cfg["robot_type"]][:2]
        acc /= len(layout)
        # smooth
        k = 15
        ker = np.ones(k) / k
        for c in range(2):
            drift_xy[:, c] = np.convolve(np.pad(acc[:, c], (k // 2, k // 2), mode="edge"),
                                         ker, mode="valid")[:n_total] * args.track_gain

    cam = mj.MjvCamera()
    renderer = mj.Renderer(model, height=args.height, width=args.width)
    writer = imageio.get_writer(args.output, fps=args.fps, quality=8,
                                macro_block_size=None)

    for k in range(n_total):
        for cfg, (qs, qe) in zip(layout, slices):
            tl = timeline[cfg["robot_type"]]
            o = origins[cfg["robot_type"]]
            rp = tl[0][k] - o
            r = tl[1][k]  # xyzw
            n_dof = qe - qs - 7
            data.qpos[qs:qs + 3] = rp + cfg["pos"]
            data.qpos[qs + 3:qs + 7] = np.array([r[3], r[0], r[1], r[2]])
            data.qpos[qs + 7:qs + 7 + n_dof] = tl[2][k][:n_dof]
        t = k / args.fps
        lookat, dist, az, el = sample_cam_t(t)
        daz, dele, dlx, dly = handheld_drift(t, args.freeze_end)
        lookat[0] += drift_xy[k, 0] + dlx
        lookat[1] += drift_xy[k, 1] + dly
        cam.lookat = lookat
        cam.distance = dist
        cam.azimuth = az + daz
        cam.elevation = el + dele
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())
        if (k + 1) % 120 == 0:
            print(f"[bb] frame {k + 1}/{n_total}")

    writer.close()
    print(f"[bb] DONE: {args.output}")


if __name__ == "__main__":
    main()
