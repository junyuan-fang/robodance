"""Group dance v5 — "web-dance" cinematic stage render.

Evolves scripts/group_dance.py: same six-robot v4 roster and (verified) qpos-slice
assignment, but with a lit-stage scene (dark glossy reflective floor, dark sky,
colored stage spotlights + rim/fill lights, haze) and an animated, keyframed
camera path (smoothstep-eased lookat/distance/azimuth/elevation), plus a clean
multi-second hold on the final formation.

Motion-agnostic: works with any same-format pkl set via --*_pkl / --start_frame /
--num_frames. Source motion is 30 fps; render at 30 fps to keep dance speed.

Render headless:
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python scripts/group_dance_v5.py ...
"""
import argparse
import pickle
import numpy as np
import mujoco as mj
import imageio

from general_motion_retargeting import ROBOT_XML_DICT


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --- Lit stage scene -------------------------------------------------------
# Dark glossy reflective floor + dark gradient sky + a small stage lighting rig:
# dim headlight (floor of visibility), warm key spot, magenta/cyan side washes,
# a cool back-rim directional (separates the near-black H1 from the dark floor),
# and a soft top fill. offsamples=8 for anti-aliasing.
BASE_SCENE_XML = """
<mujoco model="group_dance_v5_scene">
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="90" elevation="-16"/>
    <headlight ambient="0.32 0.32 0.38" diffuse="0.30 0.30 0.34" specular="0.12 0.12 0.12"/>
    <rgba haze="0.03 0.04 0.09 1"/>
    <map haze="0.18" shadowclip="1.5" shadowscale="0.8"/>
    <quality shadowsize="4096" offsamples="8"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.12 0.15 0.28" rgb2="0.02 0.02 0.06"
             width="512" height="3072"/>
    <texture type="2d" name="stagefloor" builtin="checker" mark="edge"
             rgb1="0.10 0.10 0.14" rgb2="0.055 0.055 0.08" markrgb="0.28 0.33 0.48"
             width="300" height="300"/>
    <material name="stagefloor" texture="stagefloor" texuniform="true"
              texrepeat="2 2" reflectance="0.45" shininess="0.6" specular="0.5"/>
  </asset>
  <worldbody>
    <!-- Warm key spot, front-top, main modeling light on the dancers -->
    <light name="key" pos="0 -6 6.5" dir="0 0.7 -0.72" directional="false"
           cutoff="55" exponent="12" diffuse="1.0 0.93 0.82" specular="0.5 0.47 0.4"
           attenuation="1 0 0"/>
    <!-- Magenta side wash from the left -->
    <light name="left_wash" pos="-6.5 -3.5 5" dir="0.78 0.4 -0.55" directional="false"
           cutoff="52" exponent="9" diffuse="1.0 0.18 0.75" specular="0.3 0.05 0.25"
           attenuation="1 0 0"/>
    <!-- Cyan side wash from the right (complement) -->
    <light name="right_wash" pos="6.5 -3.5 5" dir="-0.78 0.4 -0.55" directional="false"
           cutoff="52" exponent="9" diffuse="0.1 0.8 1.0" specular="0.05 0.25 0.3"
           attenuation="1 0 0"/>
    <!-- Cool back-rim directional (behind the troupe, +y) -> edge-lights H1 -->
    <light name="rim" pos="0 6 5" dir="0 -0.85 -0.53" directional="true"
           diffuse="0.7 0.8 1.1" specular="0.7 0.8 1.1"/>
    <!-- Cool front-top fill (from the camera side, -y) so the near-black H1's
         camera-facing side reads as a robot, not a silhouette -->
    <light name="front_fill" pos="0 -8 6" dir="0 0.72 -0.55" directional="true"
           diffuse="0.58 0.62 0.72" specular="0.18 0.19 0.24"/>
    <!-- Dedicated cool fill pools aimed at the two near-black robots parked at
         the back-row ends: Unitree H1 at x=+3.6 and Unitree H2 at x=-3.6 (both
         y=0). Targeted (not global) so the moody stage stays intact, but keeps
         the dark robots legible in every camera phase instead of sinking to a
         black blob. Wide cutoff covers their in-place wander. -->
    <light name="h1_fill" pos="3.6 -5.5 4.6" dir="0 0.82 -0.57" directional="false"
           cutoff="44" exponent="5" diffuse="0.9 0.94 1.05" specular="0.35 0.38 0.45"
           attenuation="1 0 0"/>
    <light name="h2_fill" pos="-3.6 -5.5 4.6" dir="0 0.82 -0.57" directional="false"
           cutoff="44" exponent="5" diffuse="0.9 0.94 1.05" specular="0.35 0.38 0.45"
           attenuation="1 0 0"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="stagefloor"/>
  </worldbody>
</mujoco>
"""


def build_scene(configs):
    root = mj.MjSpec.from_string(BASE_SCENE_XML)

    for cfg in configs:
        child = mj.MjSpec.from_file(str(ROBOT_XML_DICT[cfg["robot_type"]]))
        # Strip the child's built-in floor plane — otherwise stacked z-fighting planes.
        for geom in list(child.worldbody.geoms):
            if geom.type == mj.mjtGeom.mjGEOM_PLANE or geom.name == "floor":
                child.delete(geom)
        # Strip any per-robot lights so they don't fight the stage rig. Some models
        # (e.g. agibot_x2) nest a tracking light inside a body, so sweep all bodies.
        for lg in list(child.worldbody.lights):
            child.delete(lg)
        for body in child.bodies:
            for lg in list(body.lights):
                child.delete(lg)
        frame = root.worldbody.add_frame(pos=[0, 0, 0])
        root.attach(child, prefix=cfg["prefix"], suffix="", frame=frame)

    model = root.compile()
    data = mj.MjData(model)

    joint_slices = {cfg["prefix"]: [None, None] for cfg in configs}
    for j in range(model.njnt):
        parent_body_id = model.jnt_bodyid[j]
        bname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, parent_body_id) or ""
        for pfx in joint_slices:
            if bname.startswith(pfx):
                qadr = int(model.jnt_qposadr[j])
                jtype = model.jnt_type[j]
                jlen = {mj.mjtJoint.mjJNT_FREE: 7,
                        mj.mjtJoint.mjJNT_BALL: 4,
                        mj.mjtJoint.mjJNT_SLIDE: 1,
                        mj.mjtJoint.mjJNT_HINGE: 1}[jtype]
                start = qadr
                end = qadr + jlen
                if joint_slices[pfx][0] is None:
                    joint_slices[pfx][0] = start
                    joint_slices[pfx][1] = end
                else:
                    joint_slices[pfx][0] = min(joint_slices[pfx][0], start)
                    joint_slices[pfx][1] = max(joint_slices[pfx][1], end)
                break
    slices = [tuple(joint_slices[cfg["prefix"]]) for cfg in configs]
    return model, data, slices


# --- Camera choreography ---------------------------------------------------
# Keyframes as fractions of the animated segment so the path scales to any clip
# length. One continuous move: establish -> push-in on the X2 lead pair ->
# sweep the line -> rise to a formation view. Azimuth is monotone (steady orbit).
# Constraints: distance never below ~6 (no clipping), all 6 robots stay in frame.
CAM_KEYS = [
    # f,    lookat (x, y, z),     distance, azimuth, elevation
    # wide side establish -> low dolly-in on the X2 lead pair -> fast lateral
    # sweep across the whole line -> recentre -> crane up -> high drifting finale.
    # Azimuth stays in the front hemisphere (~55..125) so the key/washes always
    # model the robots; the two direction reversals give the "cool" energy.
    (0.00, (0.0, -1.0, 0.95), 11.0,  55.0, -20.0),
    (0.18, (0.0, -2.1, 0.70),  6.2,  75.0,  -7.0),
    (0.40, (0.0, -1.6, 0.80),  5.8, 125.0,  -9.0),
    (0.60, (0.0, -1.3, 0.95),  7.6,  90.0, -12.0),
    (0.80, (0.0, -1.2, 1.00),  9.0,  65.0, -26.0),
    (1.00, (0.0, -1.5, 0.95), 11.5, 115.0, -32.0),
]


# v6 rows-of-4 camera path — the troupe is 10 robots spanning x=[-3.6,3.6] and
# y=[0,-4.4], so the camera is pulled back (distances 8.5..15.5) and looks at the
# troupe's depth centre (y≈-2). Same choreography language as v4/v5: wide side
# establish -> low dolly-in on the front X2 lead pair -> lateral sweep across the
# whole line -> recentre -> crane up -> high drifting finale. Min distance is
# held >=8.5 so all 10 robots (incl. wide-arm frames) stay in frame at the push-in.
CAM_KEYS_V6 = [
    # f,    lookat (x, y, z),      distance, azimuth, elevation
    # Distances pulled in ~1.5-2 m vs the first cut so the troupe reads bigger at
    # the wide establish/finale. lookat x/y is additionally centroid-tracked at
    # render time (see --track_centroid) so the whole troupe stays framed as the
    # miku choreography wanders in XY.
    # Azimuth swing is bounded to ~[70,112]: past ~115 the 7.2 m-wide grid smears
    # and reads as a detached right column in stills. Keeps two direction
    # reversals (up to 112, back to 72, up to 108) so the move still has energy.
    (0.00, (0.0, -2.0, 1.05), 13.8,  70.0, -17.0),
    (0.18, (0.0, -3.2, 0.85),  8.8,  78.0,  -7.0),
    (0.40, (0.0, -2.2, 0.95),  8.6, 112.0,  -9.0),
    (0.60, (0.0, -1.9, 1.05), 11.0,  90.0, -13.0),
    (0.80, (0.0, -1.9, 1.10), 12.6,  72.0, -25.0),
    (1.00, (0.0, -2.1, 1.05), 14.2, 108.0, -33.0),
]


# One-cycle template for the long-form (multi-minute) camera. Each cycle runs
# establish -> dolly-in -> sweep -> crane and then returns to the SAME wide
# establish pose, so tiling N cycles is seamless (the shared establish key is
# both the end of cycle c and the start of cycle c+1). Azimuth is expressed as
# AZ_MID + amp*dir; dir flips each cycle so the sweep alternates left/right.
# All resulting azimuths stay inside [70,112] (mid 91, max amp 21).
CAM_CYCLE_AZ_MID = 91.0
CAM_CYCLE_TEMPLATE = [
    # local_f, lookat (x,y,z),      dist,  az_amp, elevation
    (0.00, (0.0, -2.0, 1.05), 13.8,  0.0, -17.0),  # establish (shared boundary pose)
    (0.24, (0.0, -3.1, 0.85),  8.9,  6.0,  -8.0),  # low dolly-in on the lead pair
    (0.50, (0.0, -2.2, 0.95),  8.6, 21.0,  -9.0),  # lateral sweep to the extreme
    (0.76, (0.0, -1.9, 1.10), 12.6,  6.0, -25.0),  # crane up
]


def build_cam_cycle_keys(n_out, fps, cycle_seconds):
    """Camera keyframes for a clip of n_out frames.

    Short clips (< ~1.5 cycles, capped at 45 s) keep the single v6 arc unchanged.
    Longer clips tile CAM_CYCLE_TEMPLATE into whole cycles that each return to the
    shared wide establish pose (continuous at every boundary), alternating the
    sweep direction per cycle, and end on a crane-up finale. Same output format as
    CAM_KEYS_V6 so sample_camera() consumes it directly; lookat x/y is still
    centroid-tracked at render time.
    """
    total_s = n_out / float(fps)
    if cycle_seconds <= 0 or total_s < min(45.0, 1.5 * cycle_seconds):
        return CAM_KEYS_V6
    n_cycles = max(2, int(round(total_s / cycle_seconds)))
    keys = []
    for c in range(n_cycles):
        d = 1.0 if (c % 2 == 0) else -1.0  # alternate sweep direction
        for lf, lookat, dist, az_amp, el in CAM_CYCLE_TEMPLATE:
            gf = (c + lf) / n_cycles
            keys.append((gf, lookat, dist, CAM_CYCLE_AZ_MID + az_amp * d, el))
    # Close the last cycle on a crane-up finale (leans in the last cycle's sweep
    # direction) instead of snapping back to the wide establish.
    d_last = 1.0 if ((n_cycles - 1) % 2 == 0) else -1.0
    keys.append((1.0, (0.0, -2.1, 1.05), 14.2, CAM_CYCLE_AZ_MID + 15.0 * d_last, -31.0))
    return keys


def _smoothstep(a):
    return a * a * (3.0 - 2.0 * a)


def sample_camera(f, keys=CAM_KEYS):
    """Return (lookat[3], distance, azimuth, elevation) at fraction f in [0,1]."""
    f = min(max(f, 0.0), 1.0)
    for i in range(len(keys) - 1):
        f0, l0, d0, a0, e0 = keys[i]
        f1, l1, d1, a1, e1 = keys[i + 1]
        if f <= f1 or i == len(keys) - 2:
            u = 0.0 if f1 == f0 else _smoothstep((f - f0) / (f1 - f0))
            lookat = [l0[k] + (l1[k] - l0[k]) * u for k in range(3)]
            dist = d0 + (d1 - d0) * u
            az = a0 + (a1 - a0) * u
            el = e0 + (e1 - e0) * u
            return np.array(lookat), dist, az, el
    l = keys[-1]
    return np.array(l[1]), l[2], l[3], l[4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1_pkl", default="/home/xinmiao/code/GMR/outputs/g1_lafan_dance1.pkl")
    ap.add_argument("--h1_pkl", default="/home/xinmiao/code/GMR/outputs/h1_lafan_dance1.pkl")
    ap.add_argument("--tienkung_pkl", default="/home/xinmiao/code/GMR/outputs/tienkung_lafan_dance1.pkl")
    ap.add_argument("--x2_pkl", default="/home/xinmiao/code/GMR/outputs/x2_lafan_dance1.pkl")
    # New mainstream humanoids for the v6 rows-of-4 troupe.
    ap.add_argument("--kuavo_pkl", default="/home/xinmiao/code/GMR/outputs/kuavo_lafan_dance1.pkl")
    ap.add_argument("--pm01_pkl", default="/home/xinmiao/code/GMR/outputs/pm01_lafan_dance1.pkl")
    ap.add_argument("--noetix_n2_pkl", default="/home/xinmiao/code/GMR/outputs/noetix_n2_lafan_dance1.pkl")
    ap.add_argument("--h2_pkl", default="/home/xinmiao/code/GMR/outputs/h2_lafan_dance1.pkl")
    ap.add_argument("--layout", choices=["v4", "v6"], default="v6",
                    help="v4 = original 6-robot two-row roster. v6 = 10-robot "
                         "rows-of-4: back row (tallest 4) + middle row (4) + the "
                         "two Lingxi X2 as the front-centre lead pair.")
    ap.add_argument("--output", default="/home/xinmiao/code/GMR/outputs/group_dance_v5.mp4")
    ap.add_argument("--num_frames", type=int, default=720)
    ap.add_argument("--wave_frames", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--start_frame", type=int, default=200)
    ap.add_argument("--hold_seconds", type=float, default=3.0,
                    help="Static hold on the final formation, in seconds.")
    ap.add_argument("--cam_cycle_seconds", type=float, default=35.0,
                    help="v6 long-form camera: length of one establish->dolly->"
                         "sweep->crane cycle. Clips long enough for >=~1.5 cycles "
                         "tile this arc (alternating sweep direction) instead of "
                         "the single 25s arc, so a multi-minute routine stays "
                         "dynamic. Short clips fall back to the single arc. <=0 "
                         "forces the single arc.")
    ap.add_argument("--track_centroid", type=int, default=1,
                    help="1 = camera lookat x/y follows the troupe's smoothed XY "
                         "wander (keeps the whole group framed when the dance "
                         "drifts, e.g. miku). 0 = fixed keyframed lookat.")
    ap.add_argument("--x2_spread", type=float, default=1.0,
                    help="Lateral |x| of each front-row X2 lead dancer. Raise to "
                         "spread the pair outward (e.g. 1.25 to de-crowd the "
                         "center where a front X2 stacks under a back-row robot).")
    args = ap.parse_args()

    # Camera looks toward +y, so more-negative y is nearer the camera (front).
    if args.layout == "v6":
        # 10-robot rows-of-4. Back row = the 4 tallest (h2 1.75, kuavo 1.62,
        # tienkung 1.61, h1 1.57) with the two long-armed ones (h2, h1) parked at
        # the row ends so they never reach into a neighbour. Middle row = the
        # shorter 4 (pm01, g1, g1, noetix_n2). Two Lingxi X2 lead the front centre.
        # Bigger robots sit in the back so the tiered heights all read.
        # Middle row keeps the short Noetix N2 (0.99 m) OFF the far-right edge —
        # pairing it under the near-black H1 made the right column read as
        # detached/weak. Noetix now sits interior (+1.2) where a full-size G1
        # anchors the right edge instead.
        back_row =   ["h2_ccrp", "kuavo_ccrp", "tienkung_ccrp", "unitree_h1_ccrp"]
        middle_row = ["unitree_g1", "pm01_ccrp", "noetix_n2_ccrp", "unitree_g1"]
        xs = [-3.6, -1.2, 1.2, 3.6]          # 2.4 m lateral spacing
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
        cam_keys = CAM_KEYS_V6
    else:
        # v4 roster: back row [G1, Unitree H1, Tienkung, G1] at y=0; two AgiBot
        # Lingxi X2 as the lead pair, centered front at y=-2.4.
        back_row = ["unitree_g1", "unitree_h1_ccrp", "tienkung_ccrp", "unitree_g1"]
        x_spacing = 2.4
        x0 = -(3 * x_spacing) / 2.0
        layout = []
        for col, rt in enumerate(back_row):
            layout.append({"robot_type": rt, "prefix": f"b{col}_",
                           "pos": np.array([x0 + col * x_spacing, 0.0, 0.0]),
                           "col": col})
        for i, (x, col) in enumerate([(-args.x2_spread, 1), (args.x2_spread, 2)]):
            layout.append({"robot_type": "agibot_x2", "prefix": f"x2{i}_",
                           "pos": np.array([x, -2.4, 0.0]), "col": col})
        cam_keys = CAM_KEYS

    print(f"[v5] building stage scene ({args.layout}) with {len(layout)} robots")
    model, data, slices = build_scene(layout)
    print(f"[v5] nq={model.nq} nv={model.nv}")

    used_types = {cfg["robot_type"] for cfg in layout}
    pkl_for = {
        "unitree_g1":      args.g1_pkl,
        "agibot_x2":       args.x2_pkl,
        "unitree_h1_ccrp": args.h1_pkl,
        "tienkung_ccrp":   args.tienkung_pkl,
        "kuavo_ccrp":      args.kuavo_pkl,
        "pm01_ccrp":       args.pm01_pkl,
        "noetix_n2_ccrp":  args.noetix_n2_pkl,
        "h2_ccrp":         args.h2_pkl,
    }
    motions = {t: load_pkl(pkl_for[t]) for t in used_types}

    # Normalise XY origin per motion so the dancer stays around its grid slot;
    # keep Z (height) unchanged.
    def xy_origin(motion, s):
        p = motion["root_pos"][s].copy()
        p[2] = 0.0
        return p

    origins = {k: xy_origin(m, args.start_frame) for k, m in motions.items()}
    total_src = min(len(m["dof_pos"]) for m in motions.values())
    max_phase = args.wave_frames * 3
    n_out = min(args.num_frames, total_src - args.start_frame - max_phase)
    hold_frames = int(round(args.hold_seconds * args.fps))
    print(f"[v5] Rendering {n_out} animated frames + {hold_frames} hold frames "
          f"@ {args.fps}fps -> {args.output}")

    # v6 long-form camera: for clips long enough, tile the phased cycle arc.
    if args.layout == "v6":
        cam_keys = build_cam_cycle_keys(n_out, args.fps, args.cam_cycle_seconds)
        n_cyc = (len(cam_keys) - 1) // len(CAM_CYCLE_TEMPLATE)
        print(f"[v5] camera: {'single arc' if cam_keys is CAM_KEYS_V6 else f'{n_cyc}-cycle phased arc (cycle~{args.cam_cycle_seconds}s)'}, "
              f"{len(cam_keys)} keys, azimuth bounded [70,112]")

    # Troupe XY drift per animated frame: mean over the 10 instances of each
    # robot's displacement from its start-frame origin (== how far the whole
    # group has wandered from its grid). Smoothed so the camera glides rather
    # than jitters. The camera lookat x/y is offset by this so the group stays
    # framed even when the choreography travels (miku wanders ~1 m).
    if args.track_centroid:
        disp = np.zeros((n_out, 2))
        for cfg in layout:
            m = motions[cfg["robot_type"]]
            base = m["root_pos"][args.start_frame][:2]
            seg = m["root_pos"][args.start_frame:args.start_frame + n_out, :2] - base
            disp += seg
        disp /= len(layout)
        k = min(21, n_out if n_out % 2 else n_out - 1)  # odd window for centered smoothing
        k = max(k, 1)
        pad = k // 2
        kernel = np.ones(k) / k
        drift = np.empty_like(disp)
        for c in range(2):
            padded = np.pad(disp[:, c], (pad, pad), mode="edge")
            drift[:, c] = np.convolve(padded, kernel, mode="valid")[:n_out]
    else:
        drift = np.zeros((n_out, 2))

    cam = mj.MjvCamera()

    def set_pose(t):
        """Write qpos for animated-segment frame index t (0..n_out-1)."""
        for cfg, (qs, qe) in zip(layout, slices):
            phase = cfg["col"] * args.wave_frames
            src_i = args.start_frame + t + phase
            motion = motions[cfg["robot_type"]]
            origin = origins[cfg["robot_type"]]
            root_pos = motion["root_pos"][src_i].copy() - origin
            r = motion["root_rot"][src_i]
            root_rot = np.array([r[3], r[0], r[1], r[2]])
            dof = motion["dof_pos"][src_i]
            root_pos_world = root_pos + cfg["pos"]
            n_dof = qe - qs - 7
            data.qpos[qs:qs + 3] = root_pos_world
            data.qpos[qs + 3:qs + 7] = root_rot
            data.qpos[qs + 7:qs + 7 + n_dof] = dof[:n_dof]

    def apply_cam(f, t):
        lookat, dist, az, el = sample_camera(f, cam_keys)
        ti = min(max(t, 0), n_out - 1)
        lookat[0] += drift[ti, 0]
        lookat[1] += drift[ti, 1]
        cam.lookat = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el

    renderer = mj.Renderer(model, height=args.height, width=args.width)
    writer = imageio.get_writer(args.output, fps=args.fps, quality=8,
                                macro_block_size=None)

    for t in range(n_out):
        set_pose(t)
        apply_cam(t / max(n_out - 1, 1), t)
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())
        if (t + 1) % 60 == 0:
            print(f"[v5] frame {t + 1}/{n_out}")

    # Clean hold on the final formation: freeze the last pose + final camera.
    if hold_frames > 0:
        set_pose(n_out - 1)
        apply_cam(1.0, n_out - 1)
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        last = renderer.render()
        for _ in range(hold_frames):
            writer.append_data(last)

    writer.close()
    print(f"[v5] DONE: {args.output}")


if __name__ == "__main__":
    main()
