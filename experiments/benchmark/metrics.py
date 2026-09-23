"""Baseline pain quantification for per-frame-IK retargeted motions (step 0).

For each (robot, dance) pkl, computes:
  - foot skating: horizontal foot speed while that foot is in contact
      * skate_cm_s   : mean horizontal speed (cm/s) over contact frames
      * skate_m_min  : accumulated skate distance per minute of motion
  - jerk: mean |d^3 q / dt^3| over actuated dofs (rad/s^3), central finite diff
  - root jerk: mean |d^3 root_pos / dt^3| (m/s^3)
  - self-collision: fraction of frames with >=1 penetrating self-contact
      (contacts involving a plane geom are excluded; robots whose model has
       no enabled self-collision pairs are flagged)

Feet are auto-detected with a kinematic-tree-based, name-aware detector (see
`find_leg_chains` / `pick_foot_in_chain` below): we walk the MJCF body tree
from the floating-base root, find the two leg chains by looking for the
shallowest body per branch whose name contains "hip" or "leg" (skipping
decorative "*sphere" marker bodies), then within each confirmed leg subtree
pick the most foot-specific body by name tier ("foot_end" > "foot" > "toe" >
"ankle"). This is structural (anchored to the leg kinematic chain), not a
per-frame min-z pick, so it cannot be fooled by a transiently-low non-foot
body (e.g. a hand or the waist during a roll/kick) the way the old "two
lowest-mean-z bodies" heuristic could. If a robot's naming doesn't yield
exactly two leg chains (or a chain has no foot-tier match), we fall back to
the old lowest-mean-z heuristic and print a loud warning -- this is meant to
be rare and auditable, not a silent default. After picking, a sanity check
verifies each picked foot actually gets near the clip's lowest observed body
height for a minimum fraction of frames; failures are recorded, not hidden.

Contact for skating = foot z below its own 5th percentile + 2 cm.

Usage:
  MUJOCO_GL=egl python metrics.py --dance kemusan_flashmob \
      --out ../results/baseline_v0/metrics_kemusan_flashmob.json

Also provides a standalone keypoint TRACKING-ERROR metric (fidelity axis of
the paper's Pareto plot: candidate trajectory vs a reference/target
trajectory for the same robot -- see `tracking_error` / `tracking_main`
below and `notes/tracking_error_metric.md` for the full definition). CLI:

  MUJOCO_GL=egl python metrics.py tracking --robot unitree_g1 \
      --candidate results/wp2_v0/g1_lafan_walk1_wp2_main_*.pkl \
      --reference /home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl \
      --out results/wp2_v0/tracking_walk1.json
"""
import argparse
import json
import os
import pickle
import time

import mujoco as mj
import numpy as np

GMR = "/home/xinmiao/code/GMR"

# robot_type -> (model key in ROBOT_XML_DICT, pkl name pattern)
ROSTER = {
    "unitree_g1":      ("unitree_g1",      "g1_{d}_stage"),
    "agibot_x2":       ("agibot_x2",       "x2_{d}"),
    "unitree_h1":      ("unitree_h1_ccrp", "h1_{d}"),
    "tienkung":        ("tienkung_ccrp",   "tienkung_{d}"),
    "kuavo":           ("kuavo_ccrp",      "kuavo_{d}"),
    "pm01":            ("pm01_ccrp",       "pm01_{d}"),
    "noetix_n2":       ("noetix_n2_ccrp",  "noetix_n2_{d}"),
    "unitree_h2":      ("h2_ccrp",         "h2_{d}"),
    "booster_t1":      ("booster_t1_ccrp", "booster_t1_{d}"),
    "limx_oli":        ("limx_oli_ccrp",   "limx_oli_{d}"),
    "pnd_adam":        ("pnd_adam_ccrp",   "pnd_adam_{d}"),
    "unitree_h1_2":    ("h1_2_ccrp",       "h1_2_{d}"),
}

FPS = 30.0
DT = 1.0 / FPS
CONTACT_MARGIN = 0.02  # m above per-foot 5th-percentile height


def load_model(model_key):
    from general_motion_retargeting import ROBOT_XML_DICT
    xml = str(ROBOT_XML_DICT[model_key])
    cwd = os.getcwd()
    os.chdir(os.path.dirname(xml))
    try:
        model = mj.MjModel.from_xml_path(xml)
    finally:
        os.chdir(cwd)
    return model


def set_pose(model, data, mot, f):
    q = mot["root_rot"][f]
    nd = model.nq - 7
    data.qpos[:3] = mot["root_pos"][f]
    data.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    data.qpos[7:7 + nd] = mot["dof_pos"][f][:nd]
    mj.mj_forward(model, data)


def body_world_traj(model, data, mot, body_ids, stride=1):
    n = len(mot["dof_pos"])
    frames = range(0, n, stride)
    out = np.zeros((len(frames), len(body_ids), 3))
    ncon_self = np.zeros(len(frames), dtype=int)
    plane_geoms = set(np.nonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)[0])
    for i, f in enumerate(frames):
        set_pose(model, data, mot, f)
        for j, b in enumerate(body_ids):
            out[i, j] = data.xpos[b]
        c = 0
        for k in range(data.ncon):
            con = data.contact[k]
            if con.geom1 in plane_geoms or con.geom2 in plane_geoms:
                continue
            if con.dist < 0:
                c += 1
        ncon_self[i] = c
    return out, ncon_self


# --- structural (kinematic-tree) foot detector -----------------------------
#
# Keywords are matched as case-insensitive substrings against body names.
# "sphere" is excluded from the leg-root match because every robot in this
# fleet has decorative zero-mass marker bodies named things like
# "hips_sphere" / "left_hip_sphere" (a sibling or descendant of the real hip
# chain, added by the ccrp toolkit, presumably as an IK/visualization
# anchor) that would otherwise falsely match "hip" as a THIRD leg root.
LEG_ROOT_KEYWORDS = ("hip", "leg")
LEG_ROOT_EXCLUDE = ("sphere",)
FOOT_KEYWORD_TIERS = ("foot_end", "foot", "toe", "ankle")

SANITY_NEAR_FLOOR_MARGIN_M = 0.08  # how close to the assumed floor counts as
                                    # "near the ground"
SANITY_MIN_FRAC = 0.03             # picked foot must get this close on at
                                    # least this fraction of frames


def _body_children_map(model):
    children = {}
    for b in range(model.nbody):
        if b == 0:
            continue
        children.setdefault(int(model.body_parentid[b]), []).append(b)
    return children


def _body_name(model, b):
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or f"body{b}"


def _body_depth(model, b):
    d = 0
    while b != 0:
        b = int(model.body_parentid[b])
        d += 1
    return d


def _find_root_body(model, children):
    roots = children.get(0, [])
    if not roots:
        return None
    if len(roots) == 1:
        return roots[0]

    def subtree_size(b):
        size = 1
        for c in children.get(b, []):
            size += subtree_size(c)
        return size

    return max(roots, key=subtree_size)


def find_leg_chains(model):
    """Find the two leg kinematic chains by walking the body tree from the
    floating-base root and, on each branch, stopping at the shallowest body
    whose name contains a leg-root keyword ("hip"/"leg", excluding decorative
    "*sphere" markers). Returns a list of (leg_root_id, [subtree_body_ids]);
    a healthy bipedal model should yield exactly 2 entries."""
    children = _body_children_map(model)
    root = _find_root_body(model, children)
    if root is None:
        return []

    leg_roots = []

    def dfs(b):
        name = _body_name(model, b).lower()
        if any(k in name for k in LEG_ROOT_KEYWORDS) and not any(
                x in name for x in LEG_ROOT_EXCLUDE):
            leg_roots.append(b)
            return
        for c in children.get(b, []):
            dfs(c)

    for c in children.get(root, []):
        dfs(c)

    chains = []
    for lr in leg_roots:
        subtree, stack = [], [lr]
        while stack:
            b = stack.pop()
            subtree.append(b)
            stack.extend(children.get(b, []))
        chains.append((lr, subtree))
    return chains


def pick_foot_in_chain(model, subtree):
    """Within a confirmed leg-chain subtree, pick the most foot-specific
    body by name tier. Falls back to a collision-geom / depth tie-break if a
    tier matches more than one body; returns None if nothing in any tier
    matches (caller should fall back to the z-height heuristic)."""
    names = {b: _body_name(model, b).lower() for b in subtree}
    for kw in FOOT_KEYWORD_TIERS:
        cands = [b for b in subtree if kw in names[b]]
        if not cands:
            continue
        if len(cands) == 1:
            return cands[0]
        with_geom = [b for b in cands if model.body_geomnum[b] > 0]
        pool = with_geom if with_geom else cands
        return max(pool, key=lambda b: _body_depth(model, b))
    return None


def detect_feet_structural(model):
    """Structural detector: returns (feet_ids, feet_names) or None if the
    model's naming doesn't yield exactly two clean leg-chain foot picks."""
    chains = find_leg_chains(model)
    if len(chains) != 2:
        return None
    feet = []
    for _, subtree in chains:
        f = pick_foot_in_chain(model, subtree)
        if f is None:
            return None
        feet.append(f)
    if feet[0] == feet[1]:
        return None
    names = [_body_name(model, b) for b in feet]
    return feet, names


def detect_feet_zheight(model, data, mot):
    """Legacy fallback: two lowest-mean-z bodies over a coarse pass, with a
    same-side filter. Known-unreliable on acrobatic clips (can pick a
    transiently-low non-foot body) -- only used when structural detection
    fails, and always accompanied by a loud warning + method tag."""
    n = len(mot["dof_pos"])
    sample = range(0, n, max(1, n // 60))
    sums = np.zeros(model.nbody)
    for f in sample:
        set_pose(model, data, mot, f)
        sums += data.xpos[:, 2]
    means = sums / len(list(sample))
    # lateral (y) mean per body, to avoid picking two bodies of the SAME foot
    ys = np.zeros(model.nbody)
    for f in sample:
        set_pose(model, data, mot, f)
        ys += data.xpos[:, 1]
    ys /= len(list(sample))
    order = [b for b in np.argsort(means) if b != 0]  # skip world
    feet = [int(order[0])]
    for b in order[1:]:
        if abs(ys[b] - ys[feet[0]]) > 0.05:  # other side of the body
            feet.append(int(b))
            break
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in feet]
    return feet, names


def geom_low_z(model, data, g):
    """Lowest world-z point of a collision geom, computed exactly per geom
    type (not a bounding-sphere approximation). Started from GMR's
    `scripts/prep_web_dance.py::geom_low_z` (sphere/mesh cases, used there
    for unitree_g1's foot grounding correction) and extended to
    capsule/cylinder/box, which turn out to be the dominant collision-geom
    types on most OTHER robots' leg chains (hip/knee/shin links). The
    original's sphere-bounding-radius fallback (`c[2] - geom_rbound[g]`) is
    only exact for spheres; for a capsule/cylinder/box lying roughly
    horizontal (e.g. a thigh or shin link) it drastically over-estimates how
    far the geom extends downward, which was producing spurious "foot never
    reaches the floor" warnings for most of the fleet during dev of this
    detector."""
    t = model.geom_type[g]
    c = data.geom_xpos[g]
    Rm = data.geom_xmat[g].reshape(3, 3)
    sz = model.geom_size[g]
    if t == mj.mjtGeom.mjGEOM_SPHERE:
        return float(c[2] - sz[0])
    if t == mj.mjtGeom.mjGEOM_MESH:
        did = model.geom_dataid[g]
        vadr, vnum = model.mesh_vertadr[did], model.mesh_vertnum[did]
        V = model.mesh_vert[vadr:vadr + vnum]
        return float(((V @ Rm.T) + c)[:, 2].min())
    if t == mj.mjtGeom.mjGEOM_CAPSULE:
        # Minkowski sum of a segment and a ball of radius `radius`: lowest
        # z is exactly (lowest endpoint z) - radius, for ANY orientation.
        radius, halflen = sz[0], sz[1]
        axis = Rm[:, 2]
        e1z, e2z = (c + halflen * axis)[2], (c - halflen * axis)[2]
        return float(min(e1z, e2z) - radius)
    if t == mj.mjtGeom.mjGEOM_CYLINDER:
        # Flat disk caps (no hemispheres): lowest point on a tilted disk of
        # radius r with normal `axis` dips r*sqrt(1-axis_z^2) below its center.
        radius, halflen = sz[0], sz[1]
        axis = Rm[:, 2]
        rim_drop = radius * float(np.sqrt(max(0.0, 1.0 - axis[2] ** 2)))
        e1z, e2z = (c + halflen * axis)[2], (c - halflen * axis)[2]
        return float(min(e1z, e2z) - rim_drop)
    if t == mj.mjtGeom.mjGEOM_BOX:
        hx, hy, hz = sz[0], sz[1], sz[2]
        corners = np.array([[sx * hx, sy * hy, szc * hz]
                             for sx in (-1, 1) for sy in (-1, 1) for szc in (-1, 1)])
        world = corners @ Rm.T + c
        return float(world[:, 2].min())
    # ellipsoid / other rare types: bounding-sphere approximation
    return float(c[2] - model.geom_rbound[g])


def estimate_floor_z(model, data, mot, feet_ids):
    """Empirical, per-robot floor estimate: the lowest point any collision
    geom belonging to EITHER leg's kinematic chain reaches over a coarse
    pass of the clip. This is deliberately geometry-aware rather than a flat
    "assume world z=0" -- a picked foot BODY's own origin (what skate/xpos
    tracking uses) can legitimately sit several cm above its own collision
    mesh's lowest vertex (e.g. unitree_g1's `*_toe_link` is a zero-geom
    marker body a few cm above the `*_ankle_roll_link` mesh that actually
    contacts the ground), so comparing body-origin z against an assumed
    absolute floor produces false "suspicious pick" warnings for otherwise
    correct structural picks. Falls back to a flat 0.0 if the model has no
    leg-chain geoms to sample (should not happen in practice)."""
    chains = find_leg_chains(model)
    leg_body_ids = set()
    for _, subtree in chains:
        leg_body_ids.update(subtree)
    if not leg_body_ids:
        leg_body_ids = set(feet_ids)
    leg_geoms = [g for g in range(model.ngeom)
                 if model.geom_bodyid[g] in leg_body_ids
                 and model.geom_type[g] != mj.mjtGeom.mjGEOM_PLANE]
    if not leg_geoms:
        return 0.0
    n = len(mot["dof_pos"])
    sample = range(0, n, max(1, n // 300))
    lows = []
    for f in sample:
        set_pose(model, data, mot, f)
        for g in leg_geoms:
            lows.append(geom_low_z(model, data, g))
    if not lows:
        return 0.0
    # 2nd percentile, not the raw min: a per-frame-IK clip can have a rare
    # single-frame ground-penetration glitch (exactly the kind of artifact
    # this whole benchmark exists to quantify) that would otherwise drag a
    # min-based floor estimate down and make every OTHER, normal frame look
    # "suspiciously high" by comparison.
    return float(np.percentile(lows, 2))


def sanity_check_feet(model, data, mot, feet_ids, traj, feet_names, label="?"):
    """Independent check that the picked bodies actually reach near the
    (geometry-estimated, not assumed) floor on a real fraction of frames --
    the per-frame z comes from the SAME full-resolution (stride=1)
    trajectory `body_world_traj` already produced for the skate calculation,
    so short stance phases can't be aliased away by coarse sampling. Does
    not trust the pick silently -- returns a list of warning strings (empty
    if clean) so callers can surface failures instead of hiding them."""
    floor_z = estimate_floor_z(model, data, mot, feet_ids)
    warnings = []
    for j, name in enumerate(feet_names):
        z = traj[:, j, 2]
        frac_near_floor = float((z < floor_z + SANITY_NEAR_FLOOR_MARGIN_M).mean())
        if frac_near_floor < SANITY_MIN_FRAC:
            w = (f"foot '{name}' only reaches within "
                 f"{SANITY_NEAR_FLOOR_MARGIN_M*100:.0f}cm of the estimated "
                 f"leg-chain floor (z={floor_z:.3f}) on {frac_near_floor*100:.1f}% "
                 f"of frames (< {SANITY_MIN_FRAC*100:.0f}% threshold) -- "
                 f"suspicious pick or an ungrounded/airborne clip")
            warnings.append(w)
            print(f"[WARN] {label}: {w}", flush=True)
    return warnings, floor_z


def detect_feet(model, data, mot, label="?"):
    """Pick two foot bodies: structural kinematic-tree detector first,
    z-height heuristic as a loud, auditable fallback. The ground-truthing
    sanity check runs separately in `analyze()` once the full-resolution
    trajectory is available (see `sanity_check_feet`)."""
    result = detect_feet_structural(model)
    if result is not None:
        feet, names = result
        return feet, names, "structural"

    print(f"[WARN] {label}: structural leg-chain foot detection FAILED "
          f"(model naming didn't yield exactly two clean leg-chain foot "
          f"picks) -- falling back to the z-height heuristic. This pick "
          f"is less reliable; verify 'foot_bodies' before trusting "
          f"skate numbers for this row.", flush=True)
    feet, names = detect_feet_zheight(model, data, mot)
    return feet, names, "fallback_zheight"


def analyze(robot, model_key, pkl_path):
    mot = pickle.load(open(pkl_path, "rb"))
    model = load_model(model_key)
    data = mj.MjData(model)
    n = len(mot["dof_pos"])

    label = f"{robot}:{os.path.basename(pkl_path)}"
    feet_ids, feet_names, foot_method = detect_feet(model, data, mot, label=label)
    traj, ncon_self = body_world_traj(model, data, mot, feet_ids)
    foot_warnings, floor_z = sanity_check_feet(
        model, data, mot, feet_ids, traj, feet_names, label=label)

    # --- foot skating ---
    skate_speeds, skate_dist = [], 0.0
    for j in range(len(feet_ids)):
        z = traj[:, j, 2]
        thresh = np.percentile(z, 5) + CONTACT_MARGIN
        contact = z < thresh
        vxy = np.linalg.norm(np.diff(traj[:, j, :2], axis=0), axis=1) / DT
        in_contact = contact[:-1] & contact[1:]
        if in_contact.any():
            skate_speeds.append(vxy[in_contact])
            skate_dist += float(vxy[in_contact].sum() * DT)
    skate_cm_s = float(np.concatenate(skate_speeds).mean() * 100) if skate_speeds else 0.0
    skate_m_min = skate_dist / (n / FPS) * 60.0

    # --- jerk (dofs) ---
    qd = np.asarray(mot["dof_pos"], dtype=np.float64)
    jerk = np.abs(np.diff(qd, n=3, axis=0)) / DT ** 3
    jerk_mean = float(jerk.mean())
    rp = np.asarray(mot["root_pos"], dtype=np.float64)
    root_jerk = float(np.abs(np.diff(rp, n=3, axis=0)).mean() / DT ** 3)

    # --- self-collision ---
    coll_frames = float((ncon_self > 0).mean())
    # does the model have ANY potentially colliding non-plane geom pair?
    con_enabled = bool(((model.geom_contype != 0) & (model.geom_conaffinity != 0)
                        & (model.geom_type != mj.mjtGeom.mjGEOM_PLANE)).sum() >= 2)

    return {
        "robot": robot,
        "frames": n,
        "foot_bodies": feet_names,
        "foot_detection_method": foot_method,
        "foot_sanity_warnings": foot_warnings,
        "floor_z_assumed": round(floor_z, 4),
        "skate_cm_s": round(skate_cm_s, 2),
        "skate_m_min": round(skate_m_min, 3),
        "jerk_mean_rad_s3": round(jerk_mean, 1),
        "root_jerk_m_s3": round(root_jerk, 2),
        "selfcoll_frame_frac": round(coll_frames, 4),
        "has_selfcollision_pairs": con_enabled,
    }


# ---------------------------------------------------------------------------
# Keypoint tracking-error metric (fidelity axis of the Pareto plot)
# ---------------------------------------------------------------------------
#
# Compares a CANDIDATE trajectory pkl against a REFERENCE/target trajectory
# pkl for the SAME robot, both loaded with the same `mot` schema used
# everywhere else in this file (root_pos/root_rot xyzw/dof_pos, see
# `set_pose`). Both use cases the paper needs share one function:
#
#   (a) WP2 fidelity check: candidate = optimized pkl, reference = the
#       pre-optimization per-frame-IK pkl it was warm-started from and
#       optimized to track (e.g. GMR/outputs/g1_lafan_walk1_stage.pkl).
#       This measures fidelity to the OPTIMIZER'S OWN TARGET, which is
#       itself B1's FK rendition of the source motion -- NOT the original
#       human mocap. That is exactly what WP2 needs ("how much tracking did
#       we trade away for the consistency terms").
#   (b) Baseline-vs-ground-truth check (B1 vs B3 etc.): candidate = any
#       scored pkl, reference = "ground truth". IMPORTANT CAVEAT: the
#       original human mocap keypoints that fed GMR's IK retarget are NOT
#       currently wired into this metric. GMR retargets from BVH/SMPL-X
#       human keypoints (see ~/code/GMR/general_motion_retargeting/
#       motion_retarget.py and dancefleet/notes/datasets.md) via a
#       human-joint -> robot-body correspondence that lives inside the
#       retargeter, not in the pkl itself -- reusing it here would require
#       a nontrivial second FK pass over a DIFFERENT (human) skeleton and is
#       out of scope for this pass. FALLBACK USED HERE (document this in the
#       paper): treat the B1 per-frame-IK pkl's own FK output as "ground
#       truth" for this axis, since B1 is the common ancestor every other
#       baseline/ours derives from. This means the resulting Pareto x-axis
#       reads as "fidelity to the per-frame-IK baseline's rendition of the
#       motion", NOT "fidelity to the original human performance" -- a
#       narrower but still meaningful and honestly-labelable claim. Tracing
#       through to true human-mocap fidelity is flagged as future work, not
#       attempted here.
#
# Keypoint set: default is ALL bodies except decorative zero-mass marker
# bodies (name contains "sphere", reusing the same convention as
# `LEG_ROOT_EXCLUDE` above -- these are IK/visualization anchor bodies added
# by the ccrp toolkit, not real robot links). This is deliberately the
# "standard, no-per-robot-name-guessing" choice: it requires zero extra
# detector code (FK already computes every body's position for free) and
# generalizes to all 12 heterogeneous-fleet robots unchanged, unlike trying
# to name-detect "the wrists" the way `detect_feet` name-detects feet.
# For a DIRECT cross-check against WP2's own internal tracking number (which
# optimizes against a 5-body subset, see `curobo/spike_convergence.py`'s
# `TOOL_FRAMES`), pass that subset explicitly via `keypoints=` / `--keypoints`
# -- `G1_WP2_KEYPOINTS` below is that exact list for unitree_g1.
G1_WP2_KEYPOINTS = [
    "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
]
TRACKING_MARKER_EXCLUDE = ("sphere",)  # same decorative-anchor convention as LEG_ROOT_EXCLUDE


def resolve_body_ids(model, names):
    ids = []
    for nm in names:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, nm)
        if bid == -1:
            raise ValueError(f"tracking_error: body '{nm}' not found in model "
                              f"(check spelling / robot-specific link naming)")
        ids.append(bid)
    return ids


def list_trackable_bodies(model):
    """Default keypoint set: every body except world (id 0) and decorative
    marker bodies. See module-level comment above for rationale."""
    out = []
    for b in range(1, model.nbody):
        name = _body_name(model, b).lower()
        if any(x in name for x in TRACKING_MARKER_EXCLUDE):
            continue
        out.append(b)
    return out


def tracking_error(model, data, mot_candidate, mot_reference, keypoints=None):
    """Per-frame keypoint position error (cm) between a candidate trajectory
    and a reference/target trajectory, for the SAME robot MJCF model.

    Args:
      model, data: mujoco model/data for the robot both pkls were retargeted
        to (load with `load_model`, data = mj.MjData(model)).
      mot_candidate, mot_reference: pkl-loaded dicts with the standard
        root_pos/root_rot(xyzw)/dof_pos schema (see `set_pose`).
      keypoints: optional list of MJCF body names to restrict tracking to
        (e.g. `G1_WP2_KEYPOINTS` for a WP2-comparable number). Default
        (None): all bodies except decorative marker bodies, via
        `list_trackable_bodies` -- see module comment above.

    Returns a dict of summary stats (JSON-safe) PLUS a raw `err_cm` numpy
    array [n_frames_compared, n_keypoints] for Python callers (e.g. a future
    Pareto-sweep script) that want the full distribution, not just the
    summary. Stats (mean/p50/p95/max) are computed over the FULLY FLATTENED
    (frame, keypoint) error array -- matching how WP2's own ad hoc
    mean/max_track_err_mm were computed (mean/max over all (link, frame)
    pairs, not a per-frame average first) so the two numbers are directly
    comparable. If the two trajectories have different frame counts they are
    truncated to the shared prefix (a warning is printed and recorded).
    """
    n_c = len(mot_candidate["dof_pos"])
    n_r = len(mot_reference["dof_pos"])
    n = min(n_c, n_r)
    frame_mismatch = n_c != n_r
    if frame_mismatch:
        print(f"[WARN] tracking_error: frame count mismatch "
              f"(candidate={n_c}, reference={n_r}) -- truncating to the "
              f"shared {n}-frame prefix", flush=True)

    if keypoints is None:
        body_ids = list_trackable_bodies(model)
        names = [_body_name(model, b) for b in body_ids]
        keypoint_source = "all_bodies_minus_markers"
    else:
        body_ids = resolve_body_ids(model, keypoints)
        names = list(keypoints)
        keypoint_source = "explicit"

    pos_c = np.zeros((n, len(body_ids), 3))
    pos_r = np.zeros((n, len(body_ids), 3))
    for f in range(n):
        set_pose(model, data, mot_candidate, f)
        for j, b in enumerate(body_ids):
            pos_c[f, j] = data.xpos[b]
        set_pose(model, data, mot_reference, f)
        for j, b in enumerate(body_ids):
            pos_r[f, j] = data.xpos[b]

    err_cm = np.linalg.norm(pos_c - pos_r, axis=-1) * 100.0  # [n, K], cm
    flat = err_cm.reshape(-1)
    per_keypoint_mean_cm = {names[j]: float(err_cm[:, j].mean()) for j in range(len(body_ids))}

    return {
        "keypoints": names,
        "keypoint_source": keypoint_source,
        "n_keypoints": len(body_ids),
        "n_frames_compared": n,
        "candidate_frames": n_c,
        "reference_frames": n_r,
        "frame_count_mismatch": frame_mismatch,
        "mean_cm": float(flat.mean()),
        "p50_cm": float(np.percentile(flat, 50)),
        "p95_cm": float(np.percentile(flat, 95)),
        "max_cm": float(flat.max()),
        "per_keypoint_mean_cm": per_keypoint_mean_cm,
        "err_cm": err_cm,  # raw [n, K] array, NOT JSON-serializable -- strip before json.dump
    }


def tracking_main():
    """CLI entry point: `python metrics.py tracking --robot ... --candidate ...
    --reference ...`. See module comment above `tracking_error` for the two
    use cases and what "reference" means in each."""
    ap = argparse.ArgumentParser(
        description="Keypoint tracking-error metric: mean/p50/p95/max "
                     "per-frame keypoint position error (cm) between a "
                     "candidate trajectory pkl and a reference/target "
                     "trajectory pkl for the same robot.")
    ap.add_argument("--robot", required=True, choices=list(ROSTER.keys()),
                     help="ROSTER key used to resolve the MJCF model, e.g. unitree_g1")
    ap.add_argument("--candidate", required=True,
                     help="path to the candidate trajectory pkl (e.g. a WP2-optimized "
                          "pkl, or a B1/B3 baseline pkl)")
    ap.add_argument("--reference", required=True,
                     help="path to the reference/target trajectory pkl -- for WP2, "
                          "the pre-optimization IK pkl it was optimized from; for a "
                          "baseline comparison, B1's pkl (our ground-truth fallback, "
                          "see module comment above)")
    ap.add_argument("--keypoints", default=None,
                     help="comma-separated MJCF body names to restrict tracking to "
                          "(e.g. G1_WP2_KEYPOINTS: 'pelvis,left_wrist_yaw_link,"
                          "right_wrist_yaw_link,left_ankle_roll_link,"
                          "right_ankle_roll_link'). Default: all bodies minus "
                          "decorative markers.")
    ap.add_argument("--wp2-keypoints", action="store_true",
                     help="shortcut for --keypoints=<G1_WP2_KEYPOINTS>, for a direct "
                          "cross-check against WP2's own internal tracking number")
    ap.add_argument("--out", default=None, help="optional path to write result json")
    args = ap.parse_args()

    model_key, _ = ROSTER[args.robot]
    model = load_model(model_key)
    data = mj.MjData(model)

    mot_c = pickle.load(open(args.candidate, "rb"))
    mot_r = pickle.load(open(args.reference, "rb"))

    if args.wp2_keypoints:
        keypoints = G1_WP2_KEYPOINTS
    elif args.keypoints:
        keypoints = [s.strip() for s in args.keypoints.split(",")]
    else:
        keypoints = None

    result = tracking_error(model, data, mot_c, mot_r, keypoints=keypoints)
    result.pop("err_cm")  # not JSON-serializable; use the Python API for the raw array
    result["robot"] = args.robot
    result["candidate_pkl"] = args.candidate
    result["reference_pkl"] = args.reference
    result["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")

    print(json.dumps(result, indent=1, ensure_ascii=False))
    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1, ensure_ascii=False)
        print(f"[done] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dance", default="kemusan_flashmob")
    ap.add_argument("--out", required=True)
    # --- additive, non-breaking overrides for scoring pkls that live outside
    # GMR/outputs or don't follow the ROSTER's per-robot naming pattern (e.g.
    # the B3 Butterworth+foot-lock baseline's outputs_b3/ pkls). Both default
    # to the original behavior when omitted.
    ap.add_argument("--pkl-dir", default=os.path.join(GMR, "outputs"),
                     help="directory to look for pkls in (default: GMR/outputs)")
    ap.add_argument("--pkl-template", default=None,
                     help="optional filename override supporting {robot} and "
                          "{d} placeholders, e.g. '{robot}_{d}_b3' (no .pkl "
                          "suffix). Default: use ROSTER's per-robot pattern.")
    ap.add_argument("--baseline-label", default="mink per-frame IK pipeline (GMR/ccrp)",
                     help="label recorded in the output json's config.baseline field")
    args = ap.parse_args()

    rows, t0 = [], time.time()
    for robot, (model_key, pat) in ROSTER.items():
        if args.pkl_template:
            fname = args.pkl_template.format(robot=robot, d=args.dance) + ".pkl"
        else:
            fname = pat.format(d=args.dance) + ".pkl"
        pkl = os.path.join(args.pkl_dir, fname)
        if not os.path.exists(pkl):
            print(f"[skip] {robot}: {pkl} missing", flush=True)
            continue
        r = analyze(robot, model_key, pkl)
        rows.append(r)
        print(f"[ok] {robot}: skate {r['skate_cm_s']} cm/s | jerk {r['jerk_mean_rad_s3']} "
              f"| selfcoll {r['selfcoll_frame_frac']*100:.1f}% "
              f"(pairs={r['has_selfcollision_pairs']})", flush=True)

    out = {
        "dance": args.dance,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"fps": FPS, "contact_margin_m": CONTACT_MARGIN,
                   "baseline": args.baseline_label},
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} robots in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    import sys
    # Additive sub-command dispatch: `python metrics.py tracking ...` runs the
    # keypoint tracking-error CLI; anything else (including no args) keeps
    # the original artifact-metrics `main()` behavior unchanged.
    if len(sys.argv) > 1 and sys.argv[1] == "tracking":
        sys.argv.pop(1)
        tracking_main()
    else:
        main()
