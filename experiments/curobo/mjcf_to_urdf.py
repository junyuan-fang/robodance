"""MJCF -> URDF converter for the 3 MJCF-only fleet robots (kuavo, noetix_n2,
limx_oli) per notes/fleet_config_audit.md Tier 2. These robots have per-link
STL meshes on disk but no URDF kinematic-tree file, so RobotBuilder (which
needs a URDF + per-link meshes) can't run on them directly.

APPROACH (why this is FK-safe, verified before writing):
  - We compile the SAME GMR MJCF the metrics/FK-reference pipeline uses
    (benchmark/metrics.py's ROSTER model, e.g. noetix_n2_ccrp/mjcf/n2_18dof.xml)
    with `mujoco`, and read the kinematic tree straight out of the compiled
    model. So the generated URDF is kinematically identical to the MJCF by
    construction -- the MuJoCo-FK cross-check (validate_fleet_fk.py) will
    compare cuRobo-FK-of-this-URDF against MuJoCo-FK-of-the-same-MJCF and must
    match to fp noise, exactly as it does for the tier-1 robots.
  - VERIFIED PRECONDITION (curobo/check_jntpos.py this session): all 3 robots
    have max|jnt_pos| == 0 and at most ONE joint per body (besides the free
    root). That means each MJCF body frame == its URDF link frame (joint origin
    = body pos/quat, joint axis = jnt_axis, no intra-body joint offset to
    reconcile) -- the one case where MJCF->URDF is a clean 1:1 tree copy and
    link frames (hence tool-frame FK positions) coincide with MJCF body frames.
    DO NOT reuse this converter on a robot with nonzero jnt_pos or multi-joint
    bodies without revisiting that assumption.

Closed-loop parallel linkages (limx_oli's achilles/waist rods) appear in the
MJCF tree as fixed (jointless) child bodies + <equality> constraints; the tree
copy keeps them as fixed URDF links (their equality constraints are dropped --
irrelevant to FK of the tracked serial chains and to sphere collision, and
limx_oli's B1 self-collision baseline is ~0.2%, so no spurious-overlap risk).

Mesh filenames are written as ABSOLUTE paths (RobotBuilder's join_path treats
an absolute path2 as authoritative, so asset_path is then irrelevant).

Run (gmr env, needs mujoco):
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/curobo/mjcf_to_urdf.py --robot noetix_n2
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark"))
import metrics as M  # noqa: E402
import mujoco as mj  # noqa: E402

# ROSTER model_key -> the MJCF path (resolved the SAME way metrics.load_model does)
from general_motion_retargeting import params as GMR_PARAMS  # noqa: E402

MJCF_ONLY = {
    "kuavo": "kuavo_ccrp",
    "noetix_n2": "noetix_n2_ccrp",
    "limx_oli": "limx_oli_ccrp",
}
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_configs", "urdf_from_mjcf")


def _fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def quat_wxyz_to_rpy(q):
    # mujoco quat is wxyz; scipy wants xyzw; URDF rpy == extrinsic 'xyz' euler
    xyzw = [q[1], q[2], q[3], q[0]]
    return Rotation.from_quat(xyzw).as_euler("xyz")


def parse_mesh_assets(mjcf_path):
    """Return {mesh_name: (abs_stl_path, scale3)} by parsing the MJCF asset
    block + compiler meshdir (resolved relative to the mjcf file's dir)."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "") if comp is not None else ""
    base = os.path.dirname(os.path.abspath(mjcf_path))
    mesh_root = os.path.normpath(os.path.join(base, meshdir))
    out = {}
    for asset in root.iter("mesh"):
        name = asset.get("name")
        f = asset.get("file")
        if f is None:
            continue
        if name is None:
            name = os.path.splitext(os.path.basename(f))[0]
        scale = asset.get("scale", "1 1 1")
        scale3 = [float(x) for x in scale.split()]
        out[name] = (os.path.normpath(os.path.join(mesh_root, f)), scale3)
    return out


def convert(robot_key):
    model_key = MJCF_ONLY[robot_key]
    mjcf_path = str(GMR_PARAMS.ROBOT_XML_DICT[model_key])
    print(f"[{robot_key}] MJCF = {mjcf_path}")
    mesh_assets = parse_mesh_assets(mjcf_path)
    m = M.load_model(model_key)

    urdf = ET.Element("robot", {"name": robot_key})

    # Root body (id 1, MuJoCo body 0 == 'world'); its free 'root' joint is dropped
    # (the floating base is added later as a virtual chain by build_robot_config).
    for b in range(1, m.nbody):
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b)
        link = ET.SubElement(urdf, "link", {"name": bname})

        # --- inertial (from compiled model principal inertia at ipos/iquat) ---
        mass = float(m.body_mass[b])
        if mass > 0:
            inertial = ET.SubElement(link, "inertial")
            ipos = m.body_ipos[b]
            irpy = quat_wxyz_to_rpy(m.body_iquat[b])
            ET.SubElement(inertial, "origin", {"xyz": _fmt(ipos), "rpy": _fmt(irpy)})
            ET.SubElement(inertial, "mass", {"value": f"{mass:.9g}"})
            # principal (diagonal) inertia in the iquat frame
            di = m.body_inertia[b]
            ET.SubElement(inertial, "inertia", {
                "ixx": f"{di[0]:.9g}", "iyy": f"{di[1]:.9g}", "izz": f"{di[2]:.9g}",
                "ixy": "0", "ixz": "0", "iyz": "0"})

        # --- mesh geoms -> visual + collision ---
        g0 = m.body_geomadr[b]
        for gi in range(g0, g0 + m.body_geomnum[b]):
            if m.geom_type[gi] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mesh_id = m.geom_dataid[gi]
            mesh_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mesh_id)
            if mesh_name not in mesh_assets:
                print(f"[{robot_key}] [WARN] mesh '{mesh_name}' not in asset map, skipping geom")
                continue
            stl, scale3 = mesh_assets[mesh_name]
            gpos = m.geom_pos[gi]
            grpy = quat_wxyz_to_rpy(m.geom_quat[gi])
            for tag in ("visual", "collision"):
                el = ET.SubElement(link, tag)
                ET.SubElement(el, "origin", {"xyz": _fmt(gpos), "rpy": _fmt(grpy)})
                geom = ET.SubElement(el, "geometry")
                ET.SubElement(geom, "mesh", {"filename": stl, "scale": _fmt(scale3)})

    # --- joints (one per non-root body) ---
    n_act = 0
    for b in range(1, m.nbody):
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b)
        pname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.body_parentid[b])
        if m.body_parentid[b] == 0:
            # child of world == the real root body; no tree joint (floating base
            # is overlaid later). Skip -- it becomes the URDF root link.
            continue
        origin = {"xyz": _fmt(m.body_pos[b]), "rpy": _fmt(quat_wxyz_to_rpy(m.body_quat[b]))}
        njnt = m.body_jntnum[b]
        if njnt == 0:
            j = ET.SubElement(urdf, "joint", {"name": f"{bname}_fixed", "type": "fixed"})
            ET.SubElement(j, "origin", origin)
            ET.SubElement(j, "parent", {"link": pname})
            ET.SubElement(j, "child", {"link": bname})
            continue
        jadr = m.body_jntadr[b]
        jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, jadr)
        jtype = m.jnt_type[jadr]
        if jtype == mj.mjtJoint.mjJNT_HINGE:
            utype = "revolute"
        elif jtype == mj.mjtJoint.mjJNT_SLIDE:
            utype = "prismatic"
        else:
            raise RuntimeError(f"{robot_key}: body {bname} joint {jname} unsupported type {jtype}")
        j = ET.SubElement(urdf, "joint", {"name": jname, "type": utype})
        ET.SubElement(j, "origin", origin)
        ET.SubElement(j, "parent", {"link": pname})
        ET.SubElement(j, "child", {"link": bname})
        ET.SubElement(j, "axis", {"xyz": _fmt(m.jnt_axis[jadr])})
        if m.jnt_limited[jadr]:
            lo, hi = m.jnt_range[jadr]
        else:
            lo, hi = -3.14159, 3.14159
        ET.SubElement(j, "limit", {"lower": f"{lo:.6g}", "upper": f"{hi:.6g}",
                                    "effort": "100", "velocity": "10"})
        n_act += 1

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{robot_key}.urdf")
    ET.indent(urdf, space="  ")
    ET.ElementTree(urdf).write(out_path, encoding="unicode", xml_declaration=False)
    root_body = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, 1)
    print(f"[{robot_key}] wrote {out_path}: {m.nbody-1} links, {n_act} actuated joints, "
          f"root link = '{root_body}'")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=list(MJCF_ONLY) + ["all"])
    args = ap.parse_args()
    robots = list(MJCF_ONLY) if args.robot == "all" else [args.robot]
    for r in robots:
        convert(r)


if __name__ == "__main__":
    main()
