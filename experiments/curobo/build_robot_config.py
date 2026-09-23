"""Build a cuRobo robot YAML config (spheres + self-collision matrix) from a
plain URDF, for the fleet-expansion robots (unitree_h1, pnd_adam, unitree_h2)
that don't ship a cuRobo config today (per notes/fleet_config_audit.md).

Uses `RobotBuilder` exactly per notes/curobo_api_assessment.md §2:
  fit_collision_spheres() -> compute_collision_matrix() -> build() -> save()

Key mechanical fact verified by reading curobo source before writing this
(curobo/_src/util/config_io.py::join_path -- "if path2 is absolute, path1 is
ignored"), so we do NOT need to copy URDFs/meshes into cuRobo's own
content/assets tree: `RobotBuilder(urdf_path=<abs path outside cuRobo's
assets root>, asset_path=<abs mesh dir>)` stores those as absolute paths,
`save()` writes them into the yml as absolute paths, and later
`MotionRetargeterCfg.create(robot=<abs path to our yml>)` resolves correctly
via the same absolute-path-wins join_path logic
(curobo/_src/solver/solver_core_cfg.py:231,
`resolve_config(join_path(get_robot_configs_path(), robot))`). So the saved
yml can live anywhere -- we keep it project-local at
curobo/robot_configs/<robot>.yml rather than writing into the shared
/data/curobo/curobo checkout.

Run with (curobo env, from anywhere -- no cwd requirement since all paths
used here are absolute):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/build_robot_config.py --robot unitree_h1
"""
import argparse
import copy
import os
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS  # noqa: E402

from curobo._src.robot.builder.builder_robot import RobotBuilder  # noqa: E402
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg  # noqa: E402
from curobo._src.state.state_joint import JointState  # noqa: E402
from curobo._src.util_file import load_yaml, write_yaml  # noqa: E402
import torch  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_configs")

# Floating-base virtual-joint chain, byte-for-byte the same structure as
# NVIDIA's own unitree_g1_29dof_retarget.yml (curobo/content/configs/robot/,
# read directly this session before writing this) -- G1's URDF has a
# purpose-built empty `base_link` body fixed-jointed to the real root
# (`pelvis`), and the yml's `kinematics.extra_links` overlays a NEW 6-DOF
# virtual chain (3 prismatic translation + 3 revolute XYZ-Euler, in that
# order) between base_link and pelvis, which is what gives
# MotionRetargeter's `mr.joint_names` the `base_j_x..base_j_ztheta` floating
# base per curobo/spike_convergence.py's pkl_to_q() docstring (GOTCHA #2).
# None of h1/h2/pnd_adam's URDFs have this placeholder base_link (their URDF
# root IS pelvis directly) -- so we (a) patch a copy of the URDF to add the
# same empty base_link + fixed joint (see patch_urdf_add_base_link below),
# and (b) inject the identical extra_links block into the RobotBuilder
# output before writing the final yml (see inject_floating_base below).
# Joint limits/velocity limits copied verbatim from G1's yml (generic wide
# bounds, not robot-specific).
def make_floating_base_extra_links(placeholder, root_link):
    """Build the 6-DOF virtual floating-base chain
    (placeholder -> base_link_x -> ... -> base_link_ztheta --child--> root_link),
    parametrized by the placeholder (empty base) link name and the real URDF
    root link. For the original 3-robot fleet this is placeholder="base_link",
    root_link="pelvis" -- identical to FLOATING_BASE_EXTRA_LINKS_TEMPLATE below.
    Generalized (2026-07-21, final-6 expansion) because agibot_x2 already ships
    an empty "base_link" placeholder root (so its real root is "pelvis" and the
    chain must hang off the existing base_link), and the 3 MJCF-converted robots
    (kuavo/noetix_n2/limx_oli) have their real root body literally NAMED
    "base_link", so their placeholder must be a distinct name ("float_base")."""
    t = copy.deepcopy(FLOATING_BASE_EXTRA_LINKS_TEMPLATE)
    t["base_link_x"]["parent_link_name"] = placeholder
    t["base_link_ztheta"]["child_link_name"] = root_link
    return t


FLOATING_BASE_EXTRA_LINKS_TEMPLATE = {
    "base_link_x": {
        "parent_link_name": "base_link", "link_name": "base_link_x",
        "joint_name": "base_j_x", "joint_type": "X_PRISM",
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-10.0, 10.0], "joint_velocity_limits": [-1.0, 1.0],
    },
    "base_link_y": {
        "parent_link_name": "base_link_x", "link_name": "base_link_y",
        "joint_name": "base_j_y", "joint_type": "Y_PRISM",
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-10.0, 10.0], "joint_velocity_limits": [-1.0, 1.0],
    },
    "base_link_z": {
        "parent_link_name": "base_link_y", "link_name": "base_link_z",
        "joint_name": "base_j_z", "joint_type": "Z_PRISM",
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-10.0, 10.0], "joint_velocity_limits": [-1.0, 1.0],
    },
    "base_link_xtheta": {
        "parent_link_name": "base_link_z", "link_name": "base_link_xtheta",
        "joint_name": "base_j_xtheta", "joint_type": "X_ROT",
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-16.0, 16.0], "joint_velocity_limits": [-0.5, 0.5],
    },
    "base_link_ytheta": {
        "parent_link_name": "base_link_xtheta", "link_name": "base_link_ytheta",
        "joint_name": "base_j_ytheta", "joint_type": "Y_ROT",
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-16.0, 16.0], "joint_velocity_limits": [-0.5, 0.5],
    },
    "base_link_ztheta": {
        "parent_link_name": "base_link_ytheta",
        # child_link_name only on the LAST virtual joint -- overlays this
        # chain's endpoint onto the URDF's real root link (see module note).
        "child_link_name": None,  # filled in per-robot (real URDF root, e.g. "pelvis")
        "link_name": "base_link_ztheta", "joint_name": "base_j_ztheta",
        "joint_type": "Z_ROT", "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_limits": [-16.0, 16.0], "joint_velocity_limits": [-0.5, 0.5],
    },
}


def strip_dummy_link(tree, link_name):
    """Remove a dummy link (e.g. tienkung's "world") and any <joint> elements
    that reference it as parent or child, from an already-parsed ElementTree
    IN PLACE -- see fleet_common.RobotFleetCfg.strip_link docstring for why
    this is needed (cuRobo's URDF parser has no "floating" joint-type
    support, and tienkung's raw URDF connects world->pelvis via exactly that
    joint type). Must run BEFORE patch_urdf_add_base_link so the new
    placeholder `base_link` becomes the sole thing pointing at the real root."""
    root = tree.getroot()
    for link_el in list(root.findall("link")):
        if link_el.get("name") == link_name:
            root.remove(link_el)
    for joint_el in list(root.findall("joint")):
        parent = joint_el.find("parent")
        child = joint_el.find("child")
        p = parent.get("link") if parent is not None else None
        c = child.get("link") if child is not None else None
        if p == link_name or c == link_name:
            root.remove(joint_el)


def _rot_align_z_to(a):
    """3x3 rotation R with R @ [0,0,1] == a_hat (Rodrigues)."""
    import numpy as np
    a = np.asarray(a, float)
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, a)
    s = np.linalg.norm(v)
    c = float(np.dot(z, a))
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def align_tilted_axes(tree):
    """cuRobo's URDF parser (parser_urdf.py) ONLY maps a revolute/prismatic joint
    to an X/Y/Z_ROT|PRISM JointType when its axis is EXACTLY axis-aligned
    (`abs(axis[k])==1`); a tilted axis silently stays the raw string "revolute"
    and later crashes at `body.joint_type.value`. pm01 and limx_oli have genuine
    design-tilted axes (e.g. hip-pitch [0,0.906,-0.423], ~25deg). Fix WITHOUT
    changing any link frame (so the MuJoCo-FK cross-check still passes): split
    each tilted joint J(parent->child, origin O, axis a) into
        J (same name, origin O@R, axis z)  ->  <child>__axisdummy
        <child>__axisdummy_fix (fixed, origin R^T, xyz 0)  ->  child
    where R@z=a. Then J@Rz(theta) composed with the fixed R^T equals the original
    rotation theta about a (R Rz R^T = rot about R z = a), so the child frame is
    identical at every q -- verified algebraically before writing. No-op for
    already axis-aligned joints, so safe to run on every robot."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    root = tree.getroot()

    def aligned(a):
        return any(abs(abs(a[k]) - 1) < 1e-6 and abs(a[(k + 1) % 3]) < 1e-6
                   and abs(a[(k + 2) % 3]) < 1e-6 for k in range(3))

    for joint in list(root.findall("joint")):
        jtype = joint.get("type")
        if jtype not in ("revolute", "prismatic", "continuous"):
            continue
        ax = joint.find("axis")
        if ax is None:
            continue
        a = np.array([float(x) for x in ax.get("xyz").split()])
        if np.linalg.norm(a) < 1e-9 or aligned(a):
            continue
        R = _rot_align_z_to(a)
        # original origin O = (Ro, to)
        origin = joint.find("origin")
        if origin is not None:
            to = np.array([float(x) for x in origin.get("xyz", "0 0 0").split()])
            rpy = np.array([float(x) for x in origin.get("rpy", "0 0 0").split()])
        else:
            to = np.zeros(3); rpy = np.zeros(3)
            origin = ET.SubElement(joint, "origin")
        Ro = Rotation.from_euler("xyz", rpy).as_matrix()
        new_rpy = Rotation.from_matrix(Ro @ R).as_euler("xyz")
        origin.set("xyz", " ".join(f"{x:.9g}" for x in to))
        origin.set("rpy", " ".join(f"{x:.9g}" for x in new_rpy))
        ax.set("xyz", "0 0 1")

        child_el = joint.find("child")
        real_child = child_el.get("link")
        dummy = f"{real_child}__axisdummy"
        child_el.set("link", dummy)
        # insert empty dummy link + fixed compensating joint (dummy -> real_child)
        root.append(ET.Element("link", {"name": dummy}))
        fj = ET.SubElement(root, "joint", {"name": f"{joint.get('name')}__axisfix", "type": "fixed"})
        fix_rpy = Rotation.from_matrix(R.T).as_euler("xyz")
        ET.SubElement(fj, "origin", {"xyz": "0 0 0", "rpy": " ".join(f"{x:.9g}" for x in fix_rpy)})
        ET.SubElement(fj, "parent", {"link": dummy})
        ET.SubElement(fj, "child", {"link": real_child})


def rewrite_mesh_uris(tree, strip_prefixes):
    """Rewrite <mesh filename="package://PREFIX/rest"> -> "rest" for each PREFIX
    in strip_prefixes (agibot_x2/pm01 use package:// URIs the audit flagged;
    trimesh.load can't resolve those). After stripping, filenames are relative
    to asset_dir (which points at the dir CONTAINING the meshes/ folder), e.g.
    "package://humanoid_urdf/meshes/pelvis.STL" -> "meshes/pelvis.STL"."""
    for mesh in tree.getroot().iter("mesh"):
        fn = mesh.get("filename")
        if fn is None:
            continue
        for pre in strip_prefixes:
            if fn.startswith(pre):
                mesh.set("filename", fn[len(pre):])
                break


def patch_urdf_add_base_link(src_urdf, dst_urdf, root_link_name, strip_link=None,
                             placeholder="base_link", skip_base_patch=False,
                             mesh_uri_strip=None):
    """Copy src_urdf -> dst_urdf with an empty `placeholder` body fixed-jointed
    to `root_link_name` prepended -- replicates G1's own URDF structure (see
    module docstring) so RobotBuilder's auto-detected base link becomes this
    placeholder, ready for the extra_links floating-base overlay.

    skip_base_patch=True: the URDF ALREADY has an empty placeholder root
    (agibot_x2 ships a `base_link` fixed-jointed to its real root `pelvis`) --
    only strip/URI-rewrite + copy, do not add another placeholder.
    mesh_uri_strip: list of `package://.../` prefixes to strip (agibot_x2/pm01)."""
    tree = ET.parse(src_urdf)
    root = tree.getroot()

    if strip_link:
        strip_dummy_link(tree, strip_link)
    if mesh_uri_strip:
        rewrite_mesh_uris(tree, mesh_uri_strip)
    align_tilted_axes(tree)  # no-op unless a joint has a non-axis-aligned axis

    if not skip_base_patch:
        base_link_el = ET.Element("link", {"name": placeholder})
        joint_el = ET.Element("joint", {"name": "base_fixed", "type": "fixed"})
        ET.SubElement(joint_el, "origin", {"rpy": "0 0 0", "xyz": "0 0 0"})
        ET.SubElement(joint_el, "parent", {"link": placeholder})
        ET.SubElement(joint_el, "child", {"link": root_link_name})
        # Insert right after <robot ...> opening (position 0/1 in children list).
        root.insert(0, joint_el)
        root.insert(0, base_link_el)

    os.makedirs(os.path.dirname(dst_urdf), exist_ok=True)
    tree.write(dst_urdf, encoding="unicode" if False else None, xml_declaration=False)
    return dst_urdf


def build(robot_key, sphere_density=1.0, num_samples=2000):
    cfg = ROBOTS[robot_key]
    print(f"[{robot_key}] URDF (original)={cfg.urdf_path}")
    print(f"[{robot_key}] asset_dir={cfg.asset_dir}")
    print(f"[{robot_key}] tool_frames={cfg.tool_frames}")

    placeholder = getattr(cfg, "base_placeholder", "base_link")
    patched = patch_urdf_add_base_link(
        cfg.urdf_path, cfg.patched_urdf_path, cfg.urdf_root_link,
        strip_link=cfg.strip_link, placeholder=placeholder,
        skip_base_patch=getattr(cfg, "skip_base_patch", False),
        mesh_uri_strip=getattr(cfg, "mesh_uri_strip", None))
    print(f"[{robot_key}] patched URDF (placeholder '{placeholder}' + fixed joint to "
          f"'{cfg.urdf_root_link}') -> {patched}")

    t0 = time.time()
    builder = RobotBuilder(urdf_path=patched, asset_path=cfg.asset_dir,
                            tool_frames=cfg.tool_frames)
    print(f"[{robot_key}] base_link (auto-detected) = {builder._base_link}")
    assert builder._base_link == placeholder, (
        f"expected patched placeholder '{placeholder}', got {builder._base_link}")
    print(f"[{robot_key}] mesh links = {len(builder._mesh_link_names)}, "
          f"non-fixed joints (URDF) = {len(builder._joint_names)}")

    from curobo._src.geom.sphere_fit.types import SphereFitType
    spheres = builder.fit_collision_spheres(sphere_density=sphere_density,
                                             fit_type=SphereFitType.MORPHIT,
                                             compute_metrics=True)
    total_spheres = sum(len(v) for v in spheres.values())
    print(f"[{robot_key}] fitted {total_spheres} spheres across {len(spheres)} links "
          f"({time.time()-t0:.1f}s so far)")
    # quick coverage sanity print (avg across links)
    if builder.link_metrics:
        import numpy as np
        covs = [m.coverage for m in builder.link_metrics.values()]
        prots = [m.protrusion for m in builder.link_metrics.values()]
        print(f"[{robot_key}] sphere-fit quality: mean coverage={np.mean(covs):.3f} "
              f"mean protrusion={np.mean(prots):.3f} "
              f"(low protrusion + high coverage = good fit)")

    t1 = time.time()
    matrix = builder.compute_collision_matrix(num_samples=num_samples)
    n_ignored_pairs = sum(len(v) for v in matrix.values()) // 2
    print(f"[{robot_key}] collision ignore matrix: {len(matrix)} links with ignores, "
          f"~{n_ignored_pairs} ignored pairs ({time.time()-t1:.1f}s)")

    config = builder.build()
    out_path = cfg.curobo_yml_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # --- Save WITH the floating-base extra_links overlay injected before
    # cspace generation (see module docstring) -- replicates
    # RobotBuilder.save()'s own logic (curobo/_src/robot/builder/
    # builder_robot.py ~L615-672) but with extra_links present so cspace
    # picks up the 6 virtual base_j_* joints too. ---
    extra_links = make_floating_base_extra_links(placeholder, cfg.urdf_root_link)

    data_dict = {"kinematics": vars(config).copy()}
    data_dict["kinematics"]["format_version"] = 2.0
    data_dict["kinematics"]["extra_links"] = extra_links

    robot_model_config = KinematicsCfg.from_data_dict(data_dict["kinematics"])
    cspace_config = robot_model_config.kinematics_config.cspace
    cspace_dict = vars(cspace_config).copy()
    for k in list(cspace_dict.keys()):
        if isinstance(cspace_dict[k], torch.Tensor):
            cspace_dict[k] = cspace_dict[k].cpu().tolist()
    cspace_dict.pop("device_cfg", None)
    data_dict["kinematics"]["cspace"] = cspace_dict

    for k in ("device_cfg", "load_collision_spheres", "num_envs"):
        data_dict["kinematics"].pop(k, None)

    write_yaml(data_dict, out_path)
    print(f"[{robot_key}] saved (with floating-base extra_links) -> {out_path}")

    # --- Validate: load it back via plain Kinematics + a JointState of zeros,
    # confirm compute_kinematics runs and report the ACTUAL fitted sphere
    # count / collision-pair count as loaded (not just what fit_collision_spheres
    # reported pre-pruning) -- this is the order-of-magnitude sanity check the
    # task asked for (compare to G1's 400 spheres / 55414 pairs). ---
    print(f"[{robot_key}] validating: reload via KinematicsCfg.from_data_dict + Kinematics...")
    from curobo._src.util_file import load_yaml
    data = load_yaml(out_path)
    kcfg = KinematicsCfg.from_data_dict(data["kinematics"])
    robot_model = Kinematics(kcfg)
    n_dof = robot_model.get_dof()
    joint_names = robot_model.joint_names
    n_spheres_loaded = robot_model.total_spheres
    n_pairs = robot_model.get_self_collision_config().collision_pairs.shape
    print(f"[{robot_key}] loaded OK: dof={n_dof} n_joint_names={len(joint_names)} "
          f"total_spheres={n_spheres_loaded} collision_pairs={n_pairs}")
    print(f"[{robot_key}] joint_names = {joint_names}")
    expected_dof = cfg.dof + 6
    if n_dof != expected_dof:
        print(f"[{robot_key}] [WARN] dof={n_dof} != expected {expected_dof} "
              f"(cfg.dof={cfg.dof} + 6 floating-base) -- investigate before trusting this config")
    else:
        print(f"[{robot_key}] dof check OK: {cfg.dof} actuated + 6 floating-base = {n_dof}")

    q0 = torch.zeros((1, n_dof), device=robot_model.tensor_args.device
                      if hasattr(robot_model, "tensor_args") else "cuda:0")
    js = JointState(position=q0, joint_names=joint_names)
    state = robot_model.compute_kinematics(js)
    print(f"[{robot_key}] compute_kinematics OK: tool_poses.position.shape="
          f"{tuple(state.tool_poses.position.shape)} robot_spheres.shape="
          f"{tuple(state.robot_spheres.shape)}")

    return {
        "robot": robot_key, "out_path": out_path, "n_dof": n_dof,
        "joint_names": joint_names, "n_spheres": n_spheres_loaded,
        "n_collision_pairs": int(n_pairs[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=list(ROBOTS.keys()) + ["all"])
    ap.add_argument("--sphere-density", type=float, default=1.0)
    ap.add_argument("--num-samples", type=int, default=2000)
    args = ap.parse_args()

    robots = list(ROBOTS.keys()) if args.robot == "all" else [args.robot]
    results = []
    for r in robots:
        print(f"\n{'='*70}\nBuilding {r}\n{'='*70}")
        res = build(r, sphere_density=args.sphere_density, num_samples=args.num_samples)
        results.append(res)

    print("\n=== SUMMARY ===")
    for res in results:
        print(f"{res['robot']}: dof={res['n_dof']} spheres={res['n_spheres']} "
              f"pairs={res['n_collision_pairs']}")


if __name__ == "__main__":
    main()
