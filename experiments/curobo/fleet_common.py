"""Per-robot configuration registry for the 3-robot fleet expansion
(unitree_h1, pnd_adam, unitree_h2) -- the generalization target picked by
notes/fleet_config_audit.md (cheapest tier, DOF spread 19/25/31).

All fields below were derived from DIRECT INTROSPECTION this session, not
assumed:
  - `gmr_dof_order`: the exact qpos[7:] joint-name order of the GMR/ccrp MJCF
    each robot's retarget pkls were produced against (verified via
    `mujoco.MjModel.from_xml_path` + walking `mj.mjtObj.mjOBJ_JOINT` in file
    order -- this IS the pkl's `dof_pos` column order, per
    ~/code/robodance/CLAUDE.md's "dof_pos = MJCF qpos[7:]" convention).
  - `tool_frames`: registered with cuRobo's RobotBuilder so
    `KinematicsState.tool_poses` returns positions for these links (a
    superset of `keypoints`, mirroring the breadth of G1's shipped
    `unitree_g1_29dof_retarget.yml` tool_frames list -- pelvis/torso/
    shoulder/elbow/wrist/hip/knee/ankle-equivalent links).
  - `keypoints`: the 5-link WP2-style tracking subset (pelvis + 2 "wrist"-
    equivalent + 2 "ankle"-equivalent), the direct analogue of
    `spike_convergence.py::TOOL_FRAMES` for G1. Chosen as the MOST DISTAL
    ACTUATED link in each arm/leg chain (matching G1's left_wrist_yaw_link /
    left_ankle_roll_link pattern) -- NOT necessarily named "wrist"/"ankle"
    per se (h1 has no wrist joint at all -> elbow is the arm's most distal
    actuated link; pnd_adam's most distal leg joint produces a link literally
    named "toeLeft", not "ankle*").
  - `foot_parent_link` / `foot_local_offset`: generalizes WP2 round 2's G1
    toe-contact fix (notes/wp2_round2_report.md) to all 3 robots. Verified by
    DIRECT MuJoCo body introspection this session (see
    curobo/fleet_expand_3robot.py module docstring for the exact commands):
    EVERY robot in this fleet (not just G1) has a `left/right_foot_end_link`
    body that `benchmark/metrics.py`'s structural foot detector scores,
    which is a FIXED (identity-quaternion, translation-only) child of the
    most-distal ACTUATED foot-chain link -- i.e. the ccrp toolkit applies
    this "foot_end_link" convention uniformly across the fleet, not just G1.
    This makes the exact-contact-body fix mechanical instead of G1-specific:
    compose cuRobo's differentiable FK of `foot_parent_link` with the fixed
    local offset, exactly as `wp2_prototype.py::toe_positions()` does for G1.
    NOTE the offset is NOT always symmetric left/right (unitree_h2's is
    mirrored in y, not identical) -- kept as a per-side dict, do not assume
    symmetry.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List

GMR_ASSETS = "/home/xinmiao/code/GMR/assets"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"
ROBOT_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_configs")


@dataclass
class RobotFleetCfg:
    name: str                      # fleet_common key, also benchmark/metrics.py ROSTER key
    dof: int                       # expected actuated DOF (sanity check)
    urdf_path: str                 # ORIGINAL urdf (unpatched), absolute
    asset_dir: str                 # mesh root, absolute
    urdf_root_link: str            # the URDF's actual root link (becomes floating-base child)
    gmr_dof_order: List[str]       # pkl dof_pos column order (verified via MuJoCo introspection)
    tool_frames: List[str]         # full set registered with RobotBuilder
    keypoints: List[str]           # 5-link WP2-style tracking subset, subset of tool_frames
    foot_parent_link: Dict[str, str]     # side -> most-distal actuated foot-chain link
    foot_local_offset: Dict[str, List[float]]  # side -> [x,y,z] fixed offset to foot_end_link
    model_key: str                 # benchmark/metrics.py ROSTER[name][0] (MJCF ROBOT_XML_DICT key)
    pkl_pattern: str                # GMR_OUT filename pattern, {d}=dance name
    base_placeholder: str = "base_link"   # NEW (final-6): empty floating-base placeholder
                                    # link name. Default "base_link" (h1/h2/pnd_adam/etc:
                                    # patched in). For MJCF-converted robots whose REAL root
                                    # body is literally named "base_link" (kuavo/noetix_n2/
                                    # limx_oli), set to a distinct name ("float_base") so the
                                    # virtual chain doesn't collide with the real root.
    skip_base_patch: bool = False  # NEW (final-6): URDF already ships an empty placeholder
                                    # root (agibot_x2 has "base_link" fixed-jointed to its real
                                    # root "pelvis") -- don't prepend another placeholder.
    mesh_uri_strip: List[str] = None  # NEW (final-6): package:// prefixes to strip from mesh
                                    # filenames so trimesh can resolve them (agibot_x2, pm01).
    strip_link: str = None         # NEW (2026-07-21, tienkung): name of a dummy link to
                                    # remove (with any joint referencing it) from the URDF
                                    # BEFORE base_link patching -- tienkung's raw URDF already
                                    # has a "world" link connected to `pelvis` via a
                                    # <joint type="floating">, a JointType cuRobo's URDF
                                    # parser does NOT support (only fixed/revolute/prismatic
                                    # -- verified by reading parser_urdf.py's
                                    # _get_joint_limits/joint_type switch before writing this,
                                    # zero "floating" handling). Left None for robots whose
                                    # URDF root is already the real root link (h1/h2/pnd_adam/
                                    # h1_2 pattern).

    @property
    def patched_urdf_path(self):
        return os.path.join(ROBOT_CONFIG_DIR, "urdf_patched", f"{self.name}.urdf")

    @property
    def curobo_yml_path(self):
        return os.path.join(ROBOT_CONFIG_DIR, f"{self.name}.yml")

    def pkl_path(self, dance):
        return os.path.join(GMR_OUT, self.pkl_pattern.format(d=dance))


ROBOTS: Dict[str, RobotFleetCfg] = {
    "unitree_h1": RobotFleetCfg(
        name="unitree_h1", dof=19,
        urdf_path=os.path.join(GMR_ASSETS, "unitree_h1", "h1.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "unitree_h1"),
        urdf_root_link="pelvis",
        gmr_dof_order=[
            "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
            "left_knee_joint", "left_ankle_joint",
            "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
            "right_knee_joint", "right_ankle_joint",
            "torso_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
        ],
        tool_frames=[
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "left_elbow_link",
            "right_shoulder_roll_link", "right_elbow_link",
            "left_hip_roll_link", "left_knee_link", "left_ankle_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_link",
        ],
        keypoints=["pelvis", "left_elbow_link", "right_elbow_link",
                   "left_ankle_link", "right_ankle_link"],
        foot_parent_link={"left": "left_ankle_link", "right": "right_ankle_link"},
        foot_local_offset={"left": [-0.085, 0.0, -0.065], "right": [-0.085, 0.0, -0.065]},
        model_key="unitree_h1_ccrp",
        pkl_pattern="h1_lafan_{d}.pkl",
    ),
    "unitree_h2": RobotFleetCfg(
        name="unitree_h2", dof=31,
        urdf_path=os.path.join(GMR_ASSETS, "h2_ccrp", "H2.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "h2_ccrp"),
        urdf_root_link="pelvis",
        gmr_dof_order=[
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            "head_pitch_joint", "head_yaw_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
            "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
        ],
        tool_frames=[
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
            "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
            "left_hip_roll_link", "left_knee_link", "left_ankle_pitch_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_pitch_link",
        ],
        keypoints=["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                   "left_ankle_pitch_link", "right_ankle_pitch_link"],
        foot_parent_link={"left": "left_ankle_pitch_link", "right": "right_ankle_pitch_link"},
        foot_local_offset={"left": [-0.07, 0.0373, -0.05], "right": [-0.07, -0.0373, -0.05]},
        model_key="h2_ccrp",
        pkl_pattern="h2_lafan_{d}.pkl",
    ),
    "pnd_adam": RobotFleetCfg(
        name="pnd_adam", dof=25,
        urdf_path=os.path.join(GMR_ASSETS, "pnd_adam_ccrp", "adam_lite.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "pnd_adam_ccrp"),
        urdf_root_link="pelvis",
        gmr_dof_order=[
            "hipPitch_Left", "hipRoll_Left", "hipYaw_Left", "kneePitch_Left",
            "anklePitch_Left", "ankleRoll_Left",
            "hipPitch_Right", "hipRoll_Right", "hipYaw_Right", "kneePitch_Right",
            "anklePitch_Right", "ankleRoll_Right",
            "waistRoll", "waistPitch", "waistYaw",
            "shoulderPitch_Left", "shoulderRoll_Left", "shoulderYaw_Left",
            "elbow_Left", "wristYaw_Left",
            "shoulderPitch_Right", "shoulderRoll_Right", "shoulderYaw_Right",
            "elbow_Right", "wristYaw_Right",
        ],
        tool_frames=[
            "pelvis", "torso",
            "shoulderRollLeft", "elbowLeft", "wristYawLeft",
            "shoulderRollRight", "elbowRight", "wristYawRight",
            "hipRollLeft", "shinLeft", "toeLeft",
            "hipRollRight", "shinRight", "toeRight",
        ],
        keypoints=["pelvis", "wristYawLeft", "wristYawRight", "toeLeft", "toeRight"],
        foot_parent_link={"left": "toeLeft", "right": "toeRight"},
        foot_local_offset={"left": [-0.06, 0.0, -0.05], "right": [-0.06, 0.0, -0.05]},
        model_key="pnd_adam_ccrp",
        pkl_pattern="pnd_adam_lafan_{d}.pkl",
    ),
    # --- 2026-07-21/22, 2-more expansion (tienkung 29dof, unitree_h1_2 27dof) ---
    "tienkung": RobotFleetCfg(
        name="tienkung", dof=29,
        urdf_path=os.path.join(
            os.path.expanduser("~"), "code", "robot_retargeter", "asset", "robot",
            "dex_evt", "urdf", "tiangong2dex_29.urdf"),
        # NOTE: asset_dir = the URDF's OWN directory (.../dex_evt/urdf), NOT the dex_evt
        # root -- verified by reading parser_urdf.py's add_absolute_path_to_link_meshes
        # (join_path(mesh_dir, m.filename), plain os.path.join semantics) before writing
        # this: the URDF's mesh filename= strings are "../meshes/x.STL" (relative to the
        # urdf/ subdir), unlike h1/h2/pnd_adam/h1_2 whose urdf lives directly in the mesh
        # root with "meshes/x.stl" (no "..") -- so mesh_dir must be the urdf-containing dir
        # in BOTH cases; it's dex_evt/urdf here specifically because that's where this
        # particular urdf file happens to live.
        asset_dir=os.path.join(
            os.path.expanduser("~"), "code", "robot_retargeter", "asset", "robot",
            "dex_evt", "urdf"),
        urdf_root_link="pelvis",
        # tienkung's raw URDF has an extra "world" link + <joint type="floating"> to
        # pelvis (verified via direct ElementTree read this session) -- cuRobo's URDF
        # parser has no "floating" joint-type handling, so this must be stripped before
        # the standard base_link-patch (see fleet_common.RobotFleetCfg.strip_link
        # docstring / build_robot_config.py's strip_dummy_link()).
        strip_link="world",
        gmr_dof_order=[
            "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint",
            "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
            "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint",
            "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
            "elbow_pitch_l_joint", "elbow_yaw_l_joint",
            "wrist_pitch_l_joint", "wrist_roll_l_joint",
            "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
            "elbow_pitch_r_joint", "elbow_yaw_r_joint",
            "wrist_pitch_r_joint", "wrist_roll_r_joint",
        ],
        tool_frames=[
            "pelvis", "waist_pitch_link",
            "shoulder_roll_l_link", "elbow_pitch_l_link", "wrist_roll_l_link",
            "shoulder_roll_r_link", "elbow_pitch_r_link", "wrist_roll_r_link",
            "hip_roll_l_link", "knee_pitch_l_link", "ankle_roll_l_link",
            "hip_roll_r_link", "knee_pitch_r_link", "ankle_roll_r_link",
        ],
        keypoints=["pelvis", "wrist_roll_l_link", "wrist_roll_r_link",
                   "ankle_roll_l_link", "ankle_roll_r_link"],
        foot_parent_link={"left": "ankle_roll_l_link", "right": "ankle_roll_r_link"},
        foot_local_offset={"left": [-0.07, 0.0, -0.05], "right": [-0.07, 0.0, -0.05]},
        model_key="tienkung_ccrp",
        pkl_pattern="tienkung_lafan_{d}.pkl",
    ),
    "unitree_h1_2": RobotFleetCfg(
        name="unitree_h1_2", dof=27,
        urdf_path=os.path.join(GMR_ASSETS, "h1_2_ccrp", "h1_2_handless.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "h1_2_ccrp"),
        urdf_root_link="pelvis",
        gmr_dof_order=[
            "left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_yaw_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
            "torso_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
            "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
        ],
        tool_frames=[
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
            "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
            "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
        ],
        keypoints=["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                   "left_ankle_roll_link", "right_ankle_roll_link"],
        foot_parent_link={"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"},
        foot_local_offset={"left": [-0.075, 0.0, -0.04], "right": [-0.075, 0.0, -0.04]},
        model_key="h1_2_ccrp",
        pkl_pattern="h1_2_lafan_{d}.pkl",
    ),
    # === 2026-07-21, FINAL-6 expansion (agibot_x2, pm01, booster_t1 [Tier 1];
    #     kuavo, noetix_n2, limx_oli [Tier 2, MJCF->URDF via curobo/mjcf_to_urdf.py]) ===
    # All gmr_dof_order / tool_frames / foot offsets DIRECTLY INTROSPECTED from
    # each robot's GMR-ROSTER MJCF this session (curobo/mjcf_to_urdf.py + the
    # foot-offset probe), not assumed. foot_local_offset = R_parent^T (p_end-p_parent)
    # of the *_foot_end_link body at qpos0 (fleet-wide convention holds for all 6).
    "agibot_x2": RobotFleetCfg(
        name="agibot_x2", dof=31,
        # URDF ships an empty "base_link" placeholder fixed-jointed to its real
        # root "pelvis" (verified: base_link has no inertial/visual) -- same
        # structure G1's shipped config has, so skip_base_patch=True. Meshes use
        # package://humanoid_urdf/ URIs -> strip to relative, asset_dir = the dir
        # containing meshes/.
        urdf_path=os.path.join(os.path.expanduser("~"), "code", "robot_retargeter",
                                "asset", "robot", "agibot_x2", "urdf", "x2_ultra.urdf"),
        asset_dir=os.path.join(os.path.expanduser("~"), "code", "robot_retargeter",
                                "asset", "robot", "agibot_x2"),
        urdf_root_link="pelvis", skip_base_patch=True,
        mesh_uri_strip=["package://humanoid_urdf/"],
        gmr_dof_order=[
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
            "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
            "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
            "left_wrist_roll_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
            "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
            "right_wrist_roll_joint", "head_yaw_joint", "head_pitch_joint",
        ],
        tool_frames=[
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
            "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
            "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
        ],
        keypoints=["pelvis", "left_wrist_roll_link", "right_wrist_roll_link",
                   "left_ankle_roll_link", "right_ankle_roll_link"],
        foot_parent_link={"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"},
        foot_local_offset={"left": [-0.07, 0.0, -0.065], "right": [-0.07, 0.0, -0.065]},
        model_key="agibot_x2",
        pkl_pattern="x2_lafan_{d}.pkl",
    ),
    "pm01": RobotFleetCfg(
        name="pm01", dof=24,
        urdf_path=os.path.join(GMR_ASSETS, "pm01_ccrp", "urdf", "serial_pm01_edu.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "pm01_ccrp"),
        urdf_root_link="LINK_BASE",
        mesh_uri_strip=["package://resource/robot/pm01_edu/"],
        gmr_dof_order=[
            "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L",
            "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L",
            "J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R", "J09_KNEE_PITCH_R",
            "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
            "J12_WAIST_YAW",
            "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
            "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L",
            "J18_SHOULDER_PITCH_R", "J19_SHOULDER_ROLL_R", "J20_SHOULDER_YAW_R",
            "J21_ELBOW_PITCH_R", "J22_ELBOW_YAW_R", "J23_HEAD_YAW",
        ],
        tool_frames=[
            "LINK_BASE", "LINK_TORSO_YAW",
            "LINK_SHOULDER_ROLL_L", "LINK_ELBOW_PITCH_L", "LINK_ELBOW_YAW_L",
            "LINK_SHOULDER_ROLL_R", "LINK_ELBOW_PITCH_R", "LINK_ELBOW_YAW_R",
            "LINK_HIP_ROLL_L", "LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L",
            "LINK_HIP_ROLL_R", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R",
        ],
        keypoints=["LINK_BASE", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R",
                   "LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"],
        foot_parent_link={"left": "LINK_ANKLE_ROLL_L", "right": "LINK_ANKLE_ROLL_R"},
        foot_local_offset={"left": [-0.06, 0.0, -0.045], "right": [-0.06, 0.0, -0.045]},
        model_key="pm01_ccrp",
        pkl_pattern="pm01_lafan_{d}.pkl",
    ),
    "booster_t1": RobotFleetCfg(
        name="booster_t1", dof=23,
        urdf_path=os.path.join(GMR_ASSETS, "booster_t1_ccrp", "T1_serial.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "booster_t1_ccrp"),
        urdf_root_link="Trunk",
        gmr_dof_order=[
            "AAHead_yaw", "Head_pitch",
            "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
            "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
            "Waist",
            "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch",
            "Left_Ankle_Pitch", "Left_Ankle_Roll",
            "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch",
            "Right_Ankle_Pitch", "Right_Ankle_Roll",
        ],
        tool_frames=[
            "Trunk", "Waist",
            "AL1", "AL3", "left_hand_link", "AR1", "AR3", "right_hand_link",
            "Hip_Pitch_Left", "Shank_Left", "left_foot_link",
            "Hip_Pitch_Right", "Shank_Right", "right_foot_link",
        ],
        keypoints=["Trunk", "left_hand_link", "right_hand_link",
                   "left_foot_link", "right_foot_link"],
        foot_parent_link={"left": "left_foot_link", "right": "right_foot_link"},
        foot_local_offset={"left": [-0.08, 0.0, -0.027], "right": [-0.08, 0.0, -0.027]},
        model_key="booster_t1_ccrp",
        pkl_pattern="booster_t1_lafan_{d}.pkl",
    ),
    "kuavo": RobotFleetCfg(
        name="kuavo", dof=29,
        # URDF generated from the GMR MJCF by curobo/mjcf_to_urdf.py (absolute
        # mesh paths embedded, so asset_dir is informational). Real root body is
        # literally named "base_link" -> placeholder must be a distinct name.
        urdf_path=os.path.join(ROBOT_CONFIG_DIR, "urdf_from_mjcf", "kuavo.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "kuavo_ccrp", "meshes"),
        urdf_root_link="base_link", base_placeholder="float_base",
        gmr_dof_order=[
            "leg_l1_joint", "leg_l2_joint", "leg_l3_joint", "leg_l4_joint",
            "leg_l5_joint", "leg_l6_joint",
            "leg_r1_joint", "leg_r2_joint", "leg_r3_joint", "leg_r4_joint",
            "leg_r5_joint", "leg_r6_joint",
            "waist_yaw_joint",
            "zarm_l1_joint", "zarm_l2_joint", "zarm_l3_joint", "zarm_l4_joint",
            "zarm_l5_joint", "zarm_l6_joint", "zarm_l7_joint",
            "zarm_r1_joint", "zarm_r2_joint", "zarm_r3_joint", "zarm_r4_joint",
            "zarm_r5_joint", "zarm_r6_joint", "zarm_r7_joint",
            "zhead_1_joint", "zhead_2_joint",
        ],
        tool_frames=[
            "base_link", "waist_yaw",
            "zarm_l1_link", "zarm_l4_link", "zarm_l7_link",
            "zarm_r1_link", "zarm_r4_link", "zarm_r7_link",
            "leg_l1_link", "leg_l4_link", "leg_l6_link",
            "leg_r1_link", "leg_r4_link", "leg_r6_link",
        ],
        keypoints=["base_link", "zarm_l7_link", "zarm_r7_link", "leg_l6_link", "leg_r6_link"],
        foot_parent_link={"left": "leg_l6_link", "right": "leg_r6_link"},
        foot_local_offset={"left": [-0.065, 0.0, -0.06], "right": [-0.065, 0.0, -0.06]},
        model_key="kuavo_ccrp",
        pkl_pattern="kuavo_lafan_{d}.pkl",
    ),
    "noetix_n2": RobotFleetCfg(
        name="noetix_n2", dof=18,
        urdf_path=os.path.join(ROBOT_CONFIG_DIR, "urdf_from_mjcf", "noetix_n2.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "noetix_n2_ccrp", "meshes"),
        urdf_root_link="base_link", base_placeholder="float_base",
        gmr_dof_order=[
            "L_arm_shoulder_pitch_joint", "L_arm_shoulder_roll_joint",
            "L_arm_shoulder_yaw_joint", "L_arm_elbow_joint",
            "L_leg_hip_yaw_joint", "L_leg_hip_roll_joint", "L_leg_hip_pitch_joint",
            "L_leg_knee_joint", "L_leg_ankle_joint",
            "R_arm_shoulder_pitch_joint", "R_arm_shoulder_roll_joint",
            "R_arm_shoulder_yaw_joint", "R_arm_elbow_joint",
            "R_leg_hip_yaw_joint", "R_leg_hip_roll_joint", "R_leg_hip_pitch_joint",
            "R_leg_knee_joint", "R_leg_ankle_joint",
        ],
        tool_frames=[
            "base_link",
            "L_arm_shoulder_roll_Link", "L_arm_elbow_Link",
            "R_arm_shoulder_roll_Link", "R_arm_elbow_Link",
            "L_leg_hip_roll_link", "L_leg_knee_link", "L_leg_ankle_link",
            "R_leg_hip_roll_link", "R_leg_knee_link", "R_leg_ankle_link",
        ],
        keypoints=["base_link", "L_arm_elbow_Link", "R_arm_elbow_Link",
                   "L_leg_ankle_link", "R_leg_ankle_link"],
        foot_parent_link={"left": "L_leg_ankle_link", "right": "R_leg_ankle_link"},
        foot_local_offset={"left": [-0.065, 0.018, -0.04], "right": [-0.065, -0.018, -0.04]},
        model_key="noetix_n2_ccrp",
        pkl_pattern="noetix_n2_lafan_{d}.pkl",
    ),
    "limx_oli": RobotFleetCfg(
        name="limx_oli", dof=31,
        urdf_path=os.path.join(ROBOT_CONFIG_DIR, "urdf_from_mjcf", "limx_oli.urdf"),
        asset_dir=os.path.join(GMR_ASSETS, "limx_oli_ccrp", "meshes"),
        urdf_root_link="base_link", base_placeholder="float_base",
        gmr_dof_order=[
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            "head_yaw_joint", "head_pitch_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
            "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
            "left_wrist_roll_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
            "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
            "right_wrist_roll_joint",
        ],
        tool_frames=[
            "base_link", "waist_pitch_link",
            "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
            "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
            "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
        ],
        keypoints=["base_link", "left_wrist_roll_link", "right_wrist_roll_link",
                   "left_ankle_roll_link", "right_ankle_roll_link"],
        foot_parent_link={"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"},
        foot_local_offset={"left": [-0.106, 0.0, -0.0625], "right": [-0.106, 0.0, -0.0625]},
        model_key="limx_oli_ccrp",
        pkl_pattern="limx_oli_lafan_{d}.pkl",
    ),
}
