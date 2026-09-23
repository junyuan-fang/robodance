"""Independent MuJoCo FK reference for a handful of frames/links, used to
cross-check the cuRobo q_IK reconstruction (base 6-DOF + 29-DOF reorder)."""
import pickle
import numpy as np
import mujoco

MODEL = "/home/xinmiao/code/GMR/assets/unitree_g1/g1_mocap_29dof.xml"
PKL = "/home/xinmiao/code/GMR/outputs/g1_lafan_walk1_stage.pkl"

TOOL_FRAMES = [
    "pelvis", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
    "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link",
    "right_wrist_yaw_link", "left_hip_roll_link", "left_knee_link",
    "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link",
    "right_ankle_roll_link",
    # added round-2 (2026-07-21): left/right_toe_link, to validate the
    # ankle-FK + fixed-local-offset composition wp2_prototype.py round 2
    # uses to get an EXACT virtual toe_link pose (cuRobo's URDF has no
    # toe_link body at all -- see wp2_round2_report.md).
    "left_toe_link", "right_toe_link",
]

FRAMES = [0, 50, 150, 299]

m = mujoco.MjModel.from_xml_path(MODEL)
d = mujoco.MjData(m)

with open(PKL, "rb") as f:
    pkl = pickle.load(f)

root_pos = pkl["root_pos"]
root_rot = pkl["root_rot"]  # xyzw
dof_pos = pkl["dof_pos"]

out = {}
for fi in FRAMES:
    d.qpos[0:3] = root_pos[fi]
    xyzw = root_rot[fi]
    d.qpos[3:7] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]  # wxyz for mujoco
    d.qpos[7:] = dof_pos[fi]
    mujoco.mj_forward(m, d)
    positions = []
    for link in TOOL_FRAMES:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
        positions.append(d.xpos[bid].copy())
    out[fi] = np.stack(positions)

import os
OUT_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mujoco_fk_ref.npz")
np.savez(OUT_NPZ,
         frames=np.array(FRAMES), tool_frames=np.array(TOOL_FRAMES),
         **{f"f{fi}": out[fi] for fi in FRAMES})
print("saved. sample frame 0 pelvis pos:", out[0][0])
print("sample frame 0 left_wrist_yaw_link pos:", out[0][4])
