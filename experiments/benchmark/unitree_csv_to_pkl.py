"""Convert Unitree's published LAFAN1_Retargeting_Dataset G1 CSVs to our pkl format,
then score them with the same metrics as our own retargets (external baseline B5).

Source: HuggingFace lvhaidong/LAFAN1_Retargeting_Dataset (the Unitree community
retargeting: Interaction-Mesh + IK numerical optimization with end-effector,
joint-position and joint-velocity constraints for anti-foot-slip; kinematics only).

Their G1 CSV convention (README, verified against our model):
  - 30 FPS, no header, 36 columns per row.
  - cols 0:3  = root position  X Y Z              (m)
  - cols 3:7  = root quaternion QX QY QZ QW       (xyzw -- SAME as our pkl)
  - cols 7:36 = 29 joint angles, in the exact order of GMR unitree_g1 qpos[7:]
                (left leg 6, right leg 6, waist yaw/roll/pitch, left arm 7,
                 right arm 7). Byte-compatible -- no remap, no quat swap.

So conversion is a straight column split into {root_pos, root_rot, dof_pos, fps}.

Usage:
  python unitree_csv_to_pkl.py --csv unitree_lafan1_g1/dance1_subject2.csv \
      --save_path /home/xinmiao/code/GMR/outputs/unitree_g1_lafan_dance1.pkl
"""
import argparse
import os
import pickle

import numpy as np


def convert(csv_path):
    arr = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == 36, f"expected Nx36, got {arr.shape}"
    return {
        "fps": 30,
        "root_pos": arr[:, 0:3].astype(np.float32),
        "root_rot": arr[:, 3:7].astype(np.float32),   # xyzw already
        "dof_pos": arr[:, 7:36].astype(np.float32),    # 29 dof, our g1 qpos order
        "local_body_pos": None,
        "link_body_list": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--save_path", required=True)
    args = ap.parse_args()
    mot = convert(args.csv)
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    with open(args.save_path, "wb") as f:
        pickle.dump(mot, f)
    print(f"Saved {len(mot['dof_pos'])} frames to {args.save_path}")


if __name__ == "__main__":
    main()
