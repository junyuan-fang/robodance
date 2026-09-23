"""Convert a GMR G1 pkl to a ccrp robot_retargeter source CSV.

GMR's unitree_g1 qpos joint order was verified identical (by name and order) to
ccrp's g1_description MJCF qpos order (29 dof), so this is a direct slice -- no
remapping. Output layout matches dataset/lafan1_g1/dance1_subject2.csv:
  cols 0:3  = root pos xyz
  cols 3:7  = root quat xyzw
  cols 7:36 = 29 G1 joint angles in MJCF qpos[7:] order

Usage:
  python scripts/g1_pkl_to_csv.py --pkl outputs/g1_miku_stage.pkl \
      --csv /home/xinmiao/code/robot_retargeter/dataset/web_dance/miku_g1.csv
"""
import argparse
import os
import pickle
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    with open(args.pkl, "rb") as f:
        m = pickle.load(f)
    root_pos = np.asarray(m["root_pos"], dtype=np.float64)
    root_rot = np.asarray(m["root_rot"], dtype=np.float64)  # xyzw
    dof = np.asarray(m["dof_pos"], dtype=np.float64)
    assert dof.shape[1] == 29, f"expected 29 G1 dof, got {dof.shape[1]}"

    n = np.linalg.norm(root_rot, axis=1, keepdims=True)
    n[n == 0] = 1.0
    root_rot = root_rot / n

    out = np.concatenate([root_pos, root_rot, dof], axis=1)  # (N, 36)
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    np.savetxt(args.csv, out, delimiter=",", fmt="%.6f")
    print(f"[g1_pkl_to_csv] {args.pkl} -> {args.csv}  shape {out.shape}  "
          f"root_z mean {root_pos[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
