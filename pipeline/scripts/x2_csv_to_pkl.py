"""Convert ccrp robot_retargeter agibot_x2 motion CSV to a GMR-format pkl.

The ccrp robot_retarget.py saves a per-frame MuJoCo qpos CSV where the first 7
columns are root posXYZ + quaternion in xyzw order (it re-orders wxyz->xyzw on
save), and the remaining columns are the robot hinge joint angles in the MJCF's
qpos[7:] order. That is exactly the layout GMR pkls use (root_rot is xyzw), so
the conversion is a direct slice.

Usage:
    python scripts/x2_csv_to_pkl.py --csv <x2 motion csv> --save_path outputs/x2_lafan_dance1.pkl
"""
import argparse
import pickle
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    data = np.loadtxt(args.csv, delimiter=",")
    if data.ndim == 1:
        data = data[None, :]
    print(f"[x2_csv_to_pkl] loaded {data.shape} from {args.csv}")

    root_pos = data[:, 0:3].astype(np.float32)
    root_rot = data[:, 3:7].astype(np.float32)   # already xyzw
    dof_pos = data[:, 7:].astype(np.float32)

    # Normalize quaternions defensively.
    norms = np.linalg.norm(root_rot, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    root_rot = root_rot / norms

    out = {
        "fps": args.fps,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
    }
    with open(args.save_path, "wb") as f:
        pickle.dump(out, f)

    print(f"[x2_csv_to_pkl] saved {args.save_path}")
    print(f"  frames={root_pos.shape[0]} dof={dof_pos.shape[1]}")
    print(f"  root_z range: {root_pos[:,2].min():.3f}..{root_pos[:,2].max():.3f} mean {root_pos[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
