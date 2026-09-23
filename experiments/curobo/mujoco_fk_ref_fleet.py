"""Generalized version of mujoco_fk_ref.py (the G1 spike's independent-FK
cross-check) for the 3 fleet-expansion robots. Computes MuJoCo world
positions for each robot's `tool_frames` set (cuRobo link names == MJCF body
names for this fleet, verified via direct introspection -- see
fleet_common.py) at a handful of sample frames of a reference pkl, and saves
an npz per robot for curobo/validate_fleet_fk.py (a different conda env,
curobo, has no mujoco) to compare cuRobo's FK against.

Run in the gmr env:
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/curobo/mujoco_fk_ref_fleet.py
"""
import os
import pickle
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark"))
import metrics as M  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS  # noqa: E402

DANCE = "walk1"
SAMPLE_FRAMES = [0, 50, 120, 250, 400]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    for robot_key, cfg in ROBOTS.items():
        pkl_path = cfg.pkl_path(DANCE)
        mot = pickle.load(open(pkl_path, "rb"))
        n = len(mot["dof_pos"])
        frames = [f for f in SAMPLE_FRAMES if f < n]

        model = M.load_model(cfg.model_key)
        data = mj.MjData(model)

        body_ids = []
        for name in cfg.tool_frames:
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if bid == -1:
                print(f"[{robot_key}] [WARN] body '{name}' not found in MJCF, skipping")
                continue
            body_ids.append((name, bid))

        out = {"frames": np.array(frames), "tool_frames": np.array([n for n, _ in body_ids])}
        for f in frames:
            M.set_pose(model, data, mot, f)
            out[f"f{f}"] = np.stack([data.xpos[bid].copy() for _, bid in body_ids], axis=0)

        out_path = os.path.join(OUT_DIR, f"mujoco_fk_ref_{robot_key}.npz")
        np.savez(out_path, **out)
        print(f"[{robot_key}] saved {out_path} ({len(body_ids)} bodies x {len(frames)} frames)")


if __name__ == "__main__":
    main()
