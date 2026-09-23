"""AMASS (ACCAD) SMPL-X npz -> unitree_g1 pkl, self-contained.

Why not GMR's scripts/smplx_to_robot.py directly: its load_smplx_file()
builds the SMPL-X body model with smplx.create(..., use_pca=False) but WITHOUT
num_betas=..., so the model defaults to num_betas=10 while ACCAD/AMASS npz ship
16 betas -> shape_components (16+10 expr = 26) doesn't broadcast against
shapedirs (10+10 = 20). This is exactly the "verify load_smplx_file handles the
npz" gotcha flagged in notes/datasets.md. Rather than mutate GMR's shared
library (other pipelines import it), we replicate the minimal load here with
num_betas set to the npz's actual beta count, then reuse GMR's own
get_smplx_data_offline_fast (which SLERP-resamples 120->30 fps) and the GMR
retargeter unchanged.

Output pkl matches GMR's convention exactly (root_pos Nx3, root_rot Nx4 xyzw,
dof_pos Nx29, fps=30) -- identical to what scripts/smplx_to_robot.py writes, so
the whole LAFAN downstream (prep_web_dance -> g1_pkl_to_csv -> ccrp fleet
retarget -> cuRobo) consumes it with zero changes.

Run (gmr env, MUJOCO_GL=egl not needed -- no rendering):
  /home/xinmiao/.conda/envs/gmr/bin/python curobo/amass_smplx_to_g1.py \
      --smplx_file <seq>.npz --save_path outputs/g1_amass_<name>.pkl
"""
import argparse
import os
import pathlib
import pickle
import sys

import numpy as np
import smplx
import torch

GMR_ROOT = "/home/xinmiao/code/GMR"
sys.path.insert(0, GMR_ROOT)

from general_motion_retargeting import GeneralMotionRetargeting as GMR  # noqa: E402
from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast  # noqa: E402


def load_smplx_file_fixed(smplx_file, smplx_body_model_path):
    """Same as GMR's load_smplx_file but with num_betas matched to the npz."""
    smplx_data = np.load(smplx_file, allow_pickle=True)
    betas = np.asarray(smplx_data["betas"]).reshape(-1)
    n_betas = int(betas.shape[0])
    body_model = smplx.create(
        smplx_body_model_path, "smplx",
        gender=str(smplx_data["gender"]), use_pca=False, num_betas=n_betas,
    )
    num_frames = smplx_data["pose_body"].shape[0]
    smplx_output = body_model(
        betas=torch.tensor(betas).float().view(1, -1),
        global_orient=torch.tensor(smplx_data["root_orient"]).float(),
        body_pose=torch.tensor(smplx_data["pose_body"]).float(),
        transl=torch.tensor(smplx_data["trans"]).float(),
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        expression=torch.zeros(num_frames, 10).float(),
        return_full_pose=True,
    )
    human_height = 1.66 + 0.1 * betas[0]
    return smplx_data, body_model, smplx_output, human_height


def convert(smplx_file, save_path, robot="unitree_g1", tgt_fps=30):
    smplx_body_model = os.path.join(GMR_ROOT, "assets", "body_models")
    smplx_data, body_model, smplx_output, human_height = load_smplx_file_fixed(
        smplx_file, smplx_body_model)
    frames, aligned_fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)

    retarget = GMR(actual_human_height=human_height, src_human="smplx", tgt_robot=robot)

    qpos_list = []
    for i in range(len(frames)):
        qpos = retarget.retarget(frames[i])
        qpos_list.append(np.asarray(qpos).copy())

    qpos_arr = np.stack(qpos_list, axis=0)
    root_pos = qpos_arr[:, :3]
    root_rot = qpos_arr[:, 3:7][:, [1, 2, 3, 0]]  # wxyz -> xyzw
    dof_pos = qpos_arr[:, 7:]

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    motion = {"fps": aligned_fps, "root_pos": root_pos, "root_rot": root_rot,
              "dof_pos": dof_pos, "local_body_pos": None, "link_body_list": None}
    with open(save_path, "wb") as f:
        pickle.dump(motion, f)
    print(f"[amass->g1] {pathlib.Path(smplx_file).name}: {len(frames)} frames @ "
          f"{aligned_fps:.2f}fps  root_z[min/med/max]="
          f"{root_pos[:,2].min():.3f}/{np.median(root_pos[:,2]):.3f}/{root_pos[:,2].max():.3f}"
          f"  dof={dof_pos.shape[1]}  -> {save_path}", flush=True)
    return motion


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smplx_file", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--tgt_fps", type=int, default=30)
    args = ap.parse_args()
    convert(args.smplx_file, args.save_path, args.robot, args.tgt_fps)
