"""Headless GVHMR (SMPLX) -> robot retargeting. No viewer; saves a 30fps qpos pkl."""
import argparse, os, pathlib, pickle, json
import numpy as np
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file, get_gvhmr_data_offline_fast
from tqdm import tqdm

HERE = pathlib.Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--gvhmr_pred_file", required=True)
ap.add_argument("--robot", default="unitree_g1")
ap.add_argument("--save_path", required=True)
ap.add_argument("--tgt_fps", type=int, default=30)
args = ap.parse_args()

SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"

smplx_data, body_model, smplx_output, actual_human_height = load_gvhmr_pred_file(
    args.gvhmr_pred_file, SMPLX_FOLDER
)
smplx_data_frames, aligned_fps = get_gvhmr_data_offline_fast(
    smplx_data, body_model, smplx_output, tgt_fps=args.tgt_fps
)
print(f"[headless] frames={len(smplx_data_frames)} aligned_fps={aligned_fps} human_height={actual_human_height:.3f}")

retarget = GMR(actual_human_height=actual_human_height, src_human="smplx", tgt_robot=args.robot)

qpos_list = []
for smplx_frame in tqdm(smplx_data_frames, desc="retarget"):
    qpos = retarget.retarget(smplx_frame)
    qpos_list.append(qpos.copy())

os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
root_pos = np.array([q[:3] for q in qpos_list])
root_rot = np.array([q[3:7][[1, 2, 3, 0]] for q in qpos_list])  # wxyz -> xyzw
dof_pos = np.array([q[7:] for q in qpos_list])
motion_data = {
    "fps": aligned_fps,
    "root_pos": root_pos,
    "root_rot": root_rot,
    "dof_pos": dof_pos,
    "local_body_pos": None,
    "link_body_list": None,
}
with open(args.save_path, "wb") as f:
    pickle.dump(motion_data, f)
print(f"[headless] saved {len(qpos_list)} frames @ {aligned_fps}fps -> {args.save_path}")
print(f"[headless] root_pos z range: {root_pos[:,2].min():.3f}..{root_pos[:,2].max():.3f}")

# ---- facing measurement (for downstream face-the-audience yaw correction) ----
# root_rot is xyzw. yaw about world +Z. Circular mean over the clip.
yaws = R.from_quat(root_rot).as_euler("ZYX")[:, 0]  # radians, world-up = Z
mean_yaw = float(np.arctan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
mean_yaw_deg = float(np.degrees(mean_yaw))
yaw_std_deg = float(np.degrees(np.std(np.angle(np.exp(1j * (yaws - mean_yaw))))))
dance = os.path.splitext(os.path.basename(args.save_path))[0]
if dance.startswith("g1_"):
    dance = dance[3:]
facing = {
    "dance": dance,
    "pkl": os.path.abspath(args.save_path),
    "fps": int(aligned_fps),
    "n_frames": len(qpos_list),
    "mean_root_yaw_deg": round(mean_yaw_deg, 2),          # heading of robot root about world +Z
    "yaw_std_deg": round(yaw_std_deg, 2),                  # spread of heading over clip
    "suggested_root_yaw_correction_deg": round(-mean_yaw_deg, 2),  # pre-multiply this about +Z to face +camera
    "note": "root_rot stored xyzw; apply correction as quaternion pre-multiply on root_rot + rotate root_pos XY about origin",
}
# per-dance sidecar
side_txt = os.path.join(os.path.dirname(args.save_path), f"g1_{dance}.facing.txt")
with open(side_txt, "w") as f:
    f.write(json.dumps(facing, indent=2) + "\n")
# shared json (merge)
shared = os.path.join(os.path.dirname(args.save_path), "g1_facing.json")
allf = {}
if os.path.exists(shared):
    try:
        allf = json.load(open(shared))
    except Exception:
        allf = {}
allf[dance] = facing
with open(shared, "w") as f:
    json.dump(allf, f, indent=2)
print(f"[headless] facing: mean_root_yaw={mean_yaw_deg:.1f}deg std={yaw_std_deg:.1f}deg -> {side_txt}")
