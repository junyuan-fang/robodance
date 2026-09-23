"""Minimal offscreen render of a physics_rollout.py run to mp4, for the
paper's supplementary "physical plausibility" figure. Reuses
physics_rollout's model-building / PD-control code path exactly (same
kp/kd, same interpolated-substep control law) so the video matches the
numbers in results/physics_v0/. Renders only the first `seconds` of sim
time (falls happen within ~1-3s anyway, per the report).

Usage (gmr env):
  MUJOCO_GL=egl python physics_rollout_render.py --robot unitree_h1 --seq fight1 --variant optimized --seconds 4
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import mujoco as mj

import physics_rollout as pr

OUT_DIR = "/home/xinmiao/code/dancefleet/results/physics_v0"


def render(robot, seq, variant, seconds=4.0, start_frame=5, width=640, height=480):
    xml_path = pr.ROBOT_XML[robot]()
    pkl_path = pr.PKLS[(robot, seq, variant)]
    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)

    root_pos, root_rot, dof_pos, fps = pr.load_trajectory(pkl_path)
    s0 = start_frame
    root_pos, root_rot, dof_pos = root_pos[s0:], root_rot[s0:], dof_pos[s0:]
    T, nd = dof_pos.shape

    dt_ctrl = 1.0 / fps
    n_sub = max(1, int(round(dt_ctrl / model.opt.timestep)))

    data.qpos[:3] = root_pos[0]
    q0 = root_rot[0]
    data.qpos[3:7] = [q0[3], q0[0], q0[1], q0[2]]
    data.qpos[7:7 + nd] = dof_pos[0]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
    kp = ctrl_hi / pr.Q_ERR_BUDGET
    kd = pr.KD_RATIO * kp

    renderer = mj.Renderer(model, height=height, width=width)
    cam = mj.MjvCamera()
    cam.distance = 3.0
    cam.azimuth = 120
    cam.elevation = -15

    n_frames = int(seconds * fps)
    tmpdir = tempfile.mkdtemp(prefix=f"physrender_{robot}_{seq}_{variant}_")
    img_paths = []

    for t in range(min(n_frames, T)):
        q_next = dof_pos[t + 1] if t + 1 < T else dof_pos[t]
        q_start = dof_pos[t]
        for sub in range(n_sub):
            alpha = sub / n_sub
            q_des = (1 - alpha) * q_start + alpha * q_next
            q_cur = data.qpos[7:7 + nd]
            qd_cur = data.qvel[6:6 + nd]
            tau = kp * (q_des - q_cur) - kd * qd_cur
            tau_c = np.clip(tau, -ctrl_hi, ctrl_hi)
            data.ctrl[:] = tau_c
            mj.mj_step(model, data)
        cam.lookat[:] = data.qpos[:3]
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        p = os.path.join(tmpdir, f"f{t:05d}.png")
        import imageio.v2 as imageio
        imageio.imwrite(p, img)
        img_paths.append(p)
        if not np.all(np.isfinite(data.qpos)):
            print(f"diverged at frame {t}, stopping render")
            break

    out_mp4 = os.path.join(OUT_DIR, f"video_{robot}_{seq}_{variant}.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(int(fps)),
        "-i", os.path.join(tmpdir, "f%05d.png"),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt", "yuv420p", out_mp4,
    ], check=True, capture_output=True)
    print("wrote", out_mp4)
    return out_mp4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--seq", default="fight1")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--start-frame", type=int, default=5)
    args = ap.parse_args()
    render(args.robot, args.seq, args.variant, args.seconds, args.start_frame)
