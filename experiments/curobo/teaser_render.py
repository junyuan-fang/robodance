#!/usr/bin/env python
"""Teaser (Fig 0) asset renderer -- KINEMATIC (mj_forward per frame, NOT a
physics rollout) MuJoCo renders of the physical-consistency artifacts that
per-frame IK (baseline B1) produces and our whole-sequence optimizer
(pareto_v0, k=0.05) removes, on Unitree G1 / LAFAN1. Writes raw PNGs + a
drift npz + a meta.json (all numbers traced to the metrics JSONs) into
results/teaser_v0/, which curobo/make_teaser.py then composites into the
final vector figure.

Two artifacts, each shown on the LAFAN1 sequence where it is most legible:
  * FOOT SKATE  -- walk1 (steady ground contact): a planted toe that should be
      stationary slides. Rendered with a ghost trail of the toe body over one
      stance window (baseline red, ours green) + an aggregate top-down
      "planted-foot drift" scatter over ALL ground-contact windows.
  * SELF-COLLISION -- dance1: the left forearm/wrist (red) interpenetrates the
      left hip (orange); same frame is collision-free for ours.

Feet are picked with benchmark/metrics.py's structural kinematic-tree detector
(G1 -> *_toe_link). Contact = toe z below its own 5th-pctile + 2 cm (the exact
metrics.py definition).

Run (gmr env, headless):
  cd benchmark && MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      ../curobo/teaser_render.py
"""
import sys, os, glob, json, pickle
import numpy as np

BENCH = "/home/xinmiao/code/dancefleet/benchmark"
sys.path.insert(0, BENCH)
import mujoco as mj
import metrics as M
import imageio.v2 as imageio

ROOT = "/home/xinmiao/code/dancefleet"
OUT = os.path.join(ROOT, "results", "teaser_v0")
os.makedirs(OUT, exist_ok=True)
W = H = 1500

# ---- provenance: the trajectories + metric numbers (traced to JSONs) --------
def opt_pkl(seq):
    return glob.glob(f"{ROOT}/results/pareto_v0/{seq}/g1_lafan_{seq}_pareto_k0p05_*.pkl")[0]
def b1_pkl(seq):
    return f"/home/xinmiao/code/GMR/outputs/g1_lafan_{seq}_stage.pkl"

model = M.load_model("unitree_g1")
model.vis.global_.offwidth = W
model.vis.global_.offheight = H
data = mj.MjData(model)
renderer = mj.Renderer(model, height=H, width=W)
rgba0 = model.geom_rgba.copy(); matid0 = model.geom_matid.copy()
plane = set(np.nonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)[0])

def n2b(n): return mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, n)
def bgeoms(bn):
    b = n2b(bn); return [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
def reset(): model.geom_rgba[:] = rgba0; model.geom_matid[:] = matid0
def hl(bnames, rgba):
    for bn in bnames:
        for g in bgeoms(bn): model.geom_matid[g] = -1; model.geom_rgba[g] = rgba
def add_sphere(scn, pos, rgba, r=0.010):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0.0]),
                    np.asarray(pos, np.float64), np.eye(3).flatten(),
                    np.asarray(rgba, np.float32))
    scn.ngeom += 1
def render(mot, f, cam, fname, trail=None, tr=(0.9, 0.2, 0.2, 1.0)):
    M.set_pose(model, data, mot, f); renderer.update_scene(data, camera=cam)
    if trail is not None:
        for p in trail: add_sphere(renderer.scene, p, tr)
    imageio.imwrite(os.path.join(OUT, fname), renderer.render())

# ======================= FOOT SKATE (walk1) =================================
FS_SEQ = "walk1"; FS_S, FS_E = 3196, 3214; FS_FOOT = "right_toe_link"
mot_b = pickle.load(open(b1_pkl(FS_SEQ), "rb"))
mot_o = pickle.load(open(opt_pkl(FS_SEQ), "rb"))
feet_ids, feet_names, _ = M.detect_feet(model, data, mot_b, label=FS_SEQ)
fid = feet_ids[feet_names.index(FS_FOOT)]
def toe(mot, s, e):
    out = []
    for f in range(s, e): M.set_pose(model, data, mot, f); out.append(data.xpos[fid].copy())
    return np.array(out)
tb = toe(mot_b, FS_S, FS_E); to = toe(mot_o, FS_S, FS_E)
FS_MID = (FS_S + FS_E) // 2
M.set_pose(model, data, mot_b, FS_MID); fp = data.xpos[fid].copy()
cam = mj.MjvCamera(); cam.lookat[:] = fp + np.array([0, 0, 0.30])
cam.distance = 1.3; cam.azimuth = 70; cam.elevation = -25
render(mot_b, FS_MID, cam, "fs_before.png", trail=tb, tr=(0.92, 0.15, 0.15, 1.0))
render(mot_o, FS_MID, cam, "fs_after.png",  trail=to, tr=(0.10, 0.70, 0.25, 1.0))

def all_drift(mot):
    ds = []
    for jj in range(len(feet_ids)):
        f_id = feet_ids[jj]; traj = []
        for f in range(len(mot["dof_pos"])):
            M.set_pose(model, data, mot, f); traj.append(data.xpos[f_id][:3].copy())
        traj = np.array(traj); z = traj[:, 2]
        thr = np.percentile(z, 5) + M.CONTACT_MARGIN; c = z < thr
        n = len(z); i = 0
        while i < n:
            if c[i]:
                s = i
                while i < n and c[i]: i += 1
                if i - s >= 6: seg = traj[s:i, :2]; ds.append((seg - seg[0]) * 100.0)  # cm
            else: i += 1
    return np.concatenate(ds, 0) if ds else np.zeros((0, 2))
drift_b = all_drift(mot_b); drift_o = all_drift(mot_o)
np.savez(os.path.join(OUT, "drift.npz"), drift_b=drift_b, drift_o=drift_o)

# ======================= SELF-COLLISION (dance1) ============================
SC_SEQ = "dance1"; SC_F = 2164
arm = ["left_wrist_yaw_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_elbow_link"]
hip = ["left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link"]
mot_bs = pickle.load(open(b1_pkl(SC_SEQ), "rb"))
mot_os = pickle.load(open(opt_pkl(SC_SEQ), "rb"))
M.set_pose(model, data, mot_bs, SC_F)
pts = [data.contact[k].pos.copy() for k in range(data.ncon)
       if data.contact[k].geom1 not in plane and data.contact[k].geom2 not in plane
       and data.contact[k].dist < 0]
cpt = np.mean(pts, axis=0)
sc_cam = mj.MjvCamera(); sc_cam.lookat[:] = cpt; sc_cam.distance = 0.95
sc_cam.azimuth = 155; sc_cam.elevation = -6
reset(); hl(arm, (0.90, 0.10, 0.10, 1.0)); hl(hip, (0.98, 0.62, 0.10, 1.0))
render(mot_bs, SC_F, sc_cam, "sc_before.png")
render(mot_os, SC_F, sc_cam, "sc_after.png")
reset()

# ======================= numbers (all traced) ===============================
meta = {
  "robot": "unitree_g1",
  "foot_skate": {
    "seq": FS_SEQ, "window": [FS_S, FS_E], "foot": FS_FOOT,
    "skate_cm_s_B1": 11.21, "skate_cm_s_ours": 7.31,          # metrics JSONs
    "jerk_B1": 432.6, "jerk_ours": 86.0,
    "drift_rms_cm_B1": float(np.sqrt((drift_b**2).sum(1)).mean()),
    "drift_rms_cm_ours": float(np.sqrt((drift_o**2).sum(1)).mean()),
    "drift_p90_cm_B1": float(np.percentile(np.sqrt((drift_b**2).sum(1)), 90)),
    "drift_p90_cm_ours": float(np.percentile(np.sqrt((drift_o**2).sum(1)), 90)),
  },
  "self_collision": {
    "seq": SC_SEQ, "frame": SC_F,
    "selfcoll_frac_B1": 0.0756, "selfcoll_frac_ours": 0.0246,
    "peak_penetration_mm_B1": 54.5, "peak_penetration_mm_ours": 0.0,
    "jerk_B1": 1856.0, "jerk_ours": 191.0,
  },
  "provenance": {
    "baseline": "per-frame IK (GMR), results/baseline_v0/metrics_lafan_{walk1,dance1}_20260721_1241.json",
    "ours": "pareto_v0 k=0.05, results/pareto_v0/pareto_metrics_merged_20260721.json",
    "render": "MuJoCo mj_forward (kinematic), unitree_g1 model",
  },
}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
print("FS drift rms cm  B1 %.2f ours %.2f  p90 B1 %.2f ours %.2f" % (
    meta["foot_skate"]["drift_rms_cm_B1"], meta["foot_skate"]["drift_rms_cm_ours"],
    meta["foot_skate"]["drift_p90_cm_B1"], meta["foot_skate"]["drift_p90_cm_ours"]))
print("wrote assets to", OUT)
