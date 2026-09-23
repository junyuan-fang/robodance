"""Evaluate B6 (curobo/baseline_b6_motionretargeter.py, cuRobo's native
MotionRetargeter) output pkls through BOTH metric pipelines everything else
in this project uses, same pattern as eval_wp2.py / eval_pareto.py:

  - `analyze()` (artifact side -- skate/jerk/root_jerk/selfcoll, structural
    detector, unchanged pipeline).
  - `tracking_error()` (fidelity side -- WP2-compatible 5-keypoint subset
    via `G1_WP2_KEYPOINTS`, reference = the B1 per-frame-IK pkl each B6 run
    was itself given as its FK target, `g1_lafan_{seq}_stage.pkl` -- same
    "B1 as ground-truth fallback" convention documented in metrics.py and
    used by eval_pareto.py, so B1/B3/WP2/B6 tracking numbers are all
    directly comparable in one table).

Run in the gmr env (needs MuJoCo):
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/benchmark/eval_b6.py \
      --in-dir /home/xinmiao/code/dancefleet/results/baseline_v0 \
      --out /home/xinmiao/code/dancefleet/results/baseline_v0/b6_metrics_<ts>.json
"""
import argparse
import glob
import json
import os
import pickle
import re
import time

import mujoco as mj
import metrics as M  # benchmark/metrics.py

ROBOT = "unitree_g1"
MODEL_KEY = "unitree_g1"
GMR_OUT = "/home/xinmiao/code/GMR/outputs"

# g1_lafan_<seq>_b6_<mode>_<timestamp>.pkl
FNAME_RE = re.compile(r"g1_lafan_([a-z0-9]+)_b6_(ik|mpc)_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--pattern", default="g1_lafan_*_b6_*.pkl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pkls = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    print(f"[eval] loading G1 MJCF model once for {len(pkls)} pkls...", flush=True)
    model = M.load_model(MODEL_KEY)
    data = mj.MjData(model)

    rows = []
    for pkl in pkls:
        base = os.path.basename(pkl)
        m = FNAME_RE.search(base)
        if not m:
            print(f"[skip] {base}: doesn't match g1_lafan_<seq>_b6_<mode>_... pattern", flush=True)
            continue
        seq, mode = m.group(1), m.group(2)
        ref_pkl = os.path.join(GMR_OUT, f"g1_lafan_{seq}_stage.pkl")

        print(f"[eval] {base} (seq={seq}, mode={mode}) ...", flush=True)
        art = M.analyze(ROBOT, MODEL_KEY, pkl)

        mot_c = pickle.load(open(pkl, "rb"))
        mot_r = pickle.load(open(ref_pkl, "rb"))
        trk = M.tracking_error(model, data, mot_c, mot_r, keypoints=M.G1_WP2_KEYPOINTS)
        trk.pop("err_cm")

        row = {
            "seq": seq, "mode": mode, "source_pkl": base,
            "reference_pkl": ref_pkl,
            "frames": art["frames"],
            "foot_bodies": art["foot_bodies"],
            "foot_detection_method": art["foot_detection_method"],
            "foot_sanity_warnings": art["foot_sanity_warnings"],
            "skate_cm_s": art["skate_cm_s"],
            "skate_m_min": art["skate_m_min"],
            "jerk_mean_rad_s3": art["jerk_mean_rad_s3"],
            "root_jerk_m_s3": art["root_jerk_m_s3"],
            "selfcoll_frame_frac": art["selfcoll_frame_frac"],
            "has_selfcollision_pairs": art["has_selfcollision_pairs"],
            "track_mean_cm": trk["mean_cm"], "track_p50_cm": trk["p50_cm"],
            "track_p95_cm": trk["p95_cm"], "track_max_cm": trk["max_cm"],
            "track_frame_count_mismatch": trk["frame_count_mismatch"],
            "track_n_frames_compared": trk["n_frames_compared"],
        }
        rows.append(row)
        print(f"[ok] {base}: skate={row['skate_cm_s']:.2f}cm/s jerk={row['jerk_mean_rad_s3']:.1f} "
              f"root_jerk={row['root_jerk_m_s3']:.2f} selfcoll={row['selfcoll_frame_frac']*100:.2f}% "
              f"track_mean={row['track_mean_cm']:.3f}cm track_max={row['track_max_cm']:.3f}cm",
              flush=True)

    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"fps": M.FPS, "contact_margin_m": M.CONTACT_MARGIN,
                      "source": "baseline_b6_motionretargeter.py (cuRobo native MotionRetargeter)",
                      "tracking_reference": "B1 per-frame-IK pkl (g1_lafan_<seq>_stage.pkl), "
                                             "same convention as eval_pareto.py"},
           "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} pkls -> {args.out}")


if __name__ == "__main__":
    main()
