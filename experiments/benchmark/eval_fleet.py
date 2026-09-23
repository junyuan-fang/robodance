"""Evaluate curobo/run_fleet_v0.py's fleet-expansion output pkls (3 new
robots x 3 sequences) through BOTH metric pipelines, exactly matching the G1
Pareto-sweep evaluation protocol (benchmark/eval_pareto.py) for direct
comparability: `analyze()` (artifact side -- skate/jerk/root_jerk/selfcoll)
AND `tracking_error()` (fidelity side -- keypoint tracking error vs the
pre-optimization reference), using each robot's OWN 5-keypoint WP2-style
subset (`fleet_common.RobotFleetCfg.keypoints`, the direct per-robot
analogue of G1's `G1_WP2_KEYPOINTS`) instead of the all-bodies default, so
these numbers are comparable to the G1 pareto_v0 numbers in
notes/pareto_sweep_g1_report.md.

Run in the gmr env (needs MuJoCo; fleet_common.py has no curobo/torch import
so it's safe to import here too):
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/benchmark/eval_fleet.py \
      --manifest /home/xinmiao/code/dancefleet/results/fleet_v0/fleet_manifest_<ts>.json \
      --out /home/xinmiao/code/dancefleet/results/fleet_v0/fleet_metrics_<ts>.json
"""
import argparse
import json
import os
import pickle
import sys
import time

import metrics as M  # benchmark/metrics.py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "curobo"))
from fleet_common import ROBOTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    runs = manifest["runs"]

    # Load each robot's MJCF model once (cached across its runs).
    models = {}
    rows = []
    for run in runs:
        robot = run["robot"]
        cfg = ROBOTS[robot]
        if robot not in models:
            print(f"[eval] loading {robot} MJCF ({cfg.model_key}) ...", flush=True)
            import mujoco as mj
            model = M.load_model(cfg.model_key)
            data = mj.MjData(model)
            models[robot] = (model, data)
        model, data = models[robot]

        pkl = run["pkl_out"]
        ref_pkl = run["reference_pkl"]
        print(f"[eval] robot={robot} seq={run['seq']} ...", flush=True)

        art = M.analyze(robot, cfg.model_key, pkl)

        mot_c = pickle.load(open(pkl, "rb"))
        mot_r = pickle.load(open(ref_pkl, "rb"))
        trk = M.tracking_error(model, data, mot_c, mot_r, keypoints=cfg.keypoints)
        trk.pop("err_cm")

        row = {
            "robot": robot, "seq": run["seq"], "preset": run.get("preset"),
            "pkl": pkl, "reference_pkl": ref_pkl,
            "skate_cm_s": art["skate_cm_s"],
            "jerk_mean_rad_s3": art["jerk_mean_rad_s3"],
            "root_jerk_m_s3": art["root_jerk_m_s3"],
            "selfcoll_frame_frac": art["selfcoll_frame_frac"],
            "has_selfcollision_pairs": art["has_selfcollision_pairs"],
            "foot_detection_method": art.get("foot_detection_method"),
            "foot_bodies": art.get("foot_bodies"),
            "foot_sanity_warnings": art.get("foot_sanity_warnings"),
            "track_mean_cm": trk["mean_cm"], "track_p50_cm": trk["p50_cm"],
            "track_p95_cm": trk["p95_cm"], "track_max_cm": trk["max_cm"],
            "tracking_keypoints": cfg.keypoints,
        }
        rows.append(row)
        print(f"[ok] robot={robot} seq={run['seq']}: skate={row['skate_cm_s']:.2f}cm/s "
              f"jerk={row['jerk_mean_rad_s3']:.1f} root_jerk={row['root_jerk_m_s3']:.2f} "
              f"selfcoll={row['selfcoll_frame_frac']*100:.2f}% "
              f"track_mean={row['track_mean_cm']:.3f}cm track_max={row['track_max_cm']:.3f}cm",
              flush=True)

    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest": args.manifest,
           "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
