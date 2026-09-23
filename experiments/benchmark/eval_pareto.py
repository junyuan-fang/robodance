"""Evaluate curobo/pareto_sweep_g1.py's output pkls through BOTH metric
pipelines needed for the Pareto frontier: `analyze()` (artifact side --
skate/jerk/root_jerk/selfcoll, same structural-detector pipeline as
eval_wp2.py) AND `tracking_error()` (fidelity side -- the new keypoint
tracking-error metric, WP2-compatible 5-keypoint subset via
`G1_WP2_KEYPOINTS` for direct comparability with round 1/2's own numbers per
notes/tracking_error_metric.md).

Loads the MJCF model ONCE (not per-pkl) since both metrics need it and model
load is the dominant fixed cost -- the sweep_manifest json (written by
pareto_sweep_g1.py) is the source of truth for which pkl pairs with which
reference pkl, so results stay correctly matched even if filenames alone are
ambiguous.

Run in the gmr env (needs MuJoCo):
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/benchmark/eval_pareto.py \
      --manifest /home/xinmiao/code/dancefleet/results/pareto_v0/sweep_manifest_<ts>.json \
      --out /home/xinmiao/code/dancefleet/results/pareto_v0/pareto_metrics_<ts>.json
"""
import argparse
import json
import pickle
import time

import metrics as M  # benchmark/metrics.py

ROBOT = "unitree_g1"
MODEL_KEY = "unitree_g1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    runs = manifest["runs"]

    print(f"[eval] loading G1 MJCF model once for {len(runs)} runs...", flush=True)
    model = M.load_model(MODEL_KEY)
    import mujoco as mj
    data = mj.MjData(model)

    rows = []
    for run in runs:
        pkl = run["pkl_out"]
        ref_pkl = run["reference_pkl"]
        print(f"[eval] seq={run['seq']} k={run['k']} tag={run['tag']} ...", flush=True)

        # Artifact side (skate/jerk/root_jerk/selfcoll) -- same pipeline as
        # eval_wp2.py, no reference needed (absolute metric on the trajectory).
        art = M.analyze(ROBOT, MODEL_KEY, pkl)

        # Fidelity side -- tracking error vs the pre-optimization reference,
        # WP2-compatible 5-keypoint subset for comparability with round 1/2.
        mot_c = pickle.load(open(pkl, "rb"))
        mot_r = pickle.load(open(ref_pkl, "rb"))
        trk = M.tracking_error(model, data, mot_c, mot_r, keypoints=M.G1_WP2_KEYPOINTS)
        trk.pop("err_cm")  # not JSON-serializable

        row = {
            "seq": run["seq"], "k": run["k"], "tag": run["tag"],
            "pkl": pkl, "reference_pkl": ref_pkl,
            "skate_cm_s": art["skate_cm_s"],
            "jerk_mean_rad_s3": art["jerk_mean_rad_s3"],
            "root_jerk_m_s3": art["root_jerk_m_s3"],
            "selfcoll_frame_frac": art["selfcoll_frame_frac"],
            "has_selfcollision_pairs": art["has_selfcollision_pairs"],
            "foot_detection_method": art.get("foot_detection_method"),
            "foot_sanity_warnings": art.get("foot_sanity_warnings"),
            "track_mean_cm": trk["mean_cm"], "track_p50_cm": trk["p50_cm"],
            "track_p95_cm": trk["p95_cm"], "track_max_cm": trk["max_cm"],
        }
        rows.append(row)
        print(f"[ok] seq={run['seq']} k={run['k']}: skate={row['skate_cm_s']:.2f}cm/s "
              f"jerk={row['jerk_mean_rad_s3']:.1f} root_jerk={row['root_jerk_m_s3']:.2f} "
              f"selfcoll={row['selfcoll_frame_frac']*100:.2f}% "
              f"track_mean={row['track_mean_cm']:.3f}cm track_max={row['track_max_cm']:.3f}cm",
              flush=True)

    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest": args.manifest,
           "rows": rows}
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
