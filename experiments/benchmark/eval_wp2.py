"""Evaluate WP2-optimized pkls (curobo/wp2_prototype.py output) through the
SAME structural-detector metrics pipeline as the baseline (metrics.py's
`analyze()`), without touching the ROSTER-based file discovery (so we never
overwrite/clobber the original baseline pkls under GMR/outputs).

Run in the gmr env (needs MuJoCo):
  MUJOCO_GL=egl /home/xinmiao/.conda/envs/gmr/bin/python \
      /home/xinmiao/code/dancefleet/benchmark/eval_wp2.py \
      --in-dir /home/xinmiao/code/dancefleet/results/wp2_v0 \
      --out /home/xinmiao/code/dancefleet/results/wp2_v0/wp2_metrics_<ts>.json
"""
import argparse
import glob
import json
import os
import time

import metrics as M  # benchmark/metrics.py, run from benchmark/ or with it on path

ROBOT = "unitree_g1"
MODEL_KEY = "unitree_g1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--pattern", default="g1_lafan_*_wp2_*.pkl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pkls = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    rows = []
    for pkl in pkls:
        base = os.path.basename(pkl)
        print(f"[eval] {base} ...", flush=True)
        r = M.analyze(ROBOT, MODEL_KEY, pkl)
        r["source_pkl"] = base
        rows.append(r)
        print(f"[ok] {base}: skate {r['skate_cm_s']} cm/s | jerk {r['jerk_mean_rad_s3']} "
              f"| selfcoll {r['selfcoll_frame_frac']*100:.1f}%", flush=True)

    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"fps": M.FPS, "contact_margin_m": M.CONTACT_MARGIN,
                   "source": "wp2_prototype.py optimized trajectories"},
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} pkls -> {args.out}")


if __name__ == "__main__":
    main()
