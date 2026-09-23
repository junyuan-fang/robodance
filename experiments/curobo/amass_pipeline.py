"""AMASS generalization: cuRobo pareto_v0 optimize over the fleet robots x the
AMASS/ACCAD sequences (stage 3). Reuses fleet_expand_3robot.optimize /
build_retargeter UNCHANGED -- the ONLY difference from run_fleet_v0.py is the
reference pkl path (GMR_OUT/<prefix>_amass_<slug>.pkl, produced by
amass_stage2.sh's ccrp retarget) instead of the hardcoded _lafan_ pattern.

Writes optimized pkls + a manifest json (same shape as run_fleet_v0.py's) into
results/amass_v0/, so benchmark/eval_fleet.py and the null-space driver consume
it with zero changes.

Run (curobo env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/amass_pipeline.py \
      --robots noetix_n2,unitree_h1,... --out-dir .../results/amass_v0
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS, GMR_OUT  # noqa: E402
from fleet_expand_3robot import build_retargeter, optimize  # noqa: E402
from wp2_prototype import PRESETS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOTS = ["noetix_n2", "unitree_h1", "booster_t1", "pm01", "pnd_adam",
                  "unitree_h1_2", "kuavo", "tienkung", "unitree_h2", "agibot_x2",
                  "limx_oli"]


def read_seqs(path):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            slug = line.split("\t")[0]
            seqs.append(slug)
    return seqs


def amass_ref_pkl(cfg, slug):
    prefix = cfg.pkl_pattern.split("_lafan_")[0]
    return os.path.join(GMR_OUT, f"{prefix}_amass_{slug}.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", default=",".join(DEFAULT_ROBOTS))
    ap.add_argument("--seqs-file", default=os.path.join(HERE, "amass_seqs.txt"))
    ap.add_argument("--seqs", default=None, help="comma list override")
    ap.add_argument("--preset", default="pareto_v0")
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "amass_v0"))
    args = ap.parse_args()

    robots = args.robots.split(",")
    seqs = args.seqs.split(",") if args.seqs else read_seqs(args.seqs_file)
    weights = PRESETS[args.preset]
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = []
    t_all0 = time.time()
    for robot in robots:
        cfg = ROBOTS[robot]
        print(f"\n{'='*70}\nLoading {robot} ({cfg.curobo_yml_path})\n{'='*70}", flush=True)
        mr = build_retargeter(robot)
        out_dir = os.path.join(args.out_dir, robot)
        os.makedirs(out_dir, exist_ok=True)
        for slug in seqs:
            ref_pkl = amass_ref_pkl(cfg, slug)
            if not os.path.exists(ref_pkl):
                print(f"[skip] {robot}/{slug}: missing ref pkl {ref_pkl}", flush=True)
                continue
            print(f"\n[run] robot={robot} seq={slug} preset={args.preset} ...", flush=True)
            t0 = time.time()
            try:
                pkl_fields, result = optimize(mr, cfg, ref_pkl, weights,
                                              n_iters=args.n_iters, lr=args.lr)
            except Exception as e:
                print(f"[ERROR] {robot}/{slug}: {e}", flush=True)
                continue
            dt = time.time() - t0
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_pkl = os.path.join(out_dir, f"{robot}_amass_{slug}_{args.preset}_{ts}.pkl")
            out_json = os.path.join(out_dir, f"opt_result_{robot}_{slug}_{args.preset}_{ts}.json")
            with open(out_pkl, "wb") as f:
                pickle.dump(pkl_fields, f)
            with open(out_json, "w") as f:
                json.dump({"robot": robot, "seq": slug, "preset": args.preset,
                           "pkl_out": out_pkl, "reference_pkl": ref_pkl, **result}, f, indent=1)
            print(f"[done] {robot}/{slug} wall={dt:.2f}s mean_track={result['mean_track_err_mm']:.2f}mm "
                  f"jerk {result['jerk_q_before']:.2e}->{result['jerk_q_after']:.2e} "
                  f"selfcoll {result['selfcoll_frames_before']}->{result['selfcoll_frames_after']}",
                  flush=True)
            manifest.append({"robot": robot, "seq": slug, "preset": args.preset,
                             "pkl_out": out_pkl, "opt_result_json": out_json,
                             "reference_pkl": ref_pkl, "wall_time_s": dt})

    manifest_path = os.path.join(args.out_dir,
                                 f"amass_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"robots": robots, "seqs": seqs, "preset": args.preset,
               "n_iters": args.n_iters, "runs": manifest}, open(manifest_path, "w"), indent=1)
    print(f"\n[amass pipeline done] {len(manifest)} runs in {time.time()-t_all0:.1f}s")
    print(f"[amass pipeline done] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
