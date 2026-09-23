"""Driver: run fleet_expand_3robot.py's optimize() over all 3 new robots x
the project's 3 standard sequences (walk1/dance1/fight1), at the winning
`pareto_v0` preset (k=0.05 knee point, notes/pareto_sweep_g1_report.md) --
NOT re-sweeping weights per robot per the task brief ("test the SAME preset
first, that's the actual generalization question"). Writes a manifest json
(same shape as curobo/pareto_sweep_g1.py's) so benchmark/eval_fleet.py can
pair each optimized pkl with its reference pkl without filename-guessing.

Run with (curobo env, from /data/curobo/curobo or anywhere -- all paths
absolute):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/run_fleet_v0.py
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_common import ROBOTS  # noqa: E402
from fleet_expand_3robot import build_retargeter, optimize  # noqa: E402
from wp2_prototype import PRESETS  # noqa: E402

DEFAULT_SEQS = ["walk1", "dance1", "fight1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", default=",".join(ROBOTS.keys()))
    ap.add_argument("--seqs", default=",".join(DEFAULT_SEQS))
    ap.add_argument("--preset", default="pareto_v0")
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "fleet_v0"))
    args = ap.parse_args()

    robots = args.robots.split(",")
    seqs = args.seqs.split(",")
    weights = PRESETS[args.preset]

    manifest = []
    t_all0 = time.time()
    for robot in robots:
        cfg = ROBOTS[robot]
        print(f"\n{'='*70}\nLoading {robot} retargeter ({cfg.curobo_yml_path})\n{'='*70}", flush=True)
        mr = build_retargeter(robot)
        print(f"[{robot}] joint_names ({len(mr.joint_names)}): {mr.joint_names}", flush=True)

        out_dir = os.path.join(args.out_dir, robot)
        os.makedirs(out_dir, exist_ok=True)
        for seq in seqs:
            pkl_path = cfg.pkl_path(seq)
            print(f"\n[run] robot={robot} seq={seq} preset={args.preset} ...", flush=True)
            t0 = time.time()
            pkl_fields, result = optimize(mr, cfg, pkl_path, weights,
                                           n_iters=args.n_iters, lr=args.lr)
            dt = time.time() - t0

            ts = time.strftime("%Y%m%d_%H%M%S")
            out_pkl = os.path.join(out_dir, f"{robot}_lafan_{seq}_{args.preset}_{ts}.pkl")
            out_json = os.path.join(out_dir, f"opt_result_{robot}_{seq}_{args.preset}_{ts}.json")
            with open(out_pkl, "wb") as f:
                pickle.dump(pkl_fields, f)
            with open(out_json, "w") as f:
                json.dump({"robot": robot, "seq": seq, "preset": args.preset,
                           "pkl_out": out_pkl, "reference_pkl": pkl_path, **result},
                          f, indent=1)

            print(f"[done] robot={robot} seq={seq} wall_time={dt:.2f}s "
                  f"mean_track_err={result['mean_track_err_mm']:.2f}mm "
                  f"jerk {result['jerk_q_before']:.3e}->{result['jerk_q_after']:.3e} "
                  f"root_jerk {result['jerk_root_before']:.3e}->{result['jerk_root_after']:.3e} "
                  f"selfcoll_frames {result['selfcoll_frames_before']}->{result['selfcoll_frames_after']}",
                  flush=True)
            manifest.append({
                "robot": robot, "seq": seq, "preset": args.preset, "pkl_out": out_pkl,
                "opt_result_json": out_json, "reference_pkl": pkl_path, "wall_time_s": dt,
            })

    manifest_path = os.path.join(args.out_dir, f"fleet_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"robots": robots, "seqs": seqs, "preset": args.preset,
               "n_iters": args.n_iters, "runs": manifest}, open(manifest_path, "w"), indent=1)
    print(f"\n[fleet run done] {len(manifest)} runs in {time.time()-t_all0:.1f}s total")
    print(f"[fleet run done] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
