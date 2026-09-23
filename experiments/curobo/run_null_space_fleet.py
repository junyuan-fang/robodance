"""Driver: run null_space_fleet.py over every run in a fleet manifest, then
aggregate per-robot mean null-space ratios. Reuses null_space_fleet.py's exact
per-run computation (imported, not reimplemented). Writes an aggregate json.

  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/run_null_space_fleet.py \
      --manifest <fleet_manifest.json> --out <null_space_agg.json>
"""
import argparse
import json
import os
import subprocess
import sys
import time
import glob

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    runs = manifest["runs"]
    py = sys.executable
    rows = []
    for run in runs:
        robot, seq, opt_pkl = run["robot"], run["seq"], run["pkl_out"]
        tag = f"agg{int(time.time())}"
        print(f"\n### null-space {robot}/{seq} ###", flush=True)
        cmd = [py, os.path.join(HERE, "null_space_fleet.py"),
               "--robot", robot, "--seq", seq, "--opt-pkl", opt_pkl, "--tag", tag]
        subprocess.run(cmd, check=True)
        # find the json it just wrote
        pat = os.path.join(HERE, "..", "results", "fleet_v0", robot,
                           f"null_space_{robot}_{seq}_{tag}_*.json")
        f = sorted(glob.glob(pat))[-1]
        d = json.load(open(f))
        rows.append({"robot": robot, "dof": d["dof_actuated"], "seq": seq,
                     "ratio_mean": d["at_q_ik"]["ratio_mean"],
                     "fd_passed": d["fd_verification"]["passed"],
                     "json": f})

    # per-robot mean across sequences
    byrobot = {}
    for r in rows:
        byrobot.setdefault(r["robot"], {"dof": r["dof"], "ratios": []})
        byrobot[r["robot"]]["ratios"].append(r["ratio_mean"])
    agg = []
    for robot, v in byrobot.items():
        agg.append({"robot": robot, "dof": v["dof"],
                    "mean_ratio": sum(v["ratios"]) / len(v["ratios"]),
                    "per_seq": v["ratios"]})
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows, "per_robot": agg}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\n[done] -> {args.out}")
    for a in sorted(agg, key=lambda x: x["dof"]):
        print(f"  {a['robot']:14s} {a['dof']:2d}dof  mean_ratio={a['mean_ratio']:.4f}")


if __name__ == "__main__":
    main()
