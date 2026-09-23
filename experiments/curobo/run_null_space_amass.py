"""Driver: null-space projection analysis over an AMASS manifest (from
amass_pipeline.py), aggregating per-robot mean null-space ratios. Reuses
null_space_fleet.py's exact per-run computation via subprocess, passing
--ref-pkl (the AMASS reference pkl from the manifest) and --out (into
results/amass_v0/) so nothing is forced into the _lafan_ path convention.

  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/run_null_space_amass.py \
      --manifest <amass_manifest.json> --out <null_space_amass_agg.json>
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    runs = manifest["runs"]
    py = sys.executable
    out_root = os.path.dirname(os.path.abspath(args.out))
    rows = []
    for run in runs:
        robot, seq = run["robot"], run["seq"]
        opt_pkl, ref_pkl = run["pkl_out"], run["reference_pkl"]
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(out_root, robot)
        os.makedirs(out_dir, exist_ok=True)
        out_json = os.path.join(out_dir, f"null_space_{robot}_{seq}_{ts}.json")
        print(f"\n### null-space {robot}/{seq} ###", flush=True)
        cmd = [py, os.path.join(HERE, "null_space_fleet.py"),
               "--robot", robot, "--seq", seq, "--opt-pkl", opt_pkl,
               "--ref-pkl", ref_pkl, "--out", out_json]
        r = subprocess.run(cmd)
        if r.returncode != 0 or not os.path.exists(out_json):
            print(f"[WARN] null-space failed for {robot}/{seq}")
            continue
        d = json.load(open(out_json))
        rows.append({"robot": robot, "dof": d["dof_actuated"], "seq": seq,
                     "ratio_mean": d["at_q_ik"]["ratio_mean"],
                     "fd_passed": d["fd_verification"]["passed"], "json": out_json})

    byrobot = {}
    for r in rows:
        byrobot.setdefault(r["robot"], {"dof": r["dof"], "ratios": []})
        byrobot[r["robot"]]["ratios"].append(r["ratio_mean"])
    agg = [{"robot": rb, "dof": v["dof"], "mean_ratio": sum(v["ratios"]) / len(v["ratios"]),
            "n_seq": len(v["ratios"]), "per_seq": v["ratios"]} for rb, v in byrobot.items()]
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows, "per_robot": agg}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\n[done] -> {args.out}")
    for a in sorted(agg, key=lambda x: x["dof"]):
        print(f"  {a['robot']:14s} {a['dof']:2d}dof  mean_ratio={a['mean_ratio']:.4f} (n={a['n_seq']})")


if __name__ == "__main__":
    main()
