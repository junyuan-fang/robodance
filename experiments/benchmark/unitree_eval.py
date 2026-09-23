"""Score the Unitree-published LAFAN1 G1 retargets (baseline B5) with OUR metrics.

Converts each downloaded CSV -> pkl (unitree_csv_to_pkl.convert), then runs the
identical metrics.analyze() used on our own fleet, model_key unitree_g1. Emits a
per-sequence json + prints a comparison-ready table.

Usage:
  MUJOCO_GL=egl python unitree_eval.py
"""
import json
import os
import pickle
import time

import metrics
import unitree_csv_to_pkl as u

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(HERE, "unitree_lafan1_g1")
GMR_OUT = "/home/xinmiao/code/GMR/outputs"

# csv basename (their naming) -> our slug (for row labelling / cross-matching)
SEQ = {
    "dance1_subject2": "lafan_dance1",
    "dance2_subject4": "lafan_dance2",
    "walk1_subject5": "lafan_walk1",
    "walk3_subject2": "lafan_walk3",
    "run1_subject2": "lafan_run1",
    "sprint1_subject2": "lafan_sprint1",
    "fight1_subject2": "lafan_fight1",
    "fightAndSports1_subject1": "lafan_fightsports1",
    "jumps1_subject1": "lafan_jumps1",
}


def main():
    rows, t0 = [], time.time()
    for base, slug in SEQ.items():
        csv = os.path.join(CSV_DIR, base + ".csv")
        if not os.path.exists(csv):
            print(f"[skip] {base}: csv missing")
            continue
        pkl = os.path.join(GMR_OUT, f"unitree_g1_{slug}.pkl")
        mot = u.convert(csv)
        with open(pkl, "wb") as f:
            pickle.dump(mot, f)
        r = metrics.analyze("unitree_g1", "unitree_g1", pkl)
        r["sequence"] = slug
        rows.append(r)
        print(f"[ok] {slug:20s} N={r['frames']:5d} skate {r['skate_cm_s']:6.2f} cm/s "
              f"| jerk {r['jerk_mean_rad_s3']:8.1f} | selfcoll {r['selfcoll_frame_frac']*100:5.1f}% "
              f"(pairs={r['has_selfcollision_pairs']})", flush=True)

    out = {
        "dataset": "unitree lvhaidong/LAFAN1_Retargeting_Dataset (G1) -- baseline B5",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "external published G1 retarget (Interaction-Mesh+IK, anti-foot-slip), "
                "scored with dancefleet metrics.py; no dancefleet prep applied.",
        "rows": rows,
    }
    outp = os.path.join(HERE, "..", "results", "baseline_v0", "unitree_B5_g1.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1, ensure_ascii=False)
    print(f"[done] {len(rows)} seqs in {time.time()-t0:.0f}s -> {outp}")


if __name__ == "__main__":
    main()
