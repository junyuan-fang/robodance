"""Ablation v1 (G1): re-run the loss-term ablation from the ADOPTED
`pareto_v0` (k=0.05) operating point instead of the pre-sweep k=1.0 "full"
weights the original ablation (notes/wp2_prototype_report.md,
notes/wp2_round2_report.md) used.

Consistency fix for paper §4.3: the ablation should ablate FROM the method
configuration the paper actually advocates (pareto_v0), not the
over-regularized k=1.0 point that the Pareto sweep replaced.

Base preset: pareto_v0 = LossWeights(tracking=30, smooth=100, selfcoll=7.5,
contact=0.5, root_smooth=1e5, use_toe_contact=True). Ablations zero ONE of
smooth / selfcoll / contact at a time (root_smooth is an orthogonal,
already-confirmed root-jerk fix, left ON in every cell exactly like the
original ablation kept it, so the ablation isolates the three
consistency terms the paper discusses).

Reuses optimize()/LossWeights from wp2_prototype.py UNCHANGED. Writes a
manifest compatible with benchmark/eval_pareto.py so evaluation reuses the
identical metric pipeline as the Pareto sweep.

Run (curobo conda env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/ablation_v1_g1.py \
      --out-dir /home/xinmiao/code/dancefleet/results/ablation_v1
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp2_prototype import (  # noqa: E402  (reuse, don't re-derive)
    LossWeights, PRESETS, optimize, GMR_OUT,
)
from spike_convergence import build_retargeter  # noqa: E402

DEFAULT_SEQS = ["walk1", "dance1", "fight1"]

PARETO_V0 = PRESETS["pareto_v0"]

# ablation name -> LossWeights (all derived from pareto_v0)
ABLATIONS = {
    "full": PARETO_V0,                      # pareto_v0 reference, re-run in-batch
    "no_smooth": PARETO_V0.zeroed("smooth"),
    "no_selfcoll": PARETO_V0.zeroed("selfcoll"),
    "no_contact": PARETO_V0.zeroed("contact"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(DEFAULT_SEQS))
    ap.add_argument("--ablations", default=",".join(ABLATIONS.keys()))
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "ablation_v1"))
    args = ap.parse_args()

    seqs = args.seqs.split(",")
    abls = args.ablations.split(",")

    print(f"[ablation] seqs={seqs} ablations={abls} n_iters={args.n_iters}", flush=True)
    print(f"[ablation] base preset pareto_v0 = {PARETO_V0}", flush=True)
    print("Loading G1 retargeter (once, reused across all runs)...", flush=True)
    mr = build_retargeter()

    manifest = []
    t0_all = time.time()
    for seq in seqs:
        pkl_path = os.path.join(GMR_OUT, f"g1_lafan_{seq}_stage.pkl")
        seq_out_dir = os.path.join(args.out_dir, seq)
        os.makedirs(seq_out_dir, exist_ok=True)
        for abl in abls:
            weights = ABLATIONS[abl]
            print(f"\n[run] seq={seq} ablation={abl} weights={weights}", flush=True)
            t0 = time.time()
            pkl_fields, result = optimize(
                mr, pkl_path, weights, n_iters=args.n_iters, lr=args.lr,
                max_frames=args.max_frames)
            dt = time.time() - t0

            ts = time.strftime("%Y%m%d_%H%M%S")
            out_pkl = os.path.join(seq_out_dir, f"g1_lafan_{seq}_abl_{abl}_{ts}.pkl")
            out_json = os.path.join(seq_out_dir, f"opt_result_{seq}_{abl}_{ts}.json")
            with open(out_pkl, "wb") as f:
                pickle.dump(pkl_fields, f)
            with open(out_json, "w") as f:
                json.dump({"seq": seq, "ablation": abl, "pkl_out": out_pkl,
                           "reference_pkl": pkl_path, **result}, f, indent=1)

            print(f"[done] seq={seq} ablation={abl} wall_time={dt:.2f}s "
                  f"mean_track_err={result['mean_track_err_mm']:.2f}mm "
                  f"jerk {result['jerk_q_before']:.3e}->{result['jerk_q_after']:.3e} "
                  f"root_jerk {result['jerk_root_before']:.3e}->{result['jerk_root_after']:.3e} "
                  f"selfcoll_frames {result['selfcoll_frames_before']}->{result['selfcoll_frames_after']}",
                  flush=True)
            manifest.append({
                # keys mirror pareto_sweep_g1's manifest so eval_pareto.py
                # consumes this unchanged. "k" carries the ablation label.
                "seq": seq, "k": abl, "tag": abl, "pkl_out": out_pkl,
                "opt_result_json": out_json, "reference_pkl": pkl_path,
                "wall_time_s": dt,
            })

    manifest_path = os.path.join(
        args.out_dir, f"ablation_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"seqs": seqs, "ablations": abls, "n_iters": args.n_iters,
               "base_preset": "pareto_v0",
               "base_weights": {"tracking": PARETO_V0.tracking, "smooth": PARETO_V0.smooth,
                                "selfcoll": PARETO_V0.selfcoll, "contact": PARETO_V0.contact,
                                "root_smooth": PARETO_V0.root_smooth},
               "runs": manifest}, open(manifest_path, "w"), indent=1)
    print(f"\n[ablation done] {len(manifest)} runs in {time.time()-t0_all:.1f}s total")
    print(f"[ablation done] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
