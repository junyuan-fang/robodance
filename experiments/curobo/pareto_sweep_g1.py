"""Pareto sweep runner for WP2 (curobo/wp2_prototype.py), G1 only for now --
the paper's planned core experiment, run for the first time here. Reuses
`optimize()`/`LossWeights` from wp2_prototype.py UNCHANGED (no forking of the
optimizer logic) so this stays reusable for the eventual 12-robot version --
swap `build_retargeter`/`pkl_to_q`/GMR_DOF_ORDER for a per-robot config and
the sweep loop below is otherwise robot-agnostic.

Motivation / context (see notes/wp2_round2_report.md, notes/
pareto_sweep_g1_report.md): round 2 fixed root-jerk cleanly and improved
foot-skate substantially via the toe-vs-ankle contact-body fix, but with ONE
hand-picked weight setting (`tracking=30, smooth=2000, selfcoll=150,
contact=10, root_smooth=1e5`) skate is not resolved on fight1 (+90% vs
baseline). Two hand-tuning nudges this session (contact weight, root_smooth)
both surfaced genuine trade-offs, not free fixes -- motivating a proper
systematic sweep instead of more manual nudging.

Sweep design (see the report for the full reasoning): round-2's `root_smooth`
was ALREADY swept in round 2 (1e5/3e5/1e6/3e6) and found to saturate its own
target metric (root_jerk) at the smallest tested value with no further gain
-- so it is FIXED here at 1e5, not re-swept. `tracking` is fixed as the
"budget" anchor (30, unchanged from round 1/2) since everything else trades
against it for the Pareto x-axis (tracking error). The remaining 3 weights
(`smooth`, `selfcoll`, `contact`) are scaled TOGETHER by a single multiplier
`k` relative to their round-2 tuned values (2000/150/10) -- i.e. their
RATIO to each other is held fixed at round-2's hand-tuned proportions, only
their combined weight relative to `tracking` varies. This is a 1-D sweep
through weight-space, not the full 3-D grid, chosen deliberately: round-2's
report already tuned smooth/selfcoll/contact's relative proportions to each
other via targeted A/B tests (contact-weight nudge, root_smooth ablation)
and found no evidence those specific ratios were the problem -- what was
never tried was moving the WHOLE regularization budget up or down against
tracking. See the report for this limitation (a true 3-D sweep is future
work if the 1-D sweep's frontier turns out ambiguous).

k=0 is a real, meaningful anchor (not a placeholder): smooth=selfcoll=
contact=0, root_smooth stays ON at 1e5 (never zeroed here -- that's an
orthogonal, already-confirmed-effective fix for root jerk, not part of this
sweep's question) -- this is "pure tracking + root-translation smoothing
only", the closest point on this frontier to raw per-frame IK.

Run with (from /data/curobo/curobo, curobo conda env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/pareto_sweep_g1.py \
      --out-dir /home/xinmiao/code/dancefleet/results/pareto_v0
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp2_prototype import (  # noqa: E402  (reuse, don't re-derive)
    LossWeights, optimize, GMR_OUT,
)
from spike_convergence import build_retargeter  # noqa: E402

DEFAULT_K_VALUES = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
DEFAULT_SEQS = ["walk1", "dance1", "fight1"]
# Round-2 tuned proportions (see module docstring) -- held fixed, only scaled
# together by k.
BASE_SMOOTH = 2000.0
BASE_SELFCOLL = 150.0
BASE_CONTACT = 10.0
FIXED_TRACKING = 30.0
FIXED_ROOT_SMOOTH = 100000.0  # round 2's saturating value, not re-swept (see docstring)


def make_weights(k):
    return LossWeights(
        tracking=FIXED_TRACKING,
        smooth=BASE_SMOOTH * k,
        selfcoll=BASE_SELFCOLL * k,
        contact=BASE_CONTACT * k,
        root_smooth=FIXED_ROOT_SMOOTH,
        use_toe_contact=True,
        tracking_huber_delta=0.0,
    )


def k_tag(k):
    return f"k{k}".replace(".", "p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(DEFAULT_SEQS))
    ap.add_argument("--k-values", default=",".join(str(k) for k in DEFAULT_K_VALUES))
    ap.add_argument("--n-iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "pareto_v0"))
    args = ap.parse_args()

    seqs = args.seqs.split(",")
    k_values = [float(x) for x in args.k_values.split(",")]

    print(f"[sweep] seqs={seqs} k_values={k_values} n_iters={args.n_iters}", flush=True)
    print("Loading G1 retargeter (once, reused across all runs)...", flush=True)
    mr = build_retargeter()

    manifest = []
    t_sweep0 = time.time()
    for seq in seqs:
        pkl_path = os.path.join(GMR_OUT, f"g1_lafan_{seq}_stage.pkl")
        seq_out_dir = os.path.join(args.out_dir, seq)
        os.makedirs(seq_out_dir, exist_ok=True)
        for k in k_values:
            weights = make_weights(k)
            tag = k_tag(k)
            print(f"\n[run] seq={seq} k={k} weights={weights}", flush=True)
            t0 = time.time()
            pkl_fields, result = optimize(
                mr, pkl_path, weights, n_iters=args.n_iters, lr=args.lr,
                max_frames=args.max_frames)
            dt = time.time() - t0

            ts = time.strftime("%Y%m%d_%H%M%S")
            out_pkl = os.path.join(seq_out_dir, f"g1_lafan_{seq}_pareto_{tag}_{ts}.pkl")
            out_json = os.path.join(seq_out_dir, f"opt_result_{seq}_{tag}_{ts}.json")
            with open(out_pkl, "wb") as f:
                pickle.dump(pkl_fields, f)
            with open(out_json, "w") as f:
                json.dump({"dance": seq, "k": k, "tag": tag, "pkl_out": out_pkl,
                           "reference_pkl": pkl_path, **result}, f, indent=1)

            print(f"[done] seq={seq} k={k} wall_time={dt:.2f}s "
                  f"mean_track_err={result['mean_track_err_mm']:.2f}mm "
                  f"jerk {result['jerk_q_before']:.3e}->{result['jerk_q_after']:.3e} "
                  f"root_jerk {result['jerk_root_before']:.3e}->{result['jerk_root_after']:.3e} "
                  f"selfcoll_frames {result['selfcoll_frames_before']}->{result['selfcoll_frames_after']}",
                  flush=True)
            manifest.append({
                "seq": seq, "k": k, "tag": tag, "pkl_out": out_pkl,
                "opt_result_json": out_json, "reference_pkl": pkl_path,
                "wall_time_s": dt,
            })

    manifest_path = os.path.join(args.out_dir, f"sweep_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"seqs": seqs, "k_values": k_values, "n_iters": args.n_iters,
               "base_weights": {"smooth": BASE_SMOOTH, "selfcoll": BASE_SELFCOLL,
                                 "contact": BASE_CONTACT, "tracking": FIXED_TRACKING,
                                 "root_smooth": FIXED_ROOT_SMOOTH},
               "runs": manifest}, open(manifest_path, "w"), indent=1)
    print(f"\n[sweep done] {len(manifest)} runs in {time.time()-t_sweep0:.1f}s total")
    print(f"[sweep done] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
