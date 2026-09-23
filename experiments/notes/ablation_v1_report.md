# Ablation v1 (G1): loss-term ablation at the adopted `pareto_v0` operating point

Date: 2026-07-21. Consistency fix for the paper §4.3 flagged TODO
(`paper/draft_v0.md` provenance log item 2, `overleaf/main.tex`): the
published ablation was run at the **pre-sweep `k=1.0`** hand-picked default
(`smooth=2000, selfcoll=150, contact=10`), which the Pareto sweep
(`notes/pareto_sweep_g1_report.md`) later showed to be **over-regularized**
and replaced with `pareto_v0` (`k=0.05`: `smooth=100, selfcoll=7.5,
contact=0.5`, `tracking=30`, `root_smooth=1e5`). An ablation must ablate FROM
the configuration the paper actually advocates, so this re-runs the three
consistency-term ablations from `pareto_v0` as the base.

**Bottom line up front: all three qualitative conclusions from the original
`k=1.0` ablation HOLD at the lighter `k=0.05` operating point, and now hold
on all three sequences (walk1/dance1/fight1), not just dance1.** Removing
smoothness makes joint jerk explode past the raw-IK baseline; removing
self-collision erases essentially the entire self-collision gain (back to
~baseline); removing contact makes foot-skate substantially worse than the
full method (and above baseline). Each of the three consistency terms still
does real, independently-verified work protecting the metric it is meant to
protect. No conclusion reverses at the lighter regularization.

## Method

- Base preset: `pareto_v0` (`k=0.05`), the adopted operating point. Ablations
  zero ONE of `smooth` / `selfcoll` / `contact` at a time
  (`LossWeights.zeroed(...)`), leaving the other two plus `tracking=30` and
  `root_smooth=1e5` unchanged. `root_smooth` is an orthogonal,
  already-confirmed root-jerk fix, kept ON in every cell — exactly as the
  original `k=1.0` ablation kept it — so the ablation isolates the three
  consistency terms the paper discusses.
- Runner: `curobo/ablation_v1_g1.py` (reuses `optimize()`/`LossWeights` from
  `wp2_prototype.py` unchanged; writes an `eval_pareto.py`-compatible
  manifest). 4 presets (`full`=pareto_v0 re-run as in-batch reference,
  `no_smooth`, `no_selfcoll`, `no_contact`) × 3 sequences = **12 runs, 28.0s
  total** (curobo env, RTX 5090, ~2.3s/run — matches prior reports).
- Evaluation: `benchmark/eval_pareto.py` (gmr env, MuJoCo, `MUJOCO_GL=egl`) —
  the identical `metrics.py::analyze` (skate/jerk/root_jerk/selfcoll) +
  `tracking_error` (WP2 5-keypoint subset) pipeline used for the Pareto
  sweep and all baselines.
- The in-batch `full` re-run reproduced the Pareto sweep's `k=0.05` metrics
  exactly (walk1 skate 7.31, dance1 10.15, fight1 17.01 cm/s — identical to
  `pareto_metrics_merged_20260721.json`), confirming determinism and that
  `full` here == the paper's advocated method.

Data: `results/ablation_v1/ablation_metrics_20260721.json` (12 rows),
per-run pkls + `opt_result_*.json` under `results/ablation_v1/{walk1,dance1,
fight1}/`, manifest `ablation_manifest_20260721_204156.json`, logs
`ablation_run.log` / `eval_run.log`. Baseline (raw-IK) reference numbers from
`notes/pareto_sweep_g1_report.md` (same foot-detection-fixed baseline used
throughout).

## New ablation table (pareto_v0 / k=0.05 base)

Metrics: skate cm/s, jerk rad/s³, root_jerk m/s³, selfcoll % frames, tracking
error mean / max mm. **Bold** = the metric each ablation is meant to protect;
*italic* baseline row = raw per-frame IK (no optimization).

### walk1 (baseline: skate 11.21, jerk 432.6, root_jerk 46.95, selfcoll 0.55%)

| preset | skate | jerk | root_jerk | selfcoll % | trk mean/max mm |
|---|---|---|---|---|---|
| full (pareto_v0) | 7.31 | 86.3 | 9.06 | 0.04 | 6.31 / 363.0 |
| −smooth | 2.90 | **1465.6** | 9.04 | 0.23 | 3.78 / 493.6 |
| −selfcoll | 7.31 | 86.2 | 9.06 | **0.50** | 6.28 / 363.0 |
| −contact | **13.80** | 70.3 | 9.04 | 0.03 | 4.24 / 27.8 |
| *baseline* | *11.21* | *432.6* | *46.95* | *0.55* | *n/a* |

### dance1 (baseline: skate 11.55, jerk 1856.0, root_jerk 95.79, selfcoll 7.56%)

| preset | skate | jerk | root_jerk | selfcoll % | trk mean/max mm |
|---|---|---|---|---|---|
| full (pareto_v0) | 10.15 | 191.3 | 10.67 | 2.46 | 10.34 / 136.3 |
| −smooth | 7.43 | **3428.6** | 10.66 | 1.75 | 3.49 / 94.2 |
| −selfcoll | 10.17 | 190.4 | 10.67 | **7.48** | 10.06 / 137.0 |
| −contact | **21.91** | 176.4 | 10.66 | 1.93 | 9.21 / 132.2 |
| *baseline* | *11.55* | *1856.0* | *95.79* | *7.56* | *n/a* |

### fight1 (baseline: skate 18.15, jerk 1018.3, root_jerk 90.81, selfcoll 2.78%)

| preset | skate | jerk | root_jerk | selfcoll % | trk mean/max mm |
|---|---|---|---|---|---|
| full (pareto_v0) | 17.01 | 132.0 | 13.16 | 1.25 | 9.79 / 369.6 |
| −smooth | 15.29 | **2149.7** | 13.14 | 0.88 | 4.64 / 468.2 |
| −selfcoll | 17.04 | 131.8 | 13.16 | **2.75** | 9.73 / 369.1 |
| −contact | **27.80** | 108.8 | 13.15 | 1.24 | 7.53 / 186.5 |
| *baseline* | *18.15* | *1018.3* | *90.81* | *2.78* | *n/a* |

## Does each term still protect its metric at k=0.05? (the key question)

**Yes, all three, on all three sequences.**

1. **−smooth → jerk worsens past baseline.** Jerk jumps from the full
   method's 86–191 rad/s³ to 1466 (walk1), 3429 (dance1), 2150 (fight1) —
   in every case **worse than the raw-IK baseline** (432.6 / 1856.0 / 1018.3
   respectively). This is the original `k=1.0` finding ("removing smoothness
   makes jerk worse than doing nothing at all") reproduced on all three
   sequences. The explosion is somewhat smaller in absolute magnitude than at
   `k=1.0` (dance1: 3429 here vs 4806 at `k=1.0`) — expected, since the full
   method is less heavily regularized to begin with — but the qualitative
   conclusion (smoothness is essential; without it the solver produces a
   *jerkier* trajectory than raw IK) is unchanged. As at `k=1.0`, −smooth
   also gives the *best* skate and tracking of any variant (the same genuine
   three-way tension: dropping the smoothness constraint frees the other
   terms and tracking to move, at the cost of jerk).

2. **−selfcoll → self-collision gain erased.** Self-collision returns from
   the full method's 0.04 / 2.46 / 1.25 % right back to ~baseline: 0.50%
   (walk1, base 0.55), 7.48% (dance1, base 7.56), 2.75% (fight1, base 2.78).
   The self-collision term is doing essentially ALL of the self-collision
   improvement at `k=0.05`, just as the `k=1.0` ablation found (0.84→7.43% on
   dance1). Every other metric is within noise of the full run, confirming
   the term's effect is specific to self-collision.

3. **−contact → skate worsens past the full method and past baseline.** Skate
   rises from 7.31 / 10.15 / 17.01 to 13.80 / 21.91 / 27.80 cm/s — worse than
   the full method on all three, and **above the raw-IK baseline** on all
   three (11.21 / 11.55 / 18.15). Matches the `k=1.0` dance1 finding
   (14.46→28.37). The contact term (correctly targeting `toe_link`) is
   doing real, necessary foot-skate work at the lighter operating point too.

## Old (k=1.0) vs new (k=0.05) — dance1, the directly comparable cell

The original ablation (`notes/wp2_round2_report.md`) was reported on dance1
only. Direct comparison at that same sequence:

| preset | skate (1.0 → 0.05) | jerk (1.0 → 0.05) | selfcoll% (1.0 → 0.05) |
|---|---|---|---|
| full | 14.46 → 10.15 | 163.5 → 191.3 | 0.84 → 2.46 |
| −smooth | 10.24 → 7.43 | **4805.6 → 3428.6** | 3.07 → 1.75 |
| −selfcoll | 14.63 → 10.17 | 163.5 → 190.4 | **7.43 → 7.48** |
| −contact | **28.37 → 21.91** | 149.6 → 176.4 | 0.74 → 1.93 |

The full method at `k=0.05` is (as expected from the sweep) better on skate
and worse on self-collision than at `k=1.0` — that is the operating-point
change the paper already documents. The **ablation deltas point the same
direction and lead to the same conclusions at both operating points**. One
minor, non-headline sign difference: at `k=1.0`, −smooth's selfcoll (3.07%)
was *worse* than full's (0.84%); at `k=0.05`, −smooth's selfcoll (1.75%) is
*better* than full's (2.46%) — a second-order interaction (with less
smoothing the other terms get more room, and at the lighter budget that net
helps rather than hurts self-collision), not a reversal of any protected-
metric claim.

## Verdict

The consistency fix is complete and the paper's ablation conclusions are
**strengthened, not weakened**, by moving to the advocated operating point:
each of the three consistency terms provably protects its target metric at
`k=0.05`, and the finding now rests on three sequences instead of one. The
§4.3 ablation numbers should be updated from the `k=1.0` set to the
`k=0.05` (pareto_v0) set above; the qualitative discussion needs no
directional change.

## Files

- `curobo/ablation_v1_g1.py` — ablation runner (pareto_v0 base, reuses
  `optimize()`/`LossWeights`, eval_pareto-compatible manifest).
- `results/ablation_v1/{walk1,dance1,fight1}/` — 12 optimized pkls +
  per-run `opt_result_*.json`.
- `results/ablation_v1/ablation_metrics_20260721.json` — all 12 rows scored
  through the standard pipeline (source for the tables above).
- `results/ablation_v1/ablation_manifest_20260721_204156.json`,
  `ablation_run.log`, `eval_run.log`.
