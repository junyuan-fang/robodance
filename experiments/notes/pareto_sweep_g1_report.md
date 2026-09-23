# Pareto sweep v0 (G1): the first systematic weight sweep for WP2

Date: 2026-07-21. Follows `notes/wp2_round2_report.md` (round 2's verdict:
root/base jerk fully fixed, foot-skate substantially improved but NOT
resolved on fight1, +90.0% vs baseline with the hand-picked default weights
`tracking=30, smooth=2000, selfcoll=150, contact=10, root_smooth=1e5`).
Round 2's own recommendation was to run the paper's planned Pareto sweep
instead of more manual nudging — this is that sweep, run for the first time.

**Bottom line up front**: the sweep found a single weight setting
(`tracking=30, smooth=100, selfcoll=7.5, contact=0.5, root_smooth=1e5`,
i.e. round-2's `smooth`/`selfcoll`/`contact` scaled down by a factor of 20)
that gets skate to **at-or-below baseline on ALL THREE tested sequences,
including fight1** (walk1 -34.8%, dance1 -12.1%, fight1 -6.3% vs baseline),
while retaining the large jerk (-80% to -90%), root_jerk (-80% to -89%), and
self-collision (-55% to -93%) gains. This is a materially more optimistic
result than round 2's own speculation that fight1's residual gap might
reflect a genuine need for sequence-adaptive weighting — the sweep instead
shows round 2's hand-picked default was simply **over-regularized** relative
to what all three sequences actually need, calm and dynamic alike. See
"Interpretation" below for the important caveat this comes with. The
null-space projection analysis (step 5, the paper's core mechanism claim)
also came back positive and well-verified: 91-95% of the optimizer's
correction lives in the null space of the tracking Jacobian across all 3
sequences at this operating point.

## Sweep design

**Fixed**: `tracking=30` (the "budget" anchor everything else trades
against) and `root_smooth=1e5` (round 2 already swept this in isolation —
1e5/3e5/1e6/3e6 on dance1 — and found `root_jerk_m_s3` saturates at the
*smallest* tested value with zero further gain at 30x the weight; re-swept
here is not warranted, this assumption from the task brief is confirmed by
round 2's own numbers, `notes/wp2_round2_report.md` "Weight tuning" table).

**Swept**: `smooth`, `selfcoll`, `contact` — but not as an independent 3-D
grid. Round 2 already ran targeted A/B tests on 2 of these 3 weights'
relative proportions (contact-weight nudge 10→100, root_smooth ablation) and
found no evidence that *those specific ratios* (2000:150:10) were the
problem — what round 2 never tried was moving the WHOLE regularization
budget up or down relative to `tracking`. So this sweep holds the
smooth:selfcoll:contact ratio fixed at round 2's tuned proportions and
scales all three together by a single multiplier `k`:

```
smooth   = 2000 * k
selfcoll = 150  * k
contact  = 10   * k
tracking = 30        (fixed)
root_smooth = 1e5    (fixed)
```

`k=1.0` exactly reproduces round 2's default. Grid: `k ∈ {0, 0.05, 0.1, 0.2,
0.3, 1.0, 3.0, 10.0}` — 8 points, run on all 3 available sequences
(walk1/dance1/fight1) = 24 optimization runs. Started with a coarser 6-point
grid (`0, 0.1, 0.3, 1, 3, 10`), found the frontier's minimum sat between
`k=0` and `k=0.3` on all 3 sequences, and added `k=0.05` and `k=0.2` to
resolve the knee more precisely — this refinement is what surfaced `k=0.05`
as the actual minimum (a coarser grid stopping at `k=0.1` would have missed
that `k=0.1` is *not* the best point, see the tables below).

`k=0` is a real, meaningful endpoint, not a placeholder: `smooth=selfcoll=
contact=0` while `root_smooth` stays ON — "pure tracking + root-translation
smoothing only," the closest point on this frontier to raw per-frame IK.

**Known limitation of this design**: this is a 1-D sweep through weight
space (a single multiplier), not the full 3-D grid over
smooth/selfcoll/contact independently. It cannot distinguish "the *overall*
regularization budget was too high" (what it found) from "the *ratio*
between smooth/selfcoll/contact specifically needs to change" (not tested
here, though round 2's own targeted tests found no evidence for this
either). A true 3-D grid is flagged as future work if a follow-up wants to
rule this out rigorously — not attempted here given the time budget.

## Frontier data

All artifact metrics via `benchmark/eval_wp2.py`'s pipeline (`metrics.py::
analyze`, same structural foot-detector/skate/jerk/root_jerk/selfcoll as
round 1/2 and the baseline). Tracking error via `benchmark/metrics.py::
tracking_error` with `G1_WP2_KEYPOINTS` (`--wp2-keypoints`, the WP2-
compatible 5-body subset: pelvis + 2 wrists + 2 ankles) for direct
comparability with round 1/2's own numbers per `notes/
tracking_error_metric.md`. Baseline reference: `results/baseline_v0/
metrics_lafan_{seq}_20260721_1241.json`'s `unitree_g1` row (the
foot-detection-fixed baseline, same one round 2's comparison table used).

Full machine-readable data: `results/pareto_v0/pareto_metrics_merged_20260721.json`
(24 rows) + per-run `opt_result_*.json` + optimized pkls under
`results/pareto_v0/{walk1,dance1,fight1}/`.

### walk1 (baseline: skate 11.21 cm/s, jerk 432.6 rad/s³, root_jerk 46.95 m/s³, selfcoll 0.55%)

| k | skate cm/s (Δ%) | jerk rad/s³ (Δ%) | root_jerk m/s³ (Δ%) | selfcoll % (Δ%) | track mean/max mm |
|---|---|---|---|---|---|
| 0.00 | 13.27 (+18.4%) | 718.2 (+66.0%) | 9.02 (-80.8%) | 0.55% (-0.0%) | 1.39 / 28.4 |
| **0.05** | **7.31 (-34.8%)** | 86.3 (-80.1%) | 9.06 (-80.7%) | 0.04% (-92.7%) | 6.31 / 363.0 |
| 0.10 | 8.26 (-26.3%) | 81.8 (-81.1%) | 9.07 (-80.7%) | 0.03% (-94.5%) | 7.50 / 387.1 |
| 0.20 | 9.83 (-12.3%) | 78.5 (-81.9%) | 9.06 (-80.7%) | 0.01% (-98.2%) | 8.74 / 398.8 |
| 0.30 | 10.49 (-6.4%) | 76.9 (-82.2%) | 9.05 (-80.7%) | 0.01% (-98.2%) | 9.51 / 405.1 |
| 1.00 (round-2 default) | 12.31 (+9.8%) | 73.4 (-83.0%) | 9.04 (-80.7%) | 0.00% (-100.0%) | 12.03 / 414.5 |
| 3.00 | 13.52 (+20.6%) | 70.8 (-83.6%) | 9.03 (-80.8%) | 0.00% (-100.0%) | 14.27 / 428.7 |
| 10.00 | 14.33 (+27.8%) | 68.2 (-84.2%) | 9.42 (-79.9%) | 0.00% (-100.0%) | 16.18 / 438.9 |

### dance1 (baseline: skate 11.55 cm/s, jerk 1856.0 rad/s³, root_jerk 95.79 m/s³, selfcoll 7.56%)

| k | skate cm/s (Δ%) | jerk rad/s³ (Δ%) | root_jerk m/s³ (Δ%) | selfcoll % (Δ%) | track mean/max mm |
|---|---|---|---|---|---|
| 0.00 | 14.56 (+26.1%) | 2176.8 (+17.3%) | 10.66 (-88.9%) | 7.78% (+2.9%) | 1.91 / 56.5 |
| **0.05** | **10.15 (-12.1%)** | 191.3 (-89.7%) | 10.67 (-88.9%) | 2.46% (-67.5%) | 10.34 / 136.3 |
| 0.10 | 11.54 (-0.1%) | 181.9 (-90.2%) | 10.66 (-88.9%) | 1.57% (-79.2%) | 12.30 / 157.5 |
| 0.20 | 12.44 (+7.7%) | 174.6 (-90.6%) | 10.66 (-88.9%) | 1.32% (-82.5%) | 14.63 / 178.8 |
| 0.30 | 13.17 (+14.0%) | 171.1 (-90.8%) | 10.67 (-88.9%) | 1.17% (-84.5%) | 16.11 / 194.9 |
| 1.00 (round-2 default) | 14.46 (+25.2%) | 163.5 (-91.2%) | 10.64 (-88.9%) | 0.84% (-88.9%) | 20.41 / 233.9 |
| 3.00 | 15.30 (+32.5%) | 159.5 (-91.4%) | 10.71 (-88.8%) | 0.53% (-93.0%) | 23.43 / 276.9 |
| 10.00 | 15.44 (+33.7%) | 156.8 (-91.6%) | 11.12 (-88.4%) | 0.43% (-94.3%) | 25.40 / 291.7 |

### fight1 (baseline: skate 18.15 cm/s, jerk 1018.3 rad/s³, root_jerk 90.81 m/s³, selfcoll 2.78%) — the previously-disqualifying sequence

| k | skate cm/s (Δ%) | jerk rad/s³ (Δ%) | root_jerk m/s³ (Δ%) | selfcoll % (Δ%) | track mean/max mm |
|---|---|---|---|---|---|
| 0.00 | 23.69 (+30.5%) | 1338.6 (+31.5%) | 13.14 (-85.5%) | 2.71% (-2.5%) | 2.17 / 108.5 |
| **0.05** | **17.01 (-6.3%)** | 132.0 (-87.0%) | 13.16 (-85.5%) | 1.25% (-55.0%) | 9.79 / 369.6 |
| 0.10 | 20.62 (+13.6%) | 123.3 (-87.9%) | 13.17 (-85.5%) | 1.24% (-55.4%) | 11.58 / 343.3 |
| 0.20 | 25.55 (+40.8%) | 116.2 (-88.6%) | 13.16 (-85.5%) | 1.21% (-56.5%) | 13.60 / 359.4 |
| 0.30 | 28.26 (+55.7%) | 112.8 (-88.9%) | 13.17 (-85.5%) | 1.17% (-57.9%) | 14.88 / 378.6 |
| 1.00 (round-2 default) | 34.48 (+90.0%) | 104.7 (-89.7%) | 13.16 (-85.5%) | 1.09% (-60.8%) | 18.89 / 423.5 |
| 3.00 | 38.58 (+112.6%) | 99.6 (-90.2%) | 13.22 (-85.4%) | 0.86% (-69.1%) | 22.07 / 430.8 |
| 10.00 | 40.93 (+125.5%) | 95.7 (-90.6%) | 13.68 (-84.9%) | 0.84% (-69.8%) | 24.39 / 444.3 |

## The knee point: `k=0.05` (`tracking=30, smooth=100, selfcoll=7.5, contact=0.5, root_smooth=1e5`)

Skate vs `k` is **U-shaped on all three sequences**, with the minimum at
`k=0.05` on all three (not `k=0`, which is worse than `0.05` everywhere —
zero smoothing/contact regularization lets skate creep back up even though
tracking error is near-zero there, and jerk actually gets *worse* than
baseline at k=0 since nothing is regularizing it). This U-shape, consistent
across 3 different sequences with different dynamics, is a real frontier
shape, not noise — the coarser first-pass grid (stopping at `k=0.1`) would
have suggested "just go all the way to k=0," which the finer grid shows is
wrong.

At `k=0.05`, all three sequences get skate **at or below their own
baseline**: walk1 -34.8%, dance1 -12.1%, fight1 -6.3%. Jerk, root_jerk, and
self-collision all remain massively improved (jerk -80% to -90%, root_jerk
-80% to -89%, selfcoll -55% to -93%), just slightly less extreme than at
`k=1.0` for self-collision specifically (e.g. fight1 selfcoll -55.0% at
k=0.05 vs -60.8% at k=1.0) — see "Residual trade-off" below.

**Recommendation**: adopt `k=0.05` (i.e. `smooth=100, selfcoll=7.5,
contact=0.5`, `tracking=30` and `root_smooth=1e5` unchanged) as the new
default preset for the 12-robot sweep, replacing round 2's `k=1.0`
(`smooth=2000, selfcoll=150, contact=10`) defaults. This resolves the
specific "not ready for the unmodified 12-robot sweep" blocker round 2's
report ended on.

## Interpretation: does fight1 need different treatment, or was the default over-tuned?

The task brief flagged this as the key open question. **The finding here is
the more optimistic of the two possibilities**: a single weight setting
(`k=0.05`) works well for calm (walk1) and dynamic/acrobatic (fight1)
sequences alike — the SAME `k` is the minimum-skate point on all three. This
is a real reversal of round 2's own speculation ("fight1... may need a
genuinely different operating point... motivating adaptive/sequence-aware
weighting as future work") — the sweep instead shows round 2's default was
simply too heavily regularized for *all three* sequences it was tested on,
not specifically miscalibrated for fight1. `k=1.0`'s fight1 problem
(+90.0%) wasn't a "dynamic sequences are fundamentally different" issue, it
was sitting further out on a shared U-shaped curve than walk1/dance1 needed
to be to look acceptable (fight1's curve is simply steeper past the knee —
+13.6% at k=0.1 vs +55.7% at k=0.3 — punishing over-regularization harder
than the calm sequences do, but the MINIMUM is at the same k).

**Caveat on how far this generalizes**: this is 3 sequences on 1 robot.
"One k works for all sequences tested" is an empirical finding on this
specific set, not a proof that no sequence in the eventual 12-robot x
10-sequence (LAFAN1) matrix will need a different point — the honest
framing for the paper is "we found a single operating point that resolves
the fidelity-consistency trade-off's worst case in our current test set,"
not "we've shown sequence-adaptive weighting is unnecessary in general."
Re-validating `k=0.05` (or re-running a mini-sweep) on 2-3 more diverse
LAFAN1 sequences before committing it as the permanent default is a good
low-cost sanity check for whoever runs the 12-robot version.

## Residual trade-off (skate-optimal ≠ selfcoll-optimal)

Not every metric shares the same optimal `k`. Self-collision keeps
improving as `k` increases even as skate gets worse (e.g. fight1 selfcoll:
-55.0% at k=0.05 → -60.8% at k=1.0 → -69.8% at k=10.0) — a real, monotonic
trade-off, unlike skate's U-shape. At the recommended `k=0.05`, selfcoll
gains are still large (-55% to -93% across the 3 sequences) but not the
*most* selfcoll-optimal point on this frontier — that would require going
back toward higher `k`, which costs skate. This is the multi-objective
Pareto trade-off the sweep was designed to characterize, and `k=0.05` is a
reasonable single-point compromise (skate was this round's outstanding,
paper-blocking problem; selfcoll's round-2 gains were already large and not
flagged as blocking), not a claim that it's simultaneously optimal on every
axis. A genuine multi-objective frontier (skate-optimal vs selfcoll-optimal
vs jerk-optimal points differ) is itself worth showing in the paper as the
Pareto plot, rather than collapsing to one number.

## Wall-clock / GPU budget

24 optimization runs (curobo env, RTX 5090): 41.4s (first 18) + 14.3s (6
more) = **55.7s total**, ~2.3s/run, consistent with round 1/2's reported
1.5-2.6s per full-length run — confirms the "even 18-24 runs should be fast"
budget assumption from the task brief. Metrics evaluation (gmr env, MuJoCo,
24 pkls × 2 passes [`analyze` + `tracking_error`], one shared model load):
under 2 minutes total for all 24 rows (see `results/pareto_v0/eval_run.log`
timestamps). Null-space analysis (3 sequences, see below): ~6.5-13s of
Jacobian computation per sequence (2 Jacobians × 15 backward passes each) +
model build overhead; well within the 45-60 min timebox given for step 5.

## Null-space projection analysis (step 5, paper's core mechanism claim)

**Method**: for each (sequence, `k=0.05`) pair — the knee point identified
above — compute `Δq_t = q_opt_t - q_ik_t` (35-dim: 6 floating-base + 29
actuated, cuRobo's `q` convention) at each frame `t`. Compute the tracking
Jacobian `J_t` (15×35: the exact 5 links `TOOL_FRAMES`/`G1_WP2_KEYPOINTS`
WP2's own tracking loss uses — pelvis + 2 wrists + 2 ankles, stacked xyz)
via autograd, evaluated at `q_ik_t` (the natural linearization point since
the correction starts there). Project `Δq_t` onto `J_t`'s null space via the
standard pseudo-inverse projector `P_null = I - J^+J`, report `‖P_null Δq_t‖
/ ‖Δq_t‖` averaged over frames.

**Efficient Jacobian trick**: cuRobo's per-frame FK has no cross-frame
coupling, so summing one output component (one link, one xyz axis) over ALL
T frames and taking a single `autograd.grad` call yields that component's
Jacobian row at every frame simultaneously (cross-frame terms are
structurally zero). 5 links × 3 axes = **15 backward passes total**, giving
the complete `[T,15,35]` Jacobian regardless of T (7840 frames for walk1) —
this is what made computing this over full-length sequences tractable in
seconds rather than needing `O(T)` backward passes. Implementation:
`curobo/null_space_analysis.py::compute_jacobian`.

### Two bugs caught and fixed before trusting the result

Both are worth recording since they're reusable gotchas for anyone who
touches cuRobo's FK output from Python again:

1. **Buffer aliasing**: `robot_model.compute_kinematics()` reuses a FIXED
   output buffer across calls — confirmed by comparing
   `state.tool_poses.position.data_ptr()` across two separate calls with the
   same `[B,H,...]` shape (identical pointer, different Python objects).
   `tool_positions()` indexes a single link via basic integer indexing
   (`position[:, :, idx, :]`), which returns a VIEW, not a copy — so an
   uncloned position captured after one `compute_state` call silently starts
   reflecting a LATER call's data once that call overwrites the shared
   buffer. First finite-difference-verification attempt did exactly this
   (computed `q_plus`'s state, then `q_minus`'s state, before reading
   `pos_plus`), producing a bogus zero-valued FD reference and an apparent
   0.543m "error" against the true (nonzero) autograd Jacobian — this was
   NOT a Jacobian bug, it was a broken verification harness. Fixed by
   `.clone()`-ing positions immediately after each `compute_state` call,
   before the next call can overwrite the buffer. Same buffer-reuse gotcha
   family as round 2's `SelfCollisionDistance` `out_distance` shape bug —
   cuRobo's kernels generally assume single-shot forward-then-backward, not
   "call forward twice, then compare the two returned tensors."
2. **float32 finite-difference eps too small**: with bug 1 fixed, the
   default `eps=1e-5` FD check still failed (max err 1.49e-2 vs a 1e-3
   threshold). Swept `eps ∈ {1e-5, 1e-4, 1e-3, 3e-3, 1e-2}` and the error
   dropped MONOTONICALLY (1.49e-2 → 1.6e-3 → 2.3e-4 → 4.7e-5 → 1.8e-5) — the
   textbook float32 central-difference signature (too-small eps →
   catastrophic cancellation dominates for O(1)-scale positions in ~7-decimal
   precision; too-large eps → truncation error dominates), not a plateau at
   a fixed nonzero floor that would indicate a real discrepancy. Confirms
   the Jacobian trick is correct; default eps raised to `3e-3` (matching the
   sweep's sweet spot).

After both fixes, the FD check **passes cleanly on all 3 sequences**: max
`|autograd − finite_diff|` = 4.7e-5 m (fight1), 8.7e-5 m (dance1), 5.2e-5 m
(walk1) — all far under the 1e-3 m threshold, checked against 5 random
frames × 6 random DOF columns each.

### Result

| seq | ratio mean (at q_ik) | median | p10 | p90 | min | ratio mean (at q_opt, sensitivity check) | J min singular value (mean) | J condition number (mean) |
|---|---|---|---|---|---|---|---|---|
| walk1 | **0.9280** | 0.9457 | 0.8479 | 0.9833 | 0.4871 | 0.9208 | 0.048 | 57.7 |
| dance1 | **0.9549** | 0.9723 | 0.9019 | 0.9929 | 0.2566 | 0.9517 | 0.058 | 46.9 |
| fight1 | **0.9115** | 0.9325 | 0.8156 | 0.9819 | 0.2325 | 0.9040 | 0.063 | 42.4 |

**91-95% of the correction magnitude (‖Δq‖) lives in the null space of the
tracking Jacobian, on all 3 tested sequences, at the recommended `k=0.05`
operating point.** This is a strong positive result for the paper's core
mechanism claim: most of what the consistency terms (smoothness,
self-collision, contact) do to the trajectory is, to first order, "free" in
the sense of not perturbing what the tracking cost cares about — consistent
with the framing in `notes/related_work.md` that this decomposition is the
paper's differentiator from SPARK/KDMR/etc.

**Sensitivity check**: computing `J` at `q_opt` instead of `q_ik` (a
different, equally defensible linearization point) gives nearly identical
ratios (within ~0.7-1.0 percentage points on all 3 sequences) — the result
is not an artifact of which endpoint the Jacobian is evaluated at.

**Rank/conditioning diagnostics**: `J` (15×35, tracking 5 links × 3 axes
against 35 q-dims) is full row rank at every single frame checked on all 3
sequences (0.00% of frames have min singular value < 1e-6), and well-
conditioned (mean condition number 42-58, max never exceeds 1e6 on any
frame) — no numerically fragile configurations (e.g. a wrist near a
kinematic singularity) contaminating the average.

### Confidence level and what I'd want to double check further

**Medium-high confidence, with three explicit caveats**, stated honestly per
the task's request rather than overclaiming:

1. **First-order/linearization validity at outlier frames.** The projector
   is exact in the sense that it correctly answers "how much of Δq is in
   J(q_ik)'s null space *at q_ik*" — but Δq itself is not infinitesimal
   (track_mean ~6-12mm, track_max ~340-440mm at k=0.05, see the frontier
   tables). At the handful of frames with the largest tracking error, the
   robot's actual tracking Jacobian could differ meaningfully from `J(q_ik)`
   by the time the optimizer has moved to `q_opt`, so decomposing the FULL
   Δq (not an infinitesimal step) against a single fixed-point Jacobian is
   an approximation. The min-ratio frames (0.23-0.49, i.e. that specific
   frame's correction is 50-77% "expensive" in the tracking sense) are
   plausibly exactly these large-Δq outlier frames — worth checking directly
   (correlate per-frame ratio against per-frame ‖Δq‖) before citing the
   *tails* of this distribution, though the reported MEAN is likely robust
   since the sensitivity check (J at q_opt vs q_ik) agrees closely in
   aggregate.
2. **Per-frame decomposition ignores inter-frame coupling.** This analysis
   treats each frame's kinematics independently (correctly, since FK itself
   has no cross-frame coupling) but the OPTIMIZER's smoothness/contact terms
   DO couple frames — a correction that looks "free" for frame t's tracking
   Jacobian alone could still be constrained by what's optimal for frame
   t-1/t+1's smoothness. This frame-local analysis cannot see that
   interaction; it answers "is this frame's correction locally in the
   tracking null space," not "could this correction have been achieved with
   less total trajectory-wide movement." I believe this is the right
   question for the paper's claim (which is about *individual corrections*
   being cheap, not about global optimality), but flagging the distinction
   explicitly since it's easy to conflate the two.
3. **Only validated on G1, only at one weight setting.** All 3 null-space
   numbers use `k=0.05` — consistency across `k` (does the ratio stay high
   at, say, `k=1.0` or `k=10.0` too, or does it degrade as the correction
   gets larger?) was not checked given the time budget; would be a cheap and
   worthwhile follow-up (same script, different `--opt-pkl`) before treating
   "91-95%" as a robot/setting-independent constant rather than a specific
   measured point.

**What I would double-check given more time**: (a) the per-frame
ratio-vs-‖Δq‖ correlation mentioned in caveat 1, (b) re-running at 2-3 other
`k` values to see if the ratio is roughly constant or itself has a
"cheapness frontier," (c) an independent finite-difference cross-check of
the FULL Jacobian (not just 5 frames × 6 dofs) on at least one sequence, to
rule out any remaining subtle bug the spot-check might have missed (unlikely
given the clean, monotonic eps-sweep signature, but not literally exhaustive
verification).

## Files

- `curobo/pareto_sweep_g1.py` — sweep runner (reusable for 12-robot: swap
  `build_retargeter`/`GMR_OUT`/`GMR_DOF_ORDER` for per-robot equivalents,
  the sweep loop itself is robot-agnostic). Reuses `optimize()`/
  `LossWeights` from `wp2_prototype.py` unchanged.
- `curobo/null_space_analysis.py` — null-space projection analysis, with the
  two bugs above fixed and documented in the module docstring for reuse.
- `benchmark/eval_pareto.py` — combined artifact-metrics + tracking-error
  evaluator for sweep output (gmr env), driven by the sweep's manifest json
  so pkl/reference pairing is never filename-guessed.
- `results/pareto_v0/{walk1,dance1,fight1}/` — all 24 optimized pkls +
  per-run `opt_result_*.json` (cuRobo-internal numbers).
- `results/pareto_v0/sweep_manifest_20260721_133534.json` (first 18 runs, k
  ∈ {0,0.1,0.3,1,3,10}), `sweep_manifest_20260721_133815.json` (6 more, k ∈
  {0.05,0.2}).
- `results/pareto_v0/pareto_metrics_20260721.json` (first 18 rows),
  `pareto_metrics_refine_20260721.json` (6 more rows),
  `pareto_metrics_merged_20260721.json` (all 24, source for the tables
  above).
- `results/pareto_v0/null_space_{walk1,dance1,fight1}_k0p05_*.json` —
  null-space analysis results (one per sequence, all at the k=0.05 knee
  point).
- `results/pareto_v0/{sweep_run.log,eval_run.log}` — full run logs.

## Recommended next steps

1. Adopt `k=0.05` (`tracking=30, smooth=100, selfcoll=7.5, contact=0.5,
   root_smooth=1e5`) as the new default preset in `wp2_prototype.py` (a
   `"pareto_v0"` preset alongside the existing `"full"`, rather than
   overwriting `"full"` — keep round 2's point reproducible) before scaling
   to the 12-robot sweep.
2. Before fully committing to `k=0.05` as fixed across the whole fleet,
   sanity-check it on 1-2 more LAFAN1 sequences beyond the 3 used here
   (cheap — this sweep script makes that a ~5-line CLI change) given the
   "3 sequences on 1 robot" generalization caveat above.
3. If the paper wants the full multi-objective Pareto plot (not just the
   skate-focused knee point), the `pareto_metrics_merged_20260721.json` data
   already has everything needed (skate/jerk/root_jerk/selfcoll/tracking for
   24 points) — plotting is a straightforward follow-up, not re-running
   anything.
4. Null-space analysis: re-run at a couple more `k` values (cheap, same
   script) to see whether the 91-95% ratio is roughly constant across the
   frontier or itself varies — informative for how strongly to state the
   "nearly free" claim in the paper (constant-across-k would be a stronger
   claim than "true near this one point").
