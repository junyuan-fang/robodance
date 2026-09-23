# WP2 prototype report: 4-term whole-sequence trajopt (G1)

Date: 2026-07-21. Builds on `curobo/spike_convergence.py` (proved whole-clip
tracking+smoothness convergence) and `notes/curobo_api_assessment.md` (API
recon). Code: `curobo/wp2_prototype.py`. Outputs: `results/wp2_v0/`.

**Bottom line up front: the architecture works and is fast (sub-2s for a
full 4-term optimization on 4000-8000-frame G1 sequences, including the
55,414-pair self-collision kernel). Two of four loss terms do exactly what
they're supposed to and this is confirmed by independent ablations measured
through `benchmark/metrics.py` (not just the internal loss curves): jerk
drops 84-92%, self-collision drops 65-100%. But foot-skate — one of the
paper's three headline artifact metrics — gets WORSE across all 3 sequences
(+68% to +113%), and root/base jerk also gets worse (+101% to +144%). This
is not ready to scale to the 12-robot sweep as-is; see Recommendation.**

## What was built

`curobo/wp2_prototype.py` extends `spike_convergence.py`'s tracking+smoothness
loop with two new terms and combines all four behind a `LossWeights`
dataclass (easily sweepable — this is the first data point for the paper's
planned Pareto sweep, not a finished tuning):

1. **Self-collision** (`SelfCollisionTerm`, wraps
   `SelfCollisionDistance.apply` against `KinematicsState.robot_spheres`).
   **New gotcha found and fixed** (not in the prior API assessment): cuRobo's
   own `cost_self_collision.py` allocates the `out_distance` buffer as shape
   `(batch, horizon, 1)`. This is broken for autograd — the backward kernel
   computes `g_vec * grad_out_distance` where `g_vec` is
   `(B,H,num_spheres,4)`; a 3-D `(B,H,1)` gradient left-pads to `(1,B,H,1)`
   under broadcasting and then mismatches on the sphere-count dimension
   (reproduced directly: `RuntimeError: size mismatch at dim 2`). Fix:
   allocate `(B,H,1,1)` instead — identical flat memory layout (same numel,
   contiguous), so the CUDA kernel (told `b`/`h`/`num_spheres`/`num_pairs`
   explicitly, not inferred from `out_distance.ndim`) is unaffected, but now
   broadcasts correctly. This plausibly explains why the earlier assessment
   memo found `self_collision` never actually got registered/exercised in a
   real `MotionRetargeterCfg` cost-manager build — this path may simply not
   be exercised end-to-end anywhere in this cuRobo checkout. Sign convention
   (confirmed empirically via a brute-force sphere-pair-distance
   cross-check, see "Validation" below): **positive = penetrating** (depth in
   meters, already net of `sphere_padding`), `<=0` = clear.

2. **Foot-contact consistency**: self-contained heuristic, deliberately NOT
   wired to `benchmark/metrics.py`'s new kinematic-tree foot detector
   (checked — `find_leg_chains`/`pick_foot_in_chain` exist and the baseline
   re-runs at `results/baseline_v0/metrics_lafan_*_20260721_1231.json` show
   it's live and working). Not reused because it's a different domain (needs
   a live `mj.MjModel`; this optimizer only has cuRobo's URDF-derived
   `tool_frames`). Instead: contact windows are computed ONCE from the
   reference (pre-optimization) trajectory's `left_ankle_roll_link`/
   `right_ankle_roll_link` FK z-height (below per-foot 5th-percentile height
   + 2cm, same rule `metrics.py` uses), frozen for the whole optimization,
   and the loss penalizes horizontal velocity of those links during those
   windows. **Known mismatch, flagged as future unification work**:
   `metrics.py`'s structural detector actually picks `left/right_toe_link`
   for G1 (a few cm further from the ankle joint), and recomputes its
   contact window fresh from the OPTIMIZED trajectory rather than freezing it
   from the reference — this mismatch is the leading suspect for the skate
   regression (see Validation).

3. **Combined loss**: `LossWeights(tracking, smooth, selfcoll, contact)`
   dataclass + a `PRESETS` dict (`full`, `no_collision`, `no_smooth`,
   `no_contact`, `tracking_only`) for one-line ablations. Defaults
   (`tracking=30, smooth=2000, selfcoll=150, contact=10`) came from a short
   manual tuning pass on a 300-frame dance1 subset, not a rigorous sweep —
   the weight magnitudes differ by orders of magnitude because the 4 terms'
   natural units differ that much (tracking is m², smoothness is a squared
   3rd-difference of joint angle in rad² at ~1e-5 scale, etc.) — exactly why
   this needed to be a config object, not inline constants.

4. **Warm start = the baseline IK trajectory itself**, not IK+noise (unlike
   the convergence spike, which added noise specifically to stress-test
   convergence robustness). This prototype starts AT the reference and
   measures how far the 3 consistency terms pull it away while tracking
   fights to stay close — i.e., it directly measures the fidelity-vs-
   consistency trade-off the paper's pivoted claim is about.

Two bugs found and fixed during tuning, both worth flagging for the next
person touching this code:

- **Smoothness/jerk metric must be computed on the 29 actuated joint columns
  only** (`ACTUATED_SLICE = slice(6, None)`), not all 35 columns of cuRobo's
  `q`. The first 6 columns are floating-base x/y/z translation (meters) +
  Euler angles. For a locomoting sequence (walk1), the translation columns'
  raw 3rd-differences dominate the unsliced smooth_loss by orders of
  magnitude over the actual joint-angle jerk `metrics.py` measures, which
  meant an early version of this optimizer was mostly smoothing the walking
  path, not the joints, and let tracking error blow out to ~60mm mean before
  this was caught (see git history in this session's tool log; final
  runs use the sliced version throughout).
- **A100/StepLR-style LR decay was necessary**, not optional: fixed-LR Adam
  on the full loss shows the same late-run oscillation the convergence spike
  flagged for tracking-only Adam (contact_loss visibly climbs back up after
  ~200-300 iterations at fixed LR) — `torch.optim.lr_scheduler.StepLR` with
  `step_size=150, gamma=0.6` fixed this.

## Validation: self-collision term is not a no-op (task requirement)

Brute-force cross-check (see this session's tool transcript): random extreme
G1 joint configurations were sampled and checked against raw sphere-pair
distances (independent of the CUDA kernel) to find a genuinely penetrating
pose (min pair distance -138.6mm). Feeding that pose through
`SelfCollisionTerm`: `dist = 0.0105` (positive, i.e. flagged as penetrating,
matching the sign convention above) with **nonzero gradient** (`grad_norm =
0.00186`) flowing back to `q`. A clean IK pose gives `dist = 0`, zero
gradient. Confirms the term reacts correctly to real geometric penetration,
not a shape-broadcast fluke — this cross-check is also what surfaced the
`(B,H,1,1)` gotcha above (the naive `(B,H,1)` allocation errors out on
`.backward()` before ever reaching this test).

## Validation: before/after on 3 LAFAN1 sequences (the key test)

All numbers from `benchmark/metrics.py::analyze()` run in the `gmr` env
against the OPTIMIZED pkl (via `benchmark/eval_wp2.py`, which imports
`analyze()` directly rather than going through the ROSTER file-discovery, so
the original baseline pkls under `GMR/outputs/` were never touched) —
i.e. the SAME structural kinematic-tree foot detector used for the
already-fixed baseline numbers, not a different measurement path. Baseline
numbers are the latest structural-detector re-run
(`results/baseline_v0/metrics_lafan_*_20260721_1231.json`), not the older
pre-fix numbers. Full machine-readable comparison:
`results/wp2_v0/comparison_20260721_125346.json`.

| seq | metric | baseline | wp2 optimized | delta |
|---|---|---|---|---|
| walk1 (T=7840) | skate (cm/s) | 11.21 | 20.31 | **+81%** |
| | jerk (rad/s³) | 432.6 | 67.3 | **-84%** |
| | root jerk (m/s³) | 46.95 | 114.67 | **+144%** |
| | selfcoll (% frames) | 0.55% | 0.00% | **-100%** |
| dance1 (T=3944) | skate (cm/s) | 11.55 | 19.36 | **+68%** |
| | jerk (rad/s³) | 1856.0 | 158.4 | **-91%** |
| | root jerk (m/s³) | 95.79 | 210.34 | **+120%** |
| | selfcoll (% frames) | 7.56% | 0.79% | **-90%** |
| fight1 (T=7347) | skate (cm/s) | 18.15 | 38.68 | **+113%** |
| | jerk (rad/s³) | 1018.3 | 94.6 | **-91%** |
| | root jerk (m/s³) | 90.81 | 182.55 | **+101%** |
| | selfcoll (% frames) | 2.78% | 0.98% | **-65%** |

**Wall-clock**: 1.50-1.76s for the FULL 4-term optimization (600 Adam
iterations, 300-600 iters is enough to plateau) across all 3 sequences,
including the full 55,414-pair self-collision kernel every iteration. This
is well within the "seconds to low-minutes" the task brief anticipated, and
notably NOT meaningfully slower than the convergence spike's tracking-only
number once you account for the spike testing only 300 frames vs these
full-length sequences (3944-7840 frames) — self-collision's per-iteration
cost is real but small relative to FK, confirming the assessment memo's
structural expectation.

**Tracking error** (mean keypoint position error vs the original reference,
over 5 tool links: pelvis, both wrists, both ankles): 10.2mm (walk1), 17.5mm
(dance1), 15.2mm (fight1) — single-digit-cm, consistent with "some fidelity
traded for consistency" as intended. **However max tracking error is much
larger**: 277mm (walk1), 218mm (dance1), 326mm (fight1), concentrated at a
handful of specific frame clusters (e.g. walk1 frames 7488-7490,
consecutive) rather than spread evenly. Diagnosis (see next section): mixed
evidence, not a single clean cause.

### Honest diagnosis: why does skate get WORSE despite a much-improved contact loss?

This is the headline negative finding and deserves the "surface loudly, not
gloss over" treatment the task brief asked for. The optimizer's OWN contact
loss (horizontal ankle velocity during its frozen contact windows) drops by
2-4 orders of magnitude in every run (e.g. dance1: 0.0217 → 5.0e-6). Yet
`metrics.py`'s independently-measured skate gets substantially worse. Two
contributing factors, checked directly:

1. **Foot-body / contact-window mismatch** (documented as a known limitation
   above): the optimizer regularizes `ankle_roll_link` velocity during
   windows frozen from the REFERENCE trajectory; `metrics.py` measures
   `toe_link` velocity during windows recomputed fresh from the OPTIMIZED
   trajectory. These are close but not identical bodies/windows, so a
   reduction in one doesn't guarantee a reduction in the other.
2. **Outlier tracking-error frames create brief high-velocity spikes** that
   dominate `metrics.py`'s MEAN-over-contact-frames skate statistic even
   though they're a small fraction of frames. Checked two candidate causes
   for these outlier frames on walk1: (a) proximity to a baseline
   self-collision frame — only 2 of 14 checked hotspot frames were near one,
   ruling this out as the primary driver; (b) proximity to a locally
   high-jerk moment in the REFERENCE trajectory (the smoothness term fighting
   genuinely fast reference motion) — about half the hotspots (3197, 3488/89,
   5235) sit at the 89th-100th percentile of local reference jerk, consistent
   with over-smoothing fast transients, but the other half (7488-90, 7316)
   are at the 11th-37th percentile, NOT explained by this. **No single clean
   root cause identified** — most likely some combination of the above plus
   general behavior of jointly optimizing a very long (up to 7840-frame,
   227k-parameter) single Adam run with one fixed LR-decay schedule, where a
   few frames settle into a locally-favorable-for-other-terms configuration
   at tracking's expense. Flagging this as requiring more investigation
   (e.g. a robust/Huber tracking loss or a per-frame max-error penalty)
   rather than claiming a definitive explanation.

**Root/base jerk getting worse (+101% to +144%) is more straightforwardly
explained**: fixing the actuated-only smoothness bug (see above) means base
translation/rotation is now completely unregularized — a real gap, not a
mystery. Adding a small, separately-weighted base-smoothness term is
straightforward future work, deliberately not done here to keep this
prototype's scope to the 4 terms the task specified.

## Ablations (dance1, weights zeroed one at a time, measured through metrics.py)

| preset | skate (cm/s) | jerk (rad/s³) | root jerk | selfcoll (%) | track err (mm) |
|---|---|---|---|---|---|
| full (main) | 19.36 | 158.4 | 210.3 | 0.79% | 17.52 |
| −collision | 19.12 | 158.3 | 209.2 | **7.10%** | 16.61 |
| −smooth | 17.93 | **4671.9** | 220.9 | 3.27% | 2.19 |
| −contact | **24.95** | 148.9 | 154.9 | 0.63% | 15.89 |
| *baseline (no opt)* | *11.55* | *1856.0* | *95.79* | *7.56%* | *n/a* |

Each ablation does what it should, and — importantly — this is confirmed
through the INDEPENDENT `metrics.py` measurement, not just the internal loss
curves:

- **−collision**: selfcoll jumps from 0.79% back to 7.10%, essentially
  erasing the full run's improvement and landing right back near baseline's
  7.56%. Confirms the self-collision term is doing essentially ALL of the
  observed self-collision improvement, not some side effect of the other
  terms.
- **−smooth**: jerk explodes to 4671.9 — **worse than the original
  per-frame-IK baseline** (1856.0). Confirms smoothness is essential; without
  it, tracking+selfcoll+contact alone actively produce a MORE jerky
  trajectory than doing nothing. (Also has the best tracking error, 2.19mm,
  and best selfcoll of any variant, 3.27% — removing the smoothness
  constraint gives the other terms much more room to move, a genuine
  three-way tension worth remembering when tuning weights.)
- **−contact**: skate is worse (24.95) than the full run (19.36), which is
  BOTH worse than baseline (11.55) — i.e. the contact term has a real,
  directionally-correct partial effect (removing it makes things worse
  still) but is far from sufficient to fix the skate regression on its own.

## Recommendation

**Not ready to scale to the full 12-robot Pareto sweep yet.** The core
mechanics are validated and should NOT need to be revisited: whole-clip
optimization is fast (<2s even at full sequence length with the 55k-pair
self-collision kernel active every iteration), the self-collision and
smoothness terms are correctly wired and their effects are independently
confirmed via ablation through the paper's actual metrics pipeline, and the
`(B,H,1,1)` self-collision shape gotcha is now documented so nobody else
loses time on it. But two concrete things should be fixed before the 12-robot
run, both scoped and understood, not open-ended:

1. **Foot-skate regresses on every tested sequence** — the paper's own
   headline artifact metric getting worse is disqualifying for a "ready to
   scale" verdict on its face. Next step: reconcile the contact term's
   foot-body/window definition with `metrics.py`'s (either recompute contact
   windows from the current iterate instead of freezing them, or track
   `toe_link` instead of `ankle_roll_link`, or both), and investigate the
   outlier-tracking-error frames (robust loss or per-frame error cap) since
   they're implicated in inflating the mean skate statistic.
2. **Root/base jerk regresses** — straightforward fix (add a small,
   separately-weighted base-translation smoothness term), just not done in
   this pass to keep scope to the specified 4 terms.

Once those two are addressed, a real weight sweep (the paper's planned
Pareto analysis) should replace this prototype's ad hoc manually-tuned
defaults — the current weights get single-digit-cm mean tracking error with
big jerk/selfcoll wins, but they were picked by eyeballing ~10 configs on a
300-frame subset, not by any systematic search.

## Files

- `curobo/wp2_prototype.py` — the 4-term optimizer, `LossWeights` config,
  `PRESETS` for ablations, CLI (`--dance`, `--preset`, `--n-iters`, ...).
- `benchmark/eval_wp2.py` — evaluates WP2 output pkls through
  `metrics.py::analyze()` directly (gmr env), without touching the ROSTER
  baseline files.
- `results/wp2_v0/*.pkl` — optimized trajectories (drop-in pkl format:
  root_pos/root_rot xyzw/dof_pos/fps), one per (sequence, preset).
- `results/wp2_v0/opt_result_*.json` — per-run optimizer-side numbers
  (wall-clock, tracking error, internal loss curves' tail).
- `results/wp2_v0/wp2_metrics_20260721_124846.json` — all WP2 pkls scored
  through `metrics.py`.
- `results/wp2_v0/comparison_20260721_125346.json` — consolidated
  baseline-vs-optimized-vs-ablation comparison (source for the tables above).
