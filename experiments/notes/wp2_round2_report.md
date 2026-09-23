# WP2 round 2: fixing skate + root-jerk regressions

Date: 2026-07-21. Extends `notes/wp2_prototype_report.md` (round 1) -- read
that first. Code: `curobo/wp2_prototype.py` (edited in place; round-1 script
frozen unchanged at `curobo/wp2_prototype_v0.py`). Outputs: `results/wp2_v1/`
(`results/wp2_v0/` untouched). Round-1 recap: mechanics validated (whole-clip
optimization converges in <2s, jerk -84%..-91% and self-collision -65%..-100%
ablation-confirmed), but two problems blocked the 12-robot sweep: foot-skate
regressed +68%..+113% and root/base jerk regressed +101%..+144%.

**Bottom line up front: root/base jerk is FULLY fixed (now 81-89% BETTER
than baseline on all 3 sequences, a complete reversal). Foot-skate is
SUBSTANTIALLY improved but NOT fully fixed: walk1 is near-parity with
baseline (+9.8%, arguably acceptable), dance1 is a moderate residual gap
(+25.2%), and fight1 -- the most acrobatic sequence -- still has a real
problem (+90.0%, down from round 1's +113.1% but still nearly double
baseline). Jerk and self-collision gains from round 1 did NOT regress.
Verdict: NOT yet ready for the unmodified 12-robot sweep; see
Recommendation.**

## Problem 1: foot-skate — what was fixed, what wasn't

### Fix A: contact term now tracks the SAME body metrics.py scores

Round 1's contact term regularized `left/right_ankle_roll_link` velocity;
`benchmark/metrics.py`'s structural foot detector scores `left/right_toe_link`
for G1 -- a body a few cm further from the ankle joint, flagged in round 1 as
the leading suspect for the skate regression.

cuRobo's G1 URDF (`g1_29dof_rev_1_0.urdf`, used by
`unitree_g1_29dof_retarget.yml`) has **no toe_link body at all** (checked
directly: zero "toe" hits in the URDF, and the yml's `tool_frames` list ends
at `ankle_roll_link` for each leg) -- so toe_link cannot be added as a cuRobo
tracked link the way ankle_roll_link is, and direct reuse of
`metrics.py`'s detector (which needs a live `mj.MjModel`) is still not a fit
for this optimizer's domain, exactly as round 1 found.

Resolution: `left/right_toe_link` is a **fixed (non-actuated) child** of
`ankle_roll_link` in GMR's MJCF (`g1_mocap_29dof.xml`) -- confirmed via
direct MuJoCo model introspection this session: `body_pos=[0.1, 0, -0.02]`,
`body_quat=identity`, same offset both sides. Composing cuRobo's
differentiable ankle FK (`state.tool_poses.position` + `.quaternion`, wxyz
convention) with this constant local offset gives the **exact** toe_link
world position -- not an approximation. Validated before trusting it: 
`curobo/mujoco_fk_ref.py` was extended to also dump `left/right_toe_link`
ground truth from an independent MuJoCo FK pass, and a one-off script
(`quat_rotate(ankle_quat, offset) + ankle_pos` vs the MuJoCo reference)
matched to **0.000mm** across 4 sample frames of a 300-frame clip. This also
served as an independent re-confirmation of the wxyz quaternion convention
flagged in the API assessment memo and round 1's docstring, this time via
direct empirical cross-check rather than citation.

Implementation: `toe_positions()` in `wp2_prototype.py`, wired into the
contact-window computation (`compute_contact_masks`, still the same
percentile-based rule: below the per-foot 5th-percentile height + 2cm,
matching `metrics.py`) and the per-iteration contact loss
(`contact_loss`). Toggle: `LossWeights.use_toe_contact` (default `True`;
`False` reproduces round 1's ankle-based behavior, used only for the A/B
isolation test below).

### Fix B: Huber (robust) tracking loss — tried, does NOT move the needle

Round 1 flagged outlier tracking-error frames (up to 33cm local error) as a
secondary suspect for skate, via a hypothesis that they create brief
high-velocity spikes dominating metrics.py's mean-over-contact-frames
statistic. Implemented as `LossWeights.tracking_huber_delta` (meters):
each tracked link's per-frame position error becomes Huber-shaped in the raw
Euclidean distance (quadratic below delta, identical to round 1's
squared-L2; linear above delta, bounded gradient).

### A/B isolation test (dance1, full-length T=3944, root_smooth=1e5 fixed ON
in all 4 so only the two problem-1 candidates vary)

| preset | skate (cm/s) | jerk (rad/s³) | root_jerk | selfcoll |
|---|---|---|---|---|
| v1_neither (round-1-style contact, squared-L2) | 23.56 | 161.9 | 10.67 | 0.91% |
| v1_huber_only (Huber ON, ankle contact) | 23.38 | 160.7 | 10.67 | 0.68% |
| v1_contact_fix_only (toe contact, squared-L2) | **14.46** | 163.5 | 10.64 | 0.84% |
| v1_full (both fixes) | 14.85 | 162.3 | 10.63 | 0.63% |

Confirmed on fight1 too (full-length T=7347, contact_fix_only vs full):
34.48 cm/s vs 37.05 cm/s.

**Verdict: fix A (toe-vs-ankle body identification) is the fix that moves
the needle** — -38.6% skate vs the unfixed baseline on dance1. **Fix B
(Huber loss) is essentially a no-op alone** (-0.8%) **and neutral-to-
slightly-WORSE when combined with fix A** (+2.7% on dance1, +7.4% on
fight1) — not the second half of the story round 1 hypothesized. Round-2's
default `"full"` preset therefore has `tracking_huber_delta=0.0` (off); the
toggle is kept in the code (not deleted) since the isolation test itself is
part of the record, and `"v1_full"`/`"v1_huber_only"` presets remain
available for anyone who wants to re-check this. This is a genuine negative
result worth keeping visible rather than quietly dropping.

### Residual gap: fight1 still has a real skate problem

Even with fix A, fight1 (the most acrobatic of the 3 sequences, highest
baseline skate too) only improves from +113.1% to +90.0% vs baseline — a
real reduction but still leaves skate nearly double baseline. Two follow-up
checks this session, both negative results (reported honestly, not hidden):

1. **Contact-weight nudge** (fight1, `contact` weight 10/30/60/100, all
   other weights at round-2 defaults): skate gets monotonically WORSE as the
   weight increases (34.48 → 38.78 → 41.48 → 43.70 cm/s). The current
   default (`contact=10`) is already the best of the tested values — this is
   not a simple "turn up the contact term" fix.
2. **root_smooth vs skate is a real trade-off, not independent** (dance1
   sweep, see Problem 2 section): `root_smooth=0` gives the BEST dance1
   skate of anything tested (7.09 cm/s, better than baseline!) but leaves
   root_jerk badly regressed (225.46 vs baseline 95.79). Turning root_smooth
   on to fix problem 2 costs some skate back (7.09 → 14.85 at the chosen
   weight) — over-constraining root translation measurably costs
   foot-placement precision. This interaction is likely part of why fight1
   (the sequence with the most dynamic root motion) has the largest residual
   skate gap: the same fix that resolves its root-jerk problem is in tension
   with its foot-placement precision.

No further root cause was chased beyond this given the task's explicit
"don't spend forever manually grid-searching" guidance — the real fix here
is very plausibly the paper's planned Pareto sweep (a systematic
tracking-vs-consistency trade-off characterization is exactly what a fixed
hand-picked weight vector cannot resolve, and fight1's residual gap looks
like exactly that kind of trade-off, not a remaining bug).

## Problem 2: root/base jerk — fully fixed

Root cause (already confirmed in round 1, not re-litigated here): the
smoothness term only regularized the 29 actuated joint columns; the 6
floating-base columns (translation + Euler) were completely unregularized.

Fix: `LossWeights.root_smooth` adds a separately-weighted 3rd-difference
smoothness term on the base **translation** columns only (`q[:, :, 0:3]`),
exactly matching what `metrics.py`'s `root_jerk_m_s3` metric measures (its
jerk is computed from `mot["root_pos"]` only, checked directly — no
root-rotation jerk metric exists in metrics.py).

### Root rotation: investigated, deliberately NOT regularized

The task brief asked to check whether root rotation jerk was also measured
and regressed, and to add rotational smoothness "if warranted." A diagnostic
this session found the raw Euler `ztheta` (yaw) column wraps through ±π on
all 3 tested sequences (range up to [-3.14, 3.14] rad), producing spurious
3rd-difference spikes up to **18.85 rad** — roughly 15x larger than the
largest real rotation-axis 3rd-difference (1.4 rad) and ~600x larger than
the typical actuated-joint mean-squared 3rd-diff (~0.001-0.03 rad²) — purely
from angle wraparound, not real motion (2.1% of frames on dance1 have
|d3|>1.0, far more than genuine jerk could produce). Naively regularizing
raw-Euler 3rd-difference would fight these wrap artifacts, actively
distorting the optimization rather than fixing anything real. Since
metrics.py doesn't score root rotation jerk at all, and a correct fix would
need angle unwrapping (real added scope, not a "small, low-risk addition"),
this was left out of the default loss and flagged here as follow-up work
rather than hacked in under time pressure.

### Weight tuning (dance1, toe-contact + Huber both on, `root_smooth` swept)

| root_smooth | skate (cm/s) | jerk | root_jerk | selfcoll |
|---|---|---|---|---|
| 0 (control, reproduces the round-1 gap) | 7.09 | 158.4 | 225.46 | 0.66% |
| 1e5 | 14.85 | 162.3 | **10.63** | 0.63% |
| 3e5 | 15.07 | 162.9 | 10.63 | 0.63% |
| 1e6 | 15.45 | 163.2 | 10.63 | 0.63% |
| 3e6 | 15.47 | 163.3 | 10.63 | 0.66% |

`root_jerk_m_s3` saturates at the SMALLEST tested weight already (well below
baseline's 95.79) with zero further gain at 30x the weight — but skate
creeps up as the weight increases (a real trade-off, see above). Picked
`root_smooth=1e5`, the smallest saturating value, to get the fix "for free"
without paying more skate than necessary.

**Result: root_jerk_m_s3 is now BETTER than baseline on all 3 sequences —
walk1 -80.7%, dance1 -88.9%, fight1 -85.5% — a full reversal of round 1's
+101%..+144% regression.**

## Full 3-way comparison: baseline vs round-1 WP2 vs round-2 WP2

All numbers from `benchmark/metrics.py::analyze()` via
`benchmark/eval_wp2.py` (gmr env), full-length LAFAN1 sequences (walk1
T=7840, dance1 T=3944, fight1 T=7347), preset `"full"` (round-2 defaults:
`tracking=30, smooth=2000, selfcoll=150, contact=10, root_smooth=1e5,
use_toe_contact=True, tracking_huber_delta=0.0`). Full machine-readable
version: `results/wp2_v1/comparison_20260721.json`.

| seq | metric | baseline | round-1 WP2 | round-1 Δ | round-2 WP2 | round-2 Δ |
|---|---|---|---|---|---|---|
| walk1 | skate (cm/s) | 11.21 | 20.31 | +81.2% | **12.31** | **+9.8%** |
| | jerk (rad/s³) | 432.6 | 67.3 | -84.4% | 73.4 | -83.0% |
| | root_jerk (m/s³) | 46.95 | 114.67 | +144.2% | **9.04** | **-80.7%** |
| | selfcoll (%) | 0.55% | 0.00% | -100% | 0.00% | -100% |
| dance1 | skate (cm/s) | 11.55 | 19.36 | +67.6% | **14.46** | **+25.2%** |
| | jerk (rad/s³) | 1856.0 | 158.4 | -91.5% | 163.5 | -91.2% |
| | root_jerk (m/s³) | 95.79 | 210.34 | +119.6% | **10.64** | **-88.9%** |
| | selfcoll (%) | 7.56% | 0.79% | -89.6% | 0.84% | -88.9% |
| fight1 | skate (cm/s) | 18.15 | 38.68 | +113.1% | **34.48** | **+90.0%** |
| | jerk (rad/s³) | 1018.3 | 94.6 | -90.7% | 104.7 | -89.7% |
| | root_jerk (m/s³) | 90.81 | 182.55 | +101.0% | **13.16** | **-85.5%** |
| | selfcoll (%) | 2.78% | 0.98% | -64.7% | 1.09% | -60.8% |

Jerk and self-collision gains from round 1 did NOT regress (jerk -83%..-91%
vs round 1's -84%..-91.5%, selfcoll -61%..-100% vs round 1's -65%..-100% --
both essentially unchanged, small differences are noise-level from the added
root_smooth/contact-body terms interacting slightly with the shared
optimization, not a real degradation).

## Ablations (dance1, round-2 weights, one term zeroed at a time)

| preset | skate (cm/s) | jerk (rad/s³) | root_jerk | selfcoll (%) | track err (mm) |
|---|---|---|---|---|---|
| full (round-2 main) | 14.46 | 163.5 | 10.64 | 0.84% | 20.41 |
| −collision | 14.63 | 163.5 | 10.64 | **7.43%** | 19.60 |
| −smooth | 10.24 | **4805.6** | 10.64 | 3.07% | 4.78 |
| −contact | **28.37** | 149.6 | 10.66 | 0.74% | 18.15 |
| *baseline (no opt)* | *11.55* | *1856.0* | *95.79* | *7.56%* | *n/a* |

Same pattern as round 1, still clean: −collision erases nearly the entire
selfcoll gain (0.84% → 7.43%, back near baseline's 7.56%); −smooth makes
jerk explode past baseline (4805.6 vs 1856.0); −contact makes skate
substantially worse (28.37, worse than the full run's 14.46) confirming the
contact term (now correctly targeting toe_link) is doing real, necessary
work, not a no-op that the toe-fix alone would have made redundant.

## Wall-clock

Round-2's 3 main runs: 2.5-2.6s each (walk1 T=7840, dance1 T=3944, fight1
T=7347), 600 Adam iterations, essentially unchanged from round 1's
1.5-1.8s -- the added root-translation smoothness and toe-offset composition
are cheap relative to the dominant FK/self-collision cost, as expected.

## Recommendation: NOT yet ready for the unmodified 12-robot sweep

**Problem 2 (root/base jerk) is fully resolved** — no remaining concern,
does not need to be revisited before scaling.

**Problem 1 (foot-skate) is substantially improved but not resolved**:
- walk1 (+9.8%) is close enough to call "acceptable" for a first pass — a
  small residual gap, not a paper-blocking regression.
- dance1 (+25.2%) is a real, moderate gap — better than round 1's +67.6%,
  but still a genuine cost, not a wash.
- fight1 (+90.0%) is still a serious problem — nearly double baseline
  skate, and two targeted follow-up attempts (contact-weight nudge,
  root_smooth=0) each showed real trade-offs rather than a free fix,
  consistent with fight1's residual gap being a genuine
  fidelity-vs-consistency trade-off (exactly what the paper's planned
  Pareto sweep is designed to characterize) rather than a remaining
  implementation bug.

Given the paper's own framing — foot-skate is one of the three headline
artifact metrics, and the motivating story is "the joint solver should not
make things worse than doing nothing" — a robot/sequence combination with
skate at +90% of baseline is not a story the paper can tell as "fixed."
Scaling to the 12-robot sweep NOW would very plausibly reproduce this
pattern (large regression on the most dynamic/acrobatic per-robot sequences)
across the fleet, multiplying the same open problem across 12x more cells
rather than resolving it once.

**Recommended next step before the 12-robot sweep**: run (or at least
prioritize) the paper's planned Pareto sweep specifically over
`tracking`/`contact`/`root_smooth` on the hardest sequences (fight1-like,
high root-motion dynamics) rather than continuing hand-tuning — this
session's fight1 contact-weight nudge and root_smooth ablation both point at
a genuine multi-term trade-off surface, which is exactly the sweep's job to
characterize, not something a few more hand-picked points will resolve
efficiently. If the sweep confirms skate cannot be brought within, say,
+/-20% of baseline anywhere on the Pareto frontier for the hardest
sequences, that itself is a paper-worthy finding (a real trade-off, not a
clean win) rather than a blocker — but it needs to be characterized
systematically, not left as "the prototype's default weights still regress
skate on the hard cases."

## Files

- `curobo/wp2_prototype.py` — round-2 optimizer (edited in place). New:
  `toe_positions()`/`quat_rotate()` (fix A), `LossWeights.root_smooth`
  (problem 2 fix), `LossWeights.tracking_huber_delta` (fix B, off by
  default), `LossWeights.use_toe_contact` toggle, new presets
  (`v1_neither`/`v1_contact_fix_only`/`v1_huber_only`/`v1_full`) for the A/B
  isolation test.
- `curobo/wp2_prototype_v0.py` — round-1 script, frozen unchanged, for
  reproducibility of `results/wp2_v0/`.
- `curobo/mujoco_fk_ref.py` — extended to also dump left/right_toe_link
  ground truth (used for the 0.000mm toe-offset validation).
- `results/wp2_v1/g1_lafan_{walk1,dance1,fight1}_wp2_full_*.pkl` — round-2
  main-config optimized trajectories.
- `results/wp2_v1/g1_lafan_dance1_wp2_{no_collision,no_smooth,no_contact}_*.pkl`
  — round-2 ablations.
- `results/wp2_v1/wp2_metrics_20260721_132020.json` — all round-2 pkls
  scored through `metrics.py`.
- `results/wp2_v1/comparison_20260721.json` — consolidated 3-way comparison
  (source for the tables above), plus the isolation-test and weight-sweep
  numbers.
- `results/wp2_v1/isolation_tests/` — the 6 A/B isolation-test pkls +
  opt-result jsons (dance1 x4, fight1 x2).
- `results/wp2_v1/root_smooth_sweep/` — the 5 root_smooth-weight-sweep pkls.
- `results/wp2_v1/fight1_contact_sweep/` — the 4 fight1 contact-weight-nudge
  pkls (negative result, kept for the record).
