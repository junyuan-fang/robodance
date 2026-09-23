# B3 baseline: Butterworth low-pass + foot-lock reprojection — vs B1 (per-frame IK)

Written by the PI directly (2026-07-21) after the building agent generated all data
(120 pkls, 12 robots × 10 LAFAN1 sequences, + 10 metrics JSON files) but stalled
before compiling the comparison three times in a row. Numbers below are computed
directly from `metrics_lafan_*.json` (B1, post foot-detection-fix) and
`metrics_b3_*.json` (B3) in this directory.

## Methodology

- **Filter**: 4th-order Butterworth low-pass, `scipy.signal.butter` + `filtfilt`
  (zero-phase, no lag) at **6 Hz cutoff**, applied to: `dof_pos` (all actuated
  joints), `root_pos`, and `root_rot` (converted to a rotation-vector
  representation before filtering to avoid quaternion-component/branch-cut
  artifacts, then converted back — a reasonable, correct choice).
- **Foot-lock**: contact windows detected on the ORIGINAL (pre-filter) B1
  trajectory via a velocity threshold (0.2 m/s) on the already-fixed structural
  foot-body detector from `metrics.py`; each detected window's foot position is
  reprojected/locked before a local correction is applied. (Implementation is in
  `benchmark/build_b3_baseline.py`, not independently re-audited by the PI beyond
  reading the function signatures — flag for a closer look before the number goes
  in the paper if anyone doubts it.)
- Applied to the full grid: 12 robots × 10 LAFAN1 sequences = 120 cells, same
  scope as the B1 baseline measurement, so every comparison below is apples-to-apples.

## Headline numbers (mean over all 120 robot×sequence cells)

| Metric | B1 (raw IK) | B3 (filtered+locked) | Δ | B3 wins |
|---|---:|---:|---:|---:|
| foot-skate (cm/s) | 17.38 | 16.86 | **−3.0%** | 77/120 |
| joint jerk (rad/s³) | 787.6 | 379.4 | **−51.8%** | **120/120** |
| root jerk (m/s³) | 95.17 | 42.66 | **−55.2%** | **120/120** |
| self-collision (% frames) | 18.7% | 18.8% | **+0.2%** | 50/120 |

## Per-sequence breakdown

| sequence | skate B1→B3 | jerk B1→B3 | root-jerk B1→B3 | selfcoll B1→B3 |
|---|---:|---:|---:|---:|
| dance1 | 10.57→9.10 | 1644.5→674.7 | 134.0→53.5 | 21.5%→21.5% |
| dance2 | 17.43→16.75 | 1121.8→505.6 | 118.6→60.5 | 19.3%→19.3% |
| fight1 | **49.57→53.17** | 864.3→385.3 | 117.1→48.6 | 17.0%→17.0% |
| fightsports1 | 18.84→19.95 | 769.0→345.2 | 101.8→47.0 | 16.8%→16.8% |
| jumps1 | 13.48→11.57 | 691.8→359.8 | 83.8→38.9 | 20.1%→20.1% |
| obstacles1 | 15.23→13.42 | 673.2→343.3 | 86.1→35.6 | 17.8%→18.0% |
| run1 | 13.91→13.17 | 723.9→393.4 | 109.3→53.4 | 17.9%→17.9% |
| **sprint1** | **9.00→9.72** | 577.2→301.7 | 81.0→36.0 | 24.7%→24.8% |
| walk1 | 16.37→13.48 | 422.4→255.9 | 61.0→29.8 | 14.8%→14.8% |
| walk3 | 9.37→8.30 | 387.4→228.7 | 59.0→23.3 | 17.5%→17.5% |

## Verdict — exactly the story the paper needs, verified rather than assumed

1. **Jerk (both joint and root): B3 wins EVERY cell, ~52-55% average reduction.**
   Expected and unsurprising — low-pass filtering directly attacks high-frequency
   content by construction. B3 is a genuinely strong, hard-to-beat baseline on
   this one axis; our method's own jerk gains (WP2: −83 to −91%) are bigger but
   not qualitatively different in kind.
2. **Self-collision: B3 is essentially a NULL result (+0.2%, wins only 50/120,
   i.e. coin-flip).** This is the important finding: smoothing a trajectory has
   **zero geometric awareness** — it cannot know two links are about to
   interpenetrate, so it structurally cannot fix self-collision no matter how
   it's tuned. This is the clearest, most defensible reason a joint
   geometry-aware optimizer (our method, or SPARK's) is necessary rather than
   "just filter it" — B3 is not a partial competitor here, it is not a
   competitor at all.
3. **Foot-skate: a real but weak/inconsistent win (−3.0% average, 77/120 cells,
   i.e. only 64% of cells improve).** Foot-locking helps on calm, predictable
   contact (walk1 −18%, walk3 −11%, jumps1 −14%) but actively HURTS on fast,
   short-duration-contact sequences — most strikingly **fight1 (+7.3%, 49.6→53.2)
   and sprint1 (+8.0%)**. This makes sense: the lock/reprojection assumption (one
   stable contact position per detected window) breaks down when real footwork
   is fast enough that the detected "window" is short, noisy, or the true contact
   point itself moves (a pivot, a kick, a quick step) — locking to a wrong
   assumed-static point can inject MORE slip than it removes.

## Why this matters for the paper's story

B3 is a real, hard-to-beat baseline on jerk specifically — our method should not
expect to win big there relative to B3 (though it still likely will by some
margin, per WP2's numbers). But B3's blindness to self-collision and its
inconsistent, sequence-dependent behavior on skate (helps calm motion, hurts
exactly the dynamic motion where WP2's own remaining problem also concentrates —
fight1) is a strong, honest motivation for a method that reasons about
tracking+smoothness+collision+contact JOINTLY rather than as an independent
post-hoc filter. Notably: **B3's fight1 regression on skate rhymes with WP2's own
still-unresolved fight1 skate gap** — both a naive filter AND our (still-tuning)
optimizer struggle most on the same hardest sequence. That's either a coincidence
worth a footnote or a real signal that fight1-class highly dynamic/acrobatic
motion is intrinsically harder for ALL kinematic-only consistency methods
(including ours) — worth keeping in mind when interpreting the Pareto sweep now
running on this exact question.

## Caveats

- Foot-lock's local IK correction step was not independently re-derived/audited
  by the PI, only read at the signature level — if the paper leans heavily on
  the B3 comparison, do a closer code read or a couple of solo-render spot-checks
  before trusting the exact numbers (the general PATTERN — strong jerk win, null
  selfcoll, inconsistent skate — is robust and expected regardless of small
  implementation details, so the story survives even if a number moves slightly).
- 6 Hz cutoff was not swept — a different cutoff could shift the jerk/skate
  trade-off point for B3 too (more aggressive filtering = better jerk, worse
  fidelity/more skate risk from over-smoothing real footwork). Not needed for
  the current story but worth flagging if a reviewer asks "did you tune B3
  fairly" — one cutoff value, chosen once, not swept, should be disclosed as such.
