# LAFAN1 baseline_v0 — 10 sequences x 12 robots, step-0 pain quantification

**v1 (2026-07-21): corrected foot-skate numbers.** The original pass (kept
verbatim at `LAFAN1_SUMMARY_v0_broken_feet.md` for audit) used
`metrics.py::detect_feet`'s "two lowest-mean-z bodies over the clip"
heuristic, which turned out to be unreliable on ~62% of (seq,robot) cells
(single-foot picks, same-side double-picks, and on the acrobatic `fight1`
sequence two outright wrong bodies: `pnd_adam`'s `waistPitch` and the
external B5 baseline's `right_elbow_link`). `detect_feet` has been replaced
with a kinematic-tree-based structural detector (see `metrics.py` module
docstring and `find_leg_chains`/`pick_foot_in_chain`) plus a geometry-aware
sanity check; **all 120 of our own fleet's cells and all 9 B5 cells now
resolve via the structural method with zero sanity-check warnings** (full
detail in §5, new). **Jerk and self-collision numbers are unaffected by this
fix** (they never depended on `detect_feet`) and are unchanged from v0 —
reproduced here for completeness. **Bottom line: the paper's qualitative
conclusions survive the fix, and in one place (skate-vs-intensity
correlation) the corrected data makes the "skate is morphology-driven, not
intensity-driven" finding slightly stronger, not weaker** — see §2.

Generated 2026-07-21. Source: `results/baseline_v0/metrics_lafan_*_20260721_1241.json`
(mink per-frame-IK pipeline, per `benchmark/metrics.py`), plus the external
`unitree_B5_g1.json` comparison (regenerated same pass via `unitree_eval.py`).
Every number below is read directly out of those JSON files or computed
fresh from the pkls with the one-liners in the footnotes — nothing here is
invented. Robots and dance names as listed in `CLAUDE.md`'s experiment
matrix; `unitree_g1` uses the `_stage` pkl suffix.

## 1. Full per-robot x per-sequence tables (all 120 cells)

### foot skate (skate_cm_s — mean horizontal foot speed during ground contact)

| robot | walk1 | walk3 | run1 | jumps1 | obstacles1 | dance1 | dance2 | sprint1 | fight1 | fightsports1 |
|---|---|---|---|---|---|---|---|---|---|---|
| unitree_g1 | 11.21 | 8.58 | 13.50 | 8.47 | 11.09 | 11.55 | 15.86 | 9.07 | 18.15 | 12.89 |
| agibot_x2 | 14.00 | 8.57 | 11.26 | 10.57 | 12.62 | 10.82 | 10.81 | 6.14 | 13.83 | 15.22 |
| unitree_h1 | 19.74 | 11.96 | 14.58 | 19.59 | 16.90 | 9.72 | 23.47 | 10.31 | 74.70 | 30.47 |
| tienkung | 12.16 | 8.56 | 11.71 | 8.83 | 12.33 | 7.42 | 17.72 | 8.33 | 59.26 | 13.55 |
| kuavo | 15.92 | 7.08 | 14.36 | 15.03 | 15.11 | 8.75 | 21.12 | 9.43 | 73.79 | 24.08 |
| pm01 | 15.13 | 8.17 | 13.87 | 11.89 | 16.01 | 9.15 | 20.03 | 10.12 | 46.21 | 17.95 |
| noetix_n2 | 23.41 | 11.07 | 14.54 | 13.08 | 19.59 | 15.30 | 10.03 | 8.14 | 20.05 | 21.04 |
| unitree_h2 | 20.01 | 14.62 | 16.33 | 15.85 | 18.16 | 11.15 | 20.50 | 9.82 | 83.68 | 21.78 |
| booster_t1 | 22.94 | 10.96 | 14.30 | 13.95 | 19.78 | 15.39 | 9.23 | 7.84 | 19.99 | 17.05 |
| limx_oli | 12.48 | 9.04 | 14.65 | 14.08 | 12.06 | 9.46 | 21.72 | 8.18 | 64.71 | 19.47 |
| pnd_adam | 11.95 | 6.69 | 14.71 | 17.54 | 13.52 | 9.59 | 17.50 | 9.36 | **56.30** | 13.08 |
| unitree_h1_2 | 17.45 | 7.17 | 13.12 | 12.87 | 15.60 | 8.55 | 21.23 | 11.25 | 64.15 | 19.44 |

\* pnd_adam/fight1 was 102.0 in v0 (garbage: detector had picked `waistPitch`
as a "foot"). Now `left_foot_end_link`/`right_foot_end_link`, verified sane
(§5) — **56.3, still the highest in pnd_adam's row but now a real foot-skate
number**, not a torso-motion artifact.

### jerk (jerk_mean_rad_s3 — mean |d³q/dt³| over actuated dofs) — UNCHANGED from v0

| robot | walk1 | walk3 | run1 | jumps1 | obstacles1 | dance1 | dance2 | sprint1 | fight1 | fightsports1 |
|---|---|---|---|---|---|---|---|---|---|---|
| unitree_g1 | 433 | 467 | 931 | 796 | 743 | 1856 | 1284 | 653 | 1018 | 878 |
| agibot_x2 | 346 | 348 | 630 | 592 | 574 | 1422 | 1000 | 476 | 747 | 660 |
| unitree_h1 | 459 | 361 | 784 | 750 | 716 | 1678 | 1093 | 633 | 898 | 806 |
| tienkung | 433 | 434 | 744 | 735 | 699 | 1772 | 1220 | 574 | 868 | 786 |
| kuavo | 437 | 365 | 725 | 640 | 662 | 1614 | 1050 | 583 | 821 | 723 |
| pm01 | 424 | 358 | 644 | 619 | 592 | 1547 | 1080 | 504 | 787 | 708 |
| noetix_n2 | 407 | 373 | 748 | 681 | 689 | 1591 | 1079 | 650 | 850 | 734 |
| unitree_h2 | 399 | 361 | 583 | 613 | 590 | 1439 | 1038 | 476 | 764 | 736 |
| booster_t1 | 405 | 343 | 628 | 706 | 621 | 1673 | 1141 | 514 | 846 | 703 |
| limx_oli | 373 | 344 | 592 | 590 | 563 | 1433 | 1020 | 471 | 758 | 696 |
| pnd_adam | 475 | 432 | 881 | 764 | 731 | 1646 | 1145 | 735 | 1027 | 908 |
| unitree_h1_2 | 477 | 462 | 797 | 815 | 900 | 2064 | 1311 | 657 | 986 | 890 |

### self-collision (selfcoll_frame_frac) — UNCHANGED from v0

| robot | walk1 | walk3 | run1 | jumps1 | obstacles1 | dance1 | dance2 | sprint1 | fight1 | fightsports1 |
|---|---|---|---|---|---|---|---|---|---|---|
| unitree_g1 | 0.5% | 1.9% | 2.2% | 12.0% | 6.7% | 7.6% | 14.2% | 20.6% | 2.8% | 3.9% |
| agibot_x2 | 52.6% | 52.4% | 42.2% | 59.1% | 28.3% | 46.1% | 50.5% | 41.2% | 31.2% | 30.6% |
| unitree_h1 | 19.7% | 6.7% | 11.5% | 12.3% | 14.2% | 28.7% | 7.7% | 11.8% | 25.7% | 27.0% |
| tienkung | 0.1% | 8.5% | 1.0% | 3.5% | 3.0% | 8.8% | 8.3% | 14.8% | 2.0% | 2.6% |
| kuavo | 8.4% | 7.7% | 11.1% | 20.5% | 14.1% | 18.2% | 8.0% | 9.2% | 8.8% | 9.0% |
| pm01 | 11.7% | 34.6% | 38.1% | 23.5% | 33.9% | 25.4% | 25.7% | 61.1% | 18.9% | 17.7% |
| noetix_n2 | 7.0% | 5.4% | 7.0% | 18.8% | 12.8% | 12.6% | 15.6% | 16.4% | 6.0% | 5.0% |
| unitree_h2 | 1.6% | 8.8% | 4.3% | 2.6% | 6.1% | 9.4% | 12.6% | 21.0% | 9.4% | 7.1% |
| booster_t1 | **75.4%** | **77.1%** | **93.4%** | **85.4%** | **90.3%** | **88.5%** | **82.0%** | **86.5%** | **94.2%** | **92.6%** |
| limx_oli | 0.2% | 6.8% | 3.5% | 2.2% | 2.8% | 10.3% | 6.1% | 12.4% | 5.0% | 4.9% |
| pnd_adam | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% |
| unitree_h1_2 | 0.0% | 0.0% | 0.1% | 0.7% | 0.9% | 1.9% | 1.3% | 1.5% | 0.5% | 1.0% |

### Per-sequence means (avg over 12 robots)

| sequence | skate mean (cm/s) | skate range | jerk mean (rad/s³) | selfcoll mean |
|---|---|---|---|---|
| walk1 | 16.37 | 11.2–23.4 | 422 | 14.8% |
| walk3 | 9.37 | 6.7–14.6 | 387 | 17.5% |
| run1 | 13.91 | 11.3–16.3 | 724 | 17.9% |
| jumps1 | 13.48 | 8.5–19.6 | 692 | 20.1% |
| obstacles1 | 15.23 | 11.1–19.8 | 673 | 17.8% |
| dance1 | 10.57 | 7.4–15.4 | 1645 | 21.5% |
| dance2 | 17.43 | 9.2–23.5 | 1122 | 19.3% |
| sprint1 | 9.00 | 6.1–11.2 | 577 | 24.7% |
| fight1 | 49.57 | 13.8–83.7 | 864 | 17.0% |
| fightsports1 | 18.84 | 12.9–30.5 | 769 | 16.8% |

(v0 had, e.g., obstacles1 mean 77.81 cm/s with a 187.9 outlier — that outlier
is gone; see §5.)

## 2. Does artifact severity track motion intensity? — Spearman, computed not eyeballed

**Method** [footnote a]: unchanged from v0 — `root_speed` (pelvis translation
speed, m/s) and `dof_delta` (joint-space "busyness", rad/s) are computed
fresh from the pkls, independent of `detect_feet`, so their values are
**identical to v0**; only the skate side of the correlation changes here.

### Spearman correlations (intensity proxy vs sequence-mean artifact metric, n=10)

| proxy | vs skate_cm_s (NEW) | vs skate_cm_s (v0, broken) | vs jerk_rad_s3 | vs selfcoll_frac |
|---|---|---|---|---|
| root_speed | ρ=−0.079, p=0.829 | ρ=0.564, p=0.090 | ρ=−0.212, p=0.556 | ρ=0.103, p=0.777 |
| dof_delta | ρ=0.248, p=0.489 | ρ=−0.115, p=0.751 | **ρ=0.891, p=0.001** | ρ=0.406, p=0.244 |

**Honest verdict, updated:**
- **Jerk and self-collision correlations are byte-for-byte unchanged** from
  v0 (they never touched `detect_feet`) — jerk still tracks joint-space
  intensity strongly (ρ=0.89, p=0.001, with the same definitional caveat as
  before: both are derivatives of the same joint trajectory), self-collision
  still shows no significant correlation with either proxy.
- **Foot skate's correlation with root_speed actually got WEAKER and lost
  its (already-marginal) suggestiveness**: ρ went from 0.564 (p=0.090, just
  outside significance) to **−0.079 (p=0.829, no relationship at all)**.
  This is the opposite of "the fix revealed a hidden intensity trend" — if
  anything, cleaning up the broken single-foot/same-side/garbage-body picks
  removed noise that had been *coincidentally* correlated with root speed,
  and the true signal is that skate has **no meaningful relationship with
  either intensity proxy**. `dof_delta` vs skate stays non-significant too
  (ρ=0.248, p=0.489, up slightly from −0.115 but nowhere near significant at
  n=10).
- **This makes the "skate is morphology-dominated, not intensity-dominated"
  finding from v0 slightly STRONGER, not weaker**, now that it's measured
  on data with zero flagged detection warnings across all 120 cells: motion
  "difficulty" genuinely does not predict foot-skate severity in this fleet;
  per-robot morphology does (§4).

**Bottom line for the paper's motivation, updated**: unchanged in direction
from v0 — artifact severity does not cleanly track a single intensity axis;
jerk tracks joint-space tempo (with the definitional caveat), skate and
self-collision are morphology-driven. The correction to `detect_feet` did
not change this conclusion; it removed a coincidental, non-significant
correlation and left the "no relationship" finding intact and better-evidenced.

## 3. Unitree B5 (external published baseline) comparison — unitree_g1, 9/10 sequences

B5 = `lvhaidong/LAFAN1_Retargeting_Dataset` (Interaction-Mesh + IK, explicit
end-effector pose + joint velocity constraints "for anti-foot-slip", per
their README — see `notes/datasets.md`). No `obstacles1` counterpart on
their side. Frame counts match exactly on all 9 sequences.

| sequence | ours skate | B5 skate | ours jerk | B5 jerk | ours selfcoll | B5 selfcoll | frames |
|---|---|---|---|---|---|---|---|
| dance1 | 11.55 | 14.13 | 1856 | 1016 | 7.6% | 16.6% | 3944/3945 |
| dance2 | 15.86 | 18.65 | 1284 | 729 | 14.2% | 18.9% | 6771 |
| walk1 | 11.21 | 22.65 | 433 | 305 | 0.5% | 5.8% | 7840 |
| walk3 | 8.58 | 13.98 | 467 | 284 | 1.9% | 8.0% | 7399 |
| run1 | 13.50 | 15.69 | 931 | 602 | 2.2% | 3.6% | 7135 |
| sprint1 | 9.07 | 11.64 | 653 | 423 | 20.6% | 12.1% | 8194 |
| fight1 | 18.15 | 23.56 | 1018 | 631 | 2.8% | 10.5% | 7347 |
| fightsports1 | 12.89 | 20.60 | 878 | 530 | 3.9% | 26.4% | 7355 |
| jumps1 | 8.47 | 16.34 | 796 | 475 | 12.0% | 13.2% | 7334 |

fight1 is no longer flagged — both sides now pick clean, structural,
sanity-checked feet (ours: `left/right_toe_link`; B5: `left/right_toe_link`
too, same model). The B5 fight1 skate number went from a v0 flagged/garbage
27.9 (`right_elbow_link` mistaken for a foot) to a clean **23.56**.

**Verdict, reported straight, updated:** the published external baseline,
despite explicitly engineering anti-foot-slip velocity constraints, **still
has higher foot skate than our vanilla per-frame-IK baseline on every single
one of the 9 comparable sequences (9/9, unchanged from v0)** — now on fully
clean data, including the previously-flagged fight1 (18.15 vs 23.56, ours
still lower). It also still has **uniformly lower jerk** (unchanged, jerk
wasn't affected by the fix) — consistent with velocity-constrained IK
smoothing joint motion at the cost of per-frame tracking tightness.
Self-collision is mixed as before (B5 worse on 7/9, better on sprint1).
**The core motivating claim — the published industry baseline trades more
foot slip for smoother joints rather than beating our baseline outright —
survives the foot-detection fix unchanged, and is now demonstrated on 9/9
sequences with zero data-quality caveats instead of 8/9-clean-plus-1-flagged.**

## 4. Cross-robot pattern (informal — full regression is deferred)

Per-robot means across all 10 sequences (avg over 10 rows per robot):

| robot | ndof | mean skate (cm/s) | mean jerk (rad/s³) | mean selfcoll |
|---|---|---|---|---|
| unitree_g1 | 29 | 12.04 | 905.9 | 7.25% |
| agibot_x2 | 31 | **11.38** (best) | 679.6 (best) | 43.42% |
| unitree_h1 | 19 | 23.14 | 817.9 | 16.54% |
| tienkung | 29 | 15.99 | 826.6 | 5.27% |
| kuavo | 29 | 20.47 | 762.0 | 11.50% |
| pm01 | 24 | 16.85 | 726.2 | 29.07% |
| noetix_n2 | 18 | 15.62 | 780.1 | 10.66% |
| unitree_h2 | 31 | **23.19** (worst) | 699.9 | 8.30% |
| booster_t1 | 23 | 15.14 | 758.1 | **86.53%** (worst by far) |
| limx_oli | 31 | 18.59 | 683.9 | 5.42% |
| pnd_adam | 25 | 17.02 | 874.4 | 0.02% (best) |
| unitree_h1_2 | 27 | 19.08 | **935.9** (worst) | 0.80% |

**This table changed substantially from v0** (where `unitree_h1` was called
the clear skate outlier at 73.15 cm/s mean, worst by a wide margin, driven
heavily by a since-corrected 187.9 cm/s single-cell spike on obstacles1 and
a since-corrected garbage fight1 read elsewhere in the fleet). With clean
detection:

- **agibot_x2 (11.38) and unitree_g1 (12.04) are now the two best on skate**,
  essentially tied, both clearly ahead of the rest of the fleet (next-best
  is booster_t1 at 15.14). v0 had unitree_g1 alone as "best" with h1 as a
  dramatic outlier "worst"; that outlier status does not survive the fix —
  h1's true mean is 23.14, closer to the middle-to-back of the pack, tied
  closely with unitree_h2 (23.19) for worst rather than standing far apart
  from everyone else. **The v0 claim "unitree_h1 is a genuine morphology
  effect (short/stiff ankle?)" should be treated as unconfirmed / likely
  partly a detection artifact** — it was built on numbers that included at
  least one now-corrected outlier cell; a fresh morphology explanation for
  h1/h2's now-modest gap over the pack would need independent support before
  going in the paper.
- **booster_t1** is still a self-collision outlier by a wide margin — this
  metric is unaffected by the fix and the finding is unchanged (see §7 for a
  root-cause verdict, new this pass).
- **pnd_adam** and **unitree_h1_2** are still near-zero on self-collision
  (unaffected by the fix, unresolved open question as in v0).

**DOF vs severity (informal, n=12, not a real regression), updated:**
Spearman between `ndof` and each robot-mean metric: skate ρ=0.057 (p=0.861,
was −0.05/p=0.88 in v0 — still no correlation), jerk ρ=−0.40 (p=0.19,
unchanged), selfcoll ρ=−0.21 (p=0.51, unchanged). **Still no meaningful
DOF-count correlation with any artifact metric.** The specific "worst skate
robot" example changes (was h1 at 19 dof, now effectively a tie between h1
19-dof and h2 31-dof — spanning the full DOF range), if anything reinforcing
the "no DOF trend" conclusion rather than weakening it.

## 5. The foot-detection fix (new this pass) — method, verification, and residual limits

**What changed:** `benchmark/metrics.py::detect_feet` no longer picks "the
two lowest-mean-z bodies over the clip." It now:

1. Walks each robot's MJCF body tree from the floating-base root
   (`find_leg_chains`), and on each branch stops at the shallowest body
   whose name contains "hip" or "leg" (excluding decorative `*sphere`
   marker bodies like `hips_sphere`) — this identifies the two leg
   kinematic chains structurally, not by height.
2. Within each confirmed leg-chain subtree, picks the most foot-specific
   body by name tier: `foot_end` > `foot` > `toe` > `ankle`
   (`pick_foot_in_chain`). 11/12 robots resolve at the `foot_end` tier
   (`*_foot_end_link`, a marker body used consistently across the ccrp
   toolkit's models); `unitree_g1` (no `foot_end` body in its MJCF) resolves
   at the `toe` tier (`*_toe_link`).
3. Falls back to the old z-height heuristic ONLY if a robot's naming doesn't
   yield exactly two clean leg chains, printing a loud `[WARN]` and tagging
   the row `foot_detection_method: "fallback_zheight"` — **this never
   triggered across all 120 of our fleet's cells or the 9 B5 cells**, i.e.
   every robot's naming was structurally resolvable.
4. Sanity-checks the pick: estimates a per-robot, per-leg-chain floor height
   from the actual lowest point of the leg's own collision geoms
   (`estimate_floor_z`/`geom_low_z`, adapting the exact vertex/capsule/
   cylinder/box lowest-point math GMR's `scripts/prep_web_dance.py` already
   used for `unitree_g1`'s foot-grounding correction, generalized to every
   geom type appearing across the fleet's leg chains), then checks the
   picked foot's z-trajectory actually gets within 8cm of that floor on
   ≥3% of frames. **Zero warnings fired across all 129 (120 + 9) scored
   rows in this pass.**

**Why not just fix the old heuristic's y-offset filter?** The old heuristic's
core flaw wasn't the same-side filter, it was that "lowest mean-z over the
clip" is a *statistical* property of the whole trajectory, so a single
transiently-low non-foot body (a hand during a roll, the waist during a deep
bend) could win outright, especially on short/acrobatic clips where "mean"
z is noisy. The structural detector never even considers non-leg bodies as
candidates, so it's not fooled by transient height regardless of clip length
or acrobatics — this is what fixed `pnd_adam`/`fight1` and the B5
`right_elbow_link` pick (§ old-v0 §5) outright, and evidently also fixed ~40
other cells that weren't flagged as outright garbage in v0 but were silently
picking a single foot or double-counting one side (the "~62% of cells" figure
from v0's caveats).

**Confirmed-broken cells, before/after:**

| cell | v0 pick (broken) | v0 skate | v1 pick (structural) | v1 skate |
|---|---|---|---|---|
| pnd_adam / lafan_fight1 | `waistPitch` (only 1 body found; same-side filter never found a 2nd) | 102.0 | `left_foot_end_link`, `right_foot_end_link` | 56.3 |
| B5 (unitree_g1) / lafan_fight1 | `left_toe_link`, `right_elbow_link` | 27.9 | `left_toe_link`, `right_toe_link` | 23.56 |

**Spot-checks on 3 other robots' fight1 picks** (chosen because fight1 is
the sequence where v0 had known failures, so it's the highest-suspicion
sequence for latent errors): `unitree_h1` → `left_foot_end_link`,
`right_foot_end_link` (structural, no warning); `kuavo` → same tier, same
result; `limx_oli` → same. All three are genuine leg-chain terminal bodies,
not the achilles-rod or `contact_foot_heel/center/tip_*` alternate bodies
that also live in some of these subtrees (see `pick_foot_in_chain`'s tier
priority, which resolves `limx_oli` uniquely at the `foot_end` tier before
those alternates are even considered).

**Residual limitations of the new detector (nothing is perfect):**

1. **Name-dependent.** The "hip"/"leg" leg-root keywords and the
   `foot_end`/`foot`/`toe`/`ankle` foot-tier keywords are English-language
   substring matches tuned to the 12 robots in this fleet's actual MJCF
   naming (verified by reading every model's body tree, not guessed). A
   13th robot with a genuinely different naming convention (non-English,
   numeric-only link IDs, etc.) could fail the leg-chain match; that's
   exactly what the loud fallback + `foot_detection_method` field is for —
   it will not fail silently, but it also won't self-heal.
2. **The z-height fallback, when it does trigger, is exactly as unreliable
   as it was in v0** — it just no longer runs by default. Any row tagged
   `fallback_zheight` should get the same scrutiny v0's flagged rows got.
3. **The sanity check's floor estimate is itself an empirical percentile
   (2nd percentile of sampled leg-geom lowest-points), not a physically
   guaranteed floor.** It was deliberately loosened from the raw minimum
   specifically because a rare single-frame IK ground-penetration glitch
   (the exact kind of artifact this benchmark exists to quantify) could
   otherwise drag the estimate down and make every other frame look falsely
   "suspicious" — but that same loosening means a systematically-mis-grounded
   clip with, say, a consistent 5cm floating offset and no single frame ever
   near the true floor could still slip through the 8cm/3% thresholds
   without a warning. It's a real check, not an ironclad guarantee.
4. **Tier-priority ties are resolved by depth + geom presence, not verified
   against any ground truth.** No robot in this fleet actually hit the
   multi-candidate tie-break path (every tier match was unique once the
   `foot_end` tier existed), so that branch of `pick_foot_in_chain` is
   exercised by construction/reasoning, not by an observed case in this
   dataset — worth a synthetic test if a future robot triggers it.
5. **Detecting the RIGHT body still doesn't guarantee the skate NUMBER is
   free of other artifacts** — e.g. `CONTACT_MARGIN`'s per-foot 5th-percentile
   contact definition, jerk's lack of low-pass filtering, or self-collision's
   lack of adjacent-link filtering (§7 below is a concrete instance of that
   last one) are all separate, still-open limitations of `metrics.py`, not
   fixed by this pass.

## 6. Quality spot-check renders (guard against a poisoned benchmark) — unchanged from v0

(Unaffected by the foot-detection fix — reproduced from v0 for completeness.)
Rendered 3 solo frames (indices 0, 100, 300) each for 4 (robot, sequence)
combinations: `unitree_g1` and `noetix_n2` (small-DOF, 18 dof) x
`lafan_walk1` (calm) and `lafan_fight1` (violent). **Result: PASS on all 12
frames** — both robots upright, no exploded/inverted joints, no NaN poses,
plausible poses for the motion category. `noetix_n2_ccrp`'s MJCF has its
ground-plane geom commented out (cosmetic rendering-scene gap only, verified
numerically instead — see v0 for detail).

## 7. booster_t1 self-collision — root-cause verdict (new this pass)

v0 flagged booster_t1's 75–94% self-collision fraction on *every* sequence,
including plain walking, as "likely a real MJCF collision-geometry issue,
not noise" but did not investigate further. This pass did.

**Method:** rendered solo frames of `booster_t1_ccrp` in a calm pose
(`lafan_walk1`, frames 0/60/120, `MUJOCO_GL=egl`) — both the normal visual
mesh and, separately, the model's raw *collision*-group geoms only (group 3,
normally invisible) — and instrumented a standalone body-pair contact tally
over the full `lafan_walk1` clip (7840 frames) to see exactly which body
pairs dominate the flagged frames.

**Finding:** two body pairs — `Hip_Roll_Left:left_thigh` vs
`Shank_Left:left_calf`, and the mirrored right-side pair — account for the
overwhelming majority of flagged contacts (3549 + 3687 pair-hits out of 5915
total colliding frames in walk1 alone, i.e. these two pairs alone are
sufficient to explain most of the 75.4% frame-level rate). Direct inspection
of `data.contact[k].dist` for the `Hip_Roll_Right`/`Shank_Right` pair across
all 7840 frames shows **100% of recorded contacts are penetrating**
(distance < 0 on every single one), mean penetration 6.7mm, max 3.1cm — not
a borderline/grazing case.

**Root cause, confirmed from the MJCF (`assets/booster_t1_ccrp/T1_serial.xml`)
and by rendering the collision geoms directly:** the `left_thigh`/`right_thigh`
collision capsules (attached to `Hip_Roll_*`, size `0.05 0.08`, positioned
`0 0 -0.08`) and the `left_calf`/`right_calf` collision capsules (attached to
`Shank_*`, size `0.05 0.075`, positioned `0 0 -0.12`) are sized and placed so
their nearest ends are essentially flush (a hand-computed chain through the
intervening `Hip_Yaw_*` offset puts the thigh capsule's bottom cap and the
calf capsule's top cap within ~1mm of each other in the neutral pose — see
render below). Critically, `Hip_Roll_*` and `Shank_*` are **not** direct
parent/child (the chain is `Hip_Roll_* → Hip_Yaw_* → Shank_*`, two hops), so
MuJoCo's automatic adjacent-body exclusion does not apply to this pair, and
**the MJCF has zero `<contact><exclude>` entries anywhere** (checked: none
of the 12 fleet MJCFs do, but only booster_t1 has thigh/calf collision
primitives sized tightly enough for this to matter) — so this thigh/calf
pair is checked every frame and reports a near-permanent low-single-digit-mm
overlap.

**Collision-geom render (group 3 only, `lafan_walk1` frame 0, calm standing
pose):** the thigh capsule's rounded bottom cap and the calf capsule's
rounded top cap visibly abut with no gap, consistent with the numeric
penetration measurement — this is not a sensitive-threshold artifact, the
geometry is genuinely placed to touch/overlap even standing still.

**Verdict: real modeling bug in the booster_t1 MJCF**, specifically in the
thigh/calf collision-capsule sizing relative to the knee joint offset chain,
compounded by the total absence of `<contact><exclude>` entries. This is
distinct from (and additional to) the already-documented "no adjacent-link
filtering in `metrics.py`" limitation (§5.5 above / v0 caveat #3): even a
perfectly adjacent-link-filtered metric would still flag this pair, because
`Hip_Roll_*`/`Shank_*` are not adjacent in the kinematic-tree sense MuJoCo
uses for its own automatic exclusion. **Recommendation for the paper:**
either exclude booster_t1's self-collision numbers from any headline claim
pending an MJCF fix (adding `<exclude body1="Hip_Roll_Left" body2="Shank_Left"/>`
and the mirrored pair, or shrinking/repositioning the two capsules, would be
a small, well-scoped fix), or explicitly caveat the number as
"instrumentation-detected geometry overlap, not per-sequence motion-induced
self-collision" if it must be cited as-is.

## Footnotes (auditable one-liners)

**[a]** Sequence tables: load each `metrics_lafan_*_20260721_1241.json`,
index `rows[i]['skate_cm_s' | 'jerk_mean_rad_s3' | 'selfcoll_frame_frac']`
keyed by `rows[i]['robot']`. Per-sequence means: `np.mean([r[metric] for r
in rows])`. All done in a plain script reading the JSON files directly, no
manual transcription. `unitree_B5_g1.json` regenerated via
`unitree_eval.py` on the same pass.

**[b]** Intensity proxies: unchanged from v0 (computed from the pkls
directly, independent of `detect_feet`) — see v0 file for the one-liner.

**[c]** Spearman: `scipy.stats.spearmanr(x, y)` where `x` = the 10-sequence
intensity vector, `y` = the 10-sequence artifact-metric-mean vector.

**[d]** DOF counts: unchanged from v0 (`model.nq - 7` per robot).

**[e]** booster_t1 contact-pair tally: standalone script iterating
`lafan_walk1`'s 7840 frames, `mj.mj_forward` per frame, tallying
`(body_name(geom1), body_name(geom2))` for every `data.contact[k]` with
`dist < 0` and neither geom a plane — see `benchmark/metrics.py`'s
`body_world_traj` for the same per-frame contact-iteration pattern this
reused.
