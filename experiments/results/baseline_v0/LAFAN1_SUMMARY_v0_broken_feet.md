# LAFAN1 baseline_v0 — 10 sequences x 12 robots, step-0 pain quantification

Generated 2026-07-20. Source: `results/baseline_v0/metrics_lafan_*.json` (mink
per-frame-IK pipeline, per `benchmark/metrics.py`), plus the external
`unitree_B5_g1.json` comparison. Every number below is read directly out of
those JSON files or computed fresh from the pkls with the one-liners in the
footnotes — nothing here is invented. Robots and dance names as listed in
`CLAUDE.md`'s experiment matrix; `unitree_g1` uses the `_stage` pkl suffix.

## 1. Full per-robot x per-sequence tables (all 120 cells)

### foot skate (skate_cm_s — mean horizontal foot speed during ground contact)

| robot | walk1 | walk3 | run1 | jumps1 | obstacles1 | dance1 | dance2 | sprint1 | fight1 | fightsports1 |
|---|---|---|---|---|---|---|---|---|---|---|
| unitree_g1 | 12.4 | 7.4 | 13.9 | 8.1 | 11.1 | 11.6 | 14.3 | 10.0 | 16.9 | 12.2 |
| agibot_x2 | 36.5 | 17.0 | 43.4 | 24.3 | 45.3 | 13.4 | 15.6 | 28.9 | 30.2 | 19.0 |
| unitree_h1 | 100.1 | 42.7 | 44.0 | 88.1 | 187.9 | 13.3 | 43.2 | 72.7 | 97.0 | 42.5 |
| tienkung | 59.0 | 24.1 | 31.5 | 36.4 | 78.2 | 9.6 | 24.4 | 39.1 | 65.4 | 19.5 |
| kuavo | 63.7 | 18.1 | 36.2 | 32.0 | 87.9 | 10.4 | 29.2 | 42.5 | 81.0 | 31.6 |
| pm01 | 72.0 | 24.8 | 60.3 | 40.7 | 89.8 | 12.0 | 24.1 | 79.0 | 65.5 | 20.9 |
| noetix_n2 | 36.9 | 23.4 | 45.6 | 22.5 | 43.4 | 16.0 | 15.7 | 32.9 | 33.0 | 28.8 |
| unitree_h2 | 89.5 | 32.5 | 34.4 | 42.2 | 112.5 | 13.8 | 34.9 | 49.3 | 87.4 | 24.5 |
| booster_t1 | 36.2 | 15.6 | 35.9 | 18.5 | 40.3 | 15.8 | 13.3 | 28.9 | 27.6 | 21.7 |
| limx_oli | 58.9 | 23.3 | 37.1 | 44.0 | 101.5 | 11.8 | 29.9 | 44.4 | 71.5 | 23.2 |
| pnd_adam | 16.9 | 10.4 | 21.3 | 20.0 | 26.6 | 13.7 | 25.5 | 19.7 | **102.0*** | 23.5 |
| unitree_h1_2 | 81.6 | 27.0 | 39.5 | 49.3 | 109.2 | 14.1 | 35.4 | 55.9 | 88.0 | 30.9 |

\* pnd_adam/fight1 — flagged, see §5 (foot-detector picked `waistPitch` as a "foot").

### jerk (jerk_mean_rad_s3 — mean |d³q/dt³| over actuated dofs)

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

### self-collision (selfcoll_frame_frac — % of frames with >=1 penetrating self-contact)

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

All three tables are derived directly from `rows[*].{skate_cm_s,jerk_mean_rad_s3,selfcoll_frame_frac}`
in the 10 `metrics_lafan_*.json` files (verify with the script in footnote [a]).

### Per-sequence means (avg over 12 robots)

| sequence | skate mean (cm/s) | skate range | jerk mean (rad/s³) | selfcoll mean |
|---|---|---|---|---|
| walk1 | 55.31 | 12.4–100.1 | 422 | 14.8% |
| walk3 | 22.18 | 7.4–42.7 | 387 | 17.5% |
| run1 | 36.92 | 13.9–60.3 | 724 | 17.9% |
| jumps1 | 35.52 | 8.1–88.1 | 692 | 20.1% |
| obstacles1 | 77.81 | 11.1–187.9 | 673 | 17.8% |
| dance1 | 12.96 | 9.6–16.0 | 1645 | 21.5% |
| dance2 | 25.47 | 13.3–43.2 | 1122 | 19.3% |
| sprint1 | 41.95 | 10.0–79.0 | 577 | 24.7% |
| fight1 | 63.80 | 16.9–102.0 | 864 | 17.0% |
| fightsports1 | 24.87 | 12.2–42.5 | 769 | 16.8% |

## 2. Does artifact severity track motion intensity? — Spearman, computed not eyeballed

**Method** [footnote a]: two intensity proxies were computed fresh from the pkls,
independent of the artifact metrics: (1) `root_speed` = mean magnitude of
frame-to-frame pelvis/base translation, m/s; (2) `dof_delta` = mean |Δq|·fps
over all actuated dofs, rad/s (a joint-space "busyness" proxy). Both are
averaged across the 12 robots per sequence (since all 12 are retargets of the
*same* underlying human motion, the proxies should be roughly consistent
across robots for a given sequence — they are, see raw per-robot values in
`/tmp/.../summary_stats.json` generated during this analysis, reproducible
from the pkls). Spearman rank correlation (n=10 sequences) was then computed
between each proxy and each sequence-mean artifact metric.

### Intensity proxy values and rankings

| sequence | root_speed (m/s) | rank (low→high) | dof_delta (rad/s) | rank (low→high) |
|---|---|---|---|---|
| dance2 | 0.651 | 1 | 1.555 | 9 |
| dance1 | 0.655 | 2 | 1.945 | 10 |
| walk3 | 0.904 | 3 | 0.784 | 1 |
| walk1 | 1.120 | 4 | 0.945 | 2 |
| fightsports1 | 1.195 | 5 | 1.173 | 4 |
| obstacles1 | 1.200 | 6 | 1.230 | 6 |
| jumps1 | 1.204 | 7 | 1.183 | 5 |
| fight1 | 1.320 | 8 | 1.268 | 7 |
| sprint1 | 1.381 | 9 | 0.999 | 3 |
| run1 | 1.756 | 10 | 1.336 | 8 |

**The two intensity proxies disagree with each other and with the naive
"walk < run/jumps < dance/sprint < fight" prior.** Under `root_speed`
(translational pelvis speed), the dances are the *calmest* sequences (lowest
root speed — the dancers move in place) and run1/sprint1 top the list
(fast net locomotion). Under `dof_delta` (joint-space tempo), the walks are
lowest and dance1/dance2 are highest (continuous whole-body joint motion),
which matches the naive prior better on both ends — but fight1/fightsports1
land in the *middle*, not at the top, because strikes are short, punctuated
bursts of joint velocity rather than sustained high average joint speed.
This alone is worth reporting: "intensity" is not one-dimensional, and
which proxy you pick changes which sequence looks "hardest."

### Spearman correlations (intensity proxy vs sequence-mean artifact metric, n=10)

| proxy | vs skate_cm_s | vs jerk_rad_s3 | vs selfcoll_frac | vs root_jerk |
|---|---|---|---|---|
| root_speed | ρ=0.564, p=0.090 | ρ=−0.212, p=0.556 | ρ=0.103, p=0.777 | ρ=−0.164, p=0.651 |
| dof_delta | ρ=−0.115, p=0.751 | **ρ=0.891, p=0.001** | ρ=0.406, p=0.244 | **ρ=0.952, p=0.000** |

**Honest verdict:**
- **Jerk tracks joint-space intensity strongly** (ρ=0.89, p=0.001 for
  `dof_delta`; root-jerk even more so, ρ=0.95). This is the cleanest result —
  but it is partly a **mechanical/definitional** relationship, not a purely
  causal discovery: `dof_delta` (a first-difference of joint angle) and
  `jerk` (a third-difference of the same joint angle) are both computed from
  the same trajectory, so sequences with fast joint reconfiguration will
  almost always show elevated higher-order derivatives too. It confirms
  the intuition, it does not independently validate it.
- **Foot skate correlates only weakly and non-significantly with root
  speed** (ρ=0.56, p=0.09 — suggestive but not below the conventional 0.05
  threshold at n=10) and **not at all with joint-space intensity**
  (ρ=−0.12). Skate is dominated by per-robot morphology/foot-geometry
  effects (see §4) more than by how "intense" the source motion is —
  obstacles1 (moderate intensity by both proxies) has the single worst
  skate outlier (unitree_h1, 187.9 cm/s) while dance1 (high dof_delta) has
  the *lowest* mean skate of all 10 sequences (12.96 cm/s).
- **Self-collision shows essentially no correlation with either intensity
  proxy** (ρ=0.10 and ρ=0.41, neither significant). Self-collision fraction
  is dominated by per-robot geometry (booster_t1 is a near-constant ~85-94%
  regardless of sequence — see §5) rather than by motion content.

**Bottom line for the paper's motivation**: artifact severity does **not**
cleanly track a single "how hard is this motion" axis. Jerk is the one
metric that tracks a joint-space intensity proxy convincingly (with the
definitional caveat above); skate and self-collision are driven more by
per-robot morphology than by motion intensity. This is a *useful* finding
for the cuRobo pitch — it argues the pain is structural (fixed per-frame IK
+ mismatched morphology), not just "hard motions are hard," which is
actually a **stronger** motivation for a solver-level fix than a clean
intensity trend would have been.

## 3. Unitree B5 (external published baseline) comparison — unitree_g1, 9/10 sequences

B5 = `lvhaidong/LAFAN1_Retargeting_Dataset` (Interaction-Mesh + IK, explicit
end-effector pose + joint velocity constraints "for anti-foot-slip", per
their README — see `notes/datasets.md`). No `obstacles1` counterpart on
their side. Frame counts match exactly on all 9 sequences (good sanity
check that both sides are scoring the same underlying clip).

| sequence | ours skate | B5 skate | ours jerk | B5 jerk | ours selfcoll | B5 selfcoll | frames |
|---|---|---|---|---|---|---|---|
| dance1 | 11.6 | 14.1 | 1856 | 1016 | 7.6% | 16.6% | 3944/3945 |
| dance2 | 14.3 | 18.6 | 1284 | 729 | 14.2% | 18.9% | 6771 |
| walk1 | 12.4 | 22.6 | 433 | 305 | 0.5% | 5.8% | 7840 |
| walk3 | 7.4 | 11.9 | 467 | 284 | 1.9% | 8.0% | 7399 |
| run1 | 13.9 | 17.4 | 931 | 602 | 2.2% | 3.6% | 7135 |
| sprint1 | 10.0 | 12.7 | 653 | 423 | 20.6% | 12.1% | 8194 |
| fight1 | 16.9 | 27.9* | 1018 | 631* | 2.8% | 10.5% | 7347 |
| fightsports1 | 12.2 | 20.6 | 878 | 530 | 3.9% | 26.4% | 7355 |
| jumps1 | 8.1 | 17.9 | 796 | 475 | 12.0% | 13.2% | 7334 |

\* B5/fight1 flagged — its auto-detected "feet" were `left_toe_link` +
`right_elbow_link` (see §5); the skate number there is not a clean
foot-only measurement and should be treated as unreliable, not as evidence.

**Verdict, reported straight:** the published external baseline, despite
explicitly engineering anti-foot-slip velocity constraints, has **higher
foot skate than our vanilla per-frame-IK baseline on every single one of
the 9 comparable sequences** (1.3x–2.2x, e.g. walk1: 22.6 vs 12.4 cm/s).
It also has **uniformly lower jerk** (0.5x–0.65x ours on every sequence) —
consistent with their velocity-constrained IK smoothing joint motion at the
cost of per-frame tracking tightness. Self-collision is mixed: B5 is worse
on 7/9 sequences (sometimes markedly, e.g. fightsports1 26.4% vs our 3.9%)
but *better* on sprint1 (12.1% vs our 20.6%). **So: yes, the published
industry baseline also has real artifacts — just a different tradeoff point
(smoother joints, more foot slip, generally worse self-collision) than our
baseline (tighter tracking, less slip, jerkier).** This is good motivating
evidence for a solver that can hit all three simultaneously rather than
trading one for another, which is exactly the dancefleet pitch.

## 4. Cross-robot pattern (informal — full regression is deferred)

Per-robot means across all 10 sequences (avg over 10 rows per robot):

| robot | ndof | mean skate (cm/s) | mean jerk (rad/s³) | mean selfcoll |
|---|---|---|---|---|
| unitree_g1 | 29 | **11.80** (best) | 905.9 | 7.25% |
| agibot_x2 | 31 | 27.35 | 679.6 (best) | 43.42% |
| unitree_h1 | 19 | **73.15** (worst) | 817.9 | 16.54% |
| tienkung | 29 | 38.71 | 826.6 | 5.27% |
| kuavo | 29 | 43.26 | 762.0 | 11.49% |
| pm01 | 24 | 48.91 | 726.2 | 29.07% |
| noetix_n2 | 18 | 29.83 | 780.1 | 10.66% |
| unitree_h2 | 31 | 52.10 | 699.9 | 8.30% |
| booster_t1 | 23 | 25.39 | 758.1 | **86.53%** (worst by far) |
| limx_oli | 31 | 44.57 | 683.9 | 5.42% |
| pnd_adam | 25 | 27.97 | 874.4 | 0.02% (best) |
| unitree_h1_2 | 27 | 53.10 | **935.9** (worst) | 0.80% |

**Consistently best/worst:**
- **unitree_g1** is the cleanest on skate (lowest on 7/10 sequences) and
  among the cleanest on self-collision, but **also the 2nd-worst on jerk**
  — a real tradeoff, not a free lunch. It's plausible G1 gets the tightest
  per-frame keypoint tracking (it's the pipeline's anchor/source robot,
  everything else is retargeted from its csv), which reduces skate but
  produces jerkier frame-to-frame joint commands.
- **unitree_h1** is the clear skate outlier — worst or near-worst on 8/10
  sequences, including a 187.9 cm/s spike on obstacles1. Its foot_bodies
  detection looks sane (`right_toe_link`+`right_foot_end_link`, real feet)
  so this looks like a genuine morphology effect (short/stiff ankle?), not
  a metric artifact, but this is not independently confirmed by rendering
  in this pass — worth a dedicated spot-check before citing in the paper.
- **booster_t1** is a self-collision outlier by a wide margin — 75–94%
  of frames flagged on *every single sequence*, including plain walking
  (75.4% on walk1). A model that self-penetrates 3 out of 4 frames while
  just walking is very likely a genuine MJCF collision-geometry problem
  (overlapping capsules in the neutral pose, or missing self-collision
  exclusions) rather than 12-robot-fleet-wide "this dance is hard" signal.
  `has_selfcollision_pairs` is confirmed `true` for booster_t1 in all
  files, so it's not the disabled-collision case flagged in `CLAUDE.md`'s
  caveats — **flagging this for PI attention**: recommend inspecting
  `booster_t1_ccrp`'s MJCF collision geoms/exclusions before trusting its
  self-collision numbers in the paper.
- **pnd_adam** and **unitree_h1_2** are near-zero on self-collision across
  the board (0.0–1.9%) with `has_selfcollision_pairs=true` confirmed — this
  could be genuinely clean morphology, or could be under-sensitive
  collision geometry (sparse/simplified collision capsules that rarely
  touch even when visually overlapping). Not resolved here; flagged as an
  open question for whoever builds the collision-avoidance ablation.

**DOF vs severity (informal, n=12, not a real regression):** Spearman
between `ndof` and each robot-mean metric: skate ρ=−0.05 (p=0.88), jerk
ρ=−0.40 (p=0.19), selfcoll ρ=−0.21 (p=0.51). **No meaningful DOF-count
correlation with any artifact metric** at this sample size — the worst
skate robot (h1, 19 dof) and worst jerk robot (h1_2, 27 dof) and worst
selfcoll robot (booster_t1, 23 dof) span the low-to-mid DOF range, and the
highest-DOF robots (x2/h2/limx_oli, 31 dof) are mid-pack on everything.
This is consistent with the per-robot outliers above being driven by
specific model/geometry quirks rather than a smooth DOF-severity trend —
exactly the kind of morphology-dependent finding the planned
morphology-vs-tradeoff regression (with real interventions) should dig
into properly; this section is descriptive only, not that regression.

## 5. Data-quality caveats found during this pass (read before trusting a number)

1. **Foot auto-detection is unreliable for ~62% of (seq,robot) cells.**
   Of the 120 rows in our own fleet's metrics, 42 have only **one** foot
   body detected (the y-offset heuristic in `metrics.py::detect_feet`
   failed to find a second body >5cm away laterally — likely because one
   foot spends the whole clip airborne/off to the side, e.g. during a
   deep lunge or single-leg balance), and 32 more have **two bodies on the
   same physical foot** (e.g. `left_toe_link` + `left_foot_end_link` —
   same side, different links of one foot, not two feet). In both cases
   the skate number is computed from less than the full two-foot picture:
   single-foot rows entirely omit the other foot's behavior, same-side
   rows double-weight one foot while omitting the other entirely. This
   does not necessarily make the numbers *wrong* (a foot that's airborne
   or holding still contributes ~0 skate anyway, and is correctly excluded
   by the contact-frame filter), but it means the skate table is not a
   uniform two-foot average across all cells — **treat the skate numbers
   as directionally informative, not a strictly apples-to-apples measure
   across robots/sequences.** This is a `detect_feet` heuristic limitation,
   not a retarget-quality problem, but worth fixing (e.g. anchor on known
   body names per robot) before the numbers go in the paper verbatim.
2. **Two rows have a clearly broken foot detection (non-foot body picked):**
   `pnd_adam` / `lafan_fight1` picked `waistPitch` as a "foot" (skate_cm_s
   = 102.0, the highest value in pnd_adam's entire row — almost certainly
   inflated by torso motion, not footwork), and the external B5 baseline's
   `lafan_fight1` row picked `right_elbow_link` (skate_cm_s = 27.9). Both
   are flagged inline in §1 and §3 with an asterisk; **do not cite either
   number as a foot-skate measurement without re-deriving feet manually.**
   Both failures happen on `fight1`, the most acrobatic sequence in the
   set (rolls/low stances push a body part below the usual foot-height
   band momentarily) — a plausible common cause, not a coincidence.
3. **Self-collision counts have no adjacent-link filtering** (per
   `metrics.py` docstring and `CLAUDE.md` caveats) — this is a known,
   already-documented limitation, not new to this pass, but worth
   restating since §4 leans on selfcoll numbers: some of the "self
   collision" frames counted may be adjacent-link contacts (e.g. a knee
   touching its own shin guard at full flexion) that a filtered metric
   would exclude. Robots with unusually high fractions (booster_t1,
   agibot_x2, pm01) should be re-scored once adjacent-link filtering
   exists before being cited as "this robot collides with itself" in the
   paper — right now the number conflates true self-intersection with
   possibly-benign adjacent-link contact.
4. **`has_selfcollision_pairs` is `true` for all 12 robots in every file**
   checked — so none of the near-zero self-collision numbers (pnd_adam,
   unitree_h1_2) are explained by the "collision disabled" case the
   `CLAUDE.md` caveats warn about; they're either genuinely clean or
   under-sensitive collision geometry (open question, see §4).

## 6. Quality spot-check renders (guard against a poisoned benchmark)

Rendered 3 solo frames (indices 0, 100, 300) each for 4 (robot, sequence)
combinations: `unitree_g1` and `noetix_n2` (small-DOF, 18 dof) x
`lafan_walk1` (calm) and `lafan_fight1` (violent). Rendering script mirrors
`GMR/scripts/_solo_render.py` with the `cwd = model dir` pattern from
`metrics.py::load_model` for relative-include safety; `MUJOCO_GL=egl`,
`/home/xinmiao/.conda/envs/gmr/bin/python`.

**Result: PASS on all 12 frames.** Both robots are upright, no exploded /
inverted joints, no NaN poses, and the poses are plausible for the motion
category — G1 walk1 shows a clean mid-stride gait with alternating leg
swing across the 3 sampled frames; G1 fight1 shows dynamic guard/strike
arm poses with weight-shifted stance, consistent with a fight sequence;
noetix_n2 shows the same qualitative pattern on both sequences (upright,
plausible gait/strike poses, no artifacts) despite its much smaller (18
dof) frame.

**One cosmetic finding, not a data-quality issue:** `noetix_n2_ccrp`'s MJCF
(`assets/noetix_n2_ccrp/mjcf/n2_18dof.xml`) has its ground-plane geom
**commented out** (line 41: `<!-- <geom name="ground" .../> -->`), so its
solo renders show the robot against open sky with no floor to visually
confirm grounding against. Grounding was instead verified numerically by
FKing both noetix_n2 pkls through the model and checking the lowest-body
world z over the clip: walk1 min/mean = −1.4cm / −0.1cm, fight1 min/mean =
−7.6cm / −0.1cm (fight1's larger transient dip is consistent with a
floor-contact/roll frame, not a floating or sunk robot). Both are
consistent with correct FK-grounding; this is a rendering-scene gap in
that one MJCF, not a motion-quality problem — worth a one-line fix
(un-comment the ground geom) if noetix_n2 solo renders are needed again.

## Footnotes (auditable one-liners)

**[a]** Sequence tables: load each `metrics_lafan_*.json`, index
`rows[i]['skate_cm_s' | 'jerk_mean_rad_s3' | 'selfcoll_frame_frac']` keyed
by `rows[i]['robot']`. Per-sequence means: `np.mean([r[metric] for r in
rows])`. All done in a plain script reading the JSON files directly, no
manual transcription.

**[b]** Intensity proxies, computed from the pkls (not the metrics JSONs):
```python
rp = np.asarray(mot["root_pos"], dtype=np.float64)
root_speed = float(np.linalg.norm(np.diff(rp, axis=0), axis=1).mean() * FPS)   # m/s
dof = np.asarray(mot["dof_pos"], dtype=np.float64)
dof_delta = float(np.abs(np.diff(dof, axis=0)).mean() * FPS)                    # rad/s
```
computed per (robot, sequence) over all 12 robots x 10 sequences, then
averaged over the 12 robots to get one intensity value per sequence.

**[c]** Spearman: `scipy.stats.spearmanr(x, y)` where `x` = the 10-sequence
intensity vector, `y` = the 10-sequence artifact-metric-mean vector.

**[d]** DOF counts: loaded each robot's MJCF via `mj.MjModel.from_xml_path`
(with `cwd` = model dir) and read `model.nq - 7`.
