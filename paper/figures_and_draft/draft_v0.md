<!--
DRAFT v0 — dancefleet workshop paper skeleton
Written 2026-07-21 from notes/*.md and results/*/*.md on disk as of this date.
Every number below traces to a specific file cited inline or in the section
it appears in. [TODO: ...] markers flag anything that needs PI verification
or is waiting on in-flight data before submission. See the end-of-file
"Data provenance / TODO log" for the consolidated list.

STATUS AS OF WRITING: n=4 robots have the full method + null-space analysis
(unitree_h1 19dof, pnd_adam 25dof, unitree_g1 29dof, unitree_h2 31dof).
File timestamps in curobo/ (build_robot_config.py, fleet_common.py, and a
freshly-written curobo/robot_configs/urdf_patched/tienkung.urdf, all newer
than notes/fleet_expand_3robot_report.md) suggest a 2-more-robot expansion
(tienkung, and presumably one more tier-1 robot) may be in flight at time of
writing, with no corresponding report or results/fleet_v0/<robot>/ directory
yet. RE-CHECK results/fleet_v0/ and notes/ for a newer fleet-expand report
before finalizing the Experiments section numbers.
-->

# Fidelity vs. Physical Consistency in GPU-Batched Kinematic Retargeting Across Heterogeneous Humanoid Fleets

## Abstract

Retargeting human motion to humanoid robots via per-frame inverse kinematics
(IK) is fast but physically naive: on a 12-robot, 10-sequence LAFAN1
benchmark we measure foot skate up to 84 cm/s, joint jerk exceeding
1800 rad/s³, and self-collision rates up to 61% (94% on one robot with a
confirmed mesh-geometry defect) from per-frame IK alone. We study the
fidelity-vs-physical-consistency trade-off this creates in **purely
kinematic** (no inverse-dynamics stage) whole-sequence trajectory
optimization, warm-started from per-frame IK and driven by a 4-term loss
(tracking + smoothness + self-collision + contact) solved with cuRobo's
batched differentiable-FK and self-collision CUDA kernels as an accelerator
library, not through cuRobo's native (goal-reaching-only) trajectory
optimizer. A systematic weight sweep on Unitree G1 finds a single operating
point that reduces foot skate below the per-frame-IK baseline on every
tested sequence — including the hardest, most acrobatic one — while cutting
joint jerk by 80-90% and self-collision by 55-93%; a prior, more heavily
regularized default had instead made skate worse on the hardest sequence,
a genuine over-regularization finding, not a lucky parameter choice. Using
a null-space projection of the tracking Jacobian, we show that 91-95% of
the optimizer's physical-consistency correction is "free" relative to
tracking fidelity on G1, and that this ratio itself scales with a robot's
degrees of freedom (0.82 at 19 DOF to 0.93 at 29-31 DOF, Pearson r=0.95,
n=4 robots) — the first evidence, to our knowledge, that consistency-vs-
fidelity trade-offs are morphology-dependent in a predictable way. Against
four baselines — including a naive Butterworth-filter baseline and cuRobo's
own native per-frame retargeter — our method dominates on speed (30-155x
faster) and is competitive or better on every quality axis.

## 1. Introduction

Retargeting human motion-capture data to a humanoid robot's own kinematic
structure is the entry point for nearly every downstream application in
this space — imitation-learning datasets, teleoperation, and choreographed
demonstrations alike. The dominant approach, sequential per-frame IK warm
started from the previous frame's solution (as in GMR and similar
pipelines), is fast and simple, but it optimizes each frame's tracking
error independently: nothing in the objective ever sees the trajectory as
a whole, so there is no mechanism to trade a small amount of per-frame
tracking accuracy for a large gain in temporal smoothness, self-collision
avoidance, or foot-contact consistency.

We quantify exactly how bad this gap is on a controlled benchmark before
proposing a fix. Running per-frame IK across all 10 LAFAN1 sequences and
our full 12-robot fleet (`results/baseline_v0/LAFAN1_SUMMARY.md`), foot
skate during nominal ground contact reaches into the 41-78 cm/s range for
several robots on the most dynamic sequence (`fight1`: kuavo 73.8 cm/s,
unitree_h1 74.7 cm/s, limx_oli 64.7 cm/s, unitree_h1_2 64.2 cm/s, unitree_h2
83.7 cm/s), joint jerk on the dance sequences regularly exceeds
1000-2000 rad/s³ (dance1 fleet mean 1645 rad/s³, worst case unitree_h1_2 at
2064 rad/s³), and self-collision rates reach 59-61% of frames for several
robots on their hardest sequences (agibot_x2, pm01) and up to 94% on one
robot (booster_t1) across every sequence including plain walking — later
root-caused to a genuine mesh-geometry defect (thigh/calf collision
capsules two kinematic hops apart, overlapping even at rest), not a
sequence-difficulty artifact. Critically, these artifacts do **not** track
a single "how hard is the motion" axis: only joint jerk correlates
strongly with joint-space motion intensity (Spearman ρ=0.89 against a
joint-velocity proxy, `LAFAN1_SUMMARY.md` §2); foot skate and self-collision
are dominated by per-robot morphology instead. Even a *published,
production* retargeting baseline (Unitree's own LAFAN1→G1 release, B5)
that explicitly engineers anti-foot-slip velocity constraints has *worse*
foot skate than our own vanilla per-frame IK on all 9 comparable sequences
(`LAFAN1_SUMMARY.md` §3) — evidence that this is a real, unsolved gap in
current practice, not a strawman.

The gap is structural: per-frame IK has no joint solution for tracking
fidelity, temporal smoothness, self-collision avoidance, and foot-contact
consistency simultaneously, because it never optimizes more than one frame
at a time. Whole-sequence trajectory optimization (TO) is the natural fix,
and a concurrent work, SPARK (arXiv:2603.11480), already proposes almost
exactly this formulation — kinodynamically, with an inverse-dynamics
stage — but evaluates its actual constrained optimizer on a single robot
only (§3). We instead ask: at heterogeneous-fleet scale, and using only
kinematic terms (deliberately lighter than a kinodynamic pipeline, since
most budget/hobbyist humanoids in a large fleet lack characterized
actuator dynamics), what does this trade-off look like, and is there a
reusable mechanism that explains why the "free lunch" of joint
optimization is often available?

This paper's contributions, matching the four pillars established in our
novelty survey (`notes/related_work.md` §3):

1. **GPU-batched throughput at fleet scale.** A cuRobo-accelerated
   whole-clip optimizer (tracking + smoothness + self-collision + contact,
   warm-started from per-frame IK) that converges in 1.5-2.6 seconds
   regardless of sequence length (300-7840 frames), 30-155x faster than
   cuRobo's own native per-frame retargeter doing strictly less.
2. **A characterized Pareto frontier** between tracking fidelity and
   physical-consistency artifacts, found via a systematic weight sweep
   rather than hand-tuning, including the finding that a single
   regularization strength resolves the trade-off across both calm and
   highly dynamic motion — a more heavily regularized hand-picked default
   had instead looked sequence-dependent, which the sweep shows was an
   over-regularization artifact, not a real need for sequence-adaptive
   weights.
3. **A null-space mechanism analysis**: projecting the optimizer's
   correction onto the null space of the tracking Jacobian shows most of
   the physical-consistency correction is nearly free relative to
   fidelity, and quantifies how that "free-ness" scales with a robot's
   degrees of freedom.
4. **True full-constraint-set evaluation across heterogeneous
   morphologies** (4 robots at submission time, target 12, 18-31 DOF),
   not just an upstream IK-calibration step as in prior multi-robot
   tables.

## 2. Related Work

The closest prior work is **SPARK** (Wang et al., arXiv:2603.11480,
2026-03), which proposes a two-stage pipeline — IK calibration followed by
a progressive kinematic → inverse-dynamics → kinodynamic trajectory
optimization — whose constrained-optimization stage includes essentially
the same four-term family we use: task-space tracking, an
acceleration/torque smoothness regularizer, self-collision-avoidance
constraints, and foot-contact constraints (swing clearance, contact
alignment, zero-velocity stance). This is a real, direct overlap with an
earlier version of our own claim. Two things distinguish our work,
however. First, SPARK's multi-robot table (5 robots) evaluates only the
upstream IK-calibration step's per-body position error; every experiment
that exercises the actual constrained kinodynamic optimizer — the part
that overlaps our method — is demonstrated on Unitree G1 only. Second,
SPARK contains no GPU-batching or throughput framing, no Pareto-frontier
characterization, and no null-space analysis of any kind (verified by
full-text search across the paper, zero hits for all three terms). SPARK
is also kinodynamic: it produces joint torques via a full inverse-dynamics
stage, which requires actuator and mass/inertia parameters we do not
reliably have for most budget/hobbyist robots in a large heterogeneous
fleet. We are deliberately lighter — purely kinematic — as a result.

**KDMR** (arXiv:2603.09956) is a two-stage kinematic-IK-then-dynamics-NLP
pipeline evaluated only on G1 against GMR, with no self-collision term at
all (contact terms only). **GMR** (arXiv:2510.02252, the base tool our own
pipeline builds on) is itself per-frame sequential IK, quantitatively
evaluated on G1 only despite broader architectural robot support, with no
self-collision term and no Pareto/null-space content.
**Human2Humanoid** (arXiv:2606.03476) and **ReActor** (arXiv:2605.06593)
are different method families entirely — CycleGAN-based learned
retargeting and RL bilevel optimization, respectively — evaluated on 1-2
robots quantitatively. **cuRoboV2** (arXiv:2603.05493) is a general-purpose
GPU B-spline trajectory optimizer; its retargeting-specific section is
single-robot per-frame local IK against a PyRoki baseline, not our dense
whole-sequence formulation. None of these seven surveyed works combines
GPU-batched throughput, a Pareto-frontier characterization, a null-space
mechanism analysis, or full-constraint evaluation across more than
2-3 heterogeneous robot morphologies (Table below; full methodology and
source list in `notes/related_work.md`).

| Work | Formulation | Full-constraint robots | Self-collision | Contact | GPU-batch | Pareto/null-space |
|---|---|---|---|---|---|---|
| SPARK | kinodynamic TO, 3-stage | 1 (G1) | yes | yes | no | no |
| KDMR | kinematic IK → dynamics NLP | 1 (G1) | **no** | yes | no | no |
| GMR | per-frame IK | 1 (G1), quantitative | no | no | no | no |
| Human2Humanoid | learned (CycleGAN) | 1 (G1) | n/a | n/a | no | no |
| cuRoboV2 | GPU B-spline TO (general) | 1, per-frame local IK | yes (general) | n/a | yes (not for retargeting) | no |
| cuRobo `MotionRetargeter` (native) | per-frame Python loop, IK/MPC | n/a (general tool) | via IK solver | no | no | no |
| **Ours** | kinematic whole-sequence TO | **4 (target 12)** | yes | yes | **yes** | **yes** |

We compare against five baselines directly (§5): B1, GMR's own per-frame
IK (our starting point and the common ancestor every other method is
warm-started from or compared against); B3, a Butterworth low-pass filter
plus foot-lock reprojection (a strong, hard-to-beat naive smoothing
baseline); B5, Unitree's own published LAFAN1→G1 retarget (an external,
production reference point); and B6, cuRobo's own native
`MotionRetargeter` (frame-by-frame IK/MPC), included specifically because
a cuRobo-literate reviewer will ask "why not just use NVIDIA's own tool."
SPARK is discussed qualitatively only: no public code was found as of this
survey (`notes/related_work.md` §5) — this should be rechecked close to
submission, since a G1-only head-to-head against SPARK would meaningfully
strengthen the paper if code surfaces.

## 3. Method

**Formulation.** Given a per-frame IK reference trajectory
$q^{IK}_{1:T}$ (from B1/GMR) and its FK-derived keypoint targets
$x^*_{l,t}$ for a small set of tracked links $l$ (pelvis, both wrists,
both ankles/toes), we solve for $q_{1:T}$ minimizing

$$
\mathcal{L}(q_{1:T}) = w_{\text{track}}\mathcal{L}_{\text{track}} +
w_{\text{smooth}}\mathcal{L}_{\text{smooth}} +
w_{\text{selfcoll}}\mathcal{L}_{\text{selfcoll}} +
w_{\text{contact}}\mathcal{L}_{\text{contact}} +
w_{\text{root}}\mathcal{L}_{\text{root-smooth}}
$$

- $\mathcal{L}_{\text{track}}$: squared FK-position error between each
  tracked link and its target, summed over links and frames.
- $\mathcal{L}_{\text{smooth}}$: mean squared third-difference (jerk) of
  the actuated-joint columns of $q_{1:T}$ — deliberately excluding the
  6 floating-base columns, which get their own separately-weighted term
  ($\mathcal{L}_{\text{root-smooth}}$, on base translation only); an
  early version that regularized both together let base-translation jerk
  dominate the loss and left actual joint jerk under-regularized (see
  `notes/wp2_prototype_report.md`).
- $\mathcal{L}_{\text{selfcoll}}$: a differentiable pairwise sphere-pair
  penetration penalty over the robot's fitted collision-sphere model.
- $\mathcal{L}_{\text{contact}}$: horizontal velocity of each foot link
  during detected ground-contact windows (computed from the reference
  trajectory's foot height).

The optimizer is warm-started directly from $q^{IK}_{1:T}$ (not IK plus
noise) — this both accelerates convergence and, more importantly, means
the optimization directly measures how far the three consistency terms
pull the trajectory from its highest-fidelity starting point, which is
exactly the trade-off this paper studies. We optimize the **whole clip
at once** (up to 7840 frames, not fixed-length chunks or a receding
window): an early standalone convergence spike showed a 300-frame
whole-clip problem converges to sub-centimeter tracking error in under 2
seconds with plain Adam, and the full 4-term optimizer at full sequence
length (3944-7840 frames) still converges in 1.5-2.6 seconds regardless
of length, so no chunking/blending scheme was needed
(`notes/curobo_convergence_spike.md`, `notes/wp2_prototype_report.md`).

**Why cuRobo as a kernel library, not `TrajOptSolver`.** cuRobo's native
trajectory optimizer is architecturally a *goal-reaching* solver: its cost
kernels broadcast a single per-problem target across the whole horizon
(distinguished only by terminal-vs-non-terminal weighting), not a
per-frame-varying dense tracking target — confirmed directly at the
CUDA-kernel argument level, not just from documentation
(`notes/curobo_api_assessment.md` §1). NVIDIA's own reference
human-to-humanoid retargeting tool, `MotionRetargeter`, corroborates this:
it works around the same limitation by looping frame-by-frame in Python
rather than handing a whole clip to the trajectory optimizer. We instead
build a custom PyTorch outer loop directly on top of cuRobo's lower-level,
stable primitives — batched differentiable forward kinematics
(`Kinematics.compute_kinematics`) and the batched self-collision distance
CUDA kernel (`SelfCollisionDistance`) — both of which operate natively on
`[batch, horizon, ...]`-shaped tensors with no horizon-length assumption
baked in, making them a clean fit for a fixed-length whole-clip dense
tracking problem despite not being the solver's advertised use case. This
architectural choice is what makes both the whole-clip optimization and
the GPU-batched fleet-scale sweep practical; see §5 for the direct,
measured comparison against routing the same problem through cuRobo's
native goal-reaching retargeter instead (baseline B6).

## 4. Experiments

### 4.1 Setup

**Data.** LAFAN1 (Ubisoft), 10 sequences spanning calm locomotion (walk1,
walk3), athletic motion (run1, sprint1, jumps1, obstacles1), and dynamic/
acrobatic motion (dance1, dance2, fight1, fightsports1), 30 fps,
3944-8194 frames per sequence. This is our main, citable, reproducible
quantitative benchmark (`notes/datasets.md`); AIST++/AMASS registration is
pending and left as future work.

**Fleet.** Twelve target humanoid morphologies spanning 18-31 actuated
DOF (unitree_g1 29, agibot_x2 31, unitree_h1 19, tienkung 29, kuavo 29,
pm01 24, noetix_n2 18, unitree_h2 31, booster_t1 23, limx_oli 31, pnd_adam
25, unitree_h1_2 27). All 12 have per-frame-IK (B1) baseline numbers on
the full 10-sequence LAFAN1 grid. The full 4-term optimizer and null-space
analysis are validated on **4 robots as of writing** (unitree_g1 29 DOF,
unitree_h1 19 DOF, pnd_adam 25 DOF, unitree_h2 31 DOF) — chosen to span
the fleet's low/mid/high DOF range; the remaining robots are tiered by
asset readiness in `notes/fleet_config_audit.md` (8 of 11 non-G1 robots
already have a usable URDF + meshes, 3 need MJCF→URDF conversion first).
[TODO: a 2-more-robot expansion may be in flight as of this draft — check
`results/fleet_v0/` and `notes/` for a newer report before finalizing the
robot count and DOF-correlation numbers below.]

**Baselines.**
- **B1 — GMR per-frame IK.** Our own pipeline's existing sequential
  per-frame IK, warm-started frame-to-frame. This is both the paper's
  motivating "bad baseline" and the common warm-start/reference ancestor
  every other method (including ours) is initialized from or compared
  against.
- **B3 — Butterworth low-pass + foot-lock.** A 4th-order zero-phase
  Butterworth filter (6 Hz cutoff) over joint angles and root
  pose, plus a velocity-threshold foot-lock reprojection. Included as the
  natural "just smooth it" alternative any joint-optimization method must
  beat, and specifically to demonstrate what filtering *cannot* fix
  (self-collision).
- **B5 — Unitree's published LAFAN1→G1 retarget.** An external,
  production reference point using Interaction-Mesh + IK with explicit
  anti-foot-slip velocity constraints, included to show the gap exists
  even in a real, deployed, quality-conscious release.
- **B6 — cuRobo's own native `MotionRetargeter`.** Run in both its
  frame-by-frame IK and short-horizon receding-MPC modes, included
  specifically to answer "why not just use NVIDIA's own retargeting
  tool" with real measured numbers rather than an architectural argument
  alone.

### 4.2 Baseline pain, quantified

Per-frame IK (B1) produces real, sizeable artifacts across the fleet
(full 120-cell table in `results/baseline_v0/LAFAN1_SUMMARY.md`): foot
skate reaches 46-84 cm/s for several robots on the hardest sequence
(fight1), joint jerk on dance sequences regularly exceeds 1500-2000
rad/s³ (dance1 fleet mean 1645 rad/s³), and self-collision reaches 59-61%
of frames for two robots (agibot_x2, pm01) on their worst sequences and up
to 94% for one robot (booster_t1, root-caused to a genuine mesh-geometry
defect, not a motion artifact — see limitations). Critically, artifact
severity does **not** cleanly track a single motion-intensity axis: only
joint jerk correlates significantly with joint-space motion intensity
(Spearman ρ=0.89, p=0.001, partly definitional since both are derivatives
of the same trajectory); foot skate and self-collision show no
significant correlation with either a root-speed or joint-velocity
intensity proxy (ρ=-0.08 to 0.25, all p>0.4) and are instead dominated by
per-robot morphology. Even Unitree's own published, anti-foot-slip-
engineered B5 retarget has *worse* foot skate than our vanilla B1 on all 9
comparable sequences (e.g. walk1: 11.21 cm/s ours vs. 22.65 cm/s B5) while
trading for lower jerk — a real trade-off, not a clean win for either
side, and a stronger motivator for a *joint* solver than a single clean
intensity trend would have been.

### 4.3 Pareto frontier (Unitree G1)

We swept a single multiplier $k$ scaling the tuned
smoothness:self-collision:contact weight ratio (holding tracking weight
and the separately-tuned root-smoothness weight fixed) across
$k \in \{0, 0.05, 0.1, 0.2, 0.3, 1, 3, 10\}$ on three representative
sequences — walk1 (calm), dance1 (moderate dynamics), fight1 (the most
acrobatic, previously worst-behaved sequence) — 24 optimization runs total
(`notes/pareto_sweep_g1_report.md`). Foot skate vs. $k$ is U-shaped and
consistent in location across all three sequences, with the minimum at
$k=0.05$:

| sequence | baseline skate | $k{=}0$ skate (Δ%) | **$k{=}0.05$ skate (Δ%)** | $k{=}1.0$ skate (Δ%) | $k{=}0.05$ jerk (Δ%) | $k{=}0.05$ selfcoll (Δ%) |
|---|---|---|---|---|---|---|
| walk1 | 11.21 cm/s | 13.27 (+18.4%) | **7.31 (−34.8%)** | 12.31 (+9.8%) | −80.1% | −92.7% |
| dance1 | 11.55 cm/s | 14.56 (+26.1%) | **10.15 (−12.1%)** | 14.46 (+25.2%) | −89.7% | −67.5% |
| fight1 | 18.15 cm/s | 23.69 (+30.5%) | **17.01 (−6.3%)** | 34.48 (+90.0%) | −87.0% | −55.0% |

At $k{=}0.05$ (`tracking=30, smooth=100, selfcoll=7.5, contact=0.5,
root_smooth=1e5`, preset name `pareto_v0`), skate is at or below baseline
on all three sequences, including fight1, while joint jerk (−80% to
−90%), base/root jerk (−80% to −89%), and self-collision (−55% to −93%)
all remain substantially improved. This reverses an earlier, more heavily
regularized hand-picked default ($k{=}1.0$, adopted after two rounds of
manual tuning, `notes/wp2_round2_report.md`) that had left fight1's skate
+90.0% worse than baseline and appeared to suggest fight1 needed a
genuinely different operating point than calmer sequences. The systematic
sweep instead shows the $k{=}1.0$ default was simply over-regularized for
*all three* sequences — calm and dynamic alike — not specifically
miscalibrated for the hard case. This is a genuine scientific finding
from the sweep methodology, not a lucky parameter search: a coarser grid
that stopped at $k{=}0.1$ would have missed that $k{=}0.05$, not $k{=}0$
or $k{=}0.1$, is the actual minimum. Self-collision does keep improving
monotonically as $k$ increases even past the skate-optimal point — a
genuine residual multi-objective trade-off, not hidden: $k{=}0.05$
resolves skate (this round's blocking metric) while giving up some of the
self-collision gain available at higher $k$.

**Ablations** (dance1, at the $k{=}1.0$ weight setting used before the
sweep — not yet re-run at the $k{=}0.05$ knee point;
[TODO: re-run ablations at pareto_v0 weights before final submission]),
one term zeroed at a time, measured independently through the same
artifact-metric pipeline used for every other number in this paper
(`notes/wp2_round2_report.md`):

| variant | skate (cm/s) | jerk (rad/s³) | self-collision (%) |
|---|---|---|---|
| full | 14.46 | 163.5 | 0.84% |
| −collision | 14.63 | 163.5 | **7.43%** (≈ baseline's 7.56%) |
| −smoothness | 10.24 | **4805.6** (worse than baseline's 1856.0) | 3.07% |
| −contact | **28.37** (worse than full) | 149.6 | 0.74% |
| baseline (no opt.) | 11.55 | 1856.0 | 7.56% |

Removing self-collision erases essentially the entire self-collision
gain; removing smoothness makes jerk *worse than doing nothing at all*;
removing contact makes skate substantially worse than the full run. Each
term is doing real, independently-verified work, not a redundant
side-effect of the others.

**Mechanism: null-space projection.** For each sequence at the $k{=}0.05$
operating point, we compute the tracking Jacobian $J_t$ (5 tracked links
× 3 axes = 15 rows, 35 columns — 6 floating-base + 29 actuated DOF) via
autograd at every frame, and project the optimizer's correction
$\Delta q_t = q^{opt}_t - q^{IK}_t$ onto $J_t$'s null space using the
standard pseudoinverse projector. On G1, **91-95% of the correction
magnitude lies in the null space of the tracking Jacobian across all
three sequences** (walk1 92.8%, dance1 95.5%, fight1 91.2%), verified via
finite-difference cross-checks (max error 4.7×10⁻⁵–8.7×10⁻⁵ m) and stable
under a sensitivity check re-evaluating $J$ at $q^{opt}$ instead of
$q^{IK}$ (agrees within ~1 percentage point). $J$ is full row rank and
well-conditioned at essentially every frame (condition number 42-58,
mean), ruling out a near-singular-configuration artifact. This is
strong support for the "consistency corrections are nearly free relative
to fidelity" mechanism this paper's claim rests on.

### 4.4 Multi-robot generalization

Running the same `pareto_v0` weight preset **unmodified** on three
additional robots (unitree_h1 19 DOF, pnd_adam 25 DOF, unitree_h2 31 DOF —
spanning the fleet's DOF range) against their own B1 baselines, on the
same walk1/dance1/fight1 sequences (`notes/fleet_expand_3robot_report.md`):
all 3 robots' configs built with **zero blockers**, and skate/jerk/root-
jerk/self-collision gains hold or exceed G1's own numbers on every one of
the 9 (robot, sequence) cells — skate improves by −21% to −73% on the new
robots vs. G1's own −6% to −35% at the same preset, jerk by −80% to −89%,
root-jerk by −82% to −91%. The same qualitative pattern from G1 replicates
on all three new robots: fight1 (the most dynamic sequence) is
consistently the smallest-improving sequence, evidence this is a property
of fast/short-contact motion under kinematic-only methods generally, not
a G1-specific quirk.

**Headline result: null-space ratio scales with DOF.** The 91-95% G1
ratio is *not* a robot-independent constant. Across the 4 robots now
measured, mean null-space ratio is 0.821 (unitree_h1, 19 DOF), 0.891
(pnd_adam, 25 DOF), 0.932 (unitree_g1, 29 DOF), 0.918 (unitree_h2, 31
DOF). Treating (DOF, mean ratio) as four data points gives **Pearson
r=0.95** (n=4) — the lowest-DOF robot's ratio range (0.79-0.86) does not
even overlap the other three robots', a clear, non-overlapping gap rather
than a marginal trend, though n=4 is directionally suggestive rather than
statistically definitive. All 4 robots show full-row-rank, well-
conditioned tracking Jacobians throughout, so this is a genuine
kinematic-redundancy effect (fewer actuated DOF relative to a fixed
15-dimensional tracked-keypoint set leaves less null space to move in),
not a numerical artifact. This is, to our knowledge, the first measured
evidence that the "consistency corrections are nearly free" mechanism
itself is morphology-dependent in a predictable, DOF-ordered way — the
first data point for a planned fuller morphology regression once
additional robots are online.

### 4.5 Baseline comparison

| method | skate vs. B1 | jerk vs. B1 | self-collision vs. B1 | wall-clock (G1, per sequence) |
|---|---|---|---|---|
| B1 (raw per-frame IK) | — (reference) | — (reference) | — (reference) | n/a |
| B3 (Butterworth + foot-lock) | −3.0% avg, wins 77/120 cells (inconsistent; +7.3% on fight1, +8.0% on sprint1) | **−51.8% to −55.2%, wins 120/120 cells** | **+0.2%, wins only 50/120 (null result)** | n/a (not GPU-optimized) |
| B5 (Unitree published) | **worse on 9/9 comparable sequences** | better (lower) on all 9 | mixed, worse on 7/9 | n/a |
| B6 (cuRobo native, IK mode) | worse than B1 by +44% to +358% | mixed (worse 2/3 seq.) | **5-157x worse than B1** despite `self_collision_check=True` | 84-166 s |
| B6 (cuRobo native, MPC mode) | worse than B1 by +44% to +358% | better than B1 (built-in smoothing) | up to 86.2% of frames colliding | 159-320 s |
| **Ours (pareto_v0, k=0.05)** | **at/below baseline on all 3 tested seq.** | **−80% to −90%** | **−55% to −93%** | **2.1-2.6 s (30-155x faster than B6)** |

B3 tells a clean, three-part story: it wins decisively on jerk by
construction (low-pass filtering directly attacks high-frequency
content), is a structural null result on self-collision (a filter has no
geometric awareness — it cannot know two links are about to
interpenetrate, so it *cannot* fix collisions regardless of tuning), and
is inconsistent on skate (helps calm, predictable-contact motion,
actively hurts fast/short-contact motion — worst on exactly the same
fight1 sequence where our own method's residual difficulty concentrates,
suggesting fight1-class highly dynamic motion is intrinsically hard for
kinematic-only consistency methods generally, not a method-specific
artifact). B5, a real published industry baseline, loses on skate despite
explicitly engineering anti-foot-slip constraints — evidence the problem
is real, not a strawman. B6 is dominated on every axis we measure, by a
wide margin: worse tracking fidelity despite optimizing for nothing else,
5-157x worse self-collision (end-to-end confirmation of a suspected
cost-registration bug in cuRobo's default `MotionRetargeterCfg` build),
and 30-155x slower wall-clock than our whole-clip batched approach despite
solving a smaller problem — a direct, measured answer to "why not just
use NVIDIA's own retargeter."

## 5. Limitations

- **Purely kinematic.** Unlike SPARK/KDMR, we have no inverse-dynamics or
  torque-feasibility stage; a trajectory that scores well on our metrics
  could still be dynamically infeasible for a given robot's actuators.
  This is a deliberate scope choice (most of our fleet lacks
  characterized dynamics parameters), not an oversight, but it means our
  claims are about kinematic consistency only.
- **Tracking "ground truth" is not the original human motion.** The
  keypoint tracking-error metric used throughout compares each method
  against B1 (per-frame IK)'s own FK output, not the original human
  mocap — reusing GMR's human-to-robot IK correspondence table for a true
  human-fidelity metric was flagged as future work
  (`notes/tracking_error_metric.md`). All fidelity numbers in this paper
  should be read as "fidelity to the per-frame-IK baseline's rendition,"
  not "fidelity to the original human performance."
- **Self-collision counting has no adjacent-link false-positive
  filtering** project-wide. One robot (booster_t1) was root-caused to a
  genuine MJCF collision-geometry defect (two-hop-separated capsules
  overlapping even at rest, not caught by MuJoCo's automatic
  parent-child exclusion) rather than a real motion-induced collision;
  its self-collision numbers are excluded from headline claims pending an
  MJCF fix. Other robots have not been individually audited for the same
  class of false positive.
- **Not yet the full 12-robot fleet.** The full 4-term method and
  null-space analysis are validated on 4 of 12 target robots as of
  writing (19-31 DOF range); the remaining 8 are tiered by asset
  readiness (`notes/fleet_config_audit.md`) and expected to require
  bounded additional engineering, not open-ended new work. [TODO: verify
  current robot count against `results/fleet_v0/` before submission — a
  2-more-robot expansion may already have landed.]
- **No head-to-head against SPARK.** No public code was available for
  SPARK as of our novelty survey; only a qualitative comparison is
  possible. This should be rechecked close to submission.
- **Foot/leg-chain detection is name-dependent.** The structural foot
  detector underlying our skate metric relies on English-language
  substring matches (`hip`/`leg`/`foot_end`/`toe`/`ankle`) tuned to this
  fleet's naming conventions; a robot with an unfamiliar naming scheme
  would trigger a documented (loud, non-silent) fallback, not a silent
  failure, but has not been tested here.
- **Ablations were run at the pre-sweep weight setting**, not re-verified
  at the final `pareto_v0` operating point. [TODO: re-run before
  submission.]

## 6. Conclusion

Per-frame IK retargeting leaves real, quantifiable physical-consistency
artifacts on the table — and, as shown by a real published baseline
losing on foot skate despite explicitly engineering against it, current
practice has not solved this even when it tries to. We show that a
purely kinematic, GPU-batched whole-sequence trajectory optimizer,
warm-started from per-frame IK and driven by a 4-term loss, resolves this
trade-off at a systematically-found operating point rather than through
hand-tuning, and that a null-space projection of the tracking Jacobian
explains *why* this is possible: most of the correction is geometrically
free relative to what the tracking objective cares about, and how free it
is scales predictably with a robot's kinematic redundancy. Across four
heterogeneous humanoid morphologies and against four baselines — including
a strong filtering baseline and NVIDIA's own native retargeting tool —
the method is consistently competitive or dominant on every quality axis
measured, and one to two orders of magnitude faster than the closest
GPU-accelerated alternative.

**Future work.** (1) Complete the 12-robot fleet (8 of the remaining 8
non-validated robots already have usable URDF assets; 3 require a bounded
MJCF→URDF conversion first) to give the DOF-vs-null-space-ratio regression
real statistical power beyond today's n=4. (2) Validate the optimized
trajectories downstream, e.g. as reference motions for RL tracking
policies, to test whether the kinematic-consistency gains measured here
translate into easier-to-track or more robust policies — the purely
kinematic scope of this paper leaves that question open. (3) Pursue the
cuRobo upstream contribution flagged throughout this work (a
keypoint-tracking cost term and a heterogeneous batched retargeting
example), both because our own kernel-library workaround would be
unnecessary with native support, and because it would let a future
version of this comparison run natively rather than through a custom
outer loop.

---

## Data provenance / TODO log (for PI review — remove before final submission)

Every number in this draft traces to a specific file under
`/home/xinmiao/code/dancefleet/notes/` or `/home/xinmiao/code/dancefleet/results/`,
cited inline. Open items before this can move past a first draft:

1. **[TODO] Robot count / in-flight expansion**: file timestamps
   (`curobo/build_robot_config.py`, `curobo/fleet_common.py`,
   `curobo/robot_configs/urdf_patched/tienkung.urdf`) are newer than
   `notes/fleet_expand_3robot_report.md`, suggesting a 2-more-robot
   expansion (tienkung + one more) may be in flight but not yet reported
   or landed in `results/fleet_v0/`. Re-check before finalizing §4.4's
   robot count, DOF range, and the n=4 Pearson r=0.95 correlation (would
   become n=6 if this lands).
2. **[RESOLVED 2026-07-21] Ablations at final weights**: the §4.3 ablation
   was re-run from the adopted `pareto_v0`/`k=0.05` preset on all three
   sequences (`notes/ablation_v1_report.md`,
   `results/ablation_v1/ablation_metrics_20260721.json`). All three
   conclusions hold at the lighter operating point (−smooth explodes jerk
   past baseline, −selfcoll erases the self-collision gain, −contact worsens
   skate past baseline); `overleaf/main.tex` §4.3 numbers updated
   accordingly.
3. **[TODO] SPARK code availability**: recheck for public code close to
   submission (`notes/related_work.md` §5) — would allow a direct
   head-to-head instead of qualitative discussion only.
4. **[TODO] B3 implementation audit**: the foot-lock local IK correction
   step in B3 was read at the signature level only, not independently
   re-derived (`results/baseline_v0/B3_SUMMARY.md` caveats) — worth a
   closer code read or solo-render spot-check if the paper leans heavily
   on the B3 comparison numbers.
5. **[TODO] booster_t1 self-collision**: excluded from headline claims
   pending either an MJCF fix (add the missing `<contact><exclude>`
   entries or resize the offending capsules) or an explicit per-number
   caveat if it must be cited as-is (`LAFAN1_SUMMARY.md` §7).
6. **[TODO] Self-collision adjacent-link filtering**: not yet
   implemented project-wide (only booster_t1 has been individually
   root-caused) — flagged in `CLAUDE.md`'s caveats section.
7. **Numbers NOT flagged as TODO** (traced and cross-verified, safe to
   cite as-is): the Pareto sweep table (§4.3, `notes/pareto_sweep_g1_report.md`,
   cross-checked against `results/pareto_v0/pareto_metrics_merged_20260721.json`),
   the null-space ratios (§4.3/§4.4, independently finite-difference-verified
   in both `notes/pareto_sweep_g1_report.md` and
   `notes/fleet_expand_3robot_report.md`), the B6 comparison (§4.5,
   `results/baseline_v0/B6_SUMMARY.md`, cross-checked against MuJoCo-
   independent metrics), and the LAFAN1 baseline pain numbers (§4.2,
   `results/baseline_v0/LAFAN1_SUMMARY.md`, post foot-detection-fix
   version, all 129 scored rows warning-free).
