# Related work & novelty boundary (verified 2026-07-21 via deep-research workflow, ~78 sub-agent verification passes, most claims 3-0 confirmed against primary sources)

## VERDICT: claim survives, but must PIVOT from "we invented whole-sequence TO retargeting" to a sharper, still-open positioning. See §3 for the revised claim.

---

## 1. The one serious overlap: SPARK

**SPARK** — *Skeleton-Parameter Aligned Retargeting on Humanoid Robots with Kinodynamic
Trajectory Optimization*, Wang/Liao/Zhang/Ren/Sreenath/Xiong (UW-Madison/UC Berkeley/SII),
arXiv:2603.11480, submitted 2026-03-12. (https://arxiv.org/abs/2603.11480,
https://www.leggedai.com/publication/2026_spark/)

**What it does** (confirmed 3-0, multiple independent full-PDF reads):
- Two-stage pipeline: (1) skeleton/URDF calibration + IK, (2) progressive **3-stage
  kinodynamic TO**: kinematic TO → inverse dynamics → full kinodynamic TO, each stage
  warm-started from the previous one, first stage warm-started from the IK solution.
- The KTO/KDTO stages include: task-space tracking cost, acceleration/torque smoothness
  regularizer, **self-collision-avoidance constraints** (pairwise min-distance), and
  **foot-contact constraints** (swing-foot clearance, contact alignment, zero-velocity
  stance) — literally our planned 4-term constraint family (tracking + smoothness +
  self-collision + contact).
- NOT RL-based for retargeting itself; RL is only used downstream to train a tracking
  policy on the TO-refined references.
- This is a **real, direct hit** on the "whole-sequence TO warm-started from per-frame
  IK, with tracking+smoothness+collision+contact terms" part of our original claim.

**What it does NOT do** (confirmed open, full-text search = zero hits for the relevant
terms across the whole paper, multiple independent verifications):
- **No GPU-batching / parallelization / throughput framing anywhere.** Full-text search
  for "GPU", "parallel", "batch" → zero hits. Not evaluated for scale/throughput at all.
- **No Pareto frontier of fidelity-vs-physical-consistency.** Zero hits for "Pareto".
- **No null-space projection analysis** of the tracking Jacobian. Zero hits for "null
  space"/"nullspace".
- **The "5 robots" claim is misleading on close reading.** SPARK's only multi-robot
  table (Table I: G1, H1, Booster T1, EngineAI PM01, Kuavo 4Pro) evaluates ONLY the
  upstream IK/URDF-calibration step's mean-per-body-position-error — NOT the actual
  constrained kinodynamic TO. Every experiment that exercises the full TO with
  self-collision/contact terms (jump-height editing, motion connecting, dynamic
  side-flip tracking) is **Unitree G1 only**. So the interesting part of SPARK — the
  part that overlaps our constraint family — has never been evaluated across more than
  one robot.
- Dataset: AMASS ACCAD only. Zero hits for "LAFAN" or "AIST" anywhere in the paper.
- It's **kinodynamic** (produces joint torques via a full inverse-dynamics stage) — a
  heavier pipeline than pure kinematic trajopt, and one that needs actuator/dynamics
  parameters (mass, inertia, torque limits) we don't reliably have for most of our
  12-robot fleet (many are hobbyist/budget humanoids with uncharacterized dynamics).

## 2. Other close prior work (each narrower than SPARK on some axis)

| Work | Formulation | Robots (full method) | Self-collision term? | Contact term? | GPU-batch? | Pareto/null-space? |
|---|---|---|---|---|---|---|
| **GMR** (YanjieZe, ICRA'26, arXiv 2510.02252 — our own pipeline's base tool) | per-frame IK (mink), sequential warm-start from prev frame | quantitatively **G1 only**, despite ~18 robots architecturally supported | no (qualitative artifact discussion only) | no | no | no — only a qualitative user-study comparison |
| **KDMR** (arXiv 2603.09956) | 2-stage: kinematic IK → dynamics-constrained NLP, warm-started | **G1 only**, vs GMR only | **none at all** | yes (ground-contact + force-smoothing) | no | no |
| **Human2Humanoid** (arXiv 2606.03476) | NOT trajopt — CycleGAN-based learned retargeting | **G1 only** despite "cross-morphology" framing | n/a (different method family) | n/a | no | no (explicitly: no Pareto/weighting-sensitivity curves) |
| **ReActor** (arXiv 2605.06593) | RL bilevel (kinematic params upper level + sim RL policy lower level) | G1 + Lima (2 robots quantitative; ANYmal D qualitative-only) | n/a | n/a (via sim) | no | no |
| **NMR** (arXiv 2603.22201) | learned (CNN-Transformer), not optimization-based | — | n/a | n/a | no | no |
| **cuRoboV2** (arXiv 2603.05493) | GPU B-spline trajopt (general-purpose); "humanoid retargeting" section = collision-free **per-frame local IK** vs PyRoki baseline | 1 humanoid (48-DoF), not multiple morphologies | yes (as general capability, GPU map-reduce) | not specified as retargeting-specific | **general trajopt is GPU/B-spline based**, but the retargeting task itself is per-frame IK, not our dense whole-sequence formulation | no |
| **cuRobo v1 `MotionRetargeter`** (native, in our own `/data/curobo/` checkout) | Python **for-loop over frames**, warm-started IK or short-horizon receding MPC — NOT one batched whole-sequence solve | n/a (general tool) | via IK solver | no dedicated term | no | no |

## 3. Revised claim (what survives + what we add)

Old claim (killed by SPARK's overlap): *"we invent whole-sequence TO retargeting with
tracking+smoothness+collision+contact, warm-started from IK."* — SPARK got there first
(2026-03), even if only fully demonstrated on one robot.

**New claim**: We study the **fidelity-vs-physical-consistency trade-off** in **purely
kinematic** (no inverse-dynamics/torque stage — deliberately lighter than SPARK/KDMR,
so it doesn't require actuator/dynamics parameters most fleet members lack) whole-sequence
retargeting, at **heterogeneous-fleet scale**: we are the first to quantitatively evaluate
the FULL constraint-bearing method (not just an upstream IK-calibration step, as in
SPARK's Table I) across a double-digit number of distinct humanoid morphologies (12,
18–31 DOF). We characterize the trade-off as a **Pareto frontier** and show — via
**null-space projection of the tracking Jacobian** — that most physical-consistency
corrections are nearly free relative to tracking fidelity, a mechanism no prior work
(SPARK, KDMR, GMR, Human2Humanoid, cuRoboV2) analyzes. We use cuRobo's batched
differentiable-FK and self-collision CUDA kernels (not its native goal-reaching
TrajOptSolver — see `curobo_api_assessment.md`) to make 12-robot × 6-weight-setting ×
10-sequence sweeps tractable on a single GPU.

Four pillars, each independently confirmed open by the survey:
1. GPU-batched throughput at fleet scale (zero prior work touches this for retargeting).
2. The Pareto-frontier characterization itself (zero hits across all 7 surveyed papers).
3. The null-space mechanism analysis (zero hits across all 7 surveyed papers).
4. True full-constraint-set evaluation across >3 heterogeneous morphologies (everyone
   else tops out at 1-2 robots for the actually-constrained method; SPARK's 5-robot
   table is IK-calibration-only).

## 4. Comparison table for the paper (baselines to cite/compare against)

- B1: GMR per-frame IK (our own pipeline's current baseline — already measured, step 0).
- B2: ccrp geometric retarget (already measured).
- B3: Butterworth low-pass + foot-lock reproject (planned, not yet built).
- B5: Unitree published LAFAN1→G1 retarget (already measured — see LAFAN1_SUMMARY.md;
  their headline "anti-foot-slip" claim did NOT hold against our ruler: worse skate on
  9/9 comparable sequences than our vanilla IK).
- B6 (NEW, from this survey): cuRobo's own native `MotionRetargeter` (frame-by-frame
  warm-started IK/MPC) — worth a light quantitative comparison since a
  cuRobo-knowledgeable reviewer will ask "why not just use NVIDIA's retargeter."
- SPARK is NOT directly runnable as a baseline (no public code found during this survey;
  verify before paper submission) — cite/discuss qualitatively per §1, and if code
  surfaces before the deadline, a G1-only head-to-head would strengthen the paper a lot.

## 5. Residual risks to keep tracking

- SPARK could still release code/an extended version before our submission that adds
  GPU-batching or multi-robot full-constraint eval — re-check close to submission.
- cuRoboV2's exact GPU self-collision mechanism should be checked once we implement our
  own (§ curobo_api_assessment.md already reuses cuRobo v1's `SelfCollisionDistance`
  kernel — confirm cuRoboV2 isn't a strictly-better replacement worth switching to,
  low priority, revisit during WP2 implementation).
- Two claims from this survey run came back `unverified` (session-limit errors during
  voting, not refuted) — GMR repo constraint-term documentation, and one SPARK
  warm-start claim already corroborated 3-0 by a duplicate claim elsewhere in the same
  run. Low risk, but don't cite the unverified ones directly without a quick re-check.

Sources (all primary, arXiv/GitHub, fetched directly — not secondary summaries):
arxiv.org/abs/2603.11480 (SPARK), arxiv.org/abs/2603.09956 (KDMR),
arxiv.org/abs/2510.02252 (GMR paper), github.com/YanjieZe/GMR (GMR repo),
arxiv.org/html/2606.03476 (Human2Humanoid), arxiv.org/pdf/2605.06593 (ReActor),
arxiv.org/abs/2603.22201 (NMR), arxiv.org/abs/2603.05493 + arxiv.org/html/2603.05493
(cuRoboV2, this session's direct WebFetch).
