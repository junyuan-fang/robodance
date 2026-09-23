# Adversarial review — dancefleet workshop paper (IEEE Humanoids 2026)

Reviewer stance: skeptical, experienced, adversarial-but-fair. Read `overleaf/main.tex`
in full plus the supporting notes/results. Goal: make the paper acceptance-proof.

---

## 1. Overall assessment

**Lean: WEAK ACCEPT for a workshop** (would be a borderline/reject for a main
conference). The paper clears the workshop bar: there is a real system, an honest
negative result (100% fall rate reported straight, not spun), a genuine
over-regularization finding, and one legitimately interesting nugget (the null-space
decomposition of the consistency correction). The engineering is real and the
honesty is unusually good — exactly what a workshop rewards.

But the accept is *weak*, and it is weak for one specific reason that a sharp reviewer
will find: **the headline "morphological scaling law" is currently undefended against
the single most obvious linear-algebra objection, and my back-of-envelope check
suggests the objection may substantially hold.** If that result partly collapses under
scrutiny, the paper still has a workshop-worthy story (Pareto over-regularization
finding + honest physics null + fleet-scale system), but the *novelty* claim it leads
with weakens a lot. See Attack #1.

There is also a set of **internal contradictions (6 vs 12 robots) still in the live
.tex** that make the paper look unproofread/overclaiming. These are trivial to fix but
will actively cost credibility if a reviewer hits "validated on 6 of 12 target robots"
in the Limitations right after the abstract sells n=12. Fix before anyone reads it.

---

## 2. The strongest attacks, ranked by damage

### Attack #1 (MOST DAMAGING): "Your DOF scaling law is a dimensional-counting artifact — a random correction would show the same trend."

**How a reviewer phrases it:** "The tracking Jacobian J is 15 × (n+6). Its null space
has dimension (n+6−15) = n−9, so the null space occupies fraction (n−9)/(n+6) of
configuration space — and that fraction *grows monotonically with n by construction*.
An isotropic random Δq would already have expected null-space magnitude ratio
sqrt((n−9)/(n+6)), which rises from ~0.61 at 18 DOF to ~0.77 at 31 DOF. Your observed
ratios (0.80→0.93) and your reported slope (+0.0088/DOF) are barely distinguishable
from this trivial floor. You never report a random-Δq / dimension-counting baseline.
Isn't your 'first evidence that free-ness scales with DOF' just a restatement of 'more
DOF means proportionally more null space,' which is definitional?"

**Is it defended? NO.** The paper rules out *near-singular Jacobians* (condition number
42–58, full row rank) — but that is not the relevant control. The relevant control is
the expected null-space fraction from pure dimension counting, and it is absent from
`pareto_sweep_g1_report.md`, `fleet_expand_final6_report.md`, and `main.tex`. Worse:
the paper's own mechanistic explanation ("fewer actuated DOF relative to a fixed
15-dimensional tracked-keypoint set leaves less null space to move in," §IV-D) *is*
the dimensional-counting argument — so the paper simultaneously presents the trend as
a surprising empirical discovery and explains it as a dimension count. It is
having-it-both-ways.

**My own rough check (authors must do this properly):**
Dimensional floor = sqrt((n−9)/(n+6)):
- 18 DOF → 0.61 (observed 0.80, excess +0.19)
- 25 DOF → 0.72 (observed 0.89, excess +0.17)
- 29 DOF → 0.756 (observed g1 0.932, excess +0.18; kuavo 0.899, +0.14)
- 31 DOF → 0.771 (observed agibot 0.918, +0.15; limx 0.887, +0.12)

Two things fall out. (a) **The excess-over-floor is real and large (~+0.12 to +0.19):
the corrections genuinely align with the null space far more than a random vector
would — so the "corrections are mostly free" claim SURVIVES** and should be reframed as
"excess over the dimensional floor." (b) **The excess is roughly FLAT or slightly
DECREASING with DOF (~0.19 at 18 → ~0.13–0.15 at 31), and the dimensional-floor slope
(~0.012/DOF) is actually STEEPER than the observed slope (0.0088/DOF).** This strongly
suggests the *DOF-scaling* portion of the headline is mostly (possibly entirely) the
floor's own scaling, not an optimizer-specific effect. If so, "the free-ness itself
scales with DOF in a predictable way" is close to a tautology dressed as a discovery.

**What neutralizes it:** compute, per robot, the expected random-Δq null ratio (either
analytically sqrt((n−9)/(n+6)), or empirically by projecting Gaussian Δq through the
same per-frame J's), overlay it on Fig 2, and regress the **excess** (observed − floor)
against DOF. Then state honestly which of the two claims holds:
- If excess still trends up with DOF → the scaling law is real and now bulletproof.
- If excess is flat → reframe: "corrections are far more null-space-aligned than
  chance (a genuine optimizer property), *and* the absolute free-ness rises with DOF
  because higher-DOF robots have larger null spaces — the latter being a geometric
  consequence, the former the non-trivial finding." That is still a fine workshop
  result, just an honestly smaller one.

This is cheap (the Jacobians already exist on disk) and it is the single highest-value
scientific fix in the paper. Do not submit without it.

### Attack #2: "Isn't the null-space finding just the definition of null space?"

**Reviewer phrasing:** "Corrections orthogonal to the tracking objective don't hurt
tracking — that's what null space *means*. What's the non-trivial claim?"

**Is it defended? PARTIALLY.** The non-trivial content is exactly (a) the *magnitude*
(the optimizer is soft-weighted and unconstrained — it *could* trade fidelity for
consistency, and at k=0 vs higher k it demonstrably does — yet ~87% of the correction
*energy* lands in the null space, well above the ~57% a random vector gives at 29 DOF),
and (b) the DOF dependence. The paper leads with the DOF result, which is the right
instinct. But it never explicitly preempts the tautology objection with the "the
optimizer was free to trade but mostly didn't" framing, and — see Attack #1 — the
magnitude claim needs the random-baseline anchor to land. **Fix:** one sentence stating
the optimizer is unconstrained/soft-weighted so null-alignment is a measured outcome
not an imposed constraint, plus the random-baseline anchor. With both, this attack is
fully neutralized; without them it lands.

**Sub-point (subtle, worth a sentence):** "free relative to tracking" means free
w.r.t. the **5 tracked keypoints only** (pelvis, wrists, ankles). A null-space
correction can swing elbows/knees/torso substantially while holding those 5 fixed —
that is visible motion change a viewer would see, just not in the tracked set. So "91%
of the correction is free" is narrower than "91% of the correction doesn't change the
motion." Say "free w.r.t. the tracked keypoints" explicitly to avoid overreach.

### Attack #3: "Your 'physically consistent' trajectories fall over 100% of the time."

**Reviewer phrasing:** "The title is *Physical Consistency*, yet every optimized
trajectory falls within 1.3–2.8 s under a real controller. So they aren't physically
executable at all — the term is misleading."

**Is it defended? MOSTLY YES, and this is the paper's best-handled risk.** Defenses in
place: both baseline and optimized fall (it's the naive PD controller, not the
trajectory); balance control is explicitly out of scope; the 22.6% torque-violation
reduction is a real, honestly-scoped secondary positive. Workshop reviewers will
reward this honesty rather than punish it. **Residual vulnerability:** the *term*
"physical consistency" implies dynamics/forces to a robotics audience, and the metrics
(foot skate, jerk, self-collision) are kinematic/geometric proxies. Recommend either
(a) defusing early with one explicit sentence ("by physical consistency we mean
contact/collision/smoothness plausibility artifacts measurable kinematically, *not*
dynamic feasibility — see §Limitations"), or (b) softening toward "kinematic
plausibility/consistency." Right now the abstract scopes it ("physical-consistency
artifacts") but the title and running prose let the stronger implication stand, and
the 100% fall rate is exactly the counterexample a reviewer will weaponize.

### Attack #4: "The technical contribution is a PyTorch loop over existing kernels."

**Reviewer phrasing:** "You explicitly say cuRobo is used 'as an accelerator library
rather than through its native trajectory optimizer.' So the method is an Adam loop
calling NVIDIA's FK and self-collision kernels. Where is the technical novelty, and
isn't the 30–155× speed claim just beating a tool (B6) NVIDIA built for *online
streaming*, not offline batch?"

**Is it defended? ADEQUATELY for a workshop, but Contribution #1 oversells.** The
honest positioning (the contribution is the *study* — Pareto + null-space + fleet
scale — not the solver) is correct and defensible. B6 is a fair "why not NVIDIA's own
tool" answer, and the paper already discloses B6's streaming design intent. But listing
"A cuRobo-accelerated whole-clip optimizer" as contribution #1 invites the jab.
**Fix:** demote the solver to "enabling infrastructure," lead the contributions with
the Pareto/over-regularization finding and the null-space mechanism, and state the
30–155× is specifically vs cuRobo's own retargeter (the honest "next-fastest optimizer
is B3 at 2.5×" belongs next to it). See presentation issue P4.

### Attack #5: "No learning-based / RL baseline, and no head-to-head with the closest work."

**Reviewer phrasing:** "You cite Human2Humanoid (CycleGAN) and ReActor (RL) as solving
the same human→humanoid task but dismiss them as 'different method families' and never
compare. SPARK — the acknowledged closest work — gets no quantitative comparison.
KDMR isn't compared either. Your four baselines are all
kinematic-filter/IK/cuRobo — you never test against a *learned* method."

**Is it defended? PARTIALLY.** SPARK's no-public-code situation is real and disclosed
(fine — don't headline this per the brief). But "different method family" is a weak
reason to omit a *task-level* comparison to a learned retargeter, and the paper does
not even list this as a limitation. For a workshop this is survivable, but it should be
an explicit, owned limitation ("no comparison to learned/RL retargeters or to SPARK's
kinodynamic optimizer; the former is a different method family left to future work, the
latter has no public code"). Currently the reader is left to notice the gap themselves,
which reads worse than owning it.

### Attack #6: "Your fidelity axis is circular — 'ground truth' is B1's own output."

**Reviewer phrasing:** "Tracking error is measured against B1's FK, not the human
mocap. You warm-start from B1 and then measure fidelity as distance from B1. The whole
x-axis of your central Pareto figure is 'tracking error to the B1 rendition.' So 'high
fidelity' just means 'stayed close to the thing you're trying to improve on,' and k=0
trivially wins fidelity because it barely moved from its warm start. This isn't
fidelity to the performance — it's proximity to the initialization."

**Is it defended? DISCLOSED BUT UNDERWEIGHTED.** The Limitations bullet admits it
("compares against B1's own FK output, not the original mocap"). Good that it's there.
But the disclosure undersells how much it reframes the whole contribution: the Pareto
trade-off is really "consistency vs. staying near the per-frame-IK starting point,"
which is a more internal/weaker claim than "fidelity vs. physical consistency." The
defensible core — B1 is the common ancestor of all compared methods, so it's a *fair
relative axis across methods* — is true and should be stated positively. But the
abstract and Fig 1 caption should not let "fidelity" carry the implication of
"faithfulness to the human performance." **Fix:** relabel the axis/claim as "deviation
from the IK reference" and add the one-line justification (common ancestor → fair
cross-method comparison). Low effort, meaningfully lowers the attack surface.

### Attack #7: "Your method is only evaluated on 3 of the 10 sequences."

**Reviewer phrasing:** "The abstract touts a '10-sequence LAFAN1 benchmark,' but the
optimizer results (Pareto, fleet, null-space, ablations) are all on walk1/dance1/fight1
— three sequences. B1 baseline pain is on 10, your method on 3. The 33 (robot,seq)
cells are 11 robots × 3 sequences. Why not run the method on all 10? Did the other 7
not cooperate?"

**Is it defended? NOT CLEARLY.** It's inferable from the text (Pareto section says
"three representative sequences") but never owned as a scope limitation, and the
asymmetry (baseline 10, method 3) reads as potential cherry-picking — even though the 3
include the hardest sequence (fight1), which is a point in the authors' favor. The
optimizer is fast (2 s/run); running the remaining 7 sequences on G1 (or the whole
fleet) is cheap and would kill this attack outright. **Fix (best):** run all 10
sequences on at least G1, ideally the fleet. **Fix (minimum):** state explicitly that
the method is evaluated on 3 representative sequences spanning calm/moderate/acrobatic,
and why.

### Attack #8: "'Scaling law' is grandiose for n=12 with this much within-DOF scatter."

**Reviewer phrasing:** "Three robots at 29 DOF give ratios 0.899 / 0.928 / 0.932 — a
0.033 spread at *identical* DOF, as large as ~4 DOF worth of your fitted slope. So DOF
explains R²=0.777 but the residual scatter at fixed DOF is comparable to the effect.
Calling an n=12 fit a 'scaling law' overreaches."

**Is it defended? PARTIALLY** (the topology second-order caveat helps). But combined
with Attack #1, "scaling law" is too strong. **Fix:** downgrade to "DOF-ordered trend"
/ "morphology dependence," and — see Attack #1 — anchor it against the dimensional
floor so the residual scatter is interpretable.

### Attack #9 (minor): r dropped 0.95 (n=6) → 0.88 (n=12).

**Is it defended? YES, honestly** — slope stable (0.0092→0.0088), weaker r attributed
to two named topology outliers, and the "noetix_n2 strengthens the fit" point. This
reads as honest, not as an excuse, and the slope-stability framing is the right one.
The only soft spot: "excluding noetix_n2 drops r to 0.825" is the kind of
one-point-leave-out narration that a reviewer can mirror to *any* endpoint; I'd state
the n=12 fit plainly and lean less on which single points help/hurt. Low threat.

---

## 3. What's MISSING (ranked by value-per-effort)

1. **[HIGHEST] The random-Δq / dimensional-null-fraction control for Fig 2** (Attack
   #1). Cheap (Jacobians on disk), decisive for the headline. Overlay the floor,
   regress the excess. Non-negotiable before submission.
2. **[HIGH] Fix the 6-vs-12 internal contradictions** (§4 below). Trivial effort,
   high credibility cost if left. Table stakes.
3. **[HIGH] Run the method on all 10 sequences on ≥1 robot** (Attack #7). Cheap
   (~20 s of GPU per robot for 7 more sequences), removes a cherry-picking attack and
   strengthens the Pareto generality claim.
4. **[MED] Own the missing-baseline limitation** (Attack #5): one sentence
   acknowledging no learned/RL comparison and no SPARK head-to-head.
5. **[MED] Relabel the fidelity axis** as "deviation from IK reference" + the
   common-ancestor justification (Attack #6). Low effort.
6. **[MED] One sentence scoping "physical consistency"** vs dynamic feasibility
   (Attack #3), placed early, not only in Limitations.
7. **[LOW] A qualitative/quantitative SPARK positioning sentence** that survives if
   SPARK code appears before the deadline — the brief says recheck near submission;
   have a fallback framing ready either way.
8. **[LOW] Report the null-space ratio at ≥1 other k value** (the pareto report flags
   this: only k=0.05 was checked). If the ratio is roughly constant across k, the
   "nearly free" claim is stronger; if it degrades as corrections grow, say so. Cheap.

---

## 4. Presentation / clarity issues in the actual text

- **P1 [MAJOR — internal contradiction].** Three stale "6" references contradict the
  n=12 headline:
  - Line 183, Table I: `\textbf{Ours} & \textbf{6 (target 12)}` — undersells to 6.
  - Lines 581–583, Limitations: "the full method and null-space analysis are validated
    on **6 of 12** target robots; the remaining 6 are tiered by asset readiness..." —
    directly contradicts the abstract, §Experiments ("all 12 robots"), §IV-D (n=12),
    and Contribution #4 ("all 12 robots").
  - Line 603, Conclusion: "Across **six** heterogeneous humanoid morphologies..." —
    contradicts n=12.
  A reviewer who reaches the Limitations will conclude the n=12 claims are overstated.
  This is the fastest way to lose trust and it is pure proofreading. Fix all three.
  (Note: `fleet_expand_final6_report.md` §7 claims Limitations/future-work were updated
  to n=12 — they were not; the edit missed these three lines.)

- **P2 [figure legibility, Fig 1].** The annotation text collides with the legend box.
  The "over-regularization trap: dominated on BOTH axes..." callout runs *into* the
  legend and is partially obscured; the red "k=0: best tracking, still worse skate than
  the knee" annotation is largely hidden behind the legend; the gold "knee: min skate,
  small tracking..." text is clipped. The figure's core message (k=1.0 dominated by
  k=0.05) is exactly what's illegible. Move the legend (e.g. lower-right is emptier) or
  the annotations; this is the paper's central conceptual figure and must be
  reviewer-legible.

- **P3 [abstract, non-monotone phrasing].** "this ratio... scales with a robot's DOF
  (0.80 at 18 DOF to 0.93 at 29 DOF)" — the top value is G1's 29-DOF 0.932, but the
  *31*-DOF robots (agibot 0.918, limx 0.887) sit *below* it. Reading "to 0.93 at 29
  DOF" as the ceiling, when higher-DOF robots are lower, quietly reveals the
  non-monotonicity/scatter. State a range honestly (e.g. "0.80–0.93 across 18–31 DOF")
  rather than implying a clean monotone climb that ends at 29.

- **P4 [abstract/contributions, speed overclaim].** "our method dominates on speed
  (30–155× faster)" (abstract) and "30–155× faster than cuRobo's own native per-frame
  retargeter" (Contribution #1). The 30–155× is *only* vs B6. Fig 3 shows the
  next-fastest optimizer (B3) is 2.5×, and B1/B5 wall-clock was "not measured." So
  "dominates on speed" vs "four baselines" is really "30–155× vs one baseline (B6),
  2.5× vs another (B3), unmeasured vs two." Say so.

- **P5 [Contribution #1 framing].** Leads the contribution list with the solver, which
  invites Attack #4. Reorder to lead with the Pareto/over-regularization finding and
  the null-space mechanism; frame the solver as enabling infrastructure.

- **P6 [Table caption informality].** Table I caption: "full methodology and sources in
  the project's novelty survey" — "the project's novelty survey" is an internal-doc
  reference that shouldn't appear in a submitted paper. Point to a citation or an
  appendix, or drop it.

- **P7 [abstract, having-it-both-ways on 94%].** "self-collision rates up to 61% (94%
  on one robot with a confirmed mesh-geometry defect)" — using booster_t1's 94% as
  motivation in the abstract while excluding it from all headline results. It's
  disclosed inline (good), but leading motivation with a number you later disqualify is
  slightly cake-and-eat-it; consider leading with the 61% and mentioning 94% only where
  the defect is explained.

- **P8 [minor consistency].** Abstract says "12-robot, 10-sequence LAFAN1 benchmark";
  a reader reasonably assumes the *method* was run on 12×10. It was run on ≤12×3. Tie
  this to the Attack #7 fix so the "10-sequence" scope is unambiguously about the B1
  baseline-pain measurement, not the method.

---

## 5. The single highest-priority fix

**Add the dimensional-counting / random-Δq control to the null-space scaling result
(Attack #1), and reframe the claim around the excess over that floor.**

Rationale: the null-space scaling law is the paper's flagship novelty ("to our
knowledge the first evidence that this trade-off is morphology-dependent in a
predictable way"). It is currently defended only against the *wrong* control
(near-singular Jacobians) and is wide open to the *right* one (null-space dimension
grows with DOF by construction, so a random correction trends the same way). My rough
arithmetic suggests the raw ratio's DOF-trend may be largely the dimensional floor,
while the genuinely non-trivial signal — corrections aligning with the null space far
*more* than chance — is a flat-but-real excess. The fix is cheap (Jacobians already
computed), and it converts the paper's most attackable claim into either a bulletproof
one or an honestly-reframed smaller one. Everything else (the 6-vs-12 proofreading, the
figure legibility, the fidelity relabel) is necessary hygiene, but this is the one that
determines whether the headline survives an expert read.

*(Do the P1 6-vs-12 fixes too — they're trivial and non-optional — but they're
proofreading, not the scientific linchpin.)*
