# Scientific rigor audit — dancefleet paper (`overleaf/main.tex`)

Date: 2026-07-22. Auditor role: is the **science correct** and is the **research
question genuinely answered**, independent of "would it get accepted." Read: full
`main.tex`, `benchmark/metrics.py`, `curobo/null_space_analysis.py` +
`null_space_fleet.py`, the pareto/fleet/tracking-metric notes, and raw result
JSONs in `results/pareto_v0/` and `results/fleet_v0/`. Regression re-computed
independently from the 12 raw points.

**One-line bottom line:** the core mechanism claim (b, null-space) is *correctly
computed and non-circular* — the single most reassuring finding of this audit —
and the trade-off (a) is real. The scaling law (c) is a *real trend measured with
a genuine but undisclosed confound* and is over-attributed to "raw DOF." The most
serious issue is not a computation bug but a **live internal contradiction in the
paper text (6 vs 12 robots)** plus a **non-uniform-tracked-keypoint confound** that
the scaling-law section does not disclose. Nothing is fabricated; the raw numbers
reproduce.

---

## AREA 1 — Null-space claim: circular? correctly computed?

**VERDICT: SOUND (computation), SOUND-WITH-CAVEAT (framing).** This is the paper's
strongest, most defensible result. I went looking for a bug or circularity and did
not find one.

### Is the computation correct? Yes — read line-by-line.
- `null_space_analysis.py::null_space_ratio` builds `P_null = I − J⁺J` via
  `torch.linalg.pinv` (lines 183–186). That is the correct orthogonal projector
  onto ker(J) when J has full row rank. Rank/conditioning is checked, not assumed:
  `svdvals`, `min_sval`, `cond` reported per frame (lines 194–197); raw JSONs show
  `rank_deficient_frame_frac: 0.0`, `high_cond_frame_frac: 0.0`, cond ≈ 42–58 on
  G1 (226 on h1 — higher but still `< 1e6`, fine). So the "near-singular-J inflates
  the projector" failure mode is genuinely ruled out.
- `Δq = q_opt − q_ik` (line 249) — the right quantity (correction relative to the
  warm-start), 35-dim (6 floating-base + 29 actuated).
- Ratio = `proj_norm/dq_norm` per frame, averaged over frames where `‖Δq‖ > 1e-6 m`
  (lines 265–267). Raw JSON: `n_frames_valid == n_frames_total` (7840/7840 on G1
  walk1) — so essentially every frame moved and is counted; the average is not
  cherry-picked to "frames the optimizer touched."
- The efficient Jacobian trick (sum-over-frames, one backward pass per output
  scalar) is legitimate *because* cuRobo per-frame FK has no cross-frame coupling,
  and it is **finite-difference-verified** at eps=3e-3: raw JSON `max_abs_err_m` =
  5.2e-5 (G1), 4.0e-5 (h1) — far under the 1e-3 threshold. Two real bugs were caught
  and fixed *before* the numbers were trusted (buffer-aliasing giving a bogus 0.543 m
  FD "error"; float32 FD eps too small) — both documented in the docstring and both
  independently plausible. The FD gate is doing real work.

### Is the confound (tiny Δq → noise inflates the ratio) present? No — refuted by data.
The task's specific worry: warm-start at q_ik, optimizer barely moves, Δq dominated
by numerical noise. Refuted: at k=0.05 the tracking error to B1 moves from ~1.4 mm
(k=0) to **6–10 mm** (`pareto_sweep_g1_report.md` frontier tables) — the optimizer
moves the *keypoints* by several mm, i.e. a real, finite joint-space correction, not
a numerical jitter. Δq is a genuine correction.

### Is it circular / definitional? Partly definitional, but the non-trivial content is real and correctly isolated in spirit.
- The definitional part (task's point i): "motions in ker(J) don't change tracked
  keypoints" is true by construction. The paper does **not** claim that as a result.
- The non-trivial empirical part: (ii) the optimizer's *actual* correction lands
  mostly in ker(J) — it did **not** have to; a consistency gradient with a large
  row-space component would drag keypoints and force a low ratio. (iii) the specific
  magnitude (91–95% on G1) and (iv) its DOF-dependence. These are empirical and
  real.
- **The caveat the paper under-states:** the ratio is a property of *(robot,
  weights)*, not of the robot alone. The optimizer is *explicitly rewarded* by the
  tracking term (weight 30, anchored) for keeping corrections in ker(J); a higher
  tracking weight would push the ratio toward 100% mechanically. So "91–95% is free"
  is measured **at the pareto_v0 operating point** and would move if the
  tracking:consistency balance changed. `null_space_analysis.py` caveat #3 states
  this ("only at one weight setting"); `pareto_sweep_g1_report.md` repeats it. But
  the **paper** (Sec. IV mechanism paragraph, abstract) presents 91–95% as if it
  were a near-invariant robot property and never says "this fraction is itself
  weight-dependent." That is the one honest qualifier missing from the paper that is
  present in the notes.

**Net:** computation correct, non-circular, confound refuted. Only fix needed:
state in-paper that the ratio is measured at a fixed operating point and is not
weight-independent.

---

## AREA 2 — Scaling law (r=0.882, n=12): is DOF the causal variable?

**VERDICT: PARTLY-SOUND-WITH-CAVEAT, bordering on OVERCLAIMED on causal attribution.**
The trend is real and the numbers reproduce exactly; the *mechanism story* ("raw
actuated-DOF count is the dominant factor") is confounded and the confound is
undisclosed.

### The numbers reproduce (no fabrication).
Independent recompute from the 12 raw `(DOF, ratio)` points:
`r=0.8827, p=1.43e-4, slope=0.00888, R²=0.779` — matches the paper's
`r=0.882, p=1.5e-4, slope=0.0088` to rounding. Drop noetix_n2 → r=0.826 (paper says
0.825 ✓, and yes the 18-DOF point genuinely *strengthens* the fit by extending the
x-range with an on-trend point — an honest, not cherry-picked, move). Drop the two
named outliers (booster_t1, limx_oli) → r=0.951 (consistent with the "r weakened by
2 topology outliers" story). The outlier handling is **honest**: they are kept in
the headline regression, named, and given a mechanistic reason; r is reported *with*
them, not after removing them.

### Confound #1 (NEW, undisclosed, material): the tracked keypoints are NOT the same targets across robots.
`main.tex` (line 468) says the trend is redundancy "relative to a fixed
15-dimensional tracked-keypoint set." But the tracked upper-limb keypoint is
**not the same anatomical/chain-depth link across robots** — verified from the raw
`tool_frames_used_for_J` in every `null_space_*` JSON:
- **Wrist** (distal, long redundant chain): agibot_x2(31), limx_oli(31), tienkung(29),
  h1_2(27), h2(31), pnd_adam(25), G1(29).
- **Elbow** (proximal, 1–2 joints shorter chain): **unitree_h1(19), noetix_n2(18),
  pm01(24)**.
- **Hand**: booster_t1(23).

The three elbow-tracked robots are exactly among the lowest-DOF robots — because a
low-DOF arm (e.g. h1's 4-DOF arm, no actuated wrist) simply has no wrist link to
track, so the most-distal arm link *is* the elbow. A shorter tracked chain has fewer
redundant intermediate joints → smaller null space, **independent of total DOF**. So
"low DOF → low null-space ratio" is partly "low-DOF robots happen to have their arm
tracked at a more proximal, shorter-chain link." DOF and tracked-chain-depth are
mechanistically entangled here. The trend is still real (it *is* a morphology
effect), but the paper's claim that the target set is "fixed" is inaccurate in
chain-depth terms — only the *count* (5 links / 15 dims) is fixed — and the causal
attribution to "raw actuated-DOF count" (line 460, 467) is muddier than stated. This
is precisely the "DOF is a proxy, not necessarily the cause" concern; it is real and
the paper does not mention it.

### Confound #2 (task's own hypothesis, actually benign): redundancy = DOF − tracking-dim.
For a fixed 15-dim target, "redundancy" is just DOF shifted by a constant, so the
correlation is identical whether you regress on DOF or on redundancy. This one is
fine — no issue.

### Statistical strength: modest, and the paper leans on the wrong statistic.
- n=12 with two acknowledged outliers is enough for "a measured trend," not for
  a "law." The word "morphological scaling **law**" (Sec. IV-D title, abstract) is
  stronger than n=12 supports.
- Pearson r=0.88 is partly leveraged by the DOF *range* (18→31). **Spearman
  ρ = 0.739** (I computed it) — the rank correlation is notably weaker than the
  linear r, i.e. the monotonic-ordering evidence is softer than r=0.88 suggests
  (h2 at 31 DOF sits below G1 at 29; limx_oli at 31 is well below the 29-DOF
  cluster). The paper reports only Pearson. Reporting Spearman would be more honest
  and less flattering.

**Net:** real trend, honest outlier handling, exact numbers — but "law" overstates
n=12, the tracked-keypoint set is not uniform (undisclosed confound entangling DOF
with chain depth), and Spearman (0.74) is weaker than the advertised Pearson (0.88).

---

## AREA 3 — Pareto / over-regularization: real or a 1-D-slice artifact?

**VERDICT: PARTLY-SOUND-WITH-CAVEAT.** The U-shape is real and consistent; the
"trap" framing generalizes further than the evidence, and the operating point is
selected in-sample.

- **It is a 1-D slice.** The sweep varies a single multiplier `k` on a *frozen*
  ratio 2000:150:10 (`pareto_sweep_g1_report.md` "Sweep design"). It cannot
  distinguish "overall budget too high" (what it claims) from "the ratio itself is
  wrong." The report states this limitation explicitly ("1-D sweep… cannot
  distinguish… A true 3-D grid is flagged as future work"). The **paper** (Sec. IV-B,
  Fig. 1 caption "the over-regularization trap the systematic sweep exposes") states
  the sweep design ("swept a single multiplier k") but frames the finding as a
  general "over-regularization trap" — slightly overselling a one-direction slice as
  a phenomenon. A different ratio at k=1.0 might also work; untested.
- **In-sample operating point.** k=0.05 was *selected* as the skate-minimizing knee
  on walk1/dance1/fight1, and then the *same* three sequences are reported as the
  win ("skate at/below baseline on all three"). The specific −34.8%/−12.1%/−6.3%
  numbers are in-sample; there is no held-out sequence. The U-shape argument is
  robust (minimum at k=0.05 on all three, monotone on each side), so this is not
  fatal, but "reduces skate below baseline on every tested sequence" (abstract)
  should be read as "on the 3 sequences the operating point was tuned on."
- **Method run on 3 of 10 sequences.** Baseline pain is measured on all 10 LAFAN1
  sequences, but the optimizer, Pareto sweep, null-space, and scaling law are all
  evaluated on **walk1/dance1/fight1 only** (3/10). The fleet "33 (robot,sequence)
  cells" = 11×3. This asymmetry is real and is **not** in Limitations.
- The over-regularization finding itself (round-2's k=1.0 default made fight1 skate
  +90%, k=0.05 fixes it) is genuine and well-evidenced by the frontier tables, and
  the honest reframing (round-2 was globally over-regularized, not fight1-specific)
  is a real scientific correction, not spin.

**Net:** real U-shaped frontier and a legitimate over-regularization correction, but
1-D, in-sample, and on 3/10 sequences — the paper is honest about the 1-D design and
less honest about the in-sample selection and the 3/10-sequence scope.

---

## AREA 4 — Metric validity

**VERDICT: SOUND / honestly scoped**, with two minor residual threats.

### (a) Fidelity is fidelity-to-B1, not to human — correctly scoped almost everywhere.
`metrics.py` `tracking_error` compares candidate vs a reference pkl's own FK
(lines 538–608); the module docstring (lines 461–494) and
`tracking_error_metric.md` are unusually explicit that the reference is B1's
rendition, **not** human mocap. The paper honors this: Fig. 1 axis is labeled
"tracking error to the B1 rendition (mm)"; Limitations (line 573–575) states the
ground truth "is not the original human motion." I checked for a sentence that
implies fidelity-to-human and did **not** find one — the intro's "trade a small
amount of per-frame tracking accuracy" is accuracy-to-B1 in context. **This is
handled correctly.** (Consequence worth keeping in mind: since B1 is the warm-start
*and* the fidelity reference, "high fidelity" partly means "stayed near where we
started" — the trade-off is genuine but both axes are anchored to B1.)

### (b) Foot-skate / self-collision definitions.
- Skate: mean horizontal foot speed during contact, contact = foot-z below its own
  5th percentile + 2 cm (`metrics.py` lines 419–430). Structural foot detector
  (kinematic-tree, name-tiered) with a loud fallback + sanity check — a genuine
  improvement over the old lowest-z heuristic and auditable. Reasonable.
- Self-collision: fraction of frames with ≥1 penetrating non-plane contact
  (lines 439–443). **No adjacent-link false-positive filtering, fleet-wide**
  (acknowledged in Limitations, line 576–580). The booster_t1 mesh-geometry defect
  (thigh/calf capsules 2 hops apart, overlapping at rest) is correctly **quarantined**:
  excluded from the self-collision headline in the fleet reports, marked in Fig. 3,
  and its selfcoll *delta* is called uninformative in Sec. IV-C and
  `fleet_expand_final6_report.md` §5. I checked whether it leaks into an aggregate:
  the "−55% to −93% selfcoll" headline is G1-only; fleet selfcoll deltas exclude
  booster. Quarantine looks clean.
- **Residual threat:** agibot_x2 has a genuinely high B1 selfcoll baseline (31–53%
  of frames) that is *not* a known bug and *not* excluded; its modest selfcoll deltas
  (−2% to −17%) are reported honestly but the reader isn't told its baseline is an
  outlier. Minor.

### (c) Jerk correlation is partly definitional.
The motivation stat "only joint jerk correlates with joint-space intensity
(Spearman 0.89)" (intro, Sec. IV-A) is partly mechanical — jerk and the
joint-velocity intensity proxy are both derivatives of the same q. `CLAUDE.md`
admits "partly definitional"; the paper presents it as a clean finding. Minor.

---

## AREA 5 — Does the 100%-fall physics result undercut the premise?

**VERDICT: SOUND** on the logic; the distinction is maintained — but the headline
term "physical consistency" is load-bearing and one internal inconsistency (below)
is the real problem.

- The paper does **not** conflate "physical consistency" (kinematic proxies: no
  skate/collision/jerk) with "physical feasibility" (executable by a controller).
  Sec. IV-F (physical plausibility check) is an *honest null*: "Fall rate… is 100%
  for both the optimized and raw baseline… so it cannot discriminate," plus a modest
  torque-violation positive (5/6 cells, 22.6% fewer). Limitations (line 560–572)
  states plainly that a trajectory scoring well "could still be dynamically
  infeasible" and that balance is out of scope. The false "100% fall-free" framing
  an advisor apparently suggested is correctly *absent*. This is a model of not
  overclaiming.
- **Caveat:** "physical consistency" is doing marketing work. Given 100% fall, none
  of these trajectories are physically executable; the term must be read strictly as
  "kinematic-artifact reduction." The paper defines it that way, but the title +
  abstract's prominent "Physical Consistency" invites a casual reader to hear
  "physically valid." Defensible, but it is the one place a citation could
  overreach on the authors' behalf.

---

## THREATS TO VALIDITY — the list the paper should state explicitly

Covered already (good): (1) purely kinematic / dynamically infeasible / 100% fall
(Limitations + Sec. IV-F). (2) fidelity is vs B1, not human (Limitations). (3) no
adjacent-link self-collision filtering; booster_t1 excluded (Limitations). (4) no
SPARK head-to-head (Limitations). (5) 1-D weight-sweep slice (in the *notes*, and
Sec. IV-B states the single-multiplier design).

**Missing / under-stated — should be added:**
- **T1 (most important, factual error): the paper contradicts itself on fleet size.**
  Abstract + Sec. IV claim **all 12 robots** (lines 258, 406, 449, 465), but
  Related-work Table I still says "Ours 6 (target 12)" (line 183), Limitations says
  "validated on **6 of 12** target robots; the remaining 6 are tiered" (line 582),
  and the Conclusion says "Across **six** heterogeneous humanoid morphologies"
  (line 603). The evidence on disk supports **12** (`fleet_expand_final6_report.md`,
  12 null-space JSONs, 36 metric cells). So lines 183/582/603 are stale text that
  must be reconciled to 12. As written, a reviewer/citer reading Limitations will
  believe the headline is only half-done. This is the single most damaging issue and
  it is a text bug, not a data bug.
- **T2: the tracked-keypoint set is not uniform across robots** (elbow vs wrist vs
  hand — Area 2). The scaling law's "fixed 15-dimensional tracked set" phrasing is
  inaccurate in chain-depth terms and the DOF/chain-depth confound is undisclosed.
- **T3: null-space ratio is measured at one operating point and is weight-dependent**
  (Area 1) — say so where 91–95% is stated, not only in the notes.
- **T4: method evaluated on 3 of 10 sequences**, and the k=0.05 operating point is
  selected in-sample on those same 3 sequences (Area 3). No held-out sequence.
- **T5: "scaling law" + Pearson-only.** Spearman ρ=0.739 < Pearson r=0.882; "law" at
  n=12 with 2 outliers is strong wording (Area 2).

---

## THE SINGLE MOST IMPORTANT CORRECTION BEFORE THIS IS CITABLE

**Reconcile the 6-vs-12-robot contradiction (lines 183, 582, 603 vs abstract/Sec.
IV).** It is an internal factual inconsistency in the headline claim: the abstract
sells "12-robot fleet, n=12, r=0.882" while Limitations and the Conclusion still say
"6 of 12" / "six heterogeneous morphologies." The data supports 12; the stale "6"
text must go. A citation that quotes the abstract and a reviewer that quotes the
Limitations cannot both be right — this must be fixed first.

*Close second (a science, not text, fix):* disclose in Sec. IV-D that the tracked
upper-limb keypoint differs across robots (elbow for low-DOF arms, wrist for
high-DOF), so the scaling trend confounds raw DOF with tracked-chain depth — and
soften "raw actuated-DOF count is the dominant factor" accordingly (or add the
Spearman value).

---

## BOTTOM LINE — is the research question (a/b/c) actually answered by the evidence on disk?

- **(a) A characterizable fidelity-vs-consistency Pareto trade-off exists.**
  **ANSWERED (solid, narrow).** The U-shaped frontier is real, reproduces, and the
  over-regularization correction is a genuine finding. Scope caveat: 1 robot, 3
  sequences, 1-D slice, in-sample operating point. The *existence* of the trade-off
  is nailed; its *universal shape* is suggestive.

- **(b) Most consistency corrections are "free" (live in ker(J)).**
  **ANSWERED (solid) — the strongest result.** Computation is correct, non-circular,
  FD-verified, rank-checked, and the noise confound is refuted by data. The only
  missing qualifier is that 91–95% is measured at a fixed operating point and is
  weight-dependent, not a pure robot invariant. This is the part I most expected to
  find broken, and it holds up.

- **(c) Free-ness scales predictably with DOF (the "law", n=12, r=0.88).**
  **PARTIALLY ANSWERED — suggestive, not nailed.** The trend is real, the numbers
  reproduce, and outliers are handled honestly. But: (i) the tracked-keypoint set is
  not uniform (elbow vs wrist), so DOF is confounded with tracked-chain depth and the
  causal attribution to "raw DOF" is over-stated; (ii) Spearman (0.74) is much weaker
  than Pearson (0.88); (iii) n=12 with 2 outliers does not warrant "law." This is the
  weakest of the three claims and the one most likely to draw a valid objection.

**Overall:** the science is largely correct and refreshingly non-overclaimed in the
places that usually rot (the null-space mechanism is genuinely sound; the physics
null is honest; fidelity scoping is honest). No fabrication found; every number I
spot-checked reproduces. The real liabilities are (1) a self-contradicting fleet-size
statement that must be fixed, and (2) an over-attributed scaling "law" resting on a
non-uniform tracked-keypoint set — a real, citable weakness the current draft hides
rather than discloses.
