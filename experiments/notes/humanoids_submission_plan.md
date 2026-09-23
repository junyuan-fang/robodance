# Humanoids main-track submission plan: gap analysis + 8-page compaction

*Compiled 2026-07-23. Analysis only — main.tex NOT edited (anonymization agent is
editing it concurrently). Inputs: `overleaf/main.tex` (full, 973 lines, compiles to
**11 pages**), `review_adversarial.md`, `review_rigor.md`, `humanoids_bestpaper_study.md`,
and the results notes (nullspace_floor / kinodynamic_oracle / amass_generalization).*

**Hard frame (official Humanoids CFP): 8 pages MAX including references. No appendix,
no supplementary PDF. Optional supplementary video ≤20 MB.** The paper today is
**11 pages** (Conclusion ends p10, refs bottom-p10→p11). We are **~3 pages over**.
The dominant task is COMPACTION, not expansion. The user's "make it fuller / put math
in an appendix" instinct is correct — but that fuller version lives in an **arXiv
companion**, not in the Humanoids PDF.

---

## 1. Competitiveness verdict for Humanoids main track

**Verdict: BORDERLINE, leaning weak-reject on venue-fit — but worth the near-free shot
because the deadline is now and content is frozen. This is a genuinely stronger
RA-L / ICRA 2027 paper than a Humanoids main-track paper.**

### Why borderline-leaning-reject at *this* venue

The `humanoids_bestpaper_study` finding is decisive on category, and it applies to
main-track acceptance as much as to awards: Humanoids is a **hardware-and-systems
venue**. 6/6 recent best-oral winners are real-robot systems demonstrating a *new
capability*; zero are sim-only; zero are "refine/analyze an existing formulation."
Our paper is:

- **Sim-only** (kinematic + a kinematic-differentiable dynamics oracle; the one
  physics-in-the-loop check is an honest 100%-fall null). No physical robot exists
  in the project — this is a **known, unfixable** ceiling, not a to-do.
- **Method-non-novel by our own admission** — SPARK (arXiv 2603.11480) already
  publishes the whole-sequence-TO formulation. Related Work and Limitations both say
  so. A Humanoids reviewer primed for capability will read "we characterize a known
  method" as refinement.

At a venue whose median reviewer wants a robot doing something new, a sim-only
analysis of a known method is an uphill accept regardless of execution quality.

### Why it is not hopeless — the one real asset

The **unified null-space insight is a genuine scientific idea, not a metrics buffet**,
and it is more than most hardware papers carry:

- *Finding 1*: the optimizer's consistency corrections land in ker(J) at 0.80–0.93,
  **+0.16 above the derived random-Δq floor √((n−9)/(n+6))** (mean +0.159, t=22.7,
  p=1.4e-10), replicated on a 2nd OOD dataset (AMASS, +0.138). Cleanup is *measurably*
  near-free, not definitionally.
- *Finding 2*: the dynamics-feasibility residual lies only ~2% in that **same** ker(J)
  → ~98% tracking-coupled. One geometric object (ker J of the tracking Jacobian, and
  the fact that the pelvis dominates CoM mass) explains **both** "why kinematic cleanup
  is free" **and** "exactly where dynamics becomes unavoidable."

That is a clean, falsifiable, load-bearing unifying claim with a derived Proposition
behind it. The rigor audit independently confirmed the null-space computation is
correct, non-circular, FD-verified, and rank-checked — "the part I most expected to
find broken, and it holds up." This is the paper's spine and its entire case for
main-track.

### Is the null-space insight enough to carry a sim-only paper at a hardware venue?

**Honestly: not enough to make it a clear accept; enough to make it a respectable
borderline that a sympathetic reviewer can champion.** The insight is the kind of
thing an analysis-friendly reviewer likes; the sim-only + known-method combination is
the kind of thing a hardware-minded reviewer rejects. Outcome will depend heavily on
reviewer draw. Expected value: a real-but-minority chance of accept.

### Venue fit — the straight read

- **Humanoids main track:** borderline. Submit only because (a) the deadline is
  effectively now (July 24 AOE) and the 8-page compaction is a ~1-day content-frozen
  edit, so the shot is nearly free; (b) rejection here costs nothing and yields
  reviews. Do **not** treat acceptance as the base case.
- **RA-L (rolling, no deadline):** **best archival home.** Analysis/characterization
  papers are welcome, there is no hardware expectation, and reviews are less
  capability-gated. The null-space + kinematic-ceiling story is exactly an RA-L-shaped
  contribution.
- **ICRA 2027 (Sept 15, 2026):** also a better fit than Humanoids for a sim analysis;
  ~7.5 weeks of runway allows the one cheap gap-fix (all-10-sequences, below) and a
  tighter path-A reframe.
- **Humanoids 2026 workshop (paper deadline ~late-Oct–mid-Nov):** the honest *near-term*
  ceiling per the best-paper study; non-archival, low-risk showcase.

**Recommendation:** compact to 8pp and fire it at Humanoids main as a low-cost shot;
maintain the fuller arXiv companion; plan RA-L as the primary archival target where the
work is most likely to land, and where the "fuller version" desire is best satisfied.

---

## 2. The minimal complete CORE that must survive in 8 pages (incl. refs)

The essential spine — cut anything, but not these:

1. **Teaser (Fig. 1, the strip).** Best-paper study's "hero artifact" advice; the
   before/after skate + self-collision on G1 is the paper's emotional center. **KEEP**
   (tighten caption).
2. **The problem framing** (intro): per-frame IK injects artifacts; artifacts don't
   track a single intensity axis; even a production baseline (B5) has worse skate.
   ~0.75pp. **KEEP, tightened.**
3. **The method spine**: Eq. (1) 4-term loss + Eq. (2) tracking term with φ_l and
   d=n+6 defined; warm-start-from-IK; "cuRobo as kernel library not TrajOptSolver" in
   ~3 sentences. **KEEP eqs; compress prose.**
4. **The Pareto over-regularization finding** (Fig. of Pareto + the k=0.05 knee): one
   of the two surviving empirical results. **KEEP figure; cut prose to the finding.**
5. **Finding 1 — null-space excess over the derived floor**, with:
   - **Proposition 1 statement** (the derived floor √((n−9)/(n+6))) — this is the
     paper's one genuine formalism and the fix that neutralized review Attack #1.
     **KEEP statement in body; MOVE proof to arXiv.**
   - The hero null-space figure (currently Fig. 2). **KEEP** (consider single-column).
   - Summary stats (0.80–0.93 observed vs 0.61–0.77 floor; mean excess +0.16, t=22.7,
     p<1e-10; flat-in-DOF). **KEEP inline; compress the 12-row table.**
6. **Finding 2 — dynamics residual is tracking-coupled** (~2% in ker J) and the
   **kinematic-ceiling** oracle framing (oracle = SPARK-like *upper bound*, explicitly
   NOT our method; "% captured for free" 59–95% friction / 34–56% balance), with the
   Fig. 4 hero panel. This is the conceptual payoff and the path-A reframe that lifts
   sim-only → characterized ceiling. **KEEP; compress the oracle methodology.**
7. **The unifying claim** (one null-space object explains both halves) — abstract
   closer + one Conclusion sentence. **KEEP.**
8. **Minimum baselines to be credible**: B1 (raw IK, the warm-start), B3 (Butterworth,
   the "why not just filter" answer), B6 (cuRobo native, the "why not NVIDIA's tool"
   answer). B5 can shrink to one sentence. Keep **Table VI** (baseline numbers); the
   baseline *figure* (Fig. 3) is redundant with it. **KEEP one table, cut the figure.**

Everything else — the full 12-row null-space table, the AMASS table, the Pareto sweep
table, the baseline bar figure, the oracle methodology paragraphs, the proof, most of
Related Work, and 4 of 9 Limitations bullets — is a compaction candidate.

---

## 3. Compaction plan: 11pp → 8pp (incl. refs)

**Root cause of the overflow: float density.** The paper carries **5 figures**
(teaser strip + single-col Pareto Fig.1 + three *full-width* `figure*` floats: nullspace
Fig.2, ceiling Fig.4, baseline Fig.3) and **6 tables** (related, pareto, nullspace-12row,
amass, ceiling, baselines). Each `figure*` spans both columns and costs ~0.4–0.5pp.
**The single largest lever is reducing float count**, not trimming prose.

### Target 8-page budget (incl. refs ≈ 0.6pp)

| Block | Now (approx) | Target | Move |
|---|---|---|---|
| Title + abstract | 0.55 | 0.35 | abstract −40% |
| Teaser Fig. 1 (strip) | 0.30 | 0.25 | keep, caption trim |
| Intro + contributions | 1.0 | 0.75 | tighten |
| Related Work + Table I | 0.9 | 0.65 | merge paragraphs |
| Method + Eq.(1),(2) | 0.9 | 0.7 | prose trim |
| Experiments (data/fleet/baseline-pain) | 0.7 | 0.5 | tighten |
| Pareto + Fig + Table II + ablations | 1.1 | 0.75 | keep fig, cut table→text |
| Multi-robot generalization | 0.5 | 0.3 | compress gotchas |
| Null-space core: Fig.2 + Table III + Prop + Finding 1 | 1.9 | 1.35 | proof→arXiv, table→summary |
| AMASS §IV-E + Table IV | 0.8 | 0.15 | →2 sentences + 1 row, drop table |
| Kinematic ceiling: Fig.4 + Table V + Finding 2 | 1.6 | 1.15 | compress methodology |
| Baseline comparison: Fig.3 + Table VI | 1.0 | 0.5 | **drop Fig.3**, keep table |
| Physical-plausibility check | 0.35 | 0.15 | fold into Limitations |
| Limitations (9 bullets) | 0.6 | 0.35 | 9→5 bullets |
| Conclusion | 0.5 | 0.35 | tighten |
| References | 0.6 | 0.6 | — |
| **Total** | **~11.3** | **~8.0** | |

### Line-item CUT / TIGHTEN / MOVE (with rough savings)

**Top-tier moves (biggest savings, do these first):**

1. **DROP Fig. 3 (baseline_comparison, full-width `figure*`) — keep Table VI only.**
   The bar figure and Table VI carry the same 4 baselines. Table is denser and
   sufficient. **Saves ~0.5pp.** (Reviews never asked for both.)

2. **Compress the 12-row null-space Table III → summary stats in text + MOVE full table
   to arXiv.** The body needs only: observed range 0.80–0.93, floor 0.61–0.77, mean
   excess +0.159 (t=22.7, p=1.4e-10), and the elbow-confound note. Keep Fig. 2 (which
   already plots all 12 points). **Saves ~0.4pp.**

3. **Collapse AMASS §IV-E + Table IV → 2 sentences + one row folded into the null-space
   summary.** "Both findings replicate on a 2nd OOD dataset (AMASS/ACCAD, 144 cells):
   jerk −85% / root-jerk −90% on all cells, skate median −60%; null-space excess +0.138
   (t=16.1, p=5.5e-9), again flat-in-DOF." Drop the standalone table. **Saves ~0.55pp.**

**Second-tier moves:**

4. **MOVE Proposition 1 proof to arXiv; keep the statement + Eq. (4) floor + Eq. (5)
   excess in body.** The proof (lines 552–565) is ~0.25pp; the *result* is that the
   floor is derived, not asserted — one sentence ("proof in the companion report / by
   trace of the projector") preserves that. **Saves ~0.2pp.**

5. **Cut the Pareto sweep Table II → inline the three knee numbers.** The U-shape and
   the k=1.0-is-dominated point live in Fig. 1 (Pareto) + one sentence. Table II's three
   rows can be a parenthetical. **Saves ~0.25pp.**

6. **Merge Related Work's SPARK + KDMR + GMR paragraphs and shrink Table I.** Currently
   3 dense paragraphs + a 7-row positioning table. Merge SPARK/KDMR into one paragraph
   ("closest kinodynamic prior, both G1-only for the full optimizer"), GMR/Human2Humanoid/
   ReActor/cuRoboV2 into one sentence each. Table I can drop the Human2Humanoid and
   cuRoboV2 rows (kept in prose). **Saves ~0.35pp.**

7. **Compress the oracle methodology (§ kinematic-ceiling, lines 695–723).** The
   contact-model-free construction, the mj_inverse validation, and the metric-quarantine
   paragraph (why friction is primary, H1-ZMP quarantine) total ~0.6pp. The body needs:
   "oracle = SPARK-like kinodynamic upper bound, contact-model-free CoM-residual
   feasibility terms, feasibility scored post-hoc by mj_inverse; friction-cone is the
   robust primary, H1-ZMP and per-leg torques quarantined (details in companion)."
   **MOVE the full methodology + validation to arXiv. Saves ~0.4pp.**

8. **Fold the Physical-plausibility check (§ physcheck) into a single Limitations
   sentence.** The 100%-fall null + 22.6% torque-violation reduction is honest but
   secondary; it does not need its own subsection. **Saves ~0.2pp.**

9. **Limitations: 9 bullets → 5.** Keep: purely-kinematic/dynamic-infeasibility (merge
   physcheck in), fidelity-is-vs-B1, oracle-scope, non-uniform-tracked-keypoint,
   sim-only/no-hardware. Fold or drop: self-collision-filtering, foot-detection-naming,
   no-SPARK-head-to-head (move to one Related-Work clause), null-space-operating-point
   (state once at the finding). **Saves ~0.25pp.**

10. **Tighten the abstract ~40%** (currently ~48 lines / lines 66–113). It re-states
    every result in full. Cut to: problem (1 sentence) → method (1) → Pareto knee (1) →
    Finding 1 with the floor (2) → AMASS replication (1 clause) → Finding 2 + ceiling
    (2) → unifying sentence (1). **Saves ~0.2pp.**

11. **Trim intro + multi-robot gotchas.** The three URDF-toolchain gotchas (tienkung
    floating root, tilted axes, MJCF→URDF) are lovely engineering but belong in one
    clause + arXiv. **Saves ~0.35pp** across intro/generalization.

**Sum of savings ≈ 4.2pp of candidates against a ~3.3pp need** — enough headroom to
keep both hero figures (Fig. 2, Fig. 4) and the teaser, which is the right priority.

### Optional lever if still over after the above
- Make **Fig. 2 (nullspace_floor) single-column** instead of full-width `figure*`.
  It is a 2-panel scatter that reads fine at column width. **Saves ~0.35pp** and buys
  insurance. (Keep Fig. 4 full-width — it is *the* hero.)

---

## 4. arXiv companion structure (the "fuller version" the user wants)

Standard practice: short Humanoids/RA-L version + longer arXiv version at the same
title. Everything cut for length that has scientific value goes here — this is the
correct home for the user's "fuller + appendix math" instinct.

**arXiv companion = the 8-page body + appendices:**

- **App. A — Proposition 1 full proof** (the trace/idempotent derivation + the
  Beta(½(d−m), ½m) concentration argument + the O(1/d) Jensen-gap note + MC verification
  <0.01). Moved from body §IV-D.
- **App. B — Full per-robot null-space table** (all 12 robots × DOF × observed × floor
  × excess), plus the uniform-wrist-subgroup regression (r=−0.06), the raw-ratio DOF
  fit (r=0.882) with the elbow/wrist confound analysis, and Spearman ρ alongside
  Pearson (the rigor audit's requested honesty).
- **App. C — Full AMASS/ACCAD cross-dataset results** (the 144-cell breakdown, per-robot
  excess, the r=0.92 cross-dataset correlation, the G1-aerial-clip regression caveat).
- **App. D — Kinodynamic-oracle methodology** (contact-model-free base-residual
  construction, the differentiable-CoM-kinematics design, mj_inverse feasibility metric
  + machine-precision validation, the two debugged dead-ends, the full % captured Table V
  with all 9 rows, quasi-static→dynamic gradient, root-jerk cost, root-orientation-fixed
  simplification).
- **App. E — Metric definitions + foot-detection methodology** (kinematic-tree structural
  foot detector, contact-window definition, self-collision counting + the booster_t1
  MJCF-defect root-cause, the tracking-error-vs-B1 justification).
- **App. F — Extended ablations + Pareto sweep** (the full 8-value k sweep on all three
  sequences, the −collision/−smoothness/−contact ablations on all three sequences, the
  full baseline table incl. B6-IK vs B6-MPC modes, wall-clock breakdowns).
- **App. G — Multi-robot / URDF-toolchain reproducibility** (the three gotchas + the
  MJCF→URDF converter notes; FK cross-check numbers).

The companion is where nothing is lost. The Humanoids PDF cites it once ("full proofs,
per-robot tables, and oracle methodology in the extended report") — permitted, since
it is a citation, not an appendix bound to the submission.

---

## 5. Genuine content GAPS (within the 8-page reality)

Separate from length — what a reviewer would demand even at 8 pages, prioritized by
cost-to-close:

**CHEAP to close (do before submitting):**

1. **[TOP CLOSEABLE GAP] Method run on only 3 of 10 LAFAN1 sequences** (walk1/dance1/
   fight1); baseline pain is on all 10. Both reviews flag this (Attack #7 / rigor Area 3)
   as a cherry-picking surface, and the k=0.05 operating point is *selected in-sample*
   on those same 3 sequences. The optimizer runs in ~2s; **running all 10 on G1 (≈20s
   GPU) closes the attack outright** and turns "3 representative sequences" into "the
   knee holds out-of-sample." Highest value-per-effort scientific fix available. If not
   run, the current Limitations sentence owning the 3-sequence scope is the minimum
   acceptable fallback — but running it is cheap and strictly better.

2. **Speed claim scoping.** "Dominates on speed (30–155×)" is only vs B6; next-fastest
   optimizer (B3) is 2.5×; B1/B5 unmeasured. One clause fixes the overclaim (Attack P4).
   Free.

3. **"Physical consistency" scoping sentence early** (not only in Limitations): "by
   physical consistency we mean kinematically-measurable contact/collision/smoothness
   artifacts, not dynamic feasibility." Defuses the 100%-fall counterexample (Attack #3).
   Free — and the title already pivoted away from "physical consistency" toward the
   null-space framing, which helps.

**FUNDAMENTAL / unfixable (acknowledge, don't attempt):**

4. **[BIGGEST GAP, UNFIXABLE] No real-robot demonstration — the paper is sim-only.**
   This is *the* ceiling for a hardware venue (best-paper study: 6/6 winners on physical
   hardware). The user has **no physical robot**, so this is a known structural limit,
   not a to-do. The correct move is not to hide it but to (a) own it as an explicit
   scope choice in Limitations, and (b) lean on the mitigation the project already built:
   the kinodynamic oracle + Finding 2 convert the sim-only null into a *characterized
   dynamics ceiling* (the path-A reframe), which is the best available substitute for a
   hardware anchor. It does not fully close the gap for a Humanoids reviewer — hence the
   borderline verdict — but it is the strongest sim-only answer possible and should be
   framed as the deliberate contribution, not apologized for.

**MEDIUM (own in one clause each):**

5. **No learned/RL baseline, no SPARK head-to-head** (Attack #5). SPARK has no public
   code (disclosed). The learned-method omission ("different method family") should be
   an *owned* one-clause limitation rather than left for the reviewer to notice.

6. **Null-space ratio is operating-point-dependent** (rigor Area 1 / T3) — state once
   at Finding 1 that 0.80–0.93 is measured at pareto_v0 and a higher tracking weight
   pushes it toward 100%; the *excess* is the robust quantity. One clause (already
   partly present in Limitations line 905).

Note: the 6-vs-12-robot self-contradiction that both reviews called the #1 fix has
already been reconciled to 12 in the current main.tex (verified — no stale "six"/"6 of
12" survives). That gap is closed.

---

## Report-back summary

- **Competitiveness (venue fit):** Humanoids main track = **borderline, leaning
  weak-reject** on venue fit (sim-only + non-novel method at a hardware venue), but a
  near-free shot worth taking because the deadline is now and content is frozen. The
  unified null-space insight (Findings 1+2) is a real idea and the whole case — enough
  for a respectable borderline, not enough for a clear accept. **This is a stronger
  RA-L / ICRA 2027 paper than a Humanoids paper**; RA-L is the recommended primary
  archival home (and best satisfies the "fuller version" wish, alongside the arXiv
  companion).
- **Top-3 compaction moves:** (1) drop Fig. 3 baseline bars, keep Table VI (~0.5pp);
  (2) collapse AMASS §IV-E + Table IV → 2 sentences + 1 row (~0.55pp); (3) compress the
  12-row null-space Table III → summary stats + move full table & the Prop proof to the
  arXiv companion (~0.6pp). Total candidate savings ~4.2pp vs a ~3.3pp need — both hero
  figures (Fig. 2 null-space, Fig. 4 ceiling) and the teaser survive.
- **Single most important content gap:** the sim-only / no-real-robot ceiling is the
  biggest gap but is **unfixable** (no hardware) — acknowledge it and lean on the
  oracle/Finding-2 dynamics-ceiling reframe as the mitigation. The biggest *closeable*
  gap is running the method on **all 10 LAFAN1 sequences on G1** (~20s GPU) to kill the
  3-of-10 cherry-picking attack and make the in-sample operating point hold out-of-sample.
