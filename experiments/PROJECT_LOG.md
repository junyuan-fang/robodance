# dancefleet — GPU-batched trajectory optimization for heterogeneous humanoid fleet retargeting

Research project toward a workshop paper (target: Humanoids 2026 workshop, Dec, Santa Clara;
stretch: an IROS 2026 workshop, deadline ~Aug 21). Builds on the robodance pipeline
(see `~/code/robodance/CLAUDE.md` for the full existing system).

## STATUS AT A GLANCE (updated 2026-07-23 — read this first, the full status
## log below is long; this is the executive summary a fresh session needs)

**>>> ELEVATING RESULT INTEGRATED INTO main.tex — UNIFIED NULL-SPACE STORY IS
NOW THE PAPER'S HEADLINE (2026-07-23) <<<**
The kinodynamic-oracle result + the null-space mechanism are now WOVEN INTO
`overleaf/main.tex` (recompiles clean via scratchpad tectonic; only cosmetic
underfull warnings). The paper's thesis is now a SINGLE null-space
characterization that unifies both halves:
- **Finding 1** (existing): the kinematic optimizer's ARTIFACT corrections land
  0.80–0.93 in ker(J), +0.16 above the random floor (p<1e-10), 12 robots + AMASS.
- **Finding 2** (NEW, the conceptual payoff): the DYNAMICS-feasibility residual
  lies only ~2% in ker(J) (CoM-ctrl 0.021, friction-grad 0.022) → ~98%
  tracking-COUPLED. The pelvis dominates CoM mass, so cleanup (living in ker(J))
  is geometrically almost orthogonal to the dynamics fix. Same lens explains
  "cleanup is free" AND "where dynamics is unavoidable."
- New **"The kinematic ceiling" subsection (§IV-G)** presents the oracle as an
  UPPER-BOUND baseline (explicitly NOT our method — SPARK-like kinodynamic
  contextualizer): "% captured kinematically" table (friction primary
  59–95%, ZMP secondary 34–56%, H1-ZMP + per-leg-torques quarantined), a
  quasi-static→dynamic gradient, all honesty caveats kept.
- New **hero figure `figures/fig4_kinematic_ceiling.{pdf,png}`** (both overleaf/
  + paper/, gen `curobo/make_fig4_kinematic_ceiling.py`): (a) the ker(J)-fraction
  contrast 0.80–0.93 (free) vs ~0.02 (coupled); (b) % captured gradient.
  Render-verified legible (no label overlaps) via pdftoppm.
- Abstract closing, intro problem statement, and contributions all REFRAMED
  around the unified story (contributions now LEAD with the null-space
  characterization; oracle limitations bullet added).
- **PAGE COUNT: body is now ~10 pages** (Conclusion ends p10, refs start bottom
  of p10 into p11). This is OVER the old 8-page assumption and WELL over ICRA's
  6+refs. Content is complete; a COMPACTION PASS is needed before ICRA 2027 /
  RA-L submission (flagged, deliberately NOT done yet — get content right first).

**>>> KINODYNAMIC ORACLE — PHASE 1 (spike=GO) + PHASE 2 (DONE) (2026-07-23) <<<**
The path-A upper-bound experiment (highest-leverage move to lift workshop→credible
main-track per humanoids_bestpaper_study) is BUILT and RUN. Full writeup + drafted
"kinematic ceiling" paragraph: `notes/kinodynamic_oracle_report.md` (Phase-2 section
at the bottom). Code: `curobo/kinodynamic_oracle.py` (mj_inverse feasibility metric,
validated to machine precision), `kinodynamic_oracle_solve.py` (oracle re-solve),
`oracle_eval.py`, `oracle_mechanism.py`. Data `results/oracle_v0/` (comparison.json,
mechanism.json, 6 oracle pkls). Robots G1+H1 × walk1/dance1/fight1.
- **HEADLINE (outcome (ii), nuanced+strong):** the purely-kinematic method already
  captures the MAJORITY of achievable dynamics feasibility for free — **friction-cone
  slip: 59–67% (G1 dynamic), 85–95% (H1); balance/ZMP: 34–56% (G1)**. A kinodynamic
  oracle closes the rest (friction slip → 0.1–3% of frames) at a SMALL fidelity cost
  (0.3–0.65 cm keypoint dev, pelvis-concentrated).
- **THE MECHANISM (decisive, optimizer-independent, unifies the paper):** the
  dynamics-feasibility correction lives **only ~2% in the tracking null space**
  (CoM-controllability-in-ker(J) agg 0.021; friction-gradient-in-ker(J) 0.022; both
  robots), vs the kinematic ARTIFACT corrections that are **0.80–0.93 in ker(J)**
  (Finding 1). Same null-space lens explains BOTH why kinematic cleanup is (almost)
  free AND where dynamics is unavoidable: the CoM (hence friction/balance) is ~98%
  tracking-COUPLED — the pelvis keypoint dominates CoM mass — so the kinematic
  optimizer (moving in ker(J)) is geometrically almost orthogonal to it.
- **The oracle is contact-model-free** (built on the base residual, per Phase-1: feet
  float ~5cm above the sim floor → free-floating ID → per-LEG-joint torque limits are
  CONTAMINATED; friction cone |F_h|/Fz≤μ + unilaterality + point-mass ZMP are the
  clean signal, and are functions of the CoM trajectory alone → optimized via
  differentiable CoM kinematics, NO inverse dynamics in the autograd loop; feasibility
  measured INDEPENDENTLY by the mj_inverse metric as a cross-check).
- Not-wrecked checks: oracle joint-jerk IMPROVES vs kinematic, self-collision
  unchanged (0.025→0.030); honest costs disclosed: root-jerk rises (still ≪ baseline),
  root orientation held fixed (Euclidean simplification), H1 ZMP metric unreliable
  (ankle_link support-region proxy mislocated 8cm above sole → friction is the robust
  primary for both robots).
- main.tex NOW EDITED — the "kinematic ceiling" §IV-G, Finding 2, hero figure,
  and the unified-story abstract/intro/contributions/conclusion reframe are all
  in and compile (see the ELEVATING-RESULT block at the very top).

**>>> HEADLINE CLAIM REFRAMED — DONE, APPLIED TO main.tex (2026-07-22) <<<**
The honest reframe + self-contradiction reconciliation pass is COMPLETE
(`overleaf/main.tex` recompiled clean, 8 pages). The paper's headline is now
the **two-dataset excess-over-floor result, NOT a "morphological scaling law"**:
- **HEADLINE (what the paper leads with now):** the optimizer's consistency
  corrections land in the tracking null space with ratio 0.80–0.93 across all
  12 robots — **on average +0.16 above the random-Δq dimensional floor
  sqrt((n−9)/(n+6)) (0.61–0.77)**, a large excess that is highly significant on
  every robot (mean +0.159, one-sample t=22.7, p=1.4e-10) and **replicates on a
  second OOD dataset** (AMASS/ACCAD, 144 cells: mean excess +0.138, t=16.1,
  p=5.5e-9; per-robot cross-dataset r=0.92). The excess is FLAT-in-DOF on BOTH
  datasets → the raw-ratio's DOF trend is the dimensional floor, not an
  optimizer property. NO scaling law claimed anywhere.
- **DROPPED from the paper:** "morphological scaling law" / "scales with DOF" /
  r=0.882-as-headline. r=0.882 now appears once, explicitly labelled as the
  raw-ratio trend that the steeper floor slope (+0.0117 vs +0.0088) explains.
- Second confound disclosed in-paper: non-uniform tracked keypoint (elbow for
  low-DOF noetix_n2/h1/pm01, wrist for the rest); excess~DOF is dead flat within
  the uniform wrist subgroup (r=−0.06).
- Sources: `notes/nullspace_floor_report.md` §6, `notes/amass_generalization_report.md`.

**CROSS-DATASET GENERALIZATION DONE (2026-07-22, AMASS/ACCAD) — reconciled with
the floor reframing above.** Replicated the whole experiment on a second, OOD
dataset: 12 ACCAD sequences (walk/run/martial-arts, mirroring LAFAN1's intensity
spread) × the full 12-robot fleet = 144 cells, unchanged `pareto_v0`. Full
writeup `notes/amass_generalization_report.md`; data `results/amass_v0/`; scripts
`curobo/amass_smplx_to_g1.py` + `amass_stage{1,2}.sh` + `amass_pipeline.py` +
`amass_g1.py` + `run_null_space_amass.py`. **Findings (framed the RIGHT way, per
`nullspace_floor_report.md`):** (1) Artifact improvements replicate — jerk −85% /
root_jerk −90% on ALL 144 cells, skate median −60% (130/144 improve), selfcoll
−26% where headroom. (2) The SURVIVING null-space claim (excess over the
random-Δq floor `sqrt((n-9)/(n+6))`, which is dataset-independent) replicates:
**AMASS mean excess +0.138 (t=16.1, p=5.5e-9)** vs LAFAN1 +0.159 — large/positive
on every robot, and **flat-in-DOF on AMASS too** (excess~DOF slope −0.0033, n.s.),
so the second dataset INDEPENDENTLY corroborates the "raw-ratio DOF-trend is the
dimensional floor, not a scaling law" reframing. Per-robot excess correlates
r=0.92 across datasets. Honest caveats: AMASS excess sits a uniform ~0.02 lower
per robot (OOD offset, surviving claim unaffected); G1 skate regresses on 2 short
aerial running clips (kinematic contact term overcorrects in flight — same hard
case as LAFAN1 fight1). **main.tex NOT edited** (deferred to the reconciled
null-space pass the PI-action block calls for — the AMASS cross-dataset paragraph
should be added there, framed as excess-over-floor replication, NEVER as a
"scaling-law replication"; an earlier draft that used the scaling-law framing was
reverted). Infra gotcha found+fixed: GMR's `load_smplx_file` is broken for AMASS
npz (no `num_betas` → 16-vs-10 beta einsum crash, the exact `notes/datasets.md`
gotcha); worked around in a self-contained wrapper `curobo/amass_smplx_to_g1.py`
(did NOT mutate GMR's shared lib). Also added a backward-compatible `--ref-pkl`
override to `curobo/null_space_fleet.py`.

**The paper's core method + fleet claims remain validated on ALL 12 robots (18–31
DOF).** The story is still workshop-strong, just with the null-space claim
honestly downgraded from "scaling law" to "corrections are far more
null-space-aligned than chance":

- Claim pivoted (SPARK overlap, see `notes/related_work.md`) to: fidelity-vs-consistency
  Pareto trade-off in purely-kinematic retargeting, at heterogeneous-fleet scale, with
  a null-space-projection mechanism no prior work analyzes.
- **Method works**: whole-clip (300-7840 frame) 4-term cuRobo-accelerated optimization
  (tracking+smoothness+selfcoll+contact) converges in 1.5-2.6s regardless of length.
- **Winning weight preset found via real Pareto sweep** (`pareto_v0`, k=0.05): fixes
  the round-1 skate regression on ALL sequences incl. the hardest one (fight1), while
  keeping large jerk/selfcoll gains — this was a genuine scientific finding (round-1's
  default was globally over-regularized), not a lucky parameter search.
- **Core mechanism claim validated across the FULL 12-robot fleet**: null-space
  ratio 0.80–0.93, **Pearson r=0.882 vs DOF count at n=12** (`R²=0.777,
  p=1.5e-4, slope=+0.0088`; was r=0.953 at n=6 — doubling the fleet lowers the
  correlation but leaves the SLOPE essentially unchanged, 0.0092→0.0088, so the
  physical magnitude is stable; the weaker r is driven by 2 topology outliers
  booster_t1 & limx_oli, not noise). **noetix_n2 at 18 DOF (below the prior
  19-DOF minimum) lands on the line and STRENGTHENS the fit** (excluding it drops
  r to 0.825). **CAVEAT (2026-07-22, see PI-ACTION block above + Attack#1 verdict):
  this raw-ratio DOF trend is now shown to be mostly the dimensional floor —
  do NOT frame it as a "morphology scaling law." The optimizer-specific signal is
  the EXCESS over the random floor (+0.16, flat in DOF), not the DOF-slope of the
  raw ratio.**
- **Generalizes robustly across all 11 non-G1 robots**: every cuRobo config built
  and FK-cross-checked at 0.000–0.001 mm; skate/jerk/root-jerk gains hold or
  exceed G1's on all 33 (robot,seq) cells. Reusable URDF-toolchain gotchas found
  + fixed (all documented): tienkung's `floating` root joint (strip); pm01 &
  limx_oli tilted revolute axes cuRobo can't parse (split into aligned + fixed
  compensating joint, FK-exact); agibot_x2/pm01 `package://` URIs (rewrite);
  agibot's pre-existing base_link placeholder (skip patch); and a full MJCF→URDF
  converter (`curobo/mjcf_to_urdf.py`) for the 3 MJCF-only robots (kuavo,
  noetix_n2, limx_oli). See `notes/fleet_expand_final6_report.md`. CAVEAT:
  booster_t1's self-collision metric is excluded (known thigh/calf MJCF bug,
  baseline 75–94% pose-independent); its other metrics + null-space point stand.
- **Baselines all measured cleanly**: B1 (raw IK), B3 (Butterworth+foot-lock — wins
  big on jerk, NULL on selfcoll, inconsistent on skate), B5 (Unitree published,
  worse skate than our own raw IK), B6 (cuRobo's own native retargeter — dominated on
  EVERY axis, 30-155x slower, WORSE quality despite less scope).
- **Fleet scope: DONE — all 12 robots landed** (2026-07-21, see
  `notes/fleet_expand_final6_report.md`). No remaining scale-up work; the
  morphology regression is now the full-fleet n=12 result.
- **Paper is drafted, has 3 real figures, and compiles**: `overleaf/main.tex`
  now compiles cleanly to a **7-page** IEEEtran PDF (`overleaf/main.pdf`, via
  `tectonic -X compile main.tex`, limit is 8) with all 3 data-verified figures
  inserted (`overleaf/figures/fig{1,2,3}_*`, generating script + full provenance
  in `notes/paper_figures_report.md`): Fig1 Pareto over-regularization trap, Fig2
  DOF scaling law (**now n=12, r=0.882**, prior-6 circles + new-6 diamonds), Fig3
  normalized baseline bars. Paper text/table updated n=6→n=12 to match Fig2.
- **Physics-plausibility check done (honest result, do NOT overstate)**:
  first + only `mj_step` physics rollout of optimized vs. B1 trajectories
  (g1+h1, walk1/dance1/fight1) under a naive joint-PD controller
  (`notes/physics_rollout_report.md`, `results/physics_v0/`). **NULL on fall
  rate** — 100% of all 12 cells fall (both optimized and baseline; a
  non-balance-aware PD controller can't keep either upright, as expected, so
  fall rate does not discriminate). **Modest positive on torque** — optimized
  needs above-rated-limit torque less often than baseline in 5/6 cells (22.6%
  mean reduction in torque-violation frames). Stated in the paper as exactly
  this (Limitations bullet strengthened + a short "Physical plausibility
  check" subsection); the false "100% fall-free execution" framing an advisor
  suggested is the OPPOSITE of the data and appears nowhere.

Key docs to read before touching anything: `notes/related_work.md` (claim/novelty),
`notes/curobo_api_assessment.md` (API architecture), `notes/pareto_sweep_g1_report.md`
(winning weights + methodology), `notes/fleet_expand_3robot_report.md` +
`notes/fleet_expand_2more_report.md` (morphology generalization + the null-space DOF
trend, now n=6), `notes/fleet_config_audit.md` (what's left).

## Claim (one sentence) — PIVOTED 2026-07-21, see `notes/related_work.md`

~~Original claim~~ ("whole-sequence TO w/ tracking+smoothness+collision+contact,
warm-started from IK") is **already published**: SPARK (arXiv 2603.11480, Mar 2026)
does exactly this, kinodynamically. Full novelty-survey verdict in
`notes/related_work.md` — READ IT before writing anything claim-related.

**Revised claim**: we study the fidelity-vs-physical-consistency trade-off in
**purely kinematic** (deliberately lighter than SPARK/KDMR's kinodynamic pipelines —
no inverse-dynamics/torque stage, no actuator-parameter requirement) whole-sequence
retargeting, and are the first to evaluate the FULL constraint-bearing method (not
just an upstream IK-calibration step, unlike SPARK's Table I) across a heterogeneous
fleet (12 robots, 18–31 DOF). We characterize the trade-off as a **Pareto frontier**
and show via **null-space projection of the tracking Jacobian** that most
consistency corrections are nearly free relative to fidelity — a mechanism no
surveyed prior work (SPARK/KDMR/GMR/Human2Humanoid/cuRoboV2) analyzes. cuRobo is
used as an accelerator (batched FK + self-collision CUDA kernels via a custom
PyTorch outer loop — native `TrajOptSolver` does NOT fit, see
`notes/curobo_api_assessment.md`), not as the novelty claim itself.

## Deliverables (一石三鸟)

1. cuRobo PR: keypoint-tracking cost + heterogeneous batched retargeting example.
2. arXiv systems paper (4p workshop version first).
3. Workshop submission + the 12-robot dance demo video.

## Experiment matrix

- Baselines: B1 GMR per-frame IK, B2 ccrp geometric retarget (both measured, step 0),
  B3 Butterworth+foot-lock (not yet built), B5 Unitree published LAFAN1→G1 (measured),
  B6 cuRobo native `MotionRetargeter` frame-by-frame (new, from novelty survey — cite
  since reviewers familiar with cuRobo will ask "why not just use NVIDIA's tool").
  SPARK: cite/discuss qualitatively, no public code found yet — recheck near submission.
- Ours: cuRobo-accelerated purely-kinematic whole-sequence trajopt (keypoint cost +
  joint limits + self-collision + smoothness + contact), custom PyTorch outer loop.
- Metrics: foot-skate (cm/s during contact & m/min — FIXED 2026-07-21: was
  unreliable on ~62% of cells with the old lowest-mean-z heuristic, now a
  kinematic-tree-based structural detector, see status log + LAFAN1_SUMMARY.md
  §5), jerk (rad/s^3), self-collision frames (% — filter adjacent-link false
  positives, not yet done; also see booster_t1 root-cause finding in
  LAFAN1_SUMMARY.md §7), keypoint tracking error (not yet implemented — needed for
  the Pareto x-axis), throughput (fps, single & 12-concurrent, RTX 5090).
- NEW (2026-07-21, from the pivoted claim): Pareto sweep (6 weight settings x 12
  robots x tracking-error vs artifact-metrics) + null-space projection analysis
  (‖P_null·Δq‖/‖Δq‖ per frame, Δq = q_opt − q_IK) + morphology regression (DOF count /
  limb-length ratio vs Pareto-frontier slope).
- Ablations: −collision, −smoothness, −contact.
- Data: LAFAN1 (10 seq, done) is now the MAIN quantitative benchmark (citable,
  reproducible — see `~/code/robodance` web-videos are demo/teaser only, not
  benchmark data per user's earlier data-strategy decision). AIST++/AMASS optional,
  registration pending (user). Motion pkls referenced IN PLACE from
  `~/code/GMR/outputs/` (never copied — single source of truth; root disk ~86-97%
  full depending on the moment; large downloads go to `/data/` per user directive).

## Status log

- 2026-08-04 (PI, direct): **arXiv version bib + prose fixed; arXiv posting
  policy cleared.** (1) **IEEE RAS double-anonymous rules explicitly ALLOW
  preprints** — "Authors are allowed to use tools such as arXiv. Reviewers
  should not actively search for those articles to identify authors."
  (https://www.ieee-ras.org/publications/rules-for-the-double-anonymous-review-process/).
  The same page's "no links to external websites that reveal identity" rule
  constrains only the submitted PDF, which is already leak-clean. So posting
  `overleaf_arxiv/` during Humanoids review is compliant. (2) `overleaf_arxiv/
  references.bib` was STALE — it still had the 5 `{XXX Authors}` placeholders and
  wrong titles that were fixed in `humenoids/references.bib` on 07-23 but never
  back-ported (the two files had diverged). Replaced with the verified 14-entry
  version. (3) Ported the matching prose fixes: "KDMR" acronym (does not exist in
  the cited paper) -> "Zhang et al." x2 + "kinodynamic pipelines~\cite{spark,kdmr}"
  in Limitations; cuRoboV2 "B-spline" descriptor dropped (real title = distance
  fields); added the 5 citations this version used-but-never-cited (Adam, MuJoCo,
  AMASS, H2O, OmniH2O). Recompiled: 17pp, 0 errors, 0 undefined refs/cites,
  refs + all 4 prose fixes render-verified via pdftotext. (4) **REMAINING BLOCKERS
  before posting** (both need the PI, not code): the `Affiliation TBD` placeholder
  in the author block, and arXiv **endorsement** — a gmail address + no
  institutional affiliation means cs.RO will likely require an endorser, which
  takes lead time. Tectonic is not on PATH and is not installed anywhere on disk;
  `~/.cache/Tectonic` still has the bundle, so re-downloading the 0.15.0 static
  binary into the session scratchpad is enough to build.

- 2026-07-23 **Hero Fig.4 (`fig4_kinematic_ceiling`) redrawn to publication quality** (`curobo/make_fig4_kinematic_ceiling.py`, regenerated `{overleaf,paper}/figures/fig4_kinematic_ceiling.{pdf,png}`; PNG 2448px/330dpi crisp at 7in, ~2.3:1). De-infographic'd: panel (a) is now a rigorous dot/range plot (artifact 0.80–0.93 as an error-bar-style min–max marker, CoM-ctrl 0.021 + friction-grad 0.022 lollipops, compact non-floating bracket "≈98% tracking-coupled" — no text baked in bars); panel (b) friction-cone primary across all 4 cells + G1-only balance secondary + explicit hatched "ZMP quarantined" H1 slots + 50% "half the gain" line. Unified to Okabe–Ito palette (blue/vermillion in a, green/orange in b, neutral grey), thin spines, consistent ≥8pt labels. All numbers re-verified against comparison.json/mechanism.json/floor_summary.json; self-verified by viewing the rendered PNG (3 label-collision iterations). root.tex/humenoids/overleaf_arxiv untouched.
- 2026-07-23 **Teaser Fig.1 red circle repositioned onto the self-collision artifact** (`curobo/make_teaser.py`, regenerated `{overleaf,paper}/figures/fig0_teaser.{pdf,png}`; `overleaf_arxiv/` untouched). The self-collision panel's red annotation circle was drawn on empty floor lower-right of the interpenetration (axb.transAxes (0.60,0.44)); moved to (0.52,0.55) so it now frames the red forearm/wrist buried in the orange hip — matching the "forearm buried in hip" label. Cosmetic only, same style/DPI/dims; view-verified.
- 2026-07-23 **arXiv FULL VERSION CREATED at `overleaf_arxiv/`** — the public,
  author-attributed superset (source-of-truth from which the compact anonymous
  Humanoids version in `overleaf/` is cut). Copied `overleaf/` → `overleaf_arxiv/`
  (untouched `overleaf/`), de-anonymized (real `\author{Junyuan Fang}` + email +
  "Independent Researcher / Affiliation TBD" placeholder; removed the
  double-anonymous block + anonymization header comment), and added **Appendices
  A–F** (all numbers traced to notes/results, none invented): **A** full
  null-space-floor derivation (Beta-concentration + Jensen gap + MC confirm +
  rank-verify + units-invariance, from `nullspace_floor_report.md`); **B** full
  per-robot tables — 12-robot LAFAN1 null-space (obs/floor/MC-floor/excess/‖Δq‖),
  12×3 LAFAN1 artifact-reduction Δ%, 12-robot AMASS table (fleet_expand_* +
  amass_generalization + pareto reports); **C** kinodynamic-oracle methodology
  (contact-model-free friction+ZMP, mj_inverse gravity-comp validation, leg-torque
  + H1-ZMP quarantine, Phase-1 suite, oracle weights, per-cell mechanism table,
  from `kinodynamic_oracle_report.md`); **D** metric defs (foot-skate,
  find_leg_chains/pick_foot_in_chain, booster_t1 collision root-cause, tracking
  fidelity-to-B1 scoping, from `LAFAN1_SUMMARY.md` + `tracking_error_metric.md`);
  **E** full 8-point×3-seq Pareto sweep + null-space detail + full ablation
  (`pareto_sweep_g1_report.md` + `ablation_v1_report.md`); **F** cuRobo-as-kernel-
  library rationale + gotchas (`curobo_api_assessment.md`). Compiles clean via
  scratchpad tectonic to **17 pages** (no errors, no undefined refs/citations;
  only cosmetic underfull-hbox + one 8.5pt caption overfull). Render-verified via
  pdftoppm: page-1 de-anonymized author block correct; appendix pages (incl.
  full-width per-robot `table*` tables) render correctly — fixed a table-note
  overflow into the right margin by wrapping the two `table*` footnotes in
  `\parbox{\textwidth}`. **Zero `% TODO` data gaps** (every number was in the
  notes); only outstanding TODOs are the author affiliation placeholder and the
  inherited references.bib verify-markers. Full description + appendix-source map
  in `overleaf_arxiv/README.md`. `overleaf/` (anonymous Humanoids version) NOT
  touched.
- 2026-07-23 **LAFAN1 ALL-10 OUT-OF-SAMPLE VALIDATION — kills the 3-of-10
  cherry-picking attack** (full writeup `notes/lafan_all10_validation.md`; data
  `results/lafan_all10_v0/`). Ran the FROZEN `pareto_v0` (k=0.05) preset — no
  per-sequence re-tuning — on the OTHER 7 LAFAN1 sequences on G1 (dance2,
  fightsports1, jumps1, obstacles1, run1, sprint1, walk3), reusing the exact
  optimizer (`pareto_sweep_g1.py`, 7 runs / 17.3 s) + eval (`eval_pareto.py`) +
  null-space (`null_space_analysis.py`, FD-verified PASS ×7) pipeline. **VERDICT:
  the in-sample operating point HOLDS out-of-sample across all 10.** Jerk,
  root-jerk, and self-collision improve **10/10** (jerk/root-jerk −73% to −91%,
  selfcoll −54% to −98%, same magnitude as the in-sample 3). Foot-skate — the
  metric the k=0.05 knee was chosen to protect — improves **9/10** (−2% to −61%;
  the new obstacles1 −61% / walk3 −40% / jumps1 −35% beat all three in-sample
  sequences, so selection wasn't flattering). **Null-space excess over the G1
  random-Δq floor (0.756) holds 10/10**: ratio 0.88–0.96, excess +0.125 to
  +0.199, mean **+0.165** — matches the paper's fleet headline (+0.16) exactly.
  **ONE HONEST EXCEPTION: dance2 skate regresses +11.2%** (15.86→17.63 cm/s) — a
  fast planted-foot dance where the kinematic contact term overcorrects (same
  failure regime as fight1 at k=1.0 and the AMASS aerial-clip caveat); its other
  three metrics still improve (jerk −88%, selfcoll −76%) and null-space excess is
  healthy (+0.172), so it's a skate-only single-axis exception, not a broad
  failure. Net: one frozen operating point selected on 3 sequences generalizes to
  10 (smooth/collision 10/10, skate 9/10, null-space 10/10). Drafted paper
  sentences parked in the note (main.tex NOT edited — concurrent paper agents).
- 2026-07-23 **HUMANOIDS MAIN-TRACK SUBMISSION PLAN — gap analysis + 8-page
  compaction plan written** (`notes/humanoids_submission_plan.md`; main.tex NOT
  edited — anonymization agent editing concurrently). Verified current PDF =
  **11 pages** (body ~10, refs p10→p11), i.e. **~3pp over the 8-page HARD limit**
  (Humanoids CFP: 8pp incl. refs, NO appendix, NO supplementary PDF, optional
  video ≤20MB). **Competitiveness verdict: Humanoids main track = BORDERLINE,
  leaning weak-reject on venue fit** (sim-only + non-novel SPARK-like method at a
  hardware venue where 6/6 recent best-oral winners are real-robot systems) —
  worth a near-free shot only because the deadline is now and content is frozen;
  the unified null-space insight (Findings 1+2) is the entire case and enough for
  a respectable borderline, not a clear accept. **This is a stronger RA-L / ICRA
  2027 paper than a Humanoids paper**; RA-L recommended as primary archival home +
  best fit for the user's "fuller version" wish. Root cause of overflow =
  **float density** (5 figures incl. 3 full-width figure* floats + 6 tables).
  **Top-3 compaction moves:** (1) drop Fig.3 baseline bars, keep Table VI (~0.5pp);
  (2) collapse AMASS §IV-E + Table IV → 2 sentences + 1 row (~0.55pp); (3) compress
  12-row null-space Table III → summary stats + move full table & Prop-1 proof to
  arXiv companion (~0.6pp). Candidate savings ~4.2pp vs ~3.3pp need → both hero
  figures + teaser survive. **arXiv companion** (App. A–G) is where the fuller
  math/tables/oracle-methodology live. **Biggest content gap = sim-only /
  no-real-robot** (UNFIXABLE, no hardware — acknowledge + lean on oracle/Finding-2
  dynamics-ceiling reframe as mitigation); **biggest CLOSEABLE gap = run method on
  all 10 LAFAN1 seqs on G1** (~20s GPU) to kill the 3-of-10 cherry-picking attack
  (Attack #7) and make the in-sample k=0.05 knee hold out-of-sample. Note: the
  6-vs-12-robot self-contradiction both prior reviews flagged as #1 is already
  reconciled to 12 in current main.tex (verified, no stale "six" survives).
- 2026-07-23 **ELEVATING RESULT INTEGRATED — unified null-space story is now the
  paper's headline** (`overleaf/main.tex` edited + recompiled clean via
  scratchpad tectonic; hero figure `curobo/make_fig4_kinematic_ceiling.py` →
  `{overleaf,paper}/figures/fig4_kinematic_ceiling.{pdf,png}`). Wove the
  kinodynamic-oracle result (`notes/kinodynamic_oracle_report.md`) into the
  paper: (1) new **§IV-G "The kinematic ceiling"** — oracle presented as an
  UPPER-BOUND baseline (explicitly NOT our method; SPARK-like kinodynamic
  contextualizer), "% captured kinematically" Table V (friction primary G1 dance
  67%/fight 59%, H1 dance 85%/fight 95%; ZMP secondary G1 walk 56%/dance
  34%/fight 42%), H1-ZMP + per-leg-torques quarantine notes, quasi-static→dynamic
  gradient, all honesty caveats. (2) **Finding 2 (mechanism)** stated as the
  conceptual payoff: dynamics-feasibility residual is ~98% tracking-coupled
  (CoM-ctrl-in-ker(J) 0.021, friction-grad 0.022) vs artifact corrections
  0.80–0.93 in ker(J) — same null-space lens unifies "cleanup is free" and "where
  dynamics is unavoidable" (pelvis dominates CoM → CoM controllable only through
  tracked keypoints). (3) **Hero figure (Fig. 4)**: (a) ker(J)-fraction contrast
  bars 0.80–0.93 vs ~0.02; (b) % captured gradient. Render-verified legible via
  pdftoppm (fixed one green-label overflow into panel b). (4) Abstract closing +
  intro problem statement + contributions all reframed around the unified story
  (contributions LEAD with the null-space characterization); oracle limitations
  bullet added (6-cell scope, point-mass ZMP, quarantined metrics, root-jerk
  cost). Every number traced to `kinodynamic_oracle_report.md` / `mechanism.json`
  / `floor_summary.json` — no rounding from memory. Honest framing kept: kinematic
  captures the MAJORITY (not all) of dynamics feasibility; the residual is small,
  specific (dynamic foot-plant/high-CoM), and structurally outside the null space
  cleanup exploits. **PAGE COUNT: body now ~10 pages** (Conclusion ends p10, refs
  bottom-p10→p11) — over the 8-page assumption and well over ICRA's 6+refs; a
  compaction pass is flagged as needed before ICRA 2027 / RA-L (deliberately NOT
  done — content-complete first).
- 2026-07-23 **KINODYNAMIC ORACLE — PHASE 2 COMPLETE** (full writeup
  `notes/kinodynamic_oracle_report.md` Phase-2 section; code
  `curobo/kinodynamic_oracle_solve.py` + `oracle_eval.py` + `oracle_mechanism.py`;
  data `results/oracle_v0/{comparison,mechanism}.json` + 6 `*_oracle.pkl`). Built the
  kinodynamic oracle as a post-hoc dynamics-aware re-solve (gmr/MuJoCo env): warm-start
  from the kinematic (pareto_v0) solution, optimize root-translation + all joints to
  damp CoM horizontal acceleration + enforce ground-force unilaterality + point-mass
  ZMP-in-support, while softly tracking the 5 keypoints that define J and keeping
  smoothness. KEY DESIGN (per Phase-1): the friction cone + point-mass ZMP are
  functions of the CoM TRAJECTORY alone (F_ground = m(a_com + gẑ)), and MuJoCo gives
  com + its analytic Jacobian mj_jacSubtreeCom (validated 3e-8 vs FD) → the whole
  dynamics term is differentiable CoM kinematics, NO inverse dynamics threaded through
  autograd; feasibility scored INDEPENDENTLY post-hoc by the Phase-1 mj_inverse metric
  (cross-check). Two debugging dead-ends fixed + documented (raw-m/s² loss explosion →
  dimensionless/gated/capped; a GATED friction penalty that the optimizer gamed → the
  "failure" was the signal: CoM is near-uncontrollable within the tracking constraint).
  **RESULTS (G1+H1 × walk/dance/fight):** (1) "% captured kinematically" (share of the
  baseline→oracle feasibility gain the cheap kinematic method already got for free):
  friction-cone slip G1 dance 67% / fight 59%, H1 dance 85% / fight 95% (walk
  near-feasible, little to capture); balance/ZMP (G1) walk 56% / dance 34% / fight 42%.
  Oracle drives friction slip to 0.001–0.032 and G1 ZMP-out to 0.045–0.090 at only
  0.3–0.65 cm keypoint deviation (pelvis-concentrated). (2) **THE MECHANISM
  (decisive, optimizer-independent):** per-frame in consistent MuJoCo coords, the
  CoM-controllability within ker(J) = ‖J_com P_null‖/‖J_com‖ is **0.021 aggregate**
  (G1 0.025–0.033, H1 0.012–0.013) and the friction-feasibility-gradient's null-space
  fraction is **0.022** — i.e. the dynamics-feasibility correction is ~98%
  tracking-COUPLED, vs the kinematic artifact corrections which are 0.80–0.93 in
  ker(J) (Finding 1). The same null-space lens unifies "why kinematic cleanup is
  (almost) free" and "where dynamics is unavoidable": the pelvis keypoint dominates
  CoM mass, so CoM (hence friction/balance) can barely move within the tracking null
  space → the kinematic optimizer is geometrically almost orthogonal to the dynamics
  fix. Not-wrecked: oracle joint-jerk improves vs kinematic, selfcoll ~unchanged
  (0.025→0.030); honest costs: root-jerk rises (still ≪ baseline), root orientation
  held fixed. H1 ZMP metric quarantined (ankle_link support-region proxy mislocated
  8cm above sole; friction, support-region-free, is the robust primary). Drafted
  "kinematic ceiling" paragraph in the report; main.tex NOT edited (concurrent
  title/formalism agent).
- 2026-07-23 **KINODYNAMIC ORACLE — PHASE-1 FEASIBILITY SPIKE = GO** (full writeup
  `notes/kinodynamic_oracle_report.md`, code `curobo/kinodynamic_oracle.py`, data
  `results/oracle_v0/`). De-risked the path-A upper-bound experiment (per
  `notes/humanoids_bestpaper_study.md`'s single highest-leverage move). Per-frame
  `mj_inverse` inverse dynamics from (q, q̇ via `mj_differentiatePos` central diff,
  q̈ via central diff of q̇, dt=1/30) on G1 walk1/dance1/fight1, kinematic-optimized
  (pareto_v0) vs raw-IK B1. **VALIDATED** on the trivial case (static robot floating
  5m, q̇=q̈=0 → base residual Fz = 337.2 N = mass·g exactly, rel err 0.0000; joint
  torques = sensible gravity comp). Caught+fixed a validation bug (mj_forward
  overwrites qacc with free-fall accel before mj_inverse → reports ~0; trajectory
  path unaffected, it calls mj_inverse directly). **KEY FINDING:** retargeted feet
  float ~5cm above the sim floor (ncon≈0) → free-floating ID, so per-LEG-joint
  torque-limit checks are CONTAMINATED (optimized ankle "violations" are concentrated
  in ~5% foot-plant frames, p50 util 0.01 but max 34×limit — a contact-modeling
  artifact where the real foot is ground-supported, NOT infeasibility). Fix = build
  the oracle's dynamics term on the CONTACT-MODEL-FREE base residual (whole-body
  Newton–Euler net ground wrench): friction cone |F_h|/Fz≤μ, unilaterality Fz>0,
  point-mass ZMP-in-support — all immune to foot-float — plus clean UPPER-BODY torque
  limits (arms never touch ground). All three discriminate opt<baseline in the correct
  direction, MORE on dynamic motion: friction slip walk1 0.009→0.009 (already feasible,
  nothing to fix), dance1 0.119→0.043 (−64%), fight1 0.079→0.039 (−51%); ZMP excursion
  p95 dance 154→34cm (−78%), fight 88→23cm (−74%); upper-body torque-viol dance
  0.694→0.298. reqGRF/BW median = 1.00 exactly (2nd validation). Residual (still 4%
  friction-infeasible, 23–36% ZMP-out on dance/fight, concentrated at contact
  transitions) = the Phase-2 oracle target. Honest caveats logged (FD amplifies HF
  content, ZMP is point-mass proxy). Phase-2 plan: `wp2_prototype.py` + a base-residual
  feasibility penalty (post-hoc dynamics-aware re-solve first, avoids threading ID
  through cuRobo autograd), then kinematic-vs-oracle comparison on the full metric +
  feasibility suite (+H1), + null-space mechanism tie-in (is the oracle's residual in
  the non-null-space directions?). Drafted "kinematic ceiling" paragraph parked in the
  report §7 (main.tex NOT edited — title/formalism agent may be editing concurrently).

- 2026-07-23 **TITLE + FORMALISM AUDIT — formalism COMMITTED to main.tex, title
  PROPOSED** (full writeup `notes/title_formalism_audit.md`). Added the real math
  the reviewers wanted, none manufactured. **Committed to `overleaf/main.tex`
  (recompiles clean via scratchpad tectonic; body still within 8 pages —
  Conclusion ends on p8, only refs spill to p9, which don't count; no errors/
  unresolved refs):** (1) Method loss now Eq.(1) 4-term objective + Eq.(2)
  explicit tracking term with the FK map $\phi_l$ and $d=n{+}6$ defined — also
  reconciles the long-standing 4-vs-5-weight inconsistency (root-smoothness is
  the 2nd smoothness weight, stated). (2) §IV-D now opens with **Proposition 1
  (random-correction null-space floor) + proof**: the exact identity
  $\mathbb{E}\lVert P\Delta q\rVert^2/\mathbb{E}\lVert\Delta q\rVert^2
  =\operatorname{tr}(P)/d=(d-m)/d=(n-9)/(n+6)$ (Beta-mean exact for Gaussian,
  $O(1/d)$ Jensen gap for the norm ratio, MC-verified <0.01), converting the
  headline floor from asserted to derived — the single highest-value rigor fix
  per Attack #1. (3) The **excess** is now Eq.(4) $E_i=r_i-f_i$ and the result is
  stated as a named, citable **Finding 1**. (4) Sharpened the non-triviality
  sentence (optimizer free to move in row space, demonstrably does at $k{=}0$, yet
  concentrates in $\ker J$ → excess is empirical not definitional; answers Attack
  #2). Added `amsthm` + `\newtheorem{proposition}` to preamble. Numbers
  double-checked against `nullspace_floor_report.md` (18→0.612, 29→0.756,
  31→0.771 all match). **PROPOSED (NOT committed, needs PI):** retitle to drop the
  engineering/breadth framing the reviews punished ("GPU-Batched"/"Heterogeneous
  Fleets") and lead with the surviving idea — recommended **"Retargeting Artifacts
  Live in the Task Null Space: Why Kinematic Cleanup Is (Almost) Free"** (Option 2
  conservative fallback in the note); plus a null-space-first contribution reorder
  and a one-sentence problem statement. Title unchanged in main.tex.
- 2026-07-23 **HUMANOIDS BEST-PAPER STUDY + VENUE TIMELINE** (full writeup
  `notes/humanoids_bestpaper_study.md`). **Timeline (verified from official CFP
  pages):** Humanoids 2026 MAIN track deadline is **July 24, 2026 AOE** (NOT "EOD
  Pacific" as previously believed — AOE is ~19h later, but still ~1 day out and
  NOT reachable for any real elevation); video July 27, notify Oct 6, camera-ready
  Oct 26, conference **Dec 6–9 Santa Clara/San Jose CA**. WORKSHOP track: proposals
  due **Aug 3 AOE**, workshops notified **Sept 28**, event **Dec 7** — individual
  workshop PAPER deadlines are set per-workshop AFTER acceptance, so **none exist
  yet** (realistically ~late-Oct–mid-Nov; monitor the workshop list after Sept 28).
  Alt venues: **RA-L** rolling (≤6-mo decision, no deadline), **ICRA 2027** paper
  **Sept 15, 2026** (window Aug 5–Sept 9 + late Sept 17–22). **Best-paper study
  (6 recent editions 2019–2025):** Humanoids has no single "Best Paper" — it awards
  Best Oral + Best Interactive + Mike Stilman. **Modal winner = NEW HARDWARE or a
  real-robot SYSTEM demonstrating a NEW capability, evaluated on PHYSICAL hardware
  (6/6 winners), light-to-medium math** (2025 KAIST hopping-robot gearbox, 2024
  in-hand tool manip, 2023 dual-arm soft-object servoing, 2022 IHMC autonomous
  bipedal walking, 2020 musculoskeletal legs, 2019 JAXON3-P jumping). ZERO sim-only
  winners, ZERO "refine-an-existing-formulation" winners — the exact OPPOSITE of our
  sim-only kinematic analysis. **HEADLINE VERDICT (honest, no spin): best-paper is
  NOT reachable for this line of work. Honest near-term ceiling = a solid
  Humanoids-2026 WORKSHOP paper. A credible main-track-EQUIVALENT shot (ICRA 2027
  Sept 15 / RA-L rolling) is reachable ONLY via the path-A reframe ("how far can
  purely-kinematic retargeting go before dynamics is unavoidable") PLUS one added
  upper-bound experiment — a dynamics/physics-in-the-loop oracle or a single
  real-robot G1 tracked demo — which converts the sim-only null into a characterized
  kinematic ceiling. That single change (upper-bound experiment + capability/limit
  reframe, no new method needed) is the highest-leverage move and can lift
  workshop → credible main-track.**
- 2026-07-22 (~17:50) **TEASER (Fig. 1) ADDED + fig2/fig3 label fixes — page-1
  top, recompiled clean at 8 pages, no trims.** New teaser
  `overleaf/figures/fig0_teaser.{pdf,png}` (+`paper/figures/`): Unitree G1
  before/after of the two real physical-consistency artifacts, rendered
  KINEMATICALLY (`mj_forward`) from the actual B1 vs pareto_v0(k=0.05)
  trajectories — (1) foot skate on `walk1` (ghost-trail render + aggregate
  planted-foot drift RMS **2.73→1.12 cm**; contact-phase speed **11.21→7.31 cm/s
  −35%**, jerk **433→86 −80%**), (2) self-collision on `dance1` f2164 (left
  forearm buried **5.5 cm** in the hip → clean; **7.56%→2.46%** of frames −67%).
  All numbers traced to the metric JSONs (see `notes/teaser_figure_report.md`).
  Scripts: `curobo/teaser_render.py` (gmr env, renders → `results/teaser_v0/`) +
  `curobo/make_teaser.py` (curobo env, composites). Inserted as a **`cuted`
  `strip`** (NOT a `figure*` — a wide float can't sit at page-1 top after
  `\maketitle`; verified `[t]`/`[!t]`/relaxed-dbltopfraction all defer to page 2)
  with a manually-numbered caption → teaser is **Fig. 1**, old figs renumber to
  2/3/4 automatically. **Still 8 pages, refs on page 8, nothing trimmed** (fit in
  existing headroom). Also fixed two flagged label overlaps: `fig2_nullspace_floor`
  (`make_fig2_floor.py`) now curated-labels only 4 salient robots w/ leader lines
  + legend moved lower-left (was: g1/tienkung, agibot/h2, noetix/h1 name-collisions
  at shared DOF); `fig3_baseline_comparison` (generator ported to repo as
  `curobo/make_fig3_baselines.py`) moved the red booster_t1 ref text off the
  0.03/0.04 bar labels into the panel's empty mid-left. Both verified legible in
  the compiled PDF via `pdftoppm`. `\usepackage{cuted}` added to preamble.

- 2026-07-22 (~15:35) **PAPER RECONCILIATION PASS COMPLETE — honest reframe +
  self-contradiction fixes applied to `overleaf/main.tex` in one clean pass.**
  (1) Null-space result reframed: §IV-D retitled "Consistency corrections are
  null-space-aligned far beyond chance"; abstract, contributions, conclusion,
  Fig2 + Table III all rewritten around excess-over-random-floor (mean +0.16,
  t=22.7, p=1.4e-10); "morphological scaling law"/"scales with DOF"/r=0.882-as-
  headline DROPPED (r=0.882 kept once, labelled as the raw trend the steeper
  floor slope explains). Fig2 replaced with the 2-panel floor reframe
  (`results/nullspace_floor/fig2_floor_reframe.png` → regenerated as vector
  `figures/fig2_nullspace_floor.{png,pdf}` in both overleaf/ + paper/ via new
  `curobo/make_fig2_floor.py`, data-only from floor_summary.json). (2) AMASS
  cross-dataset added as §IV-E + Table IV (excess-over-floor + artifact
  replication on 144 cells; framed NEVER as scaling-law replication). (3) Abstract
  scaling-law sentence replaced with honest two-dataset excess framing.
  (4) 6-vs-12 self-contradictions all reconciled to 12 (Table I "6 (target 12)"→
  "12"; Limitations "6 of 12" bullet replaced with real limitations; Conclusion
  "six"→"twelve"); grep confirms zero stale "six/6-of/scaling-law-as-claim"
  survives. (5) Fig1 legibility fixed — regenerated via new
  `curobo/make_fig1_pareto.py` (legend moved to empty lower-right, annotations
  no longer collide). (6) Recompiled clean w/ tectonic → **8 pages** (limit 8),
  new Fig1/Fig2 + reframed text render-verified via pdftoppm. Figure-regen env:
  `/home/xinmiao/.conda/envs/curobo/bin/python`; tectonic binary lives in the
  session scratchpad (not on PATH).
- 2026-07-22 (~15:15) **CROSS-DATASET GENERALIZATION (AMASS/ACCAD) COMPLETE** —
  see the STATUS-AT-A-GLANCE block up top for the full summary and
  `notes/amass_generalization_report.md` for the writeup. Bottom line: both
  surviving findings replicate on a second OOD dataset (12 ACCAD seqs × 12 robots
  = 144 cells, unchanged `pareto_v0`). Artifact metrics: jerk −85% / root_jerk
  −90% on 144/144, skate median −60% (130/144). Null-space **excess over the
  random-Δq floor** (the claim that survived Attack #1): AMASS +0.138 (t=16.1,
  p=5.5e-9) vs LAFAN1 +0.159, flat-in-DOF on both → AMASS independently
  corroborates the floor reframing. Reconciled with `nullspace_floor_report.md`:
  framed as excess-over-floor replication, NOT a "scaling-law" replication (an
  earlier draft using the deprecated framing + its main.tex paragraph were
  reverted; main.tex AMASS integration deferred to the reconciled null-space
  pass). New infra: `curobo/amass_*.py` + `amass_stage{1,2}.sh` +
  `amass_seqs.txt`; `null_space_fleet.py` gained a `--ref-pkl` override; found +
  fixed GMR `load_smplx_file` 16-beta bug via self-contained
  `amass_smplx_to_g1.py`. Data in `results/amass_v0/`.
- 2026-07-22 **NULL-SPACE DIMENSIONAL-FLOOR CONTROL — settles review Attack #1,
  VERDICT (B)** (`curobo/nullspace_floor_analysis.py`, `results/nullspace_floor/`,
  full writeup `notes/nullspace_floor_report.md`). Computed, per robot from its
  REAL per-frame tracking Jacobian, the isotropic-random null-space floor
  `sqrt(trace(P_null)/DOF_total)` (= `sqrt((n−9)/(n+6))`, since effective rank(J)=15.00
  at every frame of every robot — rank checked, not assumed; no rank deficiency).
  Floor computed with the SAME pinv projector as the observed ratio (apples-to-apples),
  reproduced the paper's observed ratios to 4 decimals as a plumbing check, and
  cross-checked the floor by Monte-Carlo (K=64 random unit Δq through the real P_null,
  matches analytic to <0.01, Jensen gap). **Result: (a) observed ≫ floor on EVERY
  robot — excess +0.115 to +0.189, mean +0.159, one-sample t=22.7, p=1.4e-10 → the
  "corrections are mostly free / far more null-space-aligned than chance" claim is
  REAL and now bulletproofed against the right control (random gives 0.61–0.77, the
  optimizer 0.80–0.93). (b) The DOF-SCALING is the floor, not the optimizer: floor
  slope +0.0117 > observed slope +0.0088; excess~DOF slope −0.0028 (r=−0.53, p=0.074
  n.s.; Spearman ρ=−0.52), flat within a uniform-keypoint subgroup.** Second confound
  confirmed (rigor audit): tracked upper-limb keypoint is non-uniform (elbow for the
  low-DOF noetix_n2/h1/pm01, wrist for the rest); Spearman 0.74 ≪ Pearson 0.88 →
  observed fit leverage-driven by those low-DOF elbow points. **Action: drop
  "morphological scaling law," reframe around excess-over-floor (wording + new
  2-panel Fig2 `results/nullspace_floor/fig2_floor_reframe.png` in report §6);
  main.tex edit deferred to the reconciled pass (another agent editing it now).**
  ‖Δq‖ median 0.24–0.36 on all robots → ratio is NOT noise-dominated. GPU budget:
  36 (robot,seq) runs, 139s total.
- 2026-07-21 (~21:45) **FLEET COMPLETE — 12/12 robots**: expanded the final 6
  (agibot_x2 31, pm01 24, booster_t1 23, kuavo 29, noetix_n2 18, limx_oli 31) with
  the proven `pareto_v0` pipeline. All 6 built, FK-cross-checked 0.000–0.001 mm,
  optimized (18 runs), evaluated, null-space-analyzed. New reusable infra:
  `curobo/mjcf_to_urdf.py` (MJCF→URDF for the 3 MJCF-only robots, FK-exact);
  `build_robot_config.py` gained tilted-axis splitting (pm01/limx_oli — cuRobo's
  parser only handles axis-aligned joints), `package://` URI rewrite, skip-base-
  patch (agibot), parametric floating-base placeholder. **Headline: DOF-vs-null-
  space regression now n=12, r=0.882, R²=0.777, p=1.5e-4, slope=+0.0088** (was
  r=0.953 at n=6; slope stable, r weakened by 2 topology outliers booster_t1 &
  limx_oli; noetix_n2's 18-DOF point lands on the line and lifts r from 0.825→
  0.882). booster_t1 selfcoll excluded (known MJCF collision-geometry bug).
  main.tex + Fig2 updated to n=12, recompiled to 7 pages. Full writeup:
  `notes/fleet_expand_final6_report.md`.
- 2026-07 step 0: baseline pain quantification on the existing per-frame-IK pkls
  (`benchmark/metrics.py`, results in `results/baseline_v0/`). Decision gate: if the
  baseline numbers are NOT bad, the story collapses — stop and rethink.
- 2026-07-20: LAFAN1 benchmark (10 seq x 12 robots) + Unitree B5 external baseline
  comparison complete — full writeup in `results/baseline_v0/LAFAN1_SUMMARY.md`.
  Verdict: baseline numbers ARE bad (decision gate passed) but artifact severity
  does NOT cleanly track a single motion-intensity axis — only jerk correlates
  strongly with joint-space intensity (Spearman ρ=0.89, p=0.001, partly
  definitional); skate and self-collision are dominated by per-robot morphology
  instead, and B5's published "anti-foot-slip" retarget has *worse* skate than our
  vanilla per-frame IK on all 9 comparable sequences while trading for lower jerk —
  a real tradeoff story, not a clean win, which is a stronger motivation for a
  joint solver than a clean intensity trend would have been. FLAGGED: foot
  auto-detection in `metrics.py::detect_feet` (lowest-2-z-bodies heuristic) is wrong
  on ~62% of (seq,robot) cells — two confirmed garbage picks (waistPitch, elbow_link
  mistaken for feet on the acrobatic fight1 sequence). Needs a kinematic-tree-based
  fix before any skate number goes in the paper. Also: booster_t1 has 75-94%
  self-collision on EVERY sequence incl. plain walking (likely a real MJCF collision
  geometry issue, not noise) — inspect before citing.
- 2026-07-20/21: cuRobo API recon (`notes/curobo_api_assessment.md`) — VERDICT:
  PARTIAL. Native `TrajOptSolver` is goal-reaching only (confirmed at the CUDA-kernel
  level), does not fit dense per-frame tracking. Recommended path: cuRobo as
  kernel-library (`Kinematics.compute_kinematics` batched diff-FK +
  `SelfCollisionDistance.apply` self-collision kernel, both live-verified on the
  5090) + custom PyTorch Adam/L-BFGS outer loop over q_{1:T}. Self-collision
  sphere-fitting is semi-automated (`RobotBuilder`/`sphere_fit.py`), revised down to
  3-5 days for 12 robots (was feared much worse). WP2 time estimate revised UP from
  1.5 weeks to ~2.5-3 weeks. GOTCHA: cuRobo quaternion convention is wxyz, our
  pipeline is xyzw throughout — easy silent-bug source, triple-check on first wire-up.
  Single biggest open unknown: does a 300-frame (10s@30fps) whole-clip optimization
  converge in reasonable time (cuRobo's own horizons are usually O(30-64))? — worth a
  cheap standalone spike before committing to the full WP2 build.
- 2026-07-21: novelty survey resolved (deep-research workflow, ~78 verified
  sub-claims, 3-0 votes on nearly everything, full details `notes/related_work.md`).
  **SPARK (arXiv 2603.11480, Mar 2026) already publishes almost exactly our original
  claim** (whole-sequence kinodynamic TO, warm-started from IK, tracking+smoothness+
  self-collision+contact) — but only fully evaluated on ONE robot (their 5-robot
  table is IK-calibration-only, not the constrained TO), uses AMASS not LAFAN1/AIST++,
  and has zero GPU-batching/Pareto/null-space content anywhere in the paper (verified
  via full-text search, zero hits). **Claim pivoted** — see top of this file. Also
  cleared: cuRoboV2's "humanoid retargeting" section is single-robot per-frame IK vs
  PyRoki, not our formulation — low threat, checked directly via WebFetch this
  session. KDMR (2603.09956) also G1-only, has NO self-collision term at all —
  another comparison point. Human2Humanoid/ReActor/NMR are different method families
  (CycleGAN / RL-bilevel / learned-neural respectively), not competitors on the
  trajopt-formulation axis. New baseline candidate B6 = cuRobo's own native
  `MotionRetargeter` (frame-by-frame, in our `/data/curobo/` checkout already).
- 2026-07-21: cuRobo whole-clip (300-frame) convergence spike (`notes/
  curobo_convergence_spike.md`) — the "single biggest open unknown" flagged in the
  API assessment above, resolved. VERDICT: converges cleanly, sub-cm tracking error
  in <2s wall-clock, ~30-50 iterations, across both calm (LAFAN walk1) and dynamic
  (dance1) motion, Adam and L-BFGS, no NaN/divergence in any of 5 test configs.
  **No chunked-window fallback needed for WP2** — whole-clip is simpler and already
  fast enough. Caught (and fixed pre-emptively via an independent MuJoCo FK
  cross-check, not by trial and error) a NEW gotcha beyond the known xyzw/wxyz
  quaternion one: cuRobo's G1 config orders its 29 actuated joints
  [waist,left arm,right arm,left leg,right leg] while the GMR pkl's `dof_pos` is
  [left leg,right leg,waist,left arm,right arm] — must remap by joint name, not
  concatenate positionally. Reusable code + full numbers in the spike note; caveat:
  self-collision term not yet included in the timing (structurally expected to fit
  the same `[batch,horizon,...]` convention per the assessment memo, but not
  measured).
- 2026-07-21: convergence spike is a clean GO — launching the real WP2 prototype
  (agent, in flight) building directly on `curobo/spike_convergence.py`: add
  self-collision (`SelfCollisionDistance.apply`) + contact-consistency terms,
  validate on G1 across a few LAFAN1 sequences by feeding the optimized trajectory
  back through `benchmark/metrics.py` to confirm skate/jerk/selfcoll actually
  improve vs the B1 baseline (not just "it runs"). Also launching B3
  (Butterworth+foot-lock baseline) in parallel — independent workstream, needed for
  the final comparison table regardless of WP2's outcome.
- 2026-07-21: WP2 prototype built and validated on G1 (`curobo/wp2_prototype.py`,
  full writeup `notes/wp2_prototype_report.md`, data `results/wp2_v0/`). VERDICT:
  **MIXED, not yet ready to scale to 12 robots.** Mechanics are solid: whole-clip
  4-term optimization (tracking+smoothness+self-collision+contact) on full-length
  LAFAN1 sequences (3944-7840 frames, NOT the spike's 300-frame subset) converges
  in **1.5-1.8s wall-clock even with the 55,414-pair self-collision kernel active
  every iteration** — no chunking needed, confirms the spike's structural
  expectation. Jerk (rad/s³) and self-collision (% frames), independently
  re-measured through `benchmark/metrics.py` (not just internal loss curves), both
  improve a lot and the improvement is ablation-confirmed as caused by the right
  term (−smoothness alone makes jerk explode to WORSE than baseline; −collision
  alone erases nearly the entire selfcoll gain): jerk −84% to −91%, selfcoll
  −65% to −100% across walk1/dance1/fight1. **BUT foot-skate — one of the paper's
  three headline artifact metrics — gets WORSE on every tested sequence (+68% to
  +113%)**, and root/base jerk also regresses (+101% to +144%, from a real gap:
  the smoothness term only covers the 29 actuated joints, base translation is
  currently unregularized). Root cause of the skate regression is not fully
  pinned down (checked and partly ruled out: baseline self-collision-frame
  proximity explains only 2/14 checked outlier-tracking-error frames; local
  reference-trajectory jerk explains about half) — leading suspect is a mismatch
  between the contact term's foot-body/window choice (ankle_roll_link, frozen from
  the reference trajectory) and `metrics.py`'s structural detector (toe_link,
  recomputed fresh on the optimized trajectory), amplified by a few outlier frames
  with large (up to 33cm) local tracking error creating brief high-velocity spikes
  that dominate the mean-over-contact-frames skate statistic. New reusable
  finding for whoever next touches cuRobo's self-collision cost: its own
  `cost_self_collision.py` allocates the `out_distance` autograd buffer with a
  shape that is broken for backward (`(B,H,1)`, causes a broadcast-shape
  RuntimeError) — fix is `(B,H,1,1)`, same memory layout, see the report for
  the reproduction. **Next steps before the 12-robot sweep**: reconcile the
  contact term's foot/window definition with `metrics.py`'s, investigate the
  outlier-tracking-error frames (robust/Huber tracking loss candidate), add a
  small separately-weighted base-translation smoothness term, then replace the
  current ad hoc manually-tuned weights (`tracking=30, smooth=2000, selfcoll=150,
  contact=10`, picked by eyeballing ~10 configs on a 300-frame subset) with the
  paper's planned real Pareto sweep.
- 2026-07-21: foot-detection fix landed (`benchmark/metrics.py`), resolving the
  FLAGGED item above. `detect_feet` replaced with a kinematic-tree-based
  structural detector (`find_leg_chains`/`pick_foot_in_chain`: walk the MJCF
  body tree from the floating base, find the two leg chains by `hip`/`leg`
  keyword, pick the most foot-specific body per chain by name tier
  `foot_end`>`foot`>`toe`>`ankle`) plus a geometry-aware sanity check
  (`estimate_floor_z`/`geom_low_z`, adapting GMR `prep_web_dance.py`'s
  grounding-correction math to capsule/cylinder/box geoms, not just
  sphere/mesh). Re-ran the full 10-seq x 12-robot benchmark + the Unitree B5
  comparison: **all 129 scored rows (120 + 9) now resolve structurally with
  zero fallback triggers and zero sanity warnings** — full before/after,
  residual limitations, and a re-run correlation analysis in
  `results/baseline_v0/LAFAN1_SUMMARY.md` (old broken-feet version kept at
  `LAFAN1_SUMMARY_v0_broken_feet.md` for audit). Confirmed both flagged v0
  cells fixed (pnd_adam/fight1: `waistPitch`→`left/right_foot_end_link`,
  102.0→56.3 cm/s; B5 G1/fight1: `right_elbow_link`→`right_toe_link`,
  27.9→23.56 cm/s) and found the fix's impact was broader than those two
  cells (e.g. unitree_h1's v0 "skate outlier" status doesn't survive — its
  187.9 cm/s obstacles1 spike is gone, mean skate 73.15→23.14). Also
  investigated booster_t1's self-collision (rendered solo frames +
  instrumented per-body-pair contact tally): **confirmed real MJCF
  modeling bug**, not metric sensitivity — thigh (`Hip_Roll_*`) and calf
  (`Shank_*`) collision capsules are two kinematic-tree hops apart (not
  auto-excluded by MuJoCo) and sized to overlap even standing still (100%
  of that pair's recorded contacts penetrate, mean 6.7mm). Paper-motivation
  bottom line survives the fix unchanged: skate/selfcoll still don't track
  motion-intensity proxies (correlation got slightly weaker/cleaner, not
  stronger), B5 still loses on skate on 9/9 sequences (now all
  warning-free).
- 2026-07-21: keypoint tracking-error metric added (`benchmark/metrics.py`,
  `tracking_error`/`tracking_main`, CLI: `metrics.py tracking ...`; full
  writeup `notes/tracking_error_metric.md`), resolving the "not yet
  implemented" item on the Pareto x-axis in the experiment matrix above —
  this is the reusable, standalone version of the ad hoc tracking loss
  WP2's optimizer computed internally. Reports mean/p50/p95/max per-frame
  keypoint position error (cm), not just a mean, specifically because
  WP2's round-1 report flagged outlier frames (up to ~33cm) as a suspected
  skate-regression cause — a mean alone would hide that. Two keypoint
  modes: default = all MJCF bodies minus decorative marker bodies
  (needs zero per-robot name-detection, generalizes to all 12 robots
  unchanged — recommended for the paper's main Pareto x-axis); explicit
  subset via `--keypoints`/`--wp2-keypoints` for a direct cross-check
  against a specific optimizer run's own number (`G1_WP2_KEYPOINTS` = the
  5-body set `curobo/spike_convergence.py::TOOL_FRAMES` optimizes against).
  **IMPORTANT for how the Pareto x-axis gets labeled in the paper**: the
  original human mocap keypoints that fed GMR's IK retarget are NOT wired
  into this metric (would need a second FK pass over the human skeleton via
  GMR's IK correspondence table — future work, not attempted). Fallback
  used instead: B1 (per-frame IK)'s own FK output serves as "ground truth"
  when comparing baselines (B1/B3/B5/ours) against each other, since B1 is
  their common ancestor. This means the axis reads as "fidelity to the
  per-frame-IK baseline's rendition", NOT "fidelity to the original human
  performance" — a narrower, honestly-labelable claim; see the note for
  the full reasoning. For WP2 specifically, "reference" is unambiguous
  (the pre-optimization pkl it optimized against), so this caveat doesn't
  apply there. **Validated via two sanity checks**: (1) B1 vs itself gives
  exactly 0.0 cm on every keypoint/frame (plumbing check). (2) WP2's
  optimized-vs-reference numbers, computed here independently via MuJoCo
  FK using the WP2-compatible 5-keypoint subset, reproduce WP2's own
  cuRobo-FK-computed numbers to 4+ significant figures on all 3 validated
  sequences (walk1 mean 10.25mm vs WP2's 10.2467mm, max 277.41mm vs
  277.4107mm; dance1 mean 17.52mm vs 17.5213mm; fight1 max 325.77mm vs
  WP2's ~326mm, matching the "up to 33cm" outlier figure in the WP2 status
  entry above) — two independent FK implementations agreeing this closely
  is a strong correctness cross-check for both this metric and WP2's
  original ad hoc number. Full-body default gives similar but not
  identical numbers to the 5-keypoint subset (e.g. walk1 mean 8.82mm
  full-body vs 10.25mm 5-keypoint) — see the note for the complete table
  and result jsons in `results/wp2_v0/tracking_*.json`.
- 2026-07-21: WP2 round 2 — fixed both blocking problems from round 1's
  verdict (`curobo/wp2_prototype.py`, edited in place; round-1 script
  frozen at `curobo/wp2_prototype_v0.py`; full writeup
  `notes/wp2_round2_report.md`, data `results/wp2_v1/`, `results/wp2_v0/`
  untouched). **Root/base jerk: FULLY FIXED** — added
  `LossWeights.root_smooth`, a separately-weighted 3rd-difference
  smoothness term on base translation only (root_pos, matching exactly
  what `metrics.py`'s `root_jerk_m_s3` measures); weight-swept on dance1
  (1e5/3e5/1e6/3e6), picked 1e5 (smallest value where root_jerk saturates).
  Result: root_jerk now 9-13 m/s^3 vs baseline's 47-96 (-81% to -89%) on
  all 3 sequences, a full reversal of round 1's +101%..+144% regression.
  Root ROTATION smoothness was investigated and deliberately NOT added --
  the raw Euler yaw column wraps through +-pi on all 3 sequences, producing
  spurious 3rd-difference spikes up to 18.85 rad from wraparound alone (not
  real motion); metrics.py doesn't score root-rotation jerk anyway, so this
  was flagged as follow-up (needs angle unwrapping) rather than hacked in.
  **Foot-skate: SUBSTANTIALLY IMPROVED, NOT FULLY FIXED.** Root cause
  confirmed via an A/B isolation test (not just the leading-suspect
  language round 1 used): the contact term tracked `ankle_roll_link`,
  `metrics.py` scores `toe_link` for G1 -- cuRobo's G1 URDF has no toe_link
  body at all, so it was added as a fixed local offset composed onto
  cuRobo's differentiable ankle FK (`body_pos=[0.1,0,-0.02]` relative to
  ankle_roll_link, confirmed via MuJoCo introspection, validated to
  0.000mm against an independent MuJoCo FK cross-check before trusting
  it). This body-identification fix (`LossWeights.use_toe_contact`,
  default on) is confirmed via the isolation test to be THE fix that moves
  skate (-38.6% on dance1 vs the unfixed control). The other round-1
  suspect -- a robust/Huber tracking loss for outlier frames
  (`LossWeights.tracking_huber_delta`) -- was implemented and tested and is
  a negative result: essentially a no-op alone (-0.8%) and
  neutral-to-slightly-worse combined with the body fix (+2.7% dance1, +7.4%
  fight1) -- kept in the code as a toggle (default off) for the record, not
  deleted. Net result measured through `benchmark/eval_wp2.py` (full-length
  walk1/dance1/fight1): skate now +9.8% (walk1, near baseline-parity),
  +25.2% (dance1, moderate residual gap), +90.0% (fight1, still nearly
  double baseline -- down from round 1's +113.1% but not resolved). Two
  follow-up nudges on fight1 both came back negative (increasing contact
  weight 10->100 makes skate monotonically WORSE 34.48->43.70;
  root_smooth=0 gives the best skate on dance1, 7.09cm/s, better than
  baseline, but re-opens the root-jerk regression to 225 -- a genuine
  trade-off between the two fixes, not a remaining bug). Jerk/selfcoll
  round-1 gains did NOT regress (jerk still -83%..-91%, selfcoll still
  -61%..-100%). **Verdict: NOT ready for the unmodified 12-robot sweep** --
  root/base jerk is a closed item, but skate's residual gap (especially
  fight1's near-2x-baseline number) is disqualifying for a "ready to scale"
  call on the paper's own headline-metric bar; recommend running the
  planned Pareto sweep on the hardest (most dynamic-root-motion) sequences
  specifically before the 12-robot run, since two independent hand-tuning
  attempts this session both surfaced a genuine multi-term trade-off
  surface (skate vs root-smoothness, skate vs contact weight) rather than a
  free fix -- exactly what a systematic sweep, not more manual nudging, is
  for.

- 2026-07-21: B3 (Butterworth 6Hz + foot-lock) baseline complete — full 120-cell
  grid (12 robots × 10 LAFAN1 sequences), data generated by an agent that then
  stalled 3x before writing the comparison; PI compiled `results/baseline_v0/
  B3_SUMMARY.md` directly from the raw JSONs. **Exactly the story the paper
  needs**: jerk −52-55% on EVERY cell (120/120, expected — filtering directly
  attacks high-freq content), self-collision is a NULL result (+0.2%, 50/120 —
  filtering has zero geometric awareness, structurally cannot fix collisions),
  skate is weak/inconsistent (−3.0% avg, only 77/120 cells improve — helps calm
  motion, HURTS fast/short-contact motion, worst on fight1 +7.3% and sprint1
  +8.0%). Notable: **B3's fight1 skate regression rhymes with WP2's own
  still-unresolved fight1 skate gap** — worth watching whether the running
  Pareto sweep shows fight1-class dynamic motion is intrinsically hard for ALL
  kinematic-only methods, not just a WP2-specific bug.
- 2026-07-21: launched `pareto-sweep-g1` (agent, in flight) — the real Pareto
  frontier experiment on G1 (weight sweep × walk1/dance1/fight1, using the
  round-2-fixed `wp2_prototype.py`), PLUS the paper's core mechanism claim: the
  null-space projection analysis (‖P_null·Δq‖/‖Δq‖) has not been attempted by
  anyone yet — this run is the first attempt. Question to resolve: is there a
  weight setting that gets fight1's skate acceptable while keeping the
  jerk/selfcoll/root-jerk gains, or does fight1 need a genuinely different
  operating point than calm sequences (itself a reportable finding)?
- 2026-07-21: **Pareto sweep v0 (G1)** — the paper's planned core
  experiment, run for the first time (`curobo/pareto_sweep_g1.py`, full
  writeup `notes/pareto_sweep_g1_report.md`, data `results/pareto_v0/`).
  Follows directly from round 2's recommendation: root/base jerk fully
  fixed, but skate not resolved on fight1 (+90.0% vs baseline) with round
  2's one hand-picked weight setting — round 2's own conclusion was that
  further hand-tuning revealed genuine trade-offs, motivating a systematic
  sweep instead. Design: fixed `tracking=30` (budget anchor) and
  `root_smooth=1e5` (already swept/saturated in round 2, confirmed not
  worth re-sweeping); swept a single multiplier `k` scaling
  `smooth`/`selfcoll`/`contact` together (holding round 2's tuned ratio
  2000:150:10 fixed) — `k=1.0` reproduces round 2's default exactly. Grid
  `k ∈ {0, 0.05, 0.1, 0.2, 0.3, 1, 3, 10}` × 3 sequences (walk1/dance1/
  fight1) = 24 optimization runs, each scored through BOTH
  `benchmark/eval_wp2.py` (artifact metrics) AND the new tracking-error
  metric (`benchmark/metrics.py::tracking_error`, `--wp2-keypoints` mode,
  via the new combined evaluator `benchmark/eval_pareto.py`).
  **VERDICT: found a knee point, `k=0.05` (`smooth=100, selfcoll=7.5,
  contact=0.5`, new preset `"pareto_v0"` in `wp2_prototype.py`), that gets
  skate to AT-OR-BELOW baseline on ALL THREE sequences INCLUDING fight1**
  (walk1 -34.8%, dance1 -12.1%, fight1 -6.3%, down from fight1's previous
  +90.0%), while retaining large jerk (-80% to -90%), root_jerk (-80% to
  -89%), and self-collision (-55% to -93%) gains. Skate vs `k` is
  U-shaped and consistent in location (minimum at k=0.05) across all 3
  sequences — this REVERSES round 2's speculation that fight1 might need a
  genuinely different (sequence-adaptive) operating point: instead, round
  2's default was simply over-regularized for all three sequences tested,
  calm and dynamic alike, and a single lower-regularization point resolves
  it. Caveat: only 3 sequences on 1 robot — "one k fits this test set" is
  not proof no sequence in the eventual 12-robot × 10-sequence matrix will
  need a different point; cheap to re-check before fully committing.
  Residual (expected, reported honestly not hidden) trade-off:
  self-collision keeps improving monotonically as `k` increases even as
  skate gets worse past the knee — `k=0.05` is not simultaneously optimal
  on every axis, it's the point that resolves skate (this round's
  outstanding, paper-blocking metric) while keeping the other three large.
  **Null-space projection analysis (step 5, the paper's core mechanism
  claim, first attempt by anyone)**: computed the tracking Jacobian (5
  links × 3 axes = 15×35, at the exact links WP2's own tracking loss uses)
  via an efficient autograd trick (cuRobo's per-frame FK has no
  cross-frame coupling, so summing one output component over all T frames
  and taking ONE backward pass yields that Jacobian row at every frame
  simultaneously — 15 backward passes total gives the full trajectory's
  Jacobian regardless of T, making this tractable on 3944-7840-frame
  sequences in seconds). Projected `Δq = q_opt - q_ik` onto the null space
  via the standard pseudoinverse projector. **Result: 91-95% of the
  correction magnitude lives in the null space of the tracking Jacobian
  across all 3 sequences at the k=0.05 knee point** — a strong positive
  result for the paper's "consistency corrections are nearly free relative
  to fidelity" claim, cross-checked two ways (J evaluated at q_ik vs q_opt
  agree within ~1 point; J is full row rank and well-conditioned at every
  single frame checked, no singular-configuration contamination). Two real
  bugs caught and fixed before trusting this (both documented in
  `curobo/null_space_analysis.py`'s docstring for reuse): (1) cuRobo's
  `compute_kinematics` reuses a FIXED output buffer across calls (same
  `data_ptr()`), so an uncloned position view silently goes stale once a
  later call overwrites it — broke the first finite-difference
  verification attempt (bogus 0.543m apparent error), fixed by cloning
  immediately after each forward call; (2) float32 finite-difference eps
  needs to be ~3e-3 not the textbook 1e-5 for O(1)-scale positions at
  ~7-decimal precision — confirmed via an eps sweep showing classic
  monotonic FD-noise convergence (1.49e-2 → 1.8e-5 as eps grew), not a
  fixed-floor discrepancy that would indicate a real bug. Confidence:
  medium-high, three explicit caveats given in the report (linearization
  validity at outlier/high-tracking-error frames, per-frame decomposition
  can't see inter-frame smoothness coupling, only checked at one weight
  setting on one robot) — read the report before citing the 91-95% number
  without those caveats. GPU budget: 24 optimization runs = 55.7s total
  wall-clock (curobo env), MuJoCo metrics eval <2min for all 24 rows (gmr
  env), null-space analysis ~10-15s/sequence — well within budget.
  **Recommended next step**: adopt `"pareto_v0"` as the default preset for
  the 12-robot sweep (replacing round 2's `"full"`, which stays available
  unchanged for reproducibility); optionally sanity-check `k=0.05` on 1-2
  more LAFAN1 sequences first given the 3-sequence generalization caveat.
- 2026-07-21: fleet config audit for the 12-robot scale-up decision
  (`notes/fleet_config_audit.md`) — fast recon (~35min), not implementation.
  Checked all 11 non-G1 fleet robots for (a) an existing cuRobo robot config
  and (b) URDF+per-link-meshes availability (the tier-1 requirement from the
  cuRobo API assessment's `RobotBuilder.fit_collision_spheres()` path).
  **Tier 0 (already have cuRobo config): 0/11** — our local cuRobo checkout
  (real nvlabs/curobo clone, not stripped) only ships G1/franka/ur10e
  configs. **Tier 1 (URDF+meshes exist, "few hours" per the assessment memo):
  8/11** — unitree_h1 (19dof), agibot_x2 (31), tienkung (29), pm01 (24),
  unitree_h2 (31), booster_t1 (23), pnd_adam (25), unitree_h1_2 (27); all
  found in `~/code/GMR/assets/*_ccrp/` and/or `~/code/robot_retargeter/
  asset/robot/`, not previously wired into the cuRobo pipeline. **Tier 2
  (MJCF-only, needs conversion first): 3/11** — kuavo (29dof), noetix_n2
  (18), limx_oli (31); all three DO already have per-link meshes on disk,
  just no packaged URDF kinematic-tree file, so conversion reuses existing
  meshes rather than needing new ones. This is materially better than the
  API assessment's "3-5 days across 12 robots, unknown-count needs
  conversion" uncertainty — most of the fleet is cheap. Two tier-1 robots
  (unitree_h1, unitree_h1_2) have a URDF joint count that doesn't match the
  pipeline MJCF's joint count (extra joints not in the retarget pkl's
  `dof_pos`) — same class of joint-name-mapping gotcha as the G1 spike's
  joint-order lesson, needs handling per-robot, already priced into the
  "few hours" estimate. **Recommendation for a near-term partial-fleet test
  (before committing to all 12)**: unitree_h1 (19dof, low), pnd_adam (25dof,
  mid), unitree_h2 (31dof, high) — all three have self-contained relative
  mesh paths (no `package://` URI rewriting needed, unlike agibot_x2/pm01)
  and no known collision-geometry caveats (unlike booster_t1, which has the
  confirmed thigh/calf MJCF collision bug from the LAFAN1 benchmark).

## Conventions

- pkl format & robot asset paths: see `~/code/robodance/CLAUDE.md` (root_pos Nx3,
  root_rot Nx4 xyzw, dof_pos = MJCF qpos[7:], 30 fps; models under GMR assets, most
  need cwd = model dir for relative includes; MUJOCO_GL=egl for rendering — metrics
  need no rendering).
- Every result run writes a timestamped json + the exact config into `results/`.
- Envs: gmr python `/home/xinmiao/.conda/envs/gmr/bin/python` for MuJoCo metrics;
  cuRobo will get its own env later (do NOT install into gmr).

## Caveats to remember

- Self-collision counts depend on each MJCF's collision geoms/masks — a robot
  reporting 0 may simply have self-collision disabled in its model; check
  `has_selfcollision_pairs` in the metrics output before comparing.
- Self-collision counts have no adjacent-link filtering, AND MuJoCo only
  auto-excludes direct parent/child body pairs — a two-hop pair (e.g.
  grandparent/grandchild in the kinematic tree) with tightly-sized collision
  primitives and no explicit `<contact><exclude>` entry can report a
  near-permanent "self-collision" that's really just adjacent-link geometry
  touching by design. Confirmed root cause of `booster_t1`'s 75-94%
  self-collision on every LAFAN1 sequence (see
  `results/baseline_v0/LAFAN1_SUMMARY.md` §7): its thigh (`Hip_Roll_*`) and
  calf (`Shank_*`) collision capsules are two hops apart and sized flush
  enough to overlap even standing still (100% of recorded contacts for that
  pair are penetrating, mean 6.7mm). Treat booster_t1 selfcoll numbers as
  an MJCF geometry-modeling artifact, not a motion-quality signal, until the
  MJCF gets an `<exclude>` fix or the capsules are resized.
- Foot bodies are auto-detected with a kinematic-tree-based structural
  detector (`metrics.py::detect_feet` / `find_leg_chains` /
  `pick_foot_in_chain`, replacing the old "two lowest-mean-z bodies over the
  clip" heuristic as of 2026-07-21 — see
  `results/baseline_v0/LAFAN1_SUMMARY.md` §5 for the full before/after and
  known residual limits). It walks each MJCF's body tree from the floating
  base, finds the two leg chains by name (`hip`/`leg` keyword, skipping
  decorative `*sphere` markers), and within each chain picks the most
  foot-specific body by name tier (`foot_end` > `foot` > `toe` > `ankle`).
  This is structural (anchored to the verified leg kinematic chain), not a
  per-frame height pick, so a transiently-low non-foot body (a hand during a
  roll, the waist during a kick) can no longer be mistaken for a foot the
  way it could before. Falls back to the old z-height heuristic ONLY if a
  robot's naming doesn't yield exactly two clean leg chains, printing a
  loud `[WARN]` and tagging `foot_detection_method: "fallback_zheight"` in
  the output row — this has not triggered for any of the current 12 robots.
  A geometry-aware sanity check (`estimate_floor_z`/`geom_low_z`, adapted
  from GMR's `prep_web_dance.py` grounding correction) verifies the picked
  foot actually reaches near its own leg's estimated floor height on a
  minimum fraction of frames, recording warnings in
  `foot_sanity_warnings` rather than trusting silently — always check both
  `foot_detection_method` and `foot_sanity_warnings` (not just
  `foot_bodies`) before trusting a skate number. Still name-dependent (a
  13th robot with an unfamiliar naming convention could hit the fallback)
  and the sanity-check floor estimate is an empirical low percentile, not a
  physical guarantee — see LAFAN1_SUMMARY.md §5 for the full limitations
  list.

## Status log (continued)

- 2026-07-21: **B6 baseline complete** (`curobo/baseline_b6_motionretargeter.py`,
  full writeup `results/baseline_v0/B6_SUMMARY.md`, data
  `results/baseline_v0/g1_lafan_{walk1,dance1,fight1}_b6_{ik,mpc}_*.pkl` +
  `b6_metrics_20260721_142210.json`) — the real, measured answer to "why not
  just use cuRobo's own `MotionRetargeter`" flagged by the novelty survey.
  Ran both modes (`use_mpc=False` frame-by-frame warm-started IK,
  `use_mpc=True` short-horizon receding MPC) on G1 for the same 3 LAFAN1
  sequences WP2/the Pareto sweep use, tracking the exact same 5 keypoints
  (`spike_convergence.TOOL_FRAMES`) position-only, targets FK'd through
  cuRobo's own kinematics from the B1 reference pkl. **VERDICT: B6 is
  dominated on every axis, by a wide margin.** Quality: worse than B1 raw
  per-frame IK on skate (+44% to +358%) and dramatically worse on
  self-collision (5-157x worse than B1, up to 86.21% of frames
  self-colliding on walk1-MPC vs B1's 0.55%, DESPITE `self_collision_check=
  True` in every run) — this gives strong end-to-end confirmation of a bug
  the API assessment memo's Appendix only flagged from cost-manager
  introspection (`self_collision` cost not actually registered in a default
  `MotionRetargeterCfg` build); tracking fidelity is 1.5-11.7x worse than
  WP2's own tracking error on the identical 5 keypoints, even though B6 has
  nothing else competing for optimizer budget the way WP2's
  smoothness/selfcoll/contact terms do. **Speed is the most one-sided
  finding**: WP2's whole-clip trajopt (tracking+smoothness+selfcoll+contact,
  ALL active) takes 2.1-2.6s per sequence regardless of length; B6-IK takes
  84-166s, B6-MPC 159-320s — a **30-125x (IK) / 60-155x (MPC) slowdown**
  vs our method, despite optimizing for less. This is the API assessment
  memo's §1 structural finding (NVIDIA's own reference implementation loops
  frame-by-frame in Python because `TrajOptSolver` has no native
  per-frame-varying-target whole-sequence path) now confirmed end-to-end
  with real wall-clock numbers, not just kernel-signature analysis.
  Additional API friction documented for the paper's related-work
  discussion: (1) `solve_pose`'s goal must cover the robot's FULL default
  14-link tool-frame set (`GoalToolPose.reorder_links` requires a superset),
  not just the 5 links we cared about — worked around with explicit
  zero-weight criteria on the other 9, undocumented in the class's own
  usage example; (2) rediscovered (independently, in a different call
  pattern) the SAME `compute_kinematics` output-buffer-aliasing gotcha
  `curobo/null_space_analysis.py` already hit — `.detach()`/`.contiguous()`
  alone do NOT protect a held FK view from a later call silently
  overwriting it; corrupted this script's own internal tracking-error
  diagnostic (inflated IK-mode max error to 3.2-5.2m before the fix) but
  NOT the deliverable pkls or the independent MuJoCo-based `metrics.py`
  numbers, which the corrected cuRobo-side number now matches to <0.01mm
  once fixed (`.detach().clone()`) — see the report for the full "mean was
  fine, max was wildly wrong" lesson. Caveat carried into the writeup:
  `MotionRetargeter`'s API shape (sequential per-frame calls, `dt`-based
  regularization) reads as designed for online/streaming retargeting, not
  offline whole-clip batch optimization — B6 is a fair comparison for "used
  as a drop-in for our problem," but that framing nuance belongs in the
  paper's discussion, not as an excuse to omit the numbers.
- 2026-07-21: **3-robot fleet expansion complete** (unitree_h1 19dof,
  pnd_adam 25dof, unitree_h2 31dof — the DOF-spread picks from
  `notes/fleet_config_audit.md`; full writeup
  `notes/fleet_expand_3robot_report.md`, data `results/fleet_v0/`, new
  cuRobo configs `curobo/robot_configs/*.yml`, pipeline
  `curobo/fleet_expand_3robot.py` + `curobo/fleet_common.py` +
  `curobo/build_robot_config.py` + `curobo/null_space_fleet.py`).
  **3/3 robots working, zero blockers** — `RobotBuilder.fit_collision_spheres()`
  → `compute_collision_matrix()` ran cleanly on all 3 unmodified URDFs/meshes
  (sphere/pair counts 309/19663, 387/40109, 500/81178 — same order of
  magnitude as G1's 400/55414, scaling sensibly with mesh-link count). One
  real engineering gap beyond `RobotBuilder` itself, now solved and reusable:
  none of the 3 URDFs have G1's placeholder floating-base `base_link` body,
  so `MotionRetargeterCfg` has nothing to hang the 6-DOF virtual
  `base_j_x..ztheta` chain off of — fixed by (a) patching a copy of each
  URDF to add the identical empty-`base_link`-fixed-jointed-to-`pelvis`
  structure G1's own URDF has, (b) injecting the same
  `kinematics.extra_links` 6-joint overlay (verbatim from
  `unitree_g1_29dof_retarget.yml`) into the `RobotBuilder` output before
  cspace generation. Joint-order mapping (the task's explicit "same class of
  gotcha as G1" warning) verified per-robot, not assumed: each robot's real
  cuRobo joint order reorders differently from its MJCF `dof_pos` order
  (confirmed, e.g. unitree_h2 puts waist+arms before legs+head, its MJCF
  puts legs+waist+head before arms) — name-based mapping only, cross-checked
  against an INDEPENDENT MuJoCo FK reference
  (`curobo/mujoco_fk_ref_fleet.py` + `curobo/validate_fleet_fk.py`, same
  pattern as the G1 spike): **PASS on all 3, max error 0.001mm**. Also found
  (not assumed from G1): the G1-specific `toe_link`-via-fixed-offset contact
  fix from WP2 round 2 generalizes to a FLEET-WIDE convention — all 3 new
  robots also have a `left/right_foot_end_link` MJCF body that's a fixed
  child of the most-distal actuated foot-chain link, which is exactly the
  body `metrics.py`'s structural foot detector scores for them too (verified
  via direct MuJoCo introspection, not assumed) — made the contact-term
  generalization mechanical rather than requiring per-robot re-discovery.
  **Ran the SAME `pareto_v0` preset as G1, unmodified** (per the task's
  actual generalization question — no re-sweeping) on all 3 robots × the
  project's standard walk1/dance1/fight1 (full-length, 3944-7840 frames,
  23.9s total wall-clock for all 9 runs): jerk (-80% to -89%), root_jerk
  (-82% to -91%), and self-collision (-38% to -85%, where baseline headroom
  exists) gains all replicate G1's magnitude closely; **skate improves MORE
  on every one of the 9 new cells than on G1's own best pareto_v0 result**
  (-21% to -73% vs G1's -6% to -35%), with the same qualitative pattern as
  G1 (fight1 = smallest improvement of the 3 sequences, on all 3 robots).
  **Headline result — null-space projection analysis
  (`curobo/null_space_fleet.py`, same method/verification as
  `curobo/null_space_analysis.py`, FD check PASS on all 9 runs)**: the G1
  91-95% ratio is **NOT a robot-independent constant** — a real,
  DOF-ordered trend across the 4 robots now measured: unitree_h1 (19 DOF)
  mean ratio **0.821** (clearly lowest, non-overlapping with the other 3),
  pnd_adam (25 DOF) **0.891**, unitree_h2 (31 DOF) **0.918**, unitree_g1 (29
  DOF, from `pareto_sweep_g1_report.md`) **0.932** (highest). DOF vs mean
  ratio: Pearson r=0.95 (n=4, directionally clean, not statistically
  definitive) — confirms rather than refutes the task brief's hypothesis
  that lower-DOF robots have less kinematic redundancy and thus less "free"
  null-space room for consistency corrections. Rank/conditioning diagnostics
  clean on all 3 new robots (same as G1 — full row rank at essentially every
  frame), so this is a genuine kinematic effect, not a near-singular-J
  artifact. First real n=4 data point for the paper's planned DOF-vs-
  null-space-ratio morphology regression. Full metrics table, per-robot
  config-build notes (including the one non-blocking sphere-fit fallback
  warning on unitree_h1's smallest decorative link), and the complete
  DOF-trend discussion in the report. Not attempted this session (scoped as
  future work): the remaining 9 fleet robots (tiered in
  `notes/fleet_config_audit.md`), a per-link sphere-fit refit pass to reduce
  protrusion (0.52-0.69 across the 3 new robots' default fits, higher than
  ideal but not blocking), and investigating the tracking-error outlier
  frames driving the 3 new robots' higher `track_max` numbers (same
  unresolved class of issue flagged for G1 in WP2 round 1/2).
- 2026-07-21 (later): **2-more fleet expansion complete** (tienkung 29dof,
  unitree_h1_2 27dof — the "close alternates" picks from
  `notes/fleet_config_audit.md`; full writeup
  `notes/fleet_expand_2more_report.md`, data extends `results/fleet_v0/`, new
  cuRobo configs `curobo/robot_configs/{tienkung,unitree_h1_2}.yml`).
  **2/2 working**, same reusable pipeline as the prior 3, zero code changes
  needed to `fleet_expand_3robot.py`/`run_fleet_v0.py`/`null_space_fleet.py`/
  `benchmark/eval_fleet.py` — only 2 new `fleet_common.py` entries. One real
  NEW gotcha (not seen on the prior 3 robots): tienkung's raw URDF has an
  extra `world` link connected to `pelvis` via `<joint type="floating">`, a
  joint type cuRobo's URDF parser (`parser_urdf.py`) has no handling for at
  all (verified by reading the joint-type dispatch before writing any patch
  code — only fixed/revolute/prismatic covered). Fixed generically: added
  `RobotFleetCfg.strip_link` + `build_robot_config.py::strip_dummy_link()`,
  which removes a named dummy link + any joint referencing it from a parsed
  URDF copy BEFORE the existing base-link patch runs — after stripping,
  tienkung's URDF has a literal `pelvis` root exactly like every other fleet
  robot, so the rest of the pipeline needed zero further changes.
  unitree_h1_2 needed no new handling (literal `pelvis` root already,
  `strip_link=None`, identical to h1/h2/pnd_adam). Joint-order mapping
  cross-checked the same way as always: **independent MuJoCo FK, PASS on
  both, max error 0.000-0.001mm**. Ran the SAME unmodified `pareto_v0` preset
  on walk1/dance1/fight1 (18.2s total wall-clock, 6 runs): skate -19% to
  -71%, jerk -82% to -90%, root_jerk -82% to -91% vs each robot's own B1
  baseline — same magnitude and the same "fight1 = worst-improving sequence"
  qualitative signature as every prior robot, now 5/5. Tracking error
  6.6-11.9mm mean, in-family. **Null-space ratios: tienkung 0.928 (29 DOF,
  0.0033 from G1's own 29-DOF 0.932 — the closest same-DOF cross-robot
  agreement seen yet), unitree_h1_2 0.909 (27 DOF, interpolates cleanly
  between pnd_adam's 25-DOF 0.891 and the 29-DOF cluster).** DOF-vs-ratio
  correlation recomputed at n=6: **Pearson r=0.953** (vs r=0.955 at n=4) —
  essentially unchanged, meaning the 2 new robots (picked as "close
  alternates" per the audit, not cherry-picked for a clean fit) sit almost
  exactly on the trend line the first 4 implied, not just near it. Minor
  non-blocking finding worth flagging for future fleet work: the
  optimization loop's own internal self-collision diagnostic counter
  (`selfcoll_frames_before/after`, NOT the deliverable metric) read
  near-100% for both new robots at iteration 0, traced (not just noted) to a
  single spurious auto-fitted sphere pair per robot with tiny (2-4mm)
  pose-independent penetration that the default `num_samples=2000`
  collision-matrix calibration didn't catch — confirmed via
  `benchmark/eval_fleet.py`'s actual MuJoCo-mesh-based `selfcoll_frame_frac`
  (the real deliverable number) that this is a training-diagnostic artifact
  only (0.0-2.1% there, matching each robot's own B1 baseline range) with
  zero effect on any reported metric; a 10x-`num_samples` recalibration
  attempt to fix the diagnostic itself was killed after >40min with no sign
  of finishing (does not scale) and abandoned as not worth pursuing given the
  real metric is already fine. Fleet now 6/12 robots done (h1, h2, pnd_adam,
  g1, tienkung, h1_2); remaining 6 (agibot_x2, pm01, booster_t1, kuavo,
  noetix_n2, limx_oli) not attempted, tiered in `notes/fleet_config_audit.md`.
- 2026-07-21 (~20:30): **physics-plausibility check + figures + LaTeX
  integration complete** — paper is now a compiling, 3-figure, 6-page draft.
  (1) **Physics check** (`notes/physics_rollout_report.md`,
  `curobo/physics_rollout.py`, `results/physics_v0/`: 12 rollout JSONs +
  summary + 6 mp4s): the project's first + only real `mj_step` physics
  (gravity/contact/actuator dynamics ON) rollout, a direct answer to the
  paper's own "purely kinematic → could be dynamically infeasible" Limitations
  attack. Naive joint-PD tracking of optimized vs. B1 trajectories on
  unitree_g1+unitree_h1 × walk1/dance1/fight1. **Honest result: NULL on fall
  rate** (12/12 cells fall within 1.3–2.8s, both optimized and baseline,
  including plain walking — a non-balance-aware controller can't hold either,
  as expected; fall rate can't discriminate), **modest positive on torque**
  (optimized commands above-rated-limit torque less often than baseline in 5/6
  cells, 22.6% mean reduction in torque-violation frames, consistent with the
  smoothness term). NOT overstated — the false "100%-fall-free" advisor
  framing is the opposite of the data and is nowhere in the paper. (2)
  **3 figures** generated by the `paper-figures` agent, finalized this session
  (`make_figures.py`, script + full provenance/verification in
  `notes/paper_figures_report.md`): Fig1 Pareto over-regularization trap (k=1.0
  dominated on both axes by k=0.05 knee), Fig2 DOF scaling law (y=0.0092x+0.655,
  R²=0.908, r=0.953, p=0.0033, n=6), Fig3 4-panel normalized baseline bars. All
  numbers traced to results/notes files, no fabrication. Two cosmetic label
  fixes applied (Fig2 label overlap near DOF 27–31, Fig3 booster_t1 annotation
  clipped). (3) **LaTeX integration**: all 3 figures inserted into
  `overleaf/main.tex` with number-bearing captions (Fig1 §IV-B, Fig2 in a new
  §IV-D "Morphological scaling law", Fig3 as a `figure*`), physics result added
  (Limitations bullet strengthened + new "Physical plausibility check"
  subsection, verbatim from the report's §6 draft sentences), and the whole
  paper reconciled n=4→n=6 (abstract, intro, §IV null-space table now 6 rows,
  conclusion) to match the figures. Compiles cleanly via `tectonic` (binary in
  the session scratchpad; no system texlive/pdflatex) to **6 pages** (venue
  limit 8, was 5) — only benign under/overfull hbox warnings, no errors, all 3
  figures verified rendering via pdftoppm. NOTE: `paper/draft_v0.md` (the
  markdown scratch draft) still reads n=4 with its old TODO log; `overleaf/
  main.tex` is the live/authoritative artifact and is the one that was updated.

- 2026-07-21 (~20:46): **§4.3 ablation consistency fix — RESOLVED** (draft
  provenance-log TODO #2). The published ablation was run at the pre-sweep
  `k=1.0` default; re-ran it FROM the adopted `pareto_v0`/`k=0.05` operating
  point (`curobo/ablation_v1_g1.py`, reuses `optimize()`/`LossWeights`
  unchanged; base = pareto_v0, zero one of smooth/selfcoll/contact at a time,
  root_smooth left ON as before). 4 presets × 3 seqs (walk1/dance1/fight1) =
  12 runs, 28.0s (curobo env); scored via `benchmark/eval_pareto.py` (gmr
  env, same metric pipeline as the sweep). In-batch `full` re-run reproduced
  the sweep's k=0.05 metrics exactly (determinism confirmed). **All three
  qualitative conclusions HOLD at the lighter operating point, now on all 3
  sequences (was dance1 only):** −smooth explodes joint jerk past the raw-IK
  baseline (dance1 191→3429 vs base 1856; walk1 1466, fight1 2150 — all >
  baseline); −selfcoll erases the self-collision gain back to ~baseline
  (dance1 2.46→7.48% vs base 7.56%; walk1 0.50%, fight1 2.75%); −contact
  worsens skate past the full method AND baseline (dance1 10.15→21.91 vs base
  11.55; walk1 13.80, fight1 27.80). Findings STRENGTHENED, not weakened.
  `overleaf/main.tex` §4.3 ablation paragraph updated with the k=0.05 numbers
  + TODO removed; recompiled via tectonic (exit 0, still 6 pages, only benign
  hbox warnings). Data: `results/ablation_v1/`; report:
  `notes/ablation_v1_report.md`; draft TODO #2 marked RESOLVED.

- 2026-07-23 (PI, direct): **Humanoids 2026 submission package BUILT & VERIFIED**
  at `/home/xinmiao/code/humenoids/` (deadline July 24 EOD PT). Ported the
  compacted double-blind paper from `overleaf/main.tex` (IEEEtran, 9pp) to the
  **official RAS `ieeeconf.cls`** template as `root.tex` (PaperPlaza requires
  main file named root.tex). Fixes/adaptations: `\let\proof\relax` before
  amsthm (ieeeconf predefines \proof); plain `\author{Anonymous Author(s)}`
  (ieeeconf has no \IEEEauthorblockN). **Type-3 font gate (PaperPlaza reject
  trigger): fixed** — matplotlib fig1/2/4 PDFs embedded DejaVu/STIX as Type 3;
  rasterized them to 300-DPI PNG via pdftoppm, removed PDFs (fig0 teaser already
  PNG). Verified: **0 Type-3 fonts, all fonts embedded**. Compacted 9pp→**8pp
  incl refs** (the hard limit) via: dropped fig1 (Pareto scatter; data in
  Table II), dropped Table I (related-work; prose covers it), cleaned printed
  `note` fields in references.bib (were leaking "TODO: verify..." and an
  internal notes/ path into the reference list — unprofessional + bloat),
  \footnotesize bib, trimmed abstract/intro/ablation/baseline prose. **No data
  removed** — all cuts were prose compression or duplicate floats. All-10 LAFAN1
  out-of-sample validation sentence is IN (§ Pareto). Final verify: 8pp, Letter
  (612x792), 0 undefined refs/cites, 0 name leaks in compiled PDF (double-blind
  clean), teaser red circle fixed. Artifact: `humenoids/root.pdf`. Submission
  form text (title + plain-text abstract) + camera-ready TODO list in
  `humenoids/SUBMISSION_INFO.md`. NOTE: references.bib still has 5 placeholder
  author-group names + unverified titles (% TODO markers) — must fix before
  camera-ready, NOT blocking for double-blind submission.

- 2026-07-23 (PI, direct): **Abstract + Introduction rewrite** (user: "明显有
  问题" — confirmed real compaction scars). Abstract: fixed dangling modifier
  ("Via a projection..., the corrections land" — lost its "we show" during
  compaction), removed duplicated "+0.16" stated twice in one sentence,
  dropped t-statistic and the explicit floor formula from the abstract (kept
  in body/Prop 1), restored "of frames" on the 61% self-collision figure,
  restructured into problem → method+speed → generalization → why-cheap →
  where-kinematics-stops → unifying claim. Intro: deleted para-3 opening that
  restated para-1 almost verbatim ("never optimizes more than one frame...");
  collapsed the unreadable 3-question run-on into two clean questions;
  restored "across robots" on the 41–84 cm/s range; deduped contribution 1/2
  endings (both said "where dynamics becomes unavoidable"). SUBMISSION_INFO.md
  plain-text abstract synced to match. Recompiled: still 8pp/Letter, 0 Type-3,
  0 undefined refs, 0 overfull, 0 name leaks. Pages 1–2 visually re-verified.

- 2026-07-23 (PI, direct): **Three-lens pre-submission review + central fix pass**
  on humenoids/root.tex (adversarial numbers / language / compliance, ~70
  findings). Data fixes (all verified vs results/): abstract overclaim ->
  "smoothness+selfcoll 10/10, skate 9/10"; p<1e-10 -> p~=1e-10 (x3, measured
  1.4e-10); all-10 range -73%->-55%; intro 41-84 -> 46-84; oracle 0.1-3.2% ->
  0.1-5.7%; oracle jerk labeled RMS (1856-vs-4311 explained); 33-cell
  self-collision overclaim -> "improves wherever baseline has headroom",
  -71->-73; rho range corrected; 7840->8194; 0.96->0.95; oracle headline scoped
  "on dynamic sequences" 34-56->34-42 (consistent w/ Fig3); Fig3 caption H1-walk1
  omission rationale fixed + hatching explained; Table II bolding rule stated.
  Language: dangling modifiers (intro, multi-robot), competitive-with, orphaned
  "flagged throughout", B5 gerund, rollout-cells wording, double negative,
  internal jargon (round-2/spike/gotchas), UK->US, dashes, headings, B2/B4
  numbering note, keypoint caveat at definition. Compliance: identity comment
  BLOCKER removed from root.tex; **Times fonts fixed** (ieeeconf ptm silently
  fell back to Latin Modern under tectonic/XeTeX -> newtxtext+newtxmath =
  TeXGyreTermes, fixes underscore glyph defect too); Table III resizebox
  retuned (\small base, effective ~8pt, was ~7pt); unused fig1 png removed;
  template zips/SUBMISSION_INFO quarantined to humenoids/_local/ (upload set:
  root.pdf or tex+cls+bst+bib+figures only). Verified after all fixes: 8pp
  Letter, 0 Type-3, 0 overfull, 0 undefined, 0 leaks; pages 1/4/6/7/8
  re-rendered. PENDING: real bib authors (agent fetching from arXiv) to replace
  "{KDMR Authors}" etc + brace-protect acronyms.

- 2026-07-23 (PI, direct): **references.bib fully verified & replaced** (agent
  fetched arXiv export API / dblp): all 5 placeholder entries had wrong or
  partly-wrong titles; SPARK had 4 wrong author first names (Hanwen Wang /
  Qiayuan Liao / Bike Zhang / Kunzhao Ren); GMR real title "Retargeting
  Matters: ..." first author Araujo, ICRA'26 confirmed; ReActor = Disney,
  SIGGRAPH'26; cuRobo = ICRA'23 pp.8112-8119; LAFAN1 + DOI. Prose fallout
  fixed: "KDMR" acronym doesn't exist in the cited paper -> "Zhang et al." /
  "kinodynamic pipelines"; cuRoboV2 "B-spline" descriptor dropped (real title
  is distance-fields). Final verify: 8pp Letter, 0 Type-3, 0 overfull, 0
  undefined, 0 leaks, 0 placeholder authors, Times faces confirmed. Submission
  artifact: /home/xinmiao/code/humenoids/root.pdf; upload manifest + abstract
  in humenoids/_local/SUBMISSION_INFO.md (do NOT upload _local/).

- 2026-07-23 (PI, direct): **Page-8 fill + style-reference**. User noted p8 was
  ~3/4-column empty; pulled back from the cut/arXiv content: (1) related-work
  positioning table restored (now Table I, "Zhang et al." row per bib fix),
  (2) NEW slim per-robot null-space table (Table III: 12 robots x
  DOF/Observed/Floor/Excess, from arXiv App. B tab:floor_full, MC/median
  columns dropped) — replaces the "omitted for space" hedge and lands next to
  Fig 2+Finding 1 on p5. (3) Six-step experiments roadmap paragraph added at
  top of Sec. IV (imitating Humanoids'25 best-oral finalist style). Still
  EXACTLY 8pp, 0 overfull/Type-3/undefined/leaks; p8 refs now end near column
  bottom. Style reference fetched by agent: Taouil et al. "Physically
  Consistent Humanoid Loco-Manipulation using Latent Diffusion Models"
  (Humanoids 2025 Best Oral finalist, SIM-ONLY — key precedent for our
  sim-only submission), PDF + Chinese style notes at
  humenoids/_local/reference_paper_*. Takeaways applied: roadmap (done);
  camera-ready idea: enlarge Fig 4 to half-page hero like finalist's layout.

- 2026-07-24 (content-enrichment agent): **Citations + finding-style titles +
  URDF-pitfall fill on humenoids/root.tex**. (1) References grown 9->14, all
  cited (was 8 cited + nmr2026 orphaned): added AMASS (Mahmood et al., ICCV'19;
  title/authors verified via arXiv abs 1904.03278, venue via dblp record
  MahmoodGTPB19 — page numbers omitted, sources conflicted), MuJoCo (Todorov/
  Erez/Tassa, IROS'12 pp.5026-5033, verified via dblp TodorovET12), Adam
  (Kingma & Ba, ICLR'15, verified via arXiv abs 1412.6980 "Published as a
  conference paper at the 3rd ICLR"), H2O + OmniH2O (He et al. 2024, arXiv
  2403.04436 / 2406.08858; abs pages state no venue so cited as arXiv @misc —
  no fabricated venues). Cite points: H2O/OmniH2O at intro "whole-body
  teleoperation"; nmr2026 via new one-clause learned-retargeting mention in
  Related Work; Adam at "plain Adam" (Method); MuJoCo at first FK-reference
  use (IV-C); AMASS at the cross-dataset replication paragraph (IV-D). mink
  not mentioned in root.tex -> skipped per brief. All acronyms brace-protected;
  render-verified in refs list. (2) Sec-IV subsection titles converted to
  claim-style per the Humanoids'25 finalist pattern: IV-B "Pareto frontier
  (Unitree G1)" -> "A single swept operating point beats hand-tuning"; IV-C
  "Multi-robot generalization" -> "One preset transfers to all 12 robots";
  IV-F "Baseline comparison" -> "No baseline matches the joint optimization";
  all three verified one-line in the 2-col render; roadmap paragraph uses
  letters (IV-A..IV-F) so no name references broke. (3) Page-8 fill: replaced
  IV-C's "(details omitted for space)" hedge with the three concrete URDF-
  toolchain pitfalls pulled from overleaf_arxiv/main.tex (tienkung floating
  root joint; pm01/limx_oli tilted revolute axes split into aligned+fixed
  compensating joints, FK-exact; MJCF->URDF conversion) — no stale numbers
  imported (arXiv's -71% NOT re-imported; root.tex keeps corrected -73%).
  Oracle-validation + null-space sensitivity candidates were already present
  in root.tex, skipped. Final gates ALL PASS: exactly 8pp Letter, 0 Type-3
  fonts, 0 overfull, 0 undefined refs/citations, 0 identity leaks (junyuan/
  gmail/xinmiao/dancefleet grep clean), Anonymous Author(s) intact; refs end
  near p8 column bottom. figures/, _local/, overleaf*/ untouched.

- 2026-07-24 (PI, direct): **Caption surgery + reference-paper conformance
  (final polish)**. PI read the Humanoids'25 best-oral finalist PDF directly:
  its fig captions are one-liners, table captions short titles w/ notes below,
  27 refs. Fixed user-flagged "weird captions": ieeeconf renders table
  captions in SMALL CAPS — our long math-laden captions looked broken. Six
  captions rewritten (teaser 15->9 lines, Fig2 11->6, Fig3 12->6; table
  captions to short titles, math defs moved to body which already had them).
  Enrichment agent (quality-gated): refs 9->14 all primary-source-verified
  (AMASS/MuJoCo/Adam/H2O/OmniH2O added — we USED AMASS/MuJoCo/Adam uncited;
  orphan nmr2026 now cited via learned-retargeting clause), finding-style
  subsection titles (IV-B "A single swept operating point beats hand-tuning",
  IV-C "One preset transfers to all 12 robots", IV-F "No baseline matches the
  joint optimization"), URDF-pitfall details restored from arXiv version
  (stale numbers explicitly NOT imported). FINAL: exactly 8pp Letter, 0
  Type-3, 0 overfull, 0 undefined, 0 leaks, 14 refs ending flush at p8 column
  bottom. PI visually verified p1/5/6/8. root.pdf IS the submission artifact;
  deadline today July 24 EOD PT.

## 2026-07-24 readability pass (all sections after Abstract/Intro rewrite)
- Applied best-oral-finalist style (topic-sentence-first, one idea/sentence,
  signposting) to Related Work, Method, Experiments IV-A..IV-F, Limitations,
  Conclusion; Abstract/Intro untouched. All numbers/tables/captions frozen.
- Key changes: RW SPARK para de-duped vs intro P2 (param-burden now a pointer);
  Method opens with "To repair these artifacts without dynamics..." signpost;
  Experiments roadmap paragraph moved to section start; IV-A retitled
  "Per-frame IK leaves large, morphology-dominated artifacts" (keeps 94%
  mesh-defect + Spearman as first-mention; fixed "11.21 ours" -> "for B1");
  pareto_v0 now named at first body use in IV-B; forward ref to null-space
  floor now points at Sec IV-D; Conclusion split into 2 paragraphs; "(FK)"
  defined at first use.
- Gates re-verified after every section: 8 pages exactly, 0 overfull, 0
  Type-3, 0 undefined refs, 0 identity leaks, Anonymous Author(s) intact;
  pages 1-8 visually checked (floats sane, no orphan headings). One transient
  9-page state during IV-B was paid back by the Conclusion tightening.

- 2026-07-24 (PI + agent): **Abstract/Intro rewrite + full-paper readability
  pass** (user: "写的太烂了 都不知道在干什么"). PI rewrote Abstract (5-move
  spine: problem -> "This paper asks how much of that damage can be repaired
  without dynamics -- and why the repair is so cheap" -> method 1-sentence ->
  Finding 1 -> Finding 2 + one-quantity closing) and Intro (3 paragraphs:
  problem+evidence / what-we-do+why-purely-kinematic / "Our main contribution
  is not the optimizer but an explanation of why it works and where it must
  stop"); contribution 1 cut 12->6 lines; intro de-duplicated vs IV-A
  (Spearman + 94%-defect details now first-mentioned in IV-A). Readability
  agent then applied same standard to ALL other sections: topic sentences
  first, run-ons split, SPARK para de-duped vs intro, pareto_v0 first-use
  fixed, forward-ref to floor annotated "(derived in Sec. IV-D)", IV-A
  retitled to finding-style, real ambiguity fixed (11.21 cm/s was B1's not
  "ours" -> "for B1 vs. for B5"), Conclusion split to 2 paras + de-duped vs
  abstract. FINAL: exactly 8pp, 0 Type-3/overfull/undefined/leaks, all pages
  visually verified. root.pdf ready; DEADLINE TODAY July 24 EOD PT.

- 2026-07-24 (PI + agent): **Fig 3 + Fig 1 both redesigned** (user: Fig 3
  "画的很烂让人看不懂", Fig 1 also). Fig 3 redrawn BY PI (root cause was PI's
  own earlier spec): (a) 3 mixed-quantity rows -> 2 honest rows (Artifact
  cleanup vs Dynamics repair) sharing axis "fraction lying in ker J";
  background half-tints teach the axis (left=coupled/costs fidelity,
  right=free/invisible to tracking); (b) full-height hatched "ZMP quarantined"
  bars (read as 100% values!) -> small "n/a" + footnote; "half the gain" label
  moved clear of bars; titles now state claims. Caption synced (hatched
  wording removed). Fig 1 teaser redesigned by figure agent (stalled at final
  report but work COMPLETE on disk, verified rerunnable): strict grid w/
  renderer-measured alignment, 3 font sizes / 2 greys, aligned 4-card metric
  row, parallel RMS legend, Okabe-Ito green consistent w/ Fig 3, ring labels
  haloed; numbers + red circle FROZEN (verified unchanged); 2148x975.
  Both synced to humenoids + overleaf_arxiv figures. Gates after recompile:
  8pp, 0 Type-3/overfull/undefined/leaks. p1 + p7 visually verified.
