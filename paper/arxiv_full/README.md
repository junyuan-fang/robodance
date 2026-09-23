# dancefleet paper — arXiv FULL VERSION (author-attributed, with appendices)

This is the **public, author-attributed arXiv version** of the dancefleet paper.
It is the **source-of-truth superset**: the full body of the paper (identical in
substance to the compact submission) **plus** appendices A–F that promote the
deep material out of the project notes into proper, self-contained sections. It
has **no page limit** and currently compiles to **17 pages** (body ~10pp, refs,
then appendices A–F).

## Relationship to the anonymous Humanoids version (`../overleaf/`)

| | `../overleaf/` | `overleaf_arxiv/` (this dir) |
|---|---|---|
| Audience | IEEE-RAS Humanoids 2026 (double-anonymous review) | public arXiv |
| Author block | `Anonymous Author(s)` (redacted) | **Junyuan Fang** + email + affiliation-TBD |
| Length | compact (8-page hard limit target; see `notes/humanoids_submission_plan.md`) | full, no limit — **body + Appendices A–F** |
| Body content | the paper body | **same body, de-anonymized** (additive appendices only) |

The compact 8-page anonymous Humanoids version is **cut from** this full version.
**Do not edit `../overleaf/` from here** — the two are kept separate on purpose.
When the body changes, change it here first (source of truth), then re-cut the
compact version.

### What de-anonymization changed vs `../overleaf/`
1. **Header comment** (`main.tex` top) — reframed from "workshop paper" to
   "arXiv FULL VERSION".
2. **Author block** — the anonymous `\author{Anonymous Author(s)}` block was
   replaced with the real block:
   `\author{\IEEEauthorblockN{Junyuan Fang}\IEEEauthorblockA{Independent
   Researcher\\ Affiliation TBD\\ fangjunyuan1@gmail.com}}`.
   The email is included because arXiv is public.
3. **Appendices A–F added** before the bibliography (see below). Nothing in the
   body prose or numbers was otherwise altered.

## ⚠️ AFFILIATION TODO

The author affiliation is still a placeholder: **"Independent Researcher /
Affiliation TBD"** in the `\author{...}` block (search `main.tex` for
`Affiliation TBD` and the `% TODO(affiliation)` comment). Fill in the real
affiliation before posting to arXiv. This is the only content TODO in the author
metadata.

## ✅ references.bib — RESOLVED 2026-08-04

`references.bib` was replaced with the primary-source-verified version from
`../../humenoids/references.bib` (verified 2026-07-23 against the arXiv export
API / dblp / publisher records). All five `{XXX Authors}` placeholder groups and
the wrong titles are gone; the file now has 14 entries (13 cited here — the
extra `nmr2026` is cited only in the compact `humenoids/root.tex`). The old
placeholder file is backed up in this session's scratchpad as
`references_arxiv_OLD.bib`.

Prose fallout from the bib fix was applied to `main.tex` at the same time, to
match `humenoids/root.tex`:

- **"KDMR" is not a real acronym** — the cited paper (arXiv 2603.09956) has no
  such name. Three occurrences replaced: Related Work → "Zhang et al.", the
  Table-I row → "Zhang et al.", and Limitations "Unlike SPARK/KDMR" → "Unlike
  kinodynamic pipelines~\cite{spark2026,kdmr2026}".
- **cuRoboV2 is not a "B-spline" optimizer** — its real title is about
  depth-fused distance fields; the descriptor was dropped.
- **Added the five missing citations** that this version *used but never cited*:
  Adam (Method), MuJoCo (FK cross-check §IV-C), AMASS (cross-dataset §IV-D),
  H2O + OmniH2O (intro, whole-body teleoperation).

Recompiled clean: **17 pages**, 0 errors, 0 undefined refs/citations, only
cosmetic underfull-hbox warnings. Reference list and all four prose fixes were
render-verified in the PDF via `pdftotext`.

## Appendices (A–F) — what was promoted, and its source note

Every appendix number traces to a `notes/` or `results/` file (annotated inline
in each appendix). Where a required number was **not** available in the notes, a
`% TODO` was left rather than inventing one — see "Provenance gaps" below.

- **App. A — Full derivation of the random-correction null-space floor.** Expands
  Prop. 1: the trace/expectation identity, the Beta$(\tfrac{d-m}{2},\tfrac{m}{2})$
  concentration argument, the $O(1/d)$ Jensen gap and its Monte-Carlo
  confirmation, the rank-verification (effective rank 15.00 at every frame), and
  the isotropic-units invariance discussion.
  Source: `notes/nullspace_floor_report.md`.
- **App. B — Full per-robot results.** The complete 12-robot LAFAN1 null-space
  table (DOF, tracked keypoint, observed, analytic + MC floor, excess,
  $\lVert\Delta q\rVert$ median); the full 12-robot × 3-sequence LAFAN1 artifact
  reduction table (skate/jerk/root-jerk/self-collision Δ% vs. B1); and the
  12-robot AMASS/ACCAD per-robot table.
  Sources: `notes/nullspace_floor_report.md`,
  `notes/fleet_expand_{3robot,2more,final6}_report.md`,
  `notes/pareto_sweep_g1_report.md`, `notes/amass_generalization_report.md`.
- **App. C — Kinodynamic oracle methodology.** Contact-model-free friction-cone
  + point-mass-ZMP formulation, `mj_inverse` gravity-comp validation, the
  quarantine reasoning (leg torques, H1 ZMP), the Phase-1 feasibility suite,
  the oracle re-solve objective/weights, and the per-cell mechanism table.
  Source: `notes/kinodynamic_oracle_report.md` (Phase 1 + Phase 2).
- **App. D — Metric definitions & implementation.** Foot-skate definition, the
  kinematic-tree foot detector (`find_leg_chains`/`pick_foot_in_chain`),
  self-collision counting + the booster_t1 collision-geometry root cause, and the
  tracking-error metric (fidelity-to-B1 scoping).
  Sources: `results/baseline_v0/LAFAN1_SUMMARY.md` §5/§7,
  `notes/tracking_error_metric.md`.
- **App. E — Full weight sweep & ablation data.** The complete 8-point ×
  3-sequence Pareto sweep table, the per-sequence null-space detail table, and
  the full −collision/−smoothness/−contact ablation numbers.
  Sources: `notes/pareto_sweep_g1_report.md`, `notes/ablation_v1_report.md`.
- **App. F — Implementation: cuRobo as a kernel library.** Why native
  `TrajOptSolver` doesn't fit (goal-reaching, CUDA-kernel-level evidence), the
  batched-FK + `SelfCollisionDistance` kernel-reuse outer loop, whole-clip
  convergence, and the reusable quaternion/joint-order/buffer gotchas.
  Source: `notes/curobo_api_assessment.md`, `notes/curobo_convergence_spike.md`.

## Build

```bash
# tectonic (self-contained; not on PATH in the dev env — lives in the session scratchpad)
tectonic -X compile main.tex
```

Produces `main.pdf` (17 pages). Only cosmetic underfull `\hbox`/`\vbox` warnings
and one 8.5 pt overfull-hbox (a table caption) are expected; no errors, no
undefined references or citations. Figures are shared identically with
`../overleaf/` (`figures/fig{0,1,2,3,4}_*`).

## Provenance gaps (`% TODO`)

None in the appendix data: every appendix table/number was available in the
notes/results files and is cited to its source; no `% TODO` placeholders for
missing data were needed. The only outstanding `% TODO`s are the **author
affiliation** (above) and the inherited `references.bib` bibtex-verification
markers.
