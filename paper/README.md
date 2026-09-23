# Retargeting Artifacts Live in the Task Null Space: Why Kinematic Cleanup Is (Almost) Free

Paper material for the robodance / dancefleet project. Submitted to IEEE-RAS Humanoids 2026
(main track, double-anonymous, deadline 2026-07-24, conference Dec 6-9 2026, Santa Clara).

| Folder | What | Class | Pages |
|---|---|---|---|
| `humanoids2026_submission/` | **the submitted version**: `root.tex`, `references.bib`, `ieeeconf.cls`, `IEEEtran.bst`, `figures/`, `root.pdf`. Author block anonymised. `_local/` holds the submission checklist and reference-paper notes (not uploaded to PaperPlaza). | ieeeconf (RAS PaperPlaza) | 8 incl. refs |
| `arxiv_full/` | de-anonymised full version with Appendices A-F (floor proof, per-robot tables, oracle methodology, metric definitions, weight sweep). Source-of-truth superset. | IEEEtran | 17 |
| `workshop_draft/` | earlier workshop-track draft the submission was cut from | IEEEtran | ~10 |
| `figures_and_draft/` | figure masters (fig0 teaser, fig1 pareto, fig2 null-space floor / morphology scaling, fig3 baselines, fig4 kinematic ceiling) and the first markdown draft | | |

Build (any folder):

```bash
tectonic root.tex        # or: pdflatex root && bibtex root && pdflatex root && pdflatex root
```

Figures are regenerated from `../experiments/curobo/make_fig*.py` on the JSON in
`../experiments/results/`.

## Camera-ready TODO (from `_local/SUBMISSION_INFO.md`)

- Restore the real author line in `root.tex`.
- Verify the five placeholder-author entries in `references.bib` marked `% TODO`.
