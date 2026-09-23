# dancefleet paper — Overleaf source

Target venue: **IEEE-RAS Humanoids 2026** (Santa Clara, Dec 2026).

## Build

```bash
# tectonic (self-contained; not on PATH in the dev env)
tectonic -X compile main.tex
```

Produces `main.pdf`. Only cosmetic underfull \hbox/\vbox warnings are expected.

## ⚠️ DOUBLE-ANONYMOUS SUBMISSION — current state

The Humanoids CFP requires **double-anonymous** review: "Author names and
affiliations must be redacted from the submitted PDF." The current `main.tex`
is **anonymized** and ready to submit. The rendered PDF shows only:

> Anonymous Author(s)
> Paper under double-anonymous review
> Affiliation and contact redacted for submission

Page-1 render was verified (pdftoppm + pdftotext) to contain **no** author
name, email, or affiliation.

### What was redacted / what to restore for camera-ready

Everything real is **commented, not deleted**, so de-anonymizing is a one-line
uncomment. To produce the **camera-ready** (non-anonymous) PDF:

1. **Author block** — `overleaf/main.tex`, the `\author{...}` block right after
   `\title{...}` (currently near lines 32–40):
   - Delete (or comment) the anonymous block:
     `\author{\IEEEauthorblockN{Anonymous Author(s)} ...}`
   - Uncomment the real block on the line above it:
     `% \author{\IEEEauthorblockN{Junyuan Fang}\IEEEauthorblockA{...}}`
   - Fill in the real affiliation (still marked `TBD Affiliation`).

That is the **only** change required to de-anonymize — the paper carries no
acknowledgements, funding lines, `\thanks`, GitHub/personal URLs, or
identity-revealing self-citations in the rendered text, so nothing else needs
restoring.

### Anonymization audit (for the record)

- **No acknowledgements / funding / grant lines** exist in the paper — nothing
  to comment out.
- **No author-identifying URLs, GitHub links, or personal repos** appear in the
  body text.
- **No self-citations**: all 8 cited works (SPARK, KDMR, GMR, Human2Humanoid,
  ReActor, cuRoboV2, cuRobo, LAFAN1) are external; the author's own upstream
  pipeline ("robodance") is not cited. No "in our prior work [X]" phrasing.
- **Internal project names** ("dancefleet") appear only in LaTeX **comments**
  (`main.tex` line 1, `references.bib` line 1), which never render into the PDF.
  Left as-is; harmless. They must not be moved into body text.
- `references.bib` entries still carry `% TODO: verify bibtex entry` markers —
  re-check author lists / titles against the live arXiv pages before
  camera-ready (unrelated to anonymization).
