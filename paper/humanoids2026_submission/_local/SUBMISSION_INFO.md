# Humanoids 2026 submission — ready-to-upload package

> **NOTE (do not upload this file):** this file contains the real author identity.
> Upload set for papercept: `root.pdf` (or for source upload: `root.tex`,
> `ieeeconf.cls`, `IEEEtran.bst`, `references.bib`, `figures/*.png` ONLY —
> nothing from `_local/`). The paper is typeset in Times (newtx) per IEEE style.


**Deadline:** July 24, 2026, EOD Pacific.  **Conference:** Dec 6–9, 2026, Santa Clara.
**Limit:** 8 pages **including** references.  **Review:** double-anonymous.

## The artifact to upload
`root.pdf` (8 pages, US Letter, 0 Type-3 fonts, all fonts embedded, double-blind).
Verified compliant with PaperPlaza's font/page checks.

- If PaperPlaza asks for the **PDF**: upload `root.pdf`.
- If PaperPlaza uses its **built-in TeX→PDF compiler**: the main source is
  `root.tex` (named as required), with `ieeeconf.cls`, `references.bib`,
  `IEEEtran.bst`, and `figures/` all in this folder.

## Paste into the papercept submission form

**Title:**
Retargeting Artifacts Live in the Task Null Space: Why Kinematic Cleanup Is (Almost) Free

**Abstract (plain text):**
Retargeting human motion to humanoid robots via per-frame inverse kinematics (IK) is fast but physically naive: on a 12-robot, 10-sequence LAFAN1 benchmark, per-frame IK alone produces foot skate up to 84 cm/s, joint jerk above 1800 rad/s^3, and self-collision in up to 61% of frames. We study the resulting fidelity-vs-physical-consistency trade-off in purely kinematic (no inverse-dynamics stage) whole-sequence trajectory optimization: warm-started from per-frame IK, driven by a 4-term loss (tracking + smoothness + self-collision + contact), and solved in 1.5-2.6 s per sequence with cuRobo's batched differentiable-FK and self-collision CUDA kernels -- 30-155x faster than cuRobo's own native retargeter, and competitive with or better than four baselines on every measured artifact axis. A systematic weight sweep on Unitree G1 finds a single operating point that, frozen and applied out-of-sample, improves smoothness and self-collision on all ten LAFAN1 sequences and foot skate on nine of ten, replicating on a second, out-of-distribution dataset (AMASS/ACCAD). Projecting the optimizer's corrections onto the null space of the tracking Jacobian explains why this cleanup is so cheap: across 12 robots (18-31 DOF), 80-93% of the correction lies in the tracking null space, on average 0.16 above the floor a random correction of the same dimension would achieve (p~1e-10) -- a measured optimizer property, not a dimensional artifact. The same lens locates where kinematics stops: on dynamic sequences, a kinodynamic oracle upper bound shows the kinematic method already captures 59-95% of the achievable friction-cone feasibility (34-42% of balance) for free, while the residual dynamics correction lies only ~2% in that null space -- tracking-coupled, closable only by trading fidelity. One null-space characterization thus explains both why physical-consistency cleanup is nearly free and where dynamics becomes unavoidable.

## Must-fix BEFORE camera-ready (NOT needed for the double-blind submission now)
- Real author name/affiliation: uncomment the real `\author{}` line (root.tex line ~33), delete the Anonymous block.
- references.bib: 5 entries use placeholder author group names ({KDMR Authors}, etc.) and some titles/author lists are not yet verified against the live arXiv pages — see the `% TODO` comments in references.bib. Verify all before camera-ready.

## Full/extended version
The de-anonymized 17-page arXiv version (with Appendices A–F: full floor proof,
per-robot tables, oracle methodology, metric definitions, weight sweep) is at
`/home/xinmiao/code/dancefleet/overleaf_arxiv/`. Decide arXiv-posting timing
relative to double-blind review.
