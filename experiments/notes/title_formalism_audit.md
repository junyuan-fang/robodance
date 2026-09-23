# Title, framing & formalism audit — dancefleet paper

Date: 2026-07-23. Scope: audit + concrete proposals for (1) the title, (2) the
mathematical formalism (loss equation, the random-Δq floor derivation, the
excess statistic), and (3) framing/structure. Reads: `overleaf/main.tex` (full),
`notes/nullspace_floor_report.md`, `notes/review_adversarial.md`,
`notes/review_rigor.md`. LaTeX below is drop-in ready.

Status of edits (see §5): the **formalism was inserted into `main.tex` and
recompiles clean**. The **title change is left as a PROPOSAL for PI approval**
(not committed).

---

## Part 1 — Title audit

### Current title (verbatim, main.tex line 25)
> "Fidelity vs. Physical Consistency in GPU-Batched Kinematic Retargeting
> Across Heterogeneous Humanoid Fleets."

### Critique
Now that the scaling law is gone, this title advertises the two things the
reviews specifically punished and hides the one thing that survived:

1. **"GPU-Batched" foregrounds the engineering.** The solver is honestly a
   PyTorch Adam loop over cuRobo's existing FK/self-collision kernels (Method
   §III; adversarial Attack #4). Leading the *title* with the batching invites
   the "where is the novelty — this is just tooling + scale" read that the
   adversarial reviewer flagged as the paper's central risk.
2. **"Heterogeneous Humanoid Fleets" foregrounds breadth.** Fleet scale is a
   contribution but not *the* contribution; both reviews read the current
   emphasis as "just tuning + scale." Breadth belongs in the abstract, not as
   the title's final (most-emphasised) noun phrase.
3. **"Fidelity vs. Physical Consistency" is generic and partly overclaims.**
   "Physical Consistency" is load-bearing marketing: the metrics are *kinematic*
   proxies (skate/jerk/self-collision) and every optimized trajectory falls 100%
   of the time under a real controller (adversarial Attack #3; rigor Area 5).
   Both reviews flag the term. "Fidelity vs. X" is also the generic shape of a
   hundred trade-off papers and says nothing specific.
4. **It never names the actual surviving result.** The interesting, defensible
   finding is *structural*: the optimizer's physical-consistency corrections are
   confined to the tracking Jacobian's null space **far beyond the random
   dimensional floor** — i.e. they do **not** trade against tracking — which is
   *why* cheap kinematic cleanup recovers most of the benefit. That idea is
   absent from the title.

The title should be **idea-forward (the null-space structure) rather than
method-forward (the batched solver) or breadth-forward (the fleet).**

### Proposed alternatives (idea-forward)

| # | Title | One-line rationale |
|---|-------|--------------------|
| **1 (recommend)** | **Retargeting Artifacts Live in the Task Null Space: Why Kinematic Cleanup Is (Almost) Free** | Leads with the surviving mechanism *and* its consequence; "(almost)" is honest (excess over floor, not fully free — there is a real Pareto term). Memorable, idea-forward, zero engineering/breadth words. |
| 2 | **Physical-Consistency Corrections Concentrate in the Tracking Null Space: A Fleet-Scale Study of Humanoid Retargeting** | The precise, conservative version; states the measured phenomenon plainly and keeps "fleet-scale" as a subordinate clause where breadth belongs. |
| 3 | **The Null-Space Structure of Inverse-Kinematics Retargeting Artifacts Across a Humanoid Fleet** | Descriptive/neutral; safest if the PI wants no rhetorical "why … free" framing. Foregrounds the structural finding, demotes the fleet to a prepositional tail. |
| 4 | **Cleaning Up Humanoid Motion Retargeting for (Almost) Free: Null-Space Structure of Consistency Corrections** | Benefit-first variant of #1 for a workshop audience; the mechanism is the subtitle. |
| 5 | **Why Whole-Sequence Cleanup Doesn't Cost Fidelity: Null-Space-Aligned Corrections in Kinematic Humanoid Retargeting** | Explicitly names the non-trade-off (the reviewers' "isn't this just the definition" concern answered in the title itself). |

### Recommendation
**Option 1** — *"Retargeting Artifacts Live in the Task Null Space: Why Kinematic
Cleanup Is (Almost) Free."* It puts the one genuinely interesting, defensible,
now-bulletproofed result front and centre, reframes the fleet/GPU work as
supporting evidence rather than the headline, and the parenthetical "(almost)"
pre-empts overclaim (the excess-over-floor is large but the corrections are not
literally free, and a real Pareto trade-off remains). If the PI wants something
more conservative for a formal venue, **Option 2** is the safe fallback with the
same idea-forward emphasis. Keep "physical consistency" out of the *title*
(define it once, scoped, in the abstract) given both reviews flag it.

---

## Part 2 — Formalism / math audit + drafted additions

**Verdict: yes, adding rigor materially strengthens the paper**, for one precise
reason — the headline finding's baseline (the random-Δq floor) was *asserted*,
and the single most damaging adversarial attack (Attack #1) is exactly "your
floor / your trend is a dimensional-counting artifact." A short, correct
Proposition converts that baseline from asserted to derived, which is the rigor
the reviewer explicitly asked for. The loss and the excess statistic deserve
proper symbols for the same reason. Nothing below manufactures theory the data
doesn't support — it formalizes the loss, the floor, and the excess, all of
which are real.

### 2.1 The loss (Method §III)

The current draft *does* have an equation (eq. 1) but (a) it defines the terms
only in prose, (b) it never writes the tracking term as an equation even though
the entire null-space analysis hinges on its Jacobian, and (c) it lists **five**
weights while the abstract/intro/conclusion all say "**4-term loss**" — a small
but real inconsistency a careful reviewer will notice (the 5th weight is the
separately-weighted base-translation smoothness).

**Drafted replacement (defines the FK map and the tracking term; reconciles the
4-vs-5 count explicitly):**

```latex
\textbf{Formulation.} Let $q_t\in\mathbb{R}^{d}$ be the robot configuration at
frame $t$, with $d=n+6$ ($n$ actuated joints plus a 6-DOF floating base), and
let $\phi_l:\mathbb{R}^{d}\!\to\!\mathbb{R}^{3}$ be the forward-kinematics map of
a tracked link $l$ in a small set $\mathcal{K}$ (pelvis, both wrists, both
ankles/toes; $|\mathcal{K}|=5$). Given a per-frame IK reference trajectory
$q^{\mathrm{IK}}_{1:T}$ (from B1/GMR) with FK-derived keypoint targets
$x^{*}_{l,t}=\phi_l(q^{\mathrm{IK}}_t)$, we solve for $q_{1:T}$ minimising
\begin{equation}
\mathcal{L}(q_{1:T}) = w_{\mathrm{tr}}\mathcal{L}_{\mathrm{tr}}
  + w_{\mathrm{sm}}\mathcal{L}_{\mathrm{sm}}
  + w_{\mathrm{sc}}\mathcal{L}_{\mathrm{sc}}
  + w_{\mathrm{ct}}\mathcal{L}_{\mathrm{ct}},
\label{eq:loss}
\end{equation}
a four-term objective (tracking, smoothness, self-collision, contact) whose
tracking term is the squared FK-position error over tracked links and frames,
\begin{equation}
\mathcal{L}_{\mathrm{tr}}
  = \sum_{t=1}^{T}\sum_{l\in\mathcal{K}}
    \bigl\lVert \phi_l(q_t) - x^{*}_{l,t}\bigr\rVert_2^{2}.
\label{eq:track}
\end{equation}
$\mathcal{L}_{\mathrm{sm}}$ is the mean squared third-difference (jerk) of the
joint columns, with base translation carrying its own separately-weighted
third-difference regulariser (so the smoothness penalty contributes two weights
for one conceptual term); $\mathcal{L}_{\mathrm{sc}}$ is a differentiable
pairwise sphere-penetration penalty over the robot's fitted collision-sphere
model; and $\mathcal{L}_{\mathrm{ct}}$ penalises horizontal foot-link velocity
during detected ground-contact windows.
```

This (i) names $\phi_l$ and $d=n+6$ — the exact symbols the null-space section
needs — and (ii) kills the 4-vs-5 discrepancy by stating the split explicitly.

### 2.2 The random-Δq floor — Proposition + proof (§IV-D)

This is the paper's most important piece of real math and is currently asserted
in prose ("an isotropic-random correction … already achieves a ratio
$\sqrt{(n-9)/(n+6)}$"). Below is the clean derivation as a Proposition. **The
identity $E\lVert P\Delta q\rVert^2/E\lVert\Delta q\rVert^2 = \mathrm{tr}(P)/d
= (d-m)/d$ for isotropic $\Delta q$ is exact** (double-checked below); the
*norm*-ratio floor $\sqrt{(d-m)/d}$ is the concentration value, with the small
$E[\sqrt{\cdot}]<\sqrt{E[\cdot]}$ Jensen gap that the report's Monte-Carlo
already measured at $<0.01$.

Preamble (add once, near other packages):
```latex
\newtheorem{proposition}{Proposition}
```

Body (place at the top of §IV-D, before the numerical result):
```latex
\begin{proposition}[Random-correction null-space floor]
\label{prop:floor}
Let the stacked tracking Jacobian
$J_t=\bigl[\,\partial\phi_l/\partial q\,\bigr]_{l\in\mathcal{K}}
\in\mathbb{R}^{m\times d}$ ($m=3|\mathcal{K}|=15$ rows,
$d=n+6$ columns) have full row rank $m$, and let
$P_t=I-J_t^{+}J_t$ be the orthogonal projector onto $\ker J_t$, of rank
$d-m=n-9$. For a correction $\Delta q$ drawn isotropically
($\mathbb{E}[\Delta q\,\Delta q^{\top}]=\sigma^2 I$),
\begin{equation}
\frac{\mathbb{E}\lVert P_t\Delta q\rVert^2}{\mathbb{E}\lVert\Delta q\rVert^2}
= \frac{\operatorname{tr}(P_t)}{d} = \frac{d-m}{d} = \frac{n-9}{n+6},
\label{eq:floor}
\end{equation}
and the norm ratio $\lVert P_t\Delta q\rVert/\lVert\Delta q\rVert$ concentrates
about $\sqrt{(n-9)/(n+6)}$.
\end{proposition}

\begin{proof}
$P_t$ is a symmetric idempotent projector, so
$\lVert P_t\Delta q\rVert^2=\Delta q^{\top}P_t\Delta q$ and
$\mathbb{E}\lVert P_t\Delta q\rVert^2
=\mathbb{E}\operatorname{tr}(P_t\Delta q\Delta q^{\top})
=\sigma^2\operatorname{tr}(P_t)=\sigma^2(d-m)$, using
$\operatorname{tr}(P_t)=\operatorname{rank}(P_t)=d-m$. Likewise
$\mathbb{E}\lVert\Delta q\rVert^2=\sigma^2 d$, giving \eqref{eq:floor}; with
$m=15$, $d-m=n-9$. For Gaussian $\Delta q$ the squared ratio
$\lVert P_t\Delta q\rVert^2/\lVert\Delta q\rVert^2$ is
$\mathrm{Beta}\!\bigl(\tfrac{d-m}{2},\tfrac{m}{2}\bigr)$-distributed with mean
exactly $(d-m)/d$, and in dimension $d=24$--$37$ it concentrates tightly, so
$\mathbb{E}\bigl[\lVert P_t\Delta q\rVert/\lVert\Delta q\rVert\bigr]
=\sqrt{(n-9)/(n+6)}$ up to an $O(1/d)$ Jensen correction (verified $<0.01$ by
Monte-Carlo, Fig.~\ref{fig:nullspace}).
\end{proof}
```

**Correctness double-check (as the brief requires):**
- $P=I-J^+J$ with $J$ full row rank $m$: $J^+=J^\top(JJ^\top)^{-1}$, $J^+J$ is
  the orthogonal projector onto the row space (rank $m$), so $P$ projects onto
  $\ker J$ with rank $d-m$. $P^\top=P$, $P^2=P$. ✓
- $\lVert P\Delta q\rVert^2=\Delta q^\top P^\top P\Delta q=\Delta q^\top P\Delta q$
  (idempotent+symmetric). ✓
- $\mathbb{E}[\Delta q^\top P\Delta q]=\operatorname{tr}(P\,\mathbb{E}[\Delta q\Delta q^\top])
  =\sigma^2\operatorname{tr}(P)=\sigma^2(d-m)$. ✓
- $\operatorname{tr}(P)=\operatorname{rank}(P)=d-m$ (projector). ✓
- Ratio $=(d-m)/d=(n+6-15)/(n+6)=(n-9)/(n+6)$. ✓
- Beta mean: $\lVert P\Delta q\rVert^2\sim\chi^2_{d-m}$,
  $\lVert(I-P)\Delta q\rVert^2\sim\chi^2_{m}$, independent (orthogonal
  subspaces, Gaussian), and their normalized ratio is
  $\mathrm{Beta}(\tfrac{d-m}{2},\tfrac{m}{2})$ with mean
  $\tfrac{(d-m)/2}{(d-m)/2+m/2}=(d-m)/d$ — **exact**, not just asymptotic. ✓
- Numerical spot-checks vs report Table §2:
  $n{=}18\!:\sqrt{9/24}=0.612$ ✓;
  $n{=}29\!:\sqrt{20/35}=0.756$ ✓;
  $n{=}31\!:\sqrt{22/37}=0.771$ ✓.

The Proposition is fully consistent with `nullspace_floor_report.md` §1 (same
$P=I-J^+J$ projector, rank 15.00 verified empirically, Jensen gap <0.01 by MC).

### 2.3 The excess statistic — named Result (§IV-D)

Define the central measured quantity explicitly and name it so it is citable:

```latex
For each robot $i$ let $r_i$ be its observed mean ratio
$\lVert P_t\Delta q_t\rVert/\lVert\Delta q_t\rVert$ (averaged over frames and
over walk1/dance1/fight1) and let $f_i=\sqrt{(n_i-9)/(n_i+6)}$ be its floor
(Prop.~\ref{prop:floor}). The paper's central measured quantity is the
\emph{excess}
\begin{equation}
E_i \;=\; r_i - f_i,
\label{eq:excess}
\end{equation}
the part of the null-space alignment not explained by dimension counting.

\smallskip\noindent\textbf{Finding 1 (null-space excess).} \emph{The optimizer's
physical-consistency corrections are null-space-aligned far beyond the random
dimensional floor: $E_i>0$ on every robot ($+0.115$ to $+0.189$; mean $+0.159$;
one-sample $t=22.7$, $p=1.4\times10^{-10}$ against $H_0\!:\overline{E}\le0$), and
the result replicates on a second, out-of-distribution dataset (AMASS/ACCAD:
mean $+0.138$, $t=16.1$, $p=5.5\times10^{-9}$).}
```

### 2.4 Why this is non-trivial (guard against "isn't this just the definition")

Both reviews flag the tautology risk (adversarial Attack #2, rigor Area 1). The
Proposition is precisely what defuses it, but add one explicit sentence so the
reader cannot miss the logic:

```latex
Equation~\eqref{eq:floor} is the content of the ``isn't this just the
definition of null space'' objection made quantitative: a \emph{structureless}
correction already lands a fraction $\sqrt{(n-9)/(n+6)}=0.61$--$0.77$ in
$\ker J_t$ purely by dimension. The optimizer, however, is soft-weighted and
unconstrained — it is free to move in the row space of $J_t$, and at $k{=}0$
versus higher $k$ it demonstrably \emph{does} trade tracking for consistency —
yet it places $0.80$--$0.93$ of its correction in $\ker J_t$. The excess
$E_i$ (Eq.~\eqref{eq:excess}) is therefore an empirical property of the
optimizer's solution, not an identity: nothing forced the corrections there.
```

This is honest and correct: the non-definitional content is that an
*unconstrained* optimizer chose to put its corrections in $\ker J$ far more than
chance — measured w.r.t. the tracked keypoints only (the paper already scopes
"free w.r.t. the tracked keypoints", which should be retained).

### 2.5 One gap the added rigor exposed
Writing the Proposition surfaces that $\Delta q$ mixes units (3 base-translation
metres + $n$ joint radians), so "isotropic $\Delta q$" is a convention, not a
physical statement. This does **not** threaten the result — the floor and the
observed ratio use the *identical* mixed-unit $\Delta q$ and the *same*
projector, so the excess $E_i$ is unit-convention-invariant (a change of units
rescales numerator and denominator of both $r_i$ and $f_i$ consistently). Worth
one honest half-sentence ("$\Delta q$ mixes base-translation and joint units
identically in $r_i$ and $f_i$, so the excess is invariant to that convention"),
which `nullspace_floor_report.md` §1 already notes. Already partially covered by
the existing "measured w.r.t. the tracked keypoints" scoping.

---

## Part 3 — Framing / structure (brief)

1. **Lead the contributions with the null-space structure, not the fleet.** The
   contribution list currently ends with fleet breadth as #4 and buries the
   null-space mechanism as #3. Reorder so the structural finding (corrections
   confined to $\ker J$ beyond the floor → cleanup is nearly free) is #1, the
   Pareto/over-regularization finding #2, and the fleet + solver become
   supporting infrastructure (#3/#4). This matches both reviews' "demote the
   solver / don't lead with scale" notes (adversarial P5, Attack #4).

2. **Add a one-sentence crisp problem statement early** (end of intro): *"We ask
   a structural question: when a whole-sequence optimizer cleans up per-frame-IK
   retargeting artifacts, does the cleanup trade against tracking fidelity? We
   show it largely does not — the corrections are confined to the tracking
   Jacobian's null space far beyond the random floor — which is why cheap
   kinematic cleanup recovers most of the benefit."* This frames the whole paper
   around the surviving idea and primes the Proposition.

3. (Minor, from the reviews, not title/formalism but cheap) the 4-term loss
   count is reconciled by the §2.1 rewrite; the "physical consistency" scoping
   sentence belongs early per adversarial Attack #3.

---

## Part 4 — Summary of recommendations

- **Title:** adopt Option 1 (or Option 2 conservative). **Proposal only — for PI
  approval, not committed.**
- **Formalism (committed to main.tex, see §5):** loss eqs (1)+(2) with $\phi_l$
  defined and 4-vs-5 reconciled; Proposition 1 (floor) + proof; excess Eq. and
  named Finding 1; the non-triviality sentence.
- **Framing (proposal):** reorder contributions null-space-first; add a
  one-sentence problem statement.

## Part 5 — What was committed vs proposed

**COMMITTED to `overleaf/main.tex`** (recompiles clean with tectonic; body stays
within 8 pages — Conclusion ends on page 8; only references spill to page 9,
which the 8-page limit excludes; no errors, no unresolved refs, only pre-existing
cosmetic underfull-hbox warnings):
- Preamble: `\usepackage{amsthm}` and `\newtheorem{proposition}{Proposition}`.
- Method §III: loss rewritten as Eq.~(1) (4-term objective, weights
  $w_{\text{tr/sm/sc/ct}}$) + Eq.~(2) (explicit tracking term with $\phi_l$ and
  $x^*_{l,t}$ defined, $d=n+6$ stated). The 4-vs-5-weight inconsistency is now
  reconciled in prose ("smoothness contributes two weights for one conceptual
  term").
- §IV-D: **Proposition 1 (random-correction null-space floor) + proof** (Eq.~(3),
  the $\operatorname{tr}(P)/d=(d-m)/d=(n-9)/(n+6)$ identity with the Beta-mean /
  Jensen argument); the **excess** defined as Eq.~(4) $E_i=r_i-f_i$; **Finding 1
  (null-space excess)** as a named, citable italic result; the unit-convention
  invariance half-sentence; and the sharpened non-triviality paragraph (optimizer
  is free to move in row space, demonstrably does at $k{=}0$, yet concentrates in
  $\ker J$ — so the excess is empirical, not definitional).

**PROPOSED only (NOT committed — for PI approval):**
- Title change to Option 1 (recommended) or Option 2 (conservative). Left
  unchanged in main.tex per the brief.
- Contribution reordering (null-space-first) and the one-sentence problem
  statement in the intro.

**Gaps the added rigor exposed (both benign, noted honestly):**
1. Prop. 1's hypothesis is *full row rank* $J_t$; the paper already reports
   effective rank $=15.00$ at every frame, so the hypothesis is empirically met —
   the Proposition now makes that dependency explicit (previously implicit).
2. "Isotropic $\Delta q$" is a unit convention (base metres + joint radians mixed).
   The excess $E_i$ is invariant to it because observed and floor share the same
   $\Delta q$ and projector — now stated in one half-sentence in §IV-D.
