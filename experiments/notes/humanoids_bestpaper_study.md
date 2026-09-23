# Humanoids Best-Paper Study + Venue Timeline (strategic read for dancefleet)

*Compiled 2026-07-23. Sources cited inline. Purpose: (1) pin down the exact
Humanoids 2026 / alternative-venue timeline, (2) characterize what actually wins
"Best Paper" at Humanoids, (3) an honest gap analysis of where OUR paper (a
purely-kinematic, sim-only retargeting analysis — Pareto over-regularization
finding + null-space-excess-over-floor result on 12 robots × 2 datasets; the
"scaling law" was retracted; method is SPARK-like, not novel) can realistically
land.*

---

## Part 1 — Venues, deadlines, realistic runway

**Today = 2026-07-23.** All Humanoids 2026 dates are from the official Call for
Papers and Call for Workshops pages.

### Correction to a project assumption
The believed "July 24 EOD **Pacific**" main-track deadline is actually
**July 24, 2026 Anywhere-on-Earth (AOE)** per the official CFP — AOE ends ~19h
later than Pacific EOD (AOE = UTC−12). Still ~1 day out. It does **not** change
the strategic conclusion: the main track is effectively closed for any real
elevation of the paper.

| Venue / track | Key deadline(s) | Notify | Camera-ready | Event | Runway from today | Verdict for us |
|---|---|---|---|---|---|---|
| **Humanoids 2026 — MAIN track** | Paper **July 24, 2026 AOE** (video July 27) | Oct 6, 2026 | Oct 26, 2026 | Dec 6–9, 2026, Santa Clara/San Jose CA (main Dec 8–9) | **~1 day** | Not reachable for elevation — submit-as-is or skip |
| **Humanoids 2026 — WORKSHOP track** | Workshop **proposals** Aug 3, 2026 AOE → workshops notified **Sept 28, 2026**. Individual workshop **paper** deadlines are set per-workshop *after* acceptance — **none posted yet** (cannot exist before Sept 28). | per-workshop | usually none (non-archival) | Workshops **Mon Dec 7, 2026** | Paper deadline realistically **~late Oct – mid Nov 2026** (see below) → **~3–3.5 mo prep** | **Primary realistic target** |
| **IROS 2026 workshop** (project's stretch note) | ~Aug 21, 2026 (per CLAUDE.md project note; not re-verified here) | — | — | Oct 2026 | ~4 weeks | Backup workshop |
| **IEEE RA-L** (journal) | **Rolling** — submit any time, no deadline. Decision ≤6 mo (avg ~4 mo to e-pub). | — | — | continuous | anytime | Credible archival home for the analysis, no page-limit pressure |
| **ICRA 2027** | Paper **Sept 15, 2026** (submission window Aug 5–Sept 9, plus late window Sept 17–22, 11:59 PST) | ~Jan 2027 | ~Feb 2027 | mid-2027 | **~7.5 weeks** | **Credible LATER full-paper deadline** if we want a real main-track-equivalent shot with more experiments |

**Workshop-paper timing, inferred (why "~late Oct – mid Nov"):** Humanoids
workshops are notified Sept 28 for a Dec 7 event. Historically individual
workshop CfPs open right after acceptance and close ~3–6 weeks before the
workshop day (extended abstracts / short papers, typically 2–4 pp, non-archival).
That places realistic paper deadlines in the **~Oct 20 – Nov 20, 2026** window.
We won't know exact dates until specific workshops are accepted and post their
CfPs (watch the workshop list after Sept 28). Action: monitor the Humanoids 2026
workshops page in October for a workshop whose theme fits (retargeting /
whole-body motion / learning-from-human-motion / benchmarking).

**Bottom line on runway:** Humanoids 2026 *main* is out (tomorrow). The two
credible paths with real prep time are **(A) a Humanoids-2026 workshop paper
(~3 mo)** and **(B) ICRA 2027 full paper (~7.5 wk)**, with **RA-L** as a rolling
archival fallback.

Sources: [Humanoids 2026 CFP](https://2026.ieee-humanoids.org/call-for-papers/),
[Humanoids 2026 Call for Workshops/Tutorials](https://2026.ieee-humanoids.org/call-for-workshops-and-tutorials/),
[ICRA 2027 Contribute](https://2027.ieee-icra.org/contribute/),
[RA-L (IEEE-RAS)](https://www.ieee-ras.org/publications/ra-l/).

---

## Part 2 — What wins "Best Paper" at Humanoids

**Award structure note:** Humanoids does **not** hand out a single generic "Best
Paper." Each edition awards a **Best Oral Paper**, a **Best Interactive
(poster) Paper**, and (some years) the **Mike Stilman Award** (student/early-career).
The "Best Oral Paper" is the closest thing to the flagship best-paper. Below,
winners are verified from official conference award pages / lab announcements;
finalists included where listed.

| Year (host) | Best Oral Paper WINNER (title — authors, group) | Contribution type | Real hardware? | Math level |
|---|---|---|---|---|
| **2025** (Seoul) | *Design of a 3-DOF Hopping Robot with an Optimized Gearbox* — Choe, Kim, Kang et al., **KAIST** | **New hardware / mechanism design** | **Yes (real robot)** | Light (design + optimization) |
| **2024** (Nancy, FR) | *APriCoT: Action Primitives based on Contact-state Transition for In-Hand Tool Manipulation* — Saito, Kanehira, Sasabuchi, Wake, Takamatsu, Koike, Ikeuchi (Microsoft/TokyoTech) | **Method** (manipulation, contact-state) | **Yes (real robot manip)** | Medium (contact modeling) |
| **2023** (Austin) | *Visual servoing for dual-arm shaping of soft objects in 3D* — Célia Saghour, P. Fraisse, A. Cherubini et al., **LIRMM** | **Method / control** (visual servoing + online FEM) | **Yes (real dual-arm)** | Medium–heavy (FEM + servoing) |
| **2022** (Ginowan, Okinawa) | *A Fast, Autonomous, Bipedal Walking Behavior over Rapid Regions* — Calvert, Mishra, McCrory, Bertrand, Griffin, Pratt, **IHMC** | **System / locomotion** (perception→planning→walking) | **Yes (real biped)** | Medium (planning/perception) |
| **2020** (Munich; held 2021) | *Development of Musculoskeletal Legs with Planar Interskeletal Structures…* — Onitsuka, Nishiura, Kawaharazuka … Okada, Inaba, **JSK U-Tokyo** | **New hardware** (musculoskeletal legs) | **Yes (real robot)** | Light (design) |
| **2019** (Toronto) | *A Robot Design Method for Weight Saving Aimed at Dynamic Motions: JAXON3-P and Jump Motions* — Kojima, Kojio … Okada, Inaba, **JSK U-Tokyo** | **New hardware** (design method + jumping robot) | **Yes (real robot jumps)** | Light–medium |

**Finalists (a few, to widen the sample):**
- 2025 finalists: *Physically Consistent Humanoid Loco-Manipulation using Latent
  Diffusion Models* (TUM — learning + physical consistency); *Geometry-Aware
  Predictive Safety Filters on Humanoids* (Caltech — control theory). Mike
  Stilman winner: *Kid Cosmo, a Life-Like, Torque-Controlled Humanoid for
  Entertainment* (UCLA — hardware/system).
- 2024 finalists: *Delay-Robust MPC for Whole-Body Torque Control* (control),
  *RoPotter* (deformable-object manip system), *Online DNN-driven Nonlinear MPC
  for Stylistic Walking* (control + learning). All real-robot.

### The modal winner profile
1. **Contribution type — dominantly NEW HARDWARE or a real-robot SYSTEM/METHOD
   that demonstrates a NEW CAPABILITY.** Of the 6 winners: 3 are hardware/mechanism
   design (2025, 2020, 2019), 3 are real-robot method/system papers (2024 in-hand
   manipulation, 2023 soft-object servoing, 2022 autonomous bipedal walking).
   **Zero** are sim-only, and **zero** are "analysis/refinement of an existing
   formulation." Analysis/benchmark papers do not win here.
2. **Scope/ambition — a genuinely NEW capability or artifact**, not a refinement.
   Every winner introduces something the field couldn't previously do/build
   (jump-capable lightweight robot, musculoskeletal legs, in-hand tool use,
   autonomous walking over rough regions). This is precisely the axis on which our
   honest paper is weakest — it *characterizes* a known formulation.
3. **Math level — mostly LIGHT-to-MEDIUM, empirical/systems.** Humanoids is a
   hardware-and-systems venue; heavy proof-driven theory is the exception
   (Caltech safety-filter finalist is the outlier). A polished empirical/design
   story beats a theorem here.
4. **Evaluation — REAL HARDWARE is essentially mandatory for the win.** 6/6
   winners run on physical robots. This is the single strongest structural
   signal, and the sharpest contrast with our sim-only kinematic work.
5. **Craft patterns across winners:** crisp single-idea framing nameable in one
   line (often a named system/robot: JAXON3-P, APriCoT, Kid Cosmo); a memorable
   hero artifact (a robot that *jumps*, *hops*, *shapes soft objects*, *walks
   over rough terrain*) that photographs/videos well; a clear "we enabled X that
   wasn't possible before" problem statement. The win is usually carried by a
   demonstrable physical result, not a table of metrics.

Sources: [Humanoids 2025 Awards](https://2025humanoids.org/awards/),
[Humanoids 2024 Awards](https://2024.ieee-humanoids.org/program-glance/awards/),
[Humanoids 2023 best-oral (LIRMM)](https://www.lirmm.fr/2023/12/19/congratulations-to-celia-saghour-who-won-the-best-oral-paper-award-at-the-ieee-humanoids-2023-conference/),
[Humanoids 2022 Awards](https://www.humanoids2022.org/program/awards),
[Humanoids 2020 Awards](https://humanoids-2020.org/awards/),
[Humanoids 2019 Awards](https://humanoids2019.loria.fr/index.html%3Fp=338.html).

---

## Part 3 — Honest gap analysis + recommendations

### 3.1 Is Best-Paper-tier realistically reachable for this line of work?
**No — not for the paper as it exists, and not realistically at all on the
current trajectory.** The gap is structural, not cosmetic:

| Dimension | Best-Paper norm at Humanoids | Our paper today | Gap |
|---|---|---|---|
| Contribution type | New hardware / new real-robot capability | Analysis of an existing (SPARK-like) kinematic formulation | **Wrong category** |
| Ambition | Enables something new | Characterizes/refines a known method | **Wrong axis** |
| Evaluation | Real hardware (6/6 winners) | Sim-only, kinematic | **Disqualifying for the award** |
| Novelty of method | Genuinely new | Explicitly *not* novel (SPARK precedent) | Large |

Even a flawless execution of the current study tops out well short of best-paper,
because best-paper at this venue rewards *new physical capability demonstrated on
a robot*, which this work deliberately is not.

**What IS realistically reachable:**
- **Solid Humanoids-2026 workshop paper — YES, this is the honest ceiling for the
  near term.** The two surviving claims (Pareto over-regularization; null-space
  corrections far beyond the random-Δq floor, replicated on 2 datasets × 12
  robots) are a clean, honest, well-scoped analysis contribution — exactly the
  kind of focused result workshops exist to showcase. This is the right target
  for the December event.
- **A credible *main-track* (not best-paper) submission at a LATER deadline —
  PLAUSIBLE via ICRA 2027 (Sept 15, 2026) or RA-L (rolling), IF we execute the
  project's "path A".** Path A = reframe the whole paper around the genuinely
  interesting scientific question the data already answers in miniature: **"How
  much physical plausibility is achievable *purely kinematically*, and where is
  the hard ceiling that provably needs dynamics?"** That question is novel-*enough*
  and useful to the field even without a new method. To make it main-track-credible
  it needs **one upper-bound experiment**: either (a) a dynamics/torque-optimal or
  physics-in-the-loop "oracle" that quantifies the residual gap kinematics cannot
  close (turning the honest "100% fall under naive PD" null into a *characterized
  ceiling* rather than a limitation), and/or (b) **a single real-robot or
  high-fidelity closed-loop demonstration** on one platform (G1) showing an
  optimized trajectory tracked under a balance-aware controller. Either lifts the
  work out of "sim-only refinement" into "principled characterization with a
  hardware/dynamics anchor."

**Honest verdict:** *Workshop paper now; main-track-equivalent (ICRA 2027 / RA-L)
is reachable with ~1 added upper-bound experiment and the path-A reframe;
best-paper is not on the table for this line of work.* Do not spin this — the
value is the accurate read.

### 3.2 What to emulate from the best-paper study, REGARDLESS of target
1. **Name the single idea and lead with it.** Winners are one-liners (a robot
   that jumps; contact-state primitives for in-hand tools). Ours should lead with
   one crisp claim — *"most consistency corrections in kinematic retargeting are
   nearly free (live in the tracking null space, far beyond chance)"* — not a
   metrics buffet.
2. **A hero result / hero figure that a reader remembers.** Winners have a
   photogenic physical artifact. Our closest analog is the **teaser (Fig. 1)
   before/after of skate + self-collision**. Make that the emotional center and
   ensure it reads instantly.
3. **Real-hardware (or dynamics-oracle) anchor.** The one thing every winner has
   that we lack. Even a *single* platform demo, or a rigorously-framed dynamics
   upper bound, closes the most damaging credibility gap for a robotics audience.
4. **A sharp, capability-flavored problem statement.** Reframe from "we analyze a
   trade-off" (refinement language, which never wins) to "we map the *reachable
   frontier* of kinematic-only physical plausibility and locate where dynamics
   becomes necessary" (capability/limit language).
5. **Formalism just deep enough to be load-bearing.** Humanoids doesn't reward
   proofs, but the null-space-vs-random-floor argument is our one genuine piece of
   formalism — keep it tight and central; it's more than most hardware winners have.

### 3.3 The single most impactful change to move up a tier
**Add one upper-bound experiment that converts the honest sim-only null result
into a *characterized kinematic ceiling* — ideally a dynamics/physics-in-the-loop
oracle (or a single real-G1 tracked demo) — and reframe the entire paper around
"how far can purely-kinematic retargeting go before dynamics is unavoidable."**
This is the highest-leverage move because it simultaneously (a) attacks the
sim-only weakness that is most fatal to a robotics audience, (b) reframes the
contribution from "refinement" (never wins, weak for main-track) to "principled
capability/limit characterization" (main-track-viable), and (c) needs no new
method — it uses experiments the pipeline can already produce. Nothing else moves
more than one tier at once; this can move workshop → credible main-track.

---

## One-paragraph summary for the status log
Humanoids 2026 **main** track closes **July 24 AOE (tomorrow)** — not "Pacific",
and not reachable for elevation; notify Oct 6, camera-ready Oct 26, conference
Dec 6–9 Santa Clara. **Workshop** proposals due Aug 3, workshops notified Sept
28, event Dec 7 — individual workshop **paper** deadlines are set per-workshop
after acceptance (none posted yet; realistically ~late-Oct–mid-Nov). Alternatives:
**RA-L** rolling (≤6-mo decision), **ICRA 2027** paper **Sept 15, 2026**. The
modal Humanoids best-(oral)-paper is **new hardware or a real-robot system
demonstrating a NEW capability, evaluated on physical hardware (6/6 recent
winners), light-to-medium math** — the *opposite* profile of our sim-only,
kinematic, refine-an-existing-formulation study. **Honest verdict: best-paper is
not reachable for this line; the honest ceiling now is a solid Humanoids-2026
workshop paper; a credible main-track-equivalent shot (ICRA 2027 / RA-L) is
reachable only via path-A reframe + one dynamics-oracle-or-real-robot upper-bound
experiment.**
