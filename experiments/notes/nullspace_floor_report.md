# Null-space "morphological scaling law" — dimensional-floor control (Attack #1)

Date: 2026-07-22. Settles the single most damaging adversarial objection
(`notes/review_adversarial.md` Attack #1, plus the rigor-audit keypoint confound):
**is the DOF-scaling of the null-space ratio a real optimizer effect, or a
dimensional-counting artifact?**

Code: `curobo/nullspace_floor_analysis.py` (floor computation + reproduction +
Monte-Carlo cross-check). Data: `results/nullspace_floor/` (per-robot
`floor_{robot}.json`, `floor_summary.json`, `floor_extended_stats.json`,
`fig2_floor_reframe.png`). Env: `/home/xinmiao/.conda/envs/curobo/bin/python`.

---

## VERDICT: (B)

**Observed ≫ floor for every robot (the "corrections are mostly free" claim
SURVIVES strongly and is now bulletproofed), BUT the excess over the floor does
NOT increase with DOF (it is flat/slightly-decreasing and not significant), so
the "morphological SCALING LAW" framing of the DOF-dependence must be DROPPED /
heavily downgraded — the raw ratio's DOF-trend is the dimensional floor's own
DOF-trend, not an optimizer property.** A second confound (non-uniform tracked
keypoint) independently corroborates this: the residual DOF trend vanishes within
a uniform-keypoint subgroup.

This is exactly the reviewer's predicted outcome, now confirmed with the real
per-frame Jacobians rather than a back-of-envelope.

---

## 1. Method (linear algebra, done carefully)

- **Floor definition.** For an isotropic-random unit correction `x`,
  `E[‖P_null·x‖²] = trace(P_null)/DOF_total`, so the expected ratio is
  `sqrt(trace(P_null)/DOF_total)`. I compute the floor per frame as
  `sqrt(trace(P_null_t)/DOF_total)` **using the exact same pinv-based projector
  `P_null = I − J⁺J` as the observed ratio**, then average over frames the same
  way the observed ratio is averaged (mean of per-frame values, over frames with
  ‖Δq‖>1e-6). This makes floor and observed apples-to-apples by construction and
  removes any arbitrary rank-tolerance choice: `trace(P_null)` is exactly the
  effective null dimension the projector actually uses.
- **Rank checked, not assumed.** Effective rank = `DOF_total − trace(P_null)` is
  **15.00 at every frame of every robot** (range 14.99–15.01, float noise; pnd_adam
  only). No rank deficiency anywhere → the closed form `sqrt((n−9)/(n+6))` (n =
  actuated DOF) holds exactly. Min singular value ≥ 0.0087, cond ≤ ~1024 (booster_t1);
  full row rank confirmed.
- **Observed reproduced.** My code reproduces the paper's on-disk observed ratios
  to 4 decimals (e.g. G1 walk1 0.9280, dance1 0.9549, fight1 0.9115 — exact match),
  confirming my `P_null` is the paper's `P_null` before I trust the floor.
- **Monte-Carlo cross-check.** For each frame I draw K=64 isotropic unit vectors,
  project through the REAL per-frame `P_null`, average the ratio. `floor_mc` matches
  `floor_analytic` to within 0.010 everywhere (`floor_mc` is very slightly below by
  Jensen's inequality, `E[sqrt] < sqrt(E)`, exactly as expected). The linear algebra
  is sound.
- Per-robot values = mean over walk1/dance1/fight1, matching how the paper's
  per-robot ratio is aggregated. `Δq` includes the 6 floating-base DOF (3 base
  translation in m + joint angles in rad); this mixes units, but identically in
  observed AND floor, so the comparison is exact. FD Jacobian gate passed on all 36
  (robot,seq) runs.

## 2. Per-robot numbers (n=12, mean over 3 sequences)

| robot | DOF | tracked upper-limb kp | observed | floor | floor_MC | **excess** | ‖Δq‖ med |
|---|---|---|---|---|---|---|---|
| noetix_n2 | 18 | **elbow** (L_arm_elbow_Link) | 0.8005 | 0.6124 | 0.6019 | **+0.1881** | 0.245 |
| unitree_h1 | 19 | **elbow** (left_elbow_link) | 0.8214 | 0.6325 | 0.6230 | **+0.1889** | 0.241 |
| booster_t1 | 23 | hand (left_hand_link) | 0.8158 | 0.6948 | 0.6906 | **+0.1210** | 0.252 |
| pm01 | 24 | **elbow** (LINK_ELBOW_YAW_L) | 0.8757 | 0.7071 | 0.7013 | **+0.1686** | 0.269 |
| pnd_adam | 25 | wrist (wristYawLeft) | 0.8906 | 0.7184 | 0.7131 | **+0.1722** | 0.296 |
| unitree_h1_2 | 27 | wrist (left_wrist_yaw_link) | 0.9087 | 0.7385 | 0.7339 | **+0.1702** | 0.313 |
| kuavo | 29 | arm-tip (zarm_l7_link) | 0.8988 | 0.7559 | 0.7520 | **+0.1429** | 0.363 |
| tienkung | 29 | wrist (wrist_roll_l_link) | 0.9282 | 0.7559 | 0.7518 | **+0.1723** | 0.327 |
| unitree_g1 | 29 | wrist (left_wrist_yaw_link) | 0.9314 | 0.7559 | 0.7519 | **+0.1755** | 0.329 |
| agibot_x2 | 31 | wrist (left_wrist_roll_link) | 0.9180 | 0.7711 | 0.7677 | **+0.1469** | 0.293 |
| limx_oli | 31 | wrist (left_wrist_roll_link) | 0.8866 | 0.7711 | 0.7677 | **+0.1155** | 0.343 |
| unitree_h2 | 31 | wrist (left_wrist_yaw_link) | 0.9175 | 0.7711 | 0.7677 | **+0.1464** | 0.293 |

Floor values match the reviewer's hand estimate closely (18→0.61, 24→0.71,
29→0.756, 31→0.771).

**‖Δq‖ sanity (noise-domination check).** Median ‖Δq‖ is 0.24–0.36 (per frame,
mixed rad+m) on every robot — comfortably large, not noise-scale, so the ratio is
NOT numerical-noise-dominated on any robot. (For scale: track_mean ~1 cm, so the
correction is a real, substantial reconfiguration, not the optimizer sitting on
its warm start.)

## 3. The three regressions vs actuated DOF (n=12)

| relation | Pearson r | slope | p (Pearson) | Spearman ρ | p (Spearman) |
|---|---|---|---|---|---|
| **observed ~ DOF** | +0.882 | **+0.00883** | 1.5e-4 | +0.738 | 6.2e-3 |
| **floor ~ DOF** | +0.988 | **+0.01168** | 1.8e-9 | +1.000 | ~0 |
| **excess ~ DOF** | −0.534 | **−0.00284** | 7.4e-2 (n.s.) | −0.525 | 8.0e-2 (n.s.) |

Three things fall out, all decisive:

1. **The floor's DOF-slope (+0.0117) is STEEPER than the observed slope (+0.0088).**
   Pure dimension counting predicts a faster rise with DOF than the optimizer
   actually shows. So the DOF-trend in the raw ratio is *entirely* the floor — and
   the optimizer's excess actually shrinks slightly as DOF grows.
2. **The excess has NO significant positive DOF trend** — it is flat-to-slightly-
   negative (slope −0.0028, Pearson r=−0.53 p=0.074, Spearman ρ=−0.52 p=0.080).
   The "free-ness itself scales with DOF" claim is not supported.
3. **Spearman ≪ Pearson for the observed ratio (0.74 vs 0.88)** confirms the rigor
   audit: the linear fit is leverage-driven by the low-DOF endpoints (which are
   exactly the elbow-tracked robots — see §4).

## 4. Keypoint confound (rigor-audit second confound) — corroborates the verdict

The tracked upper-limb keypoint is **not uniform**: the 3 elbow-tracked robots
(`noetix_n2` 18, `unitree_h1` 19, `pm01` 24) are among the lowest-DOF, so
tracked-chain-depth is confounded with DOF. The per-robot floor already reflects
this (it uses each robot's real J), so the floor itself is robust — but it matters
for interpreting the residual.

**Within the uniform wrist/hand-tracked subgroup (n=9, elbow robots dropped):**

| relation (wrist grp, n=9) | Pearson r | slope | Spearman ρ |
|---|---|---|---|
| observed ~ DOF | +0.714 (p=0.031) | +0.00885 | +0.380 (p=0.31, **n.s.**) |
| excess ~ DOF | **−0.057 (p=0.885)** | **−0.00046** | −0.190 (p=0.63) |

The excess-vs-DOF trend is **dead flat within a uniform-keypoint group**
(r=−0.06, slope≈0). And the observed-ratio DOF trend, which looked strong at
n=12, collapses to non-significant by rank correlation within the group
(Spearman 0.38, p=0.31) — i.e. most of the apparent "scaling" was the low-DOF,
elbow-tracked, high-leverage points. Two stacked confounds (dimensional floor +
non-uniform keypoint) between them account for the entire headline trend.

## 5. What SURVIVES, and how strong it is

**"Consistency corrections are mostly free w.r.t. the tracked keypoints" — SURVIVES
STRONGLY, now anchored to the correct baseline.**
- Every robot's observed ratio is well above its random floor: **excess +0.115 to
  +0.189, mean +0.159 ± 0.024**.
- One-sample t-test that mean excess > 0: **t=22.7, p=1.4e-10**. Overwhelming.
- Concretely: a random unit correction already lands ~61–77% in the null space by
  dimension alone; the optimizer's corrections land ~80–93%, i.e. **~16 percentage
  points more null-space-aligned than chance**. That gap is the genuine,
  non-definitional finding: the optimizer — which is soft-weighted and unconstrained,
  and demonstrably DOES trade fidelity for consistency at k=0 vs higher k — chooses to
  put its consistency corrections into the tracking null space far more than a
  structureless vector would.

**"Morphological scaling LAW" (the DOF-dependence specifically) — DOES NOT SURVIVE.**
- The raw-ratio DOF-slope is the dimensional floor (floor slope steeper than observed).
- The excess (the part above the floor) has no significant DOF trend and if anything
  decreases.
- Within a uniform-keypoint group the residual is flat.

## 6. Recommended reframing (for the reconciled main.tex pass — do NOT edit main.tex now)

**Drop "morphological scaling law" and the DOF-regression-as-headline.** Replace with
the excess-over-floor framing. Specifically:

- **Abstract sentence, current** (approx): "...this ratio scales with a robot's DOF
  (0.80 at 18 DOF to 0.93 at 29 DOF), the first evidence that this trade-off is
  morphology-dependent in a predictable way."
  **Replace with**: "Across 12 robots the optimizer's consistency corrections land
  in the tracking null space with ratio 0.80–0.93 — **on average 0.16 above the
  ‖·‖ ratio a random correction of the same dimension already achieves
  (sqrt((n−9)/(n+6)) = 0.61–0.77), a gap that is large and highly significant on
  every robot (mean excess +0.16, p=1e-10)**. The corrections are thus far more
  null-space-aligned than chance — a measured property of the optimizer, not a
  dimensional artifact. The raw ratio's rise with DOF is attributable to the growing
  null-space dimension itself (the random floor rises even faster with DOF); we do
  not claim a DOF scaling law."

- **§IV-D "Morphological scaling law"**: rename to "**Consistency corrections are
  null-space-aligned far beyond chance**." Lead with the excess-over-floor result and
  the random baseline. Report the excess regression honestly (flat/n.s. in DOF).
  Explicitly note the non-uniform tracked keypoint (elbow for h1/noetix_n2/pm01, wrist
  for the rest) as a caveat that further confounds any DOF reading.

- **Fig 2**: replace the single observed-vs-DOF line with the two-panel
  `results/nullspace_floor/fig2_floor_reframe.png` story: (left) observed points, the
  random-Δq floor curve, and the per-robot analytic floor markers on the same axes,
  with elbow-tracked robots flagged; (right) the excess = observed − floor, showing it
  is a large positive band (~0.12–0.19) that is flat-to-slightly-decreasing in DOF.
  A reader then sees the non-trivial part (the gap) separated from the definitional
  part (the floor).

- Also downgrade "scaling law" wherever it appears (Attack #8) to nothing stronger
  than "the corrections are consistently well above the random floor across
  morphologies (18–31 DOF)."

## 7. Honest note on what this costs the paper

The paper loses its flagship "first evidence of a morphology scaling law" novelty
sentence. What remains is still a genuine, non-obvious, quantitatively-anchored
workshop result: **the optimizer's consistency corrections are ~16 points more
null-space-aligned than a random correction of the same dimension, uniformly across a
12-robot 18–31-DOF fleet** — which directly answers Attack #2's "isn't this just the
definition of null space" (no: a random vector gives 0.61–0.77, the optimizer gives
0.80–0.93; the excess is the content) and is now defended against the *right* control.
This is the honest, smaller, bulletproof version the reviewer explicitly said would
still be "a fine workshop result."
