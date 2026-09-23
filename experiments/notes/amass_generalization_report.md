# Cross-dataset generalization: AMASS / ACCAD (out-of-distribution replication)

Date: 2026-07-22. Tests whether the paper's two findings — (1) the `pareto_v0`
fidelity-vs-consistency artifact improvements and (2) the null-space mechanism
claim — replicate on a SECOND, out-of-distribution motion dataset (AMASS ACCAD:
different mocap rig, different subjects, 120 fps source, much shorter clips), not
just LAFAN1.

> **IMPORTANT framing note (reconciled with `notes/nullspace_floor_report.md`,
> 2026-07-22).** The adversarial review settled that the raw null-space ratio's
> rise with DOF is *mostly a dimensional-counting artifact* (a random Δq of the
> same dimension already lands `sqrt((n-9)/(n+6))` = 0.61–0.77 in the null space,
> and that floor rises with DOF even faster than the observed ratio). The
> "morphological SCALING LAW" framing is DROPPED. The SURVIVING, optimizer-specific
> claim is the **excess over the random-Δq floor**: on LAFAN1 the corrections land
> ~0.16 *above* the floor uniformly across the fleet (mean +0.159, t=22.7,
> p=1.4e-10), far more null-space-aligned than chance. This report therefore
> frames the cross-dataset test around the EXCESS, not the raw-ratio slope. (An
> earlier draft of this report/main.tex used the deprecated "scaling law"
> framing; corrected here. The raw-ratio regression numbers are retained below
> only as the dimensional-floor reference, explicitly labelled as such.)

## Bottom line up front

**Both findings replicate cleanly across datasets, under the corrected framing.**

1. **Artifact improvements replicate** (full fleet incl. G1, 12 robots × 12
   AMASS sequences = 144 cells, `pareto_v0` vs the per-frame-IK B1 baseline):
   jerk **-85%** (144/144 cells improve), root_jerk **-90%** (144/144), foot-skate
   **median -60.5%** (130/144 improve; mean -45.8%), self-collision **-26%** mean
   where the baseline has headroom. Same magnitudes and same qualitative pattern
   as LAFAN1.
2. **The surviving null-space claim (excess over the random-Δq floor) replicates.**
   The random floor `sqrt((n-9)/(n+6))` is a pure function of actuated DOF, so it
   is dataset-independent by construction (identical for a robot on LAFAN1 and
   AMASS). Excess = observed − floor:
   - **AMASS: mean excess +0.138 (range +0.088…+0.177), every robot above floor,
     one-sample t=16.1, p=5.5e-9.** vs **LAFAN1 mean excess +0.159 (t=22.7, p=1.4e-10).**
   - **The excess is flat-to-slightly-negative in DOF on AMASS too** (slope
     -0.0033, r=-0.51, p=0.093; Spearman ρ=-0.59, p=0.044) — matching LAFAN1's
     excess (slope -0.0028, r=-0.53, p=0.074). So the *reframed* finding ("large
     excess over floor, NOT a DOF scaling law") replicates on both datasets: the
     second dataset independently corroborates the floor analysis.
   - Per-robot excess correlates **r=0.920 (p=2.3e-5)** between the two datasets.

The one honest caveat (Q3): AMASS ratios/excess sit **systematically ~0.021
lower** than LAFAN1's per robot (all 12 lower, mean |Δ|=0.021), a small uniform
out-of-distribution downshift that preserves the fleet-wide pattern. And G1
specifically regresses on 2 short highly-aerial running clips (below).

## Sequences (12, spanning motion intensity to mirror LAFAN1's walk/run/fight spread)

Picked from AMASS/ACCAD to match LAFAN1's intensity axis apples-to-apples:

| slug | ACCAD source | frames@30fps | class |
|---|---|---|---|
| w_m2_turnaround | Male2Walking/B15_Walk_turn_around | 225 | walk |
| w_f1_turnaround | Female1Walking/B15_walk_turn_around | 318 | walk |
| w_m1_turnchange | Male1Walking/Walk_B16_Walk_turn_change | 363 | walk |
| r_m2_hop | Male2Running/C18_run_to_hop_to_walk | 135 | run |
| r_f1_standback | Female1Running/C6_stand_to_run_backwards | 224 | run |
| r_m2_standback | Male2Running/C6_stand_to_run_backwards | 174 | run |
| mart_extended1 | Male2MartialArtsExtended/Extended_1 | 602 | martial (fight1 analog) |
| mart_form1 | Male2MartialArtsExtended/Form_1 | 555 | martial |
| kick_double | Male2MartialArtsKicks/G16_double_kick | 119 | martial |
| mart_turnaround | MartialArtsWalksTurns/E1_Turn_around_right | 430 | martial |
| gen_lookaround | Male1General/General_A4_Look_Around | 478 | general |
| gest_conversation | Female1Gestures/D3_Conversation_Gestures | 1521 | gesture |

The `Male2MartialArts*` set is the AMASS analog of LAFAN1's `fight1` (hardest,
most dynamic). List frozen in `curobo/amass_seqs.txt`.

## Robots (12 — full fleet, matching LAFAN1's published n=12 for direct comparison)

noetix_n2 (18), unitree_h1 (19), booster_t1 (23), pm01 (24), pnd_adam (25),
unitree_h1_2 (27), kuavo (29), tienkung (29), unitree_g1 (29), agibot_x2 (31),
unitree_h2 (31), limx_oli (31). DOF span 18–31, 8 distinct DOF values. Reuses
the exact cuRobo configs / joint-order maps / foot offsets validated (0.001 mm
FK cross-check) for the LAFAN1 fleet — no per-robot re-derivation.

## Pipeline (entry differs from LAFAN1, converges at the G1 pkl, reuses everything)

LAFAN1 entered via bvh; AMASS enters via SMPL-X npz. Both converge at a G1 pkl
and share ALL downstream steps.

1. **AMASS npz → G1 pkl** (`curobo/amass_smplx_to_g1.py`, gmr env). GMR's own
   `scripts/smplx_to_robot.py` `load_smplx_file()` is **broken for AMASS**: it
   builds the SMPL-X body model without `num_betas=`, defaulting to 10 while
   ACCAD npz ship 16 betas → `einsum` shape mismatch (26 vs 20) — exactly the
   "verify load_smplx_file handles the npz" gotcha flagged in `notes/datasets.md`.
   Fixed in a self-contained wrapper (num_betas matched to the npz) rather than
   mutating GMR's shared library. The GMR helper `get_smplx_data_offline_fast`
   already SLERP-resamples 120→30 fps (frame_skip=4), so **no manual decimation**
   needed. Output pkl is byte-compatible with the GMR convention (root_pos Nx3,
   root_rot Nx4 xyzw, dof_pos Nx29, fps=30). VERIFIED: all 12 convert with
   plausible root heights (0.76–0.85 m), rendered 3 solo G1 frames per clip
   (upright, grounded, natural walk/turn poses).
2. **prep_web_dance.py --no_trim** (ground+face) → `g1_amass_<slug>_stage.pkl`.
   Grounding shifts all small (≤6 cm); root_z means 0.76–0.85 m. (`curobo/amass_stage1.sh`.)
3. **g1_pkl_to_csv.py** → ccrp source CSV (36 cols, verified).
4. **ccrp fleet retarget** (robot_retargeter env) G1 → 11 fleet robots
   (`curobo/amass_stage2.sh`, per-cell robust). 132/132 retargets, 0 failures;
   all robot root heights morphologically plausible.
5. **cuRobo `pareto_v0` optimize** (curobo env, `curobo/amass_pipeline.py` for the
   11 fleet robots reusing `fleet_expand_3robot.optimize` unchanged;
   `curobo/amass_g1.py` for G1 via its own `wp2_prototype` path). 132 + 12 = 144
   runs, 0 errors, ~2 s/run.
6. **eval** (`benchmark/eval_fleet.py`, manifest-driven, unchanged) — B1 baseline
   AND optimized metrics via the same `metrics.py` pipeline; **null-space**
   (`curobo/run_null_space_amass.py` + a backward-compatible `--ref-pkl` override
   added to `null_space_fleet.py`; G1 via `amass_g1.py`). **FD verification
   passed on all 144 runs.**

## Q1 — Does `pareto_v0` improve the artifact metrics the same way as on LAFAN1?

**Yes.** Per-robot median Δ% vs each robot's own AMASS B1 baseline (median chosen
because 2 short aerial G1 running clips are large outliers — see Q3):

| robot | DOF | skate Δ% | jerk Δ% | root_jerk Δ% | selfcoll Δ% | null-space |
|---|---|---|---|---|---|---|
| noetix_n2 | 18 | -47.7 | -85.6 | -90.7 | -17.4 | 0.7812 |
| unitree_h1 | 19 | -56.2 | -85.1 | -91.1 | -19.5 | 0.8097 |
| booster_t1 | 23 | -61.6 | -86.5 | -90.7 | n/a¹ | 0.7990 |
| pm01 | 24 | -62.2 | -85.8 | -91.0 | -51.6 | 0.8496 |
| pnd_adam | 25 | -64.2 | -85.6 | -91.5 | -33.3 | 0.8704 |
| unitree_h1_2 | 27 | -69.4 | -86.3 | -91.0 | +29.8² | 0.8989 |
| kuavo | 29 | -45.1 | -84.6 | -91.1 | -41.9 | 0.8465 |
| tienkung | 29 | -63.3 | -85.5 | -90.8 | -29.2 | 0.8991 |
| unitree_g1 | 29 | -3.3³ | -88.6 | -90.4 | -22.5 | 0.9181 |
| agibot_x2 | 31 | -48.5 | -85.1 | -91.5 | -1.7 | 0.9108 |
| limx_oli | 31 | -62.9 | -84.7 | -91.5 | +0.0² | 0.8590 |
| unitree_h2 | 31 | -70.0 | -84.3 | -91.7 | -25.3 | 0.9013 |

**Overall (144 cells):** skate mean -45.8% / **median -60.5%** (130/144 improve),
jerk -85.2% (**144/144**), root_jerk -90.3% (**144/144**), selfcoll -25.9% mean
where headroom exists (excl. booster_t1). These are squarely in-family with
LAFAN1's fleet `pareto_v0` numbers (LAFAN1: skate -10% to -73%, jerk -77% to -90%,
root_jerk -82% to -93%).

¹ booster_t1 selfcoll excluded (known thigh/calf MJCF collision-geometry bug,
75–94% pose-independent baseline — same exclusion as LAFAN1). ² unitree_h1_2 /
limx_oli have very low baseline selfcoll (near 0), so tiny absolute changes give
large/positive %; not meaningful. ³ G1 skate — see Q3.

## Q2 — Does the surviving null-space claim (excess over the random floor) replicate?

**Yes, cleanly — including its correctly-downgraded "no DOF scaling" character.**

The random-Δq floor `floor(n) = sqrt((n-9)/(n+6))` (n = actuated DOF) is the
expected null-space ratio of a structureless correction of the same dimension.
It is dataset-independent (effective tracking rank is exactly 15 at every frame,
so the closed form holds), i.e. identical for a given robot on LAFAN1 and AMASS.
The optimizer-specific signal is **excess = observed − floor**:

| robot | DOF | floor | LAFAN1 obs / excess | AMASS obs / excess | Δexcess |
|---|---|---|---|---|---|
| noetix_n2 | 18 | 0.612 | 0.800 / +0.188 | 0.781 / +0.169 | -0.019 |
| unitree_h1 | 19 | 0.632 | 0.821 / +0.189 | 0.810 / +0.177 | -0.012 |
| booster_t1 | 23 | 0.695 | 0.816 / +0.121 | 0.799 / +0.104 | -0.017 |
| pm01 | 24 | 0.707 | 0.876 / +0.169 | 0.850 / +0.143 | -0.026 |
| pnd_adam | 25 | 0.718 | 0.891 / +0.172 | 0.870 / +0.152 | -0.020 |
| unitree_h1_2 | 27 | 0.739 | 0.909 / +0.170 | 0.899 / +0.160 | -0.010 |
| kuavo | 29 | 0.756 | 0.899 / +0.143 | 0.847 / +0.091 | -0.052 |
| tienkung | 29 | 0.756 | 0.928 / +0.172 | 0.899 / +0.143 | -0.029 |
| unitree_g1 | 29 | 0.756 | 0.931 / +0.175 | 0.918 / +0.162 | -0.013 |
| agibot_x2 | 31 | 0.771 | 0.918 / +0.147 | 0.911 / +0.140 | -0.007 |
| unitree_h2 | 31 | 0.771 | 0.918 / +0.146 | 0.901 / +0.130 | -0.016 |
| limx_oli | 31 | 0.771 | 0.887 / +0.116 | 0.859 / +0.088 | -0.028 |

- **The excess is large and positive on every AMASS robot**: mean **+0.138**
  (range +0.088…+0.177), one-sample t=16.1, **p=5.5e-9** — corrections are ~14
  points more null-space-aligned than a random correction of the same dimension.
  Directly replicates LAFAN1's +0.159 (t=22.7, p=1.4e-10). This is the paper's
  surviving, non-definitional mechanism claim, now on two datasets.
- **The excess does NOT scale with DOF on AMASS either** (slope -0.0033, r=-0.51,
  p=0.093; Spearman ρ=-0.59, p=0.044) — flat-to-slightly-negative, matching
  LAFAN1's excess (slope -0.0028, r=-0.53, p=0.074, n.s.). So the *reframed*
  conclusion — "the raw ratio's DOF-trend is the dimensional floor; the
  optimizer's excess is a large, roughly DOF-independent band" — is corroborated
  by a second, independent dataset.
- **Per-robot excess correlates r=0.920 (p=2.3e-5)** across datasets.
- FD verification clean on all 144 runs (0 near-rank-deficient frames).

**Dimensional-floor reference (raw-ratio regression — NOT a scientific claim,
retained only to show the floor artifact reproduces):** raw observed ratio vs DOF
gives AMASS slope +0.00837 (r=0.825) vs LAFAN1 +0.00888 (r=0.883). These slopes
matching across datasets is EXPECTED precisely because the floor (which drives
most of that slope) is dataset-independent — it is not evidence of a
morphological scaling law, and is reported here only for completeness /
consistency with `nullspace_floor_report.md`.

## Q3 — Cross-dataset robustness (honest divergences)

Broadly in-family, with two honest, reportable divergences — neither breaks the
findings:

1. **Uniform ~0.021 excess downshift** (above). Directionally consistent across
   all 12 robots → looks like a genuine property of ACCAD motion (its corrections
   sit marginally more in the tracking-relevant subspace, plausibly because
   ACCAD's shorter, more stylized single-action clips have less redundant
   full-body motion than LAFAN1's long continuous performances). The excess stays
   large and positive on every robot regardless, so the surviving claim holds.
2. **G1 skate on 2 short aerial running clips.** G1's median skate still improves
   (-3.3%), but its *mean* is +37% because `r_m2_hop` (10→68 cm/s, +577%) and
   `r_m2_standback` (12→30, +139%) regress hard. Both are short (<180-frame),
   mostly-airborne running clips where the purely-kinematic contact term
   overcorrects during genuine flight phases (no foot is actually in contact to
   lock). This is the SAME hard case documented for LAFAN1 `fight1` — dynamic
   /aerial motion is intrinsically hard for kinematic-only methods — surfacing
   here as an outlier because G1's grounded stage-pkl reference has less skate
   headroom than the ccrp-retargeted fleet references (fleet baseline skate
   ~15–17 cm/s vs G1's ~10). The fleet as a whole (130/144 cells improve) is far
   more robust than any single robot on any single hard clip.

## Verdict

**The paper's two SURVIVING findings replicate on a second, out-of-distribution
dataset.** The `pareto_v0` artifact improvements (jerk/root_jerk universal on
144/144 cells, skate robust on 130/144) hold, and the null-space *excess over the
random-Δq floor* (the claim that survived the adversarial review) replicates:
mean excess +0.138 on AMASS (p=5.5e-9) vs +0.159 on LAFAN1, large and positive on
every robot, flat-in-DOF on both. Crucially, the AMASS run **independently
corroborates the floor reframing**: the excess shows no DOF scaling on either
dataset, confirming the raw-ratio DOF-trend is the dimensional floor, not an
optimizer property. Honest caveats: a uniform ~0.02 excess downshift on ACCAD
(surviving claim unaffected), and the same dynamic-motion skate hard case
(visible as a G1 outlier on aerial running clips) already known from LAFAN1
`fight1`. Do NOT describe the AMASS result as a "scaling-law replication" — it is
a replication of the excess-over-floor result and of the floor reframing itself.

## Files / reproduction

- Conversion: `curobo/amass_smplx_to_g1.py` (num_betas fix), `curobo/amass_seqs.txt`.
- Stage 1/2: `curobo/amass_stage1.sh` (convert→prep→csv, gmr env),
  `curobo/amass_stage2.sh` (ccrp fleet retarget).
- Optimize+manifest: `curobo/amass_pipeline.py` (11 fleet robots),
  `curobo/amass_g1.py` (G1 opt+null-space in one).
- Null-space: `curobo/run_null_space_amass.py` (+ `--ref-pkl` override added to
  `curobo/null_space_fleet.py`).
- Eval: `benchmark/eval_fleet.py` (unchanged, manifest-driven).
- Data: `results/amass_v0/` — per-(robot,seq) optimized pkls + `opt_result_*`,
  `amass_manifest_*.json`, `amass_metrics_{opt,baseline}.json` (+ `_g1_`),
  `null_space_amass_agg.json` (+ `null_space_amass_g1_*.json`),
  per-run `null_space_*.json`, `amass_perrobot_summary.json`.
- Reference G1 pkls: `~/code/GMR/outputs/g1_amass_<slug>{,_stage}.pkl`; fleet
  ccrp pkls `~/code/GMR/outputs/<prefix>_amass_<slug>.pkl`.
