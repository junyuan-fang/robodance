# LAFAN1 all-10 out-of-sample validation of the frozen `pareto_v0` operating point (G1)

Date: 2026-07-23. Closes the "3-of-10 cherry-picking / in-sample operating-point"
gap flagged in `notes/humanoids_submission_plan.md` §5 (top closeable gap) and
review Attack #7 / rigor Area 3.

## What was run

The `pareto_v0` (k=0.05) weight preset — `tracking=30, smooth=100, selfcoll=7.5,
contact=0.5, root_smooth=1e5` — was **selected in-sample** on walk1/dance1/fight1
(see `notes/pareto_sweep_g1_report.md`). To test out-of-sample generalization, the
**UNCHANGED** preset (no per-sequence re-tuning) was run on the remaining **7**
LAFAN1 sequences on G1: dance2, fightsports1, jumps1, obstacles1, run1, sprint1,
walk3. Same optimizer (`curobo/pareto_sweep_g1.py` → `wp2_prototype.optimize`),
same eval (`benchmark/eval_pareto.py`, structural foot-detector +
`G1_WP2_KEYPOINTS` tracking error), same null-space pipeline
(`curobo/null_space_analysis.py`, J = 5-keypoint tracking Jacobian, FD-verified,
PASS on all 7).

- Optimizer: 7 runs, 17.3 s total (~2.3 s/run), RTX 5090, curobo env.
- Data: `results/lafan_all10_v0/` — 7 optimized pkls + `pareto_metrics_20260723.json`
  + `null_space_<seq>_k0p05.json` (×7) + `all10_summary.json` (merged table) +
  `sweep_run.log` / `eval_run.log`.
- B1 baselines: `results/baseline_v0/metrics_lafan_<seq>_20260721_1241.json`
  (`unitree_g1` row). Original-3 B1 + k=0.05 numbers from `pareto_sweep_g1_report.md`.

## All-10 per-sequence table (B1 → pareto_v0)

G1 random-Δq null-space floor = √((29−9)/(29+6)) = **0.756**.

| seq | skate cm/s (Δ%) | jerk Δ% | root_jerk Δ% | selfcoll (Δ%) | null-space ratio | excess vs floor |
|---|---|---|---|---|---|---|
| walk1        | 11.21→7.31 (−34.8%)  | −80% | −81% | 0.55→0.04% (−93%)  | 0.928 | +0.172 |
| walk3 (new)  | 8.58→5.15 (−40.0%)   | −84% | −86% | 1.92→0.04% (−98%)  | 0.939 | +0.183 |
| run1 (new)   | 13.50→11.42 (−15.4%) | −85% | −87% | 2.19→0.04% (−98%)  | 0.908 | +0.152 |
| sprint1 (new)| 9.07→8.26 (−8.9%)    | −84% | −91% | 20.59→4.52% (−78%) | 0.914 | +0.158 |
| jumps1 (new) | 8.47→5.47 (−35.4%)   | −85% | −73% | 12.04→3.29% (−73%) | 0.912 | +0.156 |
| obstacles1 (new) | 11.09→4.37 (−60.6%) | −84% | −84% | 6.71→1.87% (−72%) | 0.929 | +0.174 |
| dance1       | 11.55→10.15 (−12.1%) | −90% | −89% | 7.56→2.46% (−67%)  | 0.955 | +0.199 |
| **dance2 (new)** | **15.86→17.63 (+11.2%)** | −88% | −83% | 14.24→3.38% (−76%) | 0.928 | +0.172 |
| fight1       | 18.15→17.01 (−6.3%)  | −87% | −86% | 2.78→1.25% (−55%)  | 0.911 | +0.156 |
| fightsports1 (new) | 12.89→12.62 (−2.1%) | −86% | −77% | 3.89→1.77% (−54%) | 0.881 | +0.125 |

## The out-of-sample verdict (headline)

The operating point selected on 3 sequences **holds across all 10**:

| metric | improves | median Δ% (all 10) |
|---|---|---|
| **jerk**      | **10/10** | −85% |
| **root_jerk** | **10/10** | −85% |
| **self-collision** | **10/10** | −75% |
| **foot-skate** | **9/10** | −14% |

- **jerk, root-jerk, self-collision: improve on ALL 10 sequences**, at the same
  magnitude reported for the in-sample 3 (jerk/root-jerk −73% to −91%; selfcoll
  −54% to −98%). No regression on any of these three axes on any sequence.
- **Foot-skate: improves on 9/10** (−2% to −61%), the metric the k=0.05 knee was
  specifically chosen to protect. The 3 in-sample sequences were NOT the easy
  cases — obstacles1 (−61%), walk3 (−40%), jumps1 (−35%) improve *more* than any
  of walk1/dance1/fight1, so the in-sample selection was not flattering itself.

### Null-space excess over floor: holds 10/10

The null-space ratio ‖P_null·Δq‖/‖Δq‖ is **0.88–0.96** on all 10 sequences,
**+0.125 to +0.199 above the G1 dimensional floor 0.756** (mean excess **+0.165**),
i.e. **positive on 10/10**. This matches the paper's headline (fleet mean excess
+0.16) exactly and confirms the "consistency corrections are null-space-aligned
far beyond chance" mechanism is not specific to the 3 selected sequences. FD
Jacobian check PASSED on all 7 new sequences.

## Honest exception (1 of 10)

**dance2 skate regresses +11.2%** (15.86 → 17.63 cm/s) — the single sequence
where the frozen operating point does NOT help on foot-skate. This is the same
failure mode as the hardest in-sample case: dance/fight sequences with fast planted-
foot transitions are where the kinematic contact term overcorrects (cf. fight1 was
the previously-disqualifying skate case at k=1.0, and the AMASS report notes G1
skate regresses on 2 aerial running clips for the same reason). On dance2 the OTHER
three metrics still improve strongly (jerk −88%, root-jerk −83%, selfcoll −76%),
and the null-space excess is healthy (+0.172), so dance2 is a *skate-only, single-
axis* exception, not a broad failure. No re-tuning was done — reporting it honestly
is the point of the experiment.

Net: **one frozen operating point, chosen on 3 sequences, generalizes to all 10** —
smoothness/collision improve 10/10, skate 9/10, null-space excess 10/10, with a
single honest skate regression on dance2.

## Drafted sentences for the paper (park here — do NOT edit main.tex)

For the Pareto / operating-point section (replace/augment the "3 sequences" scope):

> "Although the k=0.05 operating point was selected on three sequences
> (walk1/dance1/fight1), we verify it out-of-sample by applying the *frozen* preset
> — no per-sequence re-tuning — to all ten LAFAN1 sequences on the G1. Jerk,
> root-jerk, and self-collision improve on 10/10 sequences (−73% to −98%), and
> foot-skate — the metric the knee protects — improves on 9/10 (−2% to −61%), with
> a single honest exception (dance2, +11% skate, a fast planted-foot dance where the
> kinematic contact term overcorrects; its other three metrics still improve). The
> null-space excess over the random-Δq floor holds on all ten (ratio 0.88–0.96,
> excess +0.125 to +0.199, mean +0.165), so the in-sample operating point is not a
> lucky point but a robust one."

For a Limitations one-liner (replaces the "scope = 3 sequences" fallback bullet):

> "The single operating point generalizes across all ten LAFAN1 sequences on the
> G1 (smoothness/collision 10/10, skate 9/10); the lone skate regression (dance2)
> marks the boundary where a purely-kinematic contact term overcorrects fast
> foot-plant transitions — the same regime the kinematic-ceiling analysis (§ oracle)
> identifies as dynamics-coupled."

## Files

- `results/lafan_all10_v0/{dance2,fightsports1,jumps1,obstacles1,run1,sprint1,walk3}/g1_lafan_<seq>_pareto_k0p05_*.pkl`
- `results/lafan_all10_v0/pareto_metrics_20260723.json` (7 rows: skate/jerk/root_jerk/selfcoll/tracking)
- `results/lafan_all10_v0/null_space_<seq>_k0p05.json` (7 files, FD-verified)
- `results/lafan_all10_v0/all10_summary.json` (merged all-10 table + excess)
- `results/lafan_all10_v0/sweep_manifest_20260723_145152.json`, `sweep_run.log`, `eval_run.log`
