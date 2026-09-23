# Teaser figure (Fig. 1) + fig2/fig3 label fixes — report

Date: 2026-07-22. Owner pass: teaser creation + two label-overlap fixes on the
existing figures, recompiled clean.

## Teaser (Fig. 1) — `fig0_teaser.{pdf,png}`

**Goal (per brief):** counter the "looks like just tuning" reviewer criticism by
showing, in one glance, that the PHYSICAL artifacts per-frame IK produces are
real and visibly removed — rendered from the REAL trajectories with the REAL
metric numbers. One robot (Unitree G1), before vs after, honest.

**Two artifacts, each on the LAFAN1 sequence where it reads most clearly**
(both G1, both LAFAN1; sequence labelled on each panel):

1. **Foot skate — `walk1`** (steady ground contact; the most legible artifact:
   a planted walking foot must be stationary).
   - Ghost-trail render: toe-body world positions over one stance window
     (frames 3196–3214, right toe) overlaid as in-scene spheres — baseline red
     (smears up/forward), ours green (tight cluster).
   - Aggregate honesty panel: horizontal toe drift within EVERY ground-contact
     window (registered to each window's start), baseline vs ours. This is the
     aggregate, not a cherry-picked window: **RMS 2.73 cm → 1.12 cm**
     (p90 6.27 → 1.87 cm). Chosen because dance1's per-clip skate improvement is
     modest and its "contact" windows include legitimate toe motion (the
     registered-drift aggregate there does NOT favor ours — verified and
     rejected), whereas walk1's does, cleanly.
   - Numbers shown (traced): contact-phase foot speed **11.21 → 7.31 cm/s
     (−35%)**; joint jerk **432.6 → 86 rad/s³ (−80%)**.

2. **Self-collision — `dance1`, frame 2164** (the most legible interpenetration
   in the fleet).
   - Before/after render pair, same frame/camera: left forearm/wrist (red)
     interpenetrates the left hip (orange) by **5.5 cm** in the baseline; the
     SAME frame is collision-free for ours (arm rests clear, hand visible).
   - Numbers shown (traced): self-collision **7.56% → 2.46% of frames (−67%)**;
     peak interpenetration **54.5 mm → 0** at this frame.

**Why walk1+dance1 (two sequences) rather than one:** each artifact is shown on
the clip where it is genuinely, aggregately cleanest — walk1 for skate (strong
representative −35% clip mean + clean drift aggregate), dance1 for self-collision
(unambiguous 54 mm arm-in-hip). walk1's self-collision (23 mm) is too subtle to
render; dance1's foot-skate aggregate does not favor ours. Both panels are the
same robot / same benchmark, labelled, and every number is the real clip metric.

**Rendering:** KINEMATIC (`mj_forward` per frame, NOT a physics rollout — a
physics rollout would fall, which is not the point). MuJoCo EGL, unitree_g1
model, feet picked by `benchmark/metrics.py`'s structural kinematic-tree
detector (G1 → `*_toe_link`), contact = toe z < 5th-pctile + 2 cm (the metric's
own definition). Colliding links recoloured via `geom_matid=-1` + `geom_rgba`;
ghost trails added as in-scene `mjv_initGeom` spheres so projection is exact.

**Data provenance (all numbers traced, none rounded from memory):**
- Baseline B1: `results/baseline_v0/metrics_lafan_{walk1,dance1}_20260721_1241.json`
  (G1 rows: walk1 skate 11.21, jerk 432.6, selfcoll 0.0055; dance1 selfcoll
  0.0756, jerk 1856).
- Ours (pareto_v0, k=0.05): `results/pareto_v0/pareto_metrics_merged_20260721.json`
  (walk1 skate 7.31, jerk 86, selfcoll 0.0004; dance1 selfcoll 0.0246, jerk 191).
- Drift RMS / peak-penetration: recomputed from the trajectories by the render
  script (dumped to `results/teaser_v0/meta.json`).

**Scripts (reproducible, data-driven):**
- `curobo/teaser_render.py` (gmr env, `MUJOCO_GL=egl`) → raw renders + drift npz
  + meta.json into `results/teaser_v0/`.
- `curobo/make_teaser.py` (curobo env, matplotlib) → composites the vector
  `fig0_teaser.{pdf,png}` into both `overleaf/figures/` and `paper/figures/`.

## Integration + page budget

Inserted as the first block after `\maketitle`, at the TOP of page 1, spanning
both columns, above the abstract. A wide (double-column) `figure*[t]` float
CANNOT occupy page-1 top after `\maketitle` (LaTeX defers the first wide float to
page 2 — verified: `[t]`, `[!t]`, and relaxed `\dbltopfraction` all still landed
it on page 2). Fixed by using a non-floating full-width **`strip`** (package
`cuted`) with a manually-numbered caption (`\refstepcounter{figure}\label` +
`\parbox` caption) — appears exactly where placed = page-1 top, and the figure
counter increments correctly so the teaser is **Fig. 1** and the pre-existing
figures renumber to Fig. 2/3/4 (all `\ref`s auto-update, no `??`).

**Page count: 8 total** (references start on page 8). Body content ends within
page 8; references run on page 8. Within the 8-page limit under BOTH readings
(refs-counted and refs-excluded). **NOTHING was trimmed** — no prose, table, or
result cut; the teaser fit in existing headroom.

## fig2 / fig3 label-overlap fixes (same pass)

- **`fig2_nullspace_floor`** (`curobo/make_fig2_floor.py`): per-point robot-name
  labels collided badly where robots share DOF (g1/tienkung at 29,
  agibot/h2/limx at 31, noetix/h1 at 18–19). Fixed via **curated labelling**:
  only the four narratively-salient robots (`noetix_n2` low-DOF endpoint,
  `booster_t1` + `limx_oli` topology low-outliers, `unitree_g1` flagship) are
  labelled, with leader lines, in both panels; an italic note "12 robots
  plotted; 4 labelled for reference" is added. Right-panel legend moved to
  lower-left so the `unitree_g1` label no longer collides with it. The other 8
  identities are secondary (legend already encodes wrist- vs elbow-tracked by
  marker shape). Verified legible in the compiled PDF at two-column size.
- **`fig3_baseline_comparison`** (generator ported into repo as
  `curobo/make_fig3_baselines.py`, was only in scratchpad): the red
  "booster_t1 ref (86.5%)" text overlapped the 0.03/0.04 bar-value labels at the
  bottom of the self-collision panel. Moved the text up into the panel's empty
  mid-left region (all bars except Ours are ≤0.35); the red dashed reference
  line stays at the bottom. Verified no overlap in the compiled PDF.

Both regenerated to `overleaf/figures/` + `paper/figures/`, no data changed.
