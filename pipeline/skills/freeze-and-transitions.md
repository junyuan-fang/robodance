# Skill: freezing robots and entering the live timeline

Many shots hold the troupe still (an entrance beat, a camera reveal) before the
dance starts. Two rules make this look intentional instead of broken.

## Rule 1 — never freeze on a mid-step frame

The audio/motion mapping's dance-start frame is often a **mid-step** pose (one leg
raised, weight shifting). Holding that for several seconds looks like a bug — a robot
frozen mid-stride on one foot.

Instead, **scan a window (±~35 frames) around the mapped start and pick the most
planted, upright frame.** Score each candidate and take the minimum of:

```
score(f) = root_xy_velocity(f) + max_dof_velocity(f) − root_height(f)
```

i.e. prefer low root translation speed, low joint speed (statically standing), and
**high** hip height (both feet down, not crouched mid-move). Velocities are
frame-to-frame diffs of `root_pos[:, :2]` and `dof_pos`.

Worked examples:
- Boyband (`_boyband_render_inline.py`): mapped start `mf(17)=2331` was mid-step;
  froze on **2362** (nearest planted frame) instead.
- Boyband _2 (`_flashmob_render_inline.py`): froze on **547**.
- Flash-mob v3 (`_flashmob_render_v3.py`): motion starts already standing at
  attention (self-extracted, `FREEZE_F=0`) — no scan needed.

## Rule 2 — morph into the live timeline, don't cut

Freezing on a planted frame that isn't the true dance-start frame means there's a
pose gap when the dance begins. Bridge it with a short (~0.3 s) **morph**, not a hard
cut:

- **lerp** `root_pos` and `dof_pos` from the freeze pose to the mapped timeline pose,
- **slerp** the `root_rot` quaternion (xyzw),
- weight by a smoothstep `w = j·j·(3−2j)` over the blend frames.

After the blend completes (`w ≥ 1`) the pose equals the exact mapped timeline, so
**sync is intact** — the morph only smooths the entry, it doesn't drift timing. See
the `BLEND_S = 0.3` blocks in `_boyband_render_inline.py` /
`group_dance_boyband.py` (the latter exposes `--blend_seconds`).

## Keeping the frozen formation on its grid

Set each robot's XY origin to its position at the **dance-start** frame, so the
formation is on-grid the instant dancing begins and the freeze (holding an earlier
frame) sits at most a fraction of a second of wander off-grid. During a locked wide
shot, add smoothed troupe-centroid drift to the camera lookat so a traveling
formation stays framed (`disp` convolution in the mimic scripts).
