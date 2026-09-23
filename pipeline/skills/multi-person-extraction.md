# Skill: extracting one dancer from a group video (GVHMR)

**Problem.** GVHMR (YOLO track → ViTPose → HMR2 → GVHMR) locks onto **one** person
for the whole clip. On a group video the tracker may grab a partial/edge dancer,
switch identity mid-clip, or average across bodies, giving a glitchy pkl.

**Fix: crop so the target is the only complete central figure.** Center-crop the
frame with ffmpeg before inference so the C位 (lead / center dancer) fills the
middle and the flanking dancers are cut off (partial bodies the tracker rejects).

Real example (the suit flash-mob v3): source was 1280×720 with a line of ~10
dancers. Crop kept the center 640-wide column, full height:

```bash
ffmpeg -y -i raw.mp4 -vf "crop=640:720:320:0" -r 30 -an \
  $GVHMR/inputs/dance_clips/<name>.mp4
```

`crop=W:H:X:Y` = keep a `W×H` window whose top-left is at `(X,Y)`. Here 640×720 at
x=320 is the middle third of a 1280-wide frame. The extract log confirmed the fed
frame size `(L,W,H) = (903, 640, 720)`, i.e. 903 frames at 640×720. This locked the
center dancer cleanly: 903 frames, facing-yaw std ≈ 12°, no identity switches.

**A bonus of self-extraction:** when the motion is extracted from the target video
itself, the opening "stand at attention" pose and the whole timeline come **for
free** — the audio→motion mapping is the identity (just the trim offset). No
cross-video timing search needed (contrast `timing-alignment.md`).

## Verifying you tracked the right identity

1. **Solo-render the G1 pkl** and eyeball it against the source frames at matched
   timestamps (use `_solo_render.py` in GMR, `MUJOCO_GL=egl`, 640×640). Same limbs
   doing the same thing at the same time = right person.
2. **Glitch scan** (cheap, catches identity switches / averaging):
   - **facing-yaw std** over the clip — a clean solo lock is tight (~12°); a wild
     std means the tracker jumped between people facing different ways.
   - **max per-frame DOF delta** — a single-frame spike in `abs(diff(dof_pos))` is a
     teleport (identity switch or a dropped-then-reacquired track). Clean motion has
     no per-frame joint jumps.
   The per-dance facing sidecars (`g1_<name>.facing.txt`, merged into
   `g1_facing.json`) already record `mean_root_yaw_deg` and `yaw_std_deg` — a low
   `yaw_std_deg` is the first signal the lock held.

## When cropping is not enough

If the target still can't be isolated (occlusion, crossing dancers), the clip is a
poor source — prefer a front-facing solo or a documented single-subject shot
(`sourcing.md`). Do not ship a glitchy pkl; a bad extraction poisons every
downstream robot.
