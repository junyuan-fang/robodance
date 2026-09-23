# Skill: translating a source video's 运镜 into MjvCamera keyframes

Rendering is a per-frame `mj.MjvCamera` with four fields: `lookat` (x,y,z),
`distance`, `azimuth` (deg), `elevation` (deg). All camera moves are piecewise
**smoothstep**-eased keyframes (`u = a·a·(3−2a)`) so there are no velocity pops.
The camera looks toward **+y**, so **more-negative y is nearer the camera (front)**.
The v6 troupe spans x=[−3.6, 3.6], y=[0, −4.4] (10 robots, rows of 4 + front X2 pair).

Below are the actual keyframe tables from the shipped render scripts. Reuse them as
a vocabulary; read the source for the exact interpolation.

## 1. The default cinematic arc (`group_dance_v5.py`)

One continuous move in beats: **wide establish → push-in on the X2 lead pair →
lateral sweep down the line → recentre → crane up → high drifting finale.** Keyframes
are fractions of the animated segment, so the path scales to any clip length.

`CAM_KEYS` (v4, 6-robot):
```
(0.00, (0,-1.0,0.95), 11.0,  55, -20)   wide side establish
(0.18, (0,-2.1,0.70),  6.2,  75,  -7)   low dolly-in on the X2 lead pair
(0.40, (0,-1.6,0.80),  5.8, 125,  -9)   fast lateral sweep across the line
(0.60, (0,-1.3,0.95),  7.6,  90, -12)   recentre
(0.80, (0,-1.2,1.00),  9.0,  65, -26)   crane up
(1.00, (0,-1.5,0.95), 11.5, 115, -32)   high drifting finale
```
`CAM_KEYS_V6` (10-robot) is the same language, pulled back (distances 8.6–14.2) and
looking at the troupe's depth centre (y≈−2). **Azimuth is bounded to ~[70,112]:**
past ~115 the 7.2 m-wide grid smears and reads as a detached right column in stills.
Two direction reversals keep the energy.

**Constraints baked in:** distance never below ~6 (v4) / ~8.5 (v6) so the camera
never clips through a robot and all robots stay in frame at the push-in.

## 2. Long-form phased camera (clips > ~45 s)

For a multi-minute routine one arc is monotonous. `build_cam_cycle_keys()` tiles a
one-cycle template (`CAM_CYCLE_TEMPLATE`: establish→dolly-in→sweep→crane) into whole
cycles that each **return to the same wide establish pose**, so tiling is seamless.
The sweep direction **alternates each cycle** (`az = 91 ± amp·dir`, amp up to 21, so
all azimuths stay in [70,112]); the last cycle ends on a crane-up finale instead of
snapping back. CLI: `--cam_cycle_seconds 35` (default). Short clips fall back to the
single arc automatically; `<=0` forces the single arc. `render_kemusan_full.sh`
drives this for the 153 s routine (~4.4 cycles).

## 3. Centroid tracking (wandering choreography)

Web dances travel in XY (miku wanders ~1 m). With `--track_centroid 1` (default) the
camera `lookat` x/y is offset by the **smoothed mean displacement of the whole troupe
from its start-frame grid**, so the group stays framed as it drifts. Off = fixed
keyframed lookat.

## 4. Behind-the-formation push-in + 180° orbit (backs-to-camera entrance)

For a source where the group enters with **backs to camera then turns** (wedding
groomsmen), the robots can't walk in — make it **camera language**. From
`group_dance_boyband.py` / `_boyband_render_inline.py` (time-keyed, seconds):
```
[0,14)s   az 270 (behind), slow push-in dist 13→11 + crane-down el −14→−7 on their backs
[14,17)s  180° orbit az 270→90  ("the troupe turns to face us"), ease dist to 12.5
[17,end]  locked frontal wide  az 90, el −6, dist 13.5
```
The robots stay **frozen** in the ready pose through the whole reveal (see
`freeze-and-transitions.md`), so the motion doesn't fight the camera.

## 5. Pan-reveal + suspense freeze (crowd-POV entrance)

From `_flashmob_render_v3.py` (35.6 s flash-mob):
```
[0,5)s     crowd-POV pan: az 140→90 (off-axis→frontal), dist 10→13.5, el −9→−6
[5,5.5)s   locked wide, suspense beat (robots still frozen)
[5.5,end]  locked frontal wide az 90 el −6 dist 13.5 + handheld drift
```

## 6. Locked wide + sub-degree handheld drift

A "static" locked-off shot reads as dead-CG. Add barely-perceptible handheld life on
top of the locked pose: `az += 0.8·sin(2π·t/12)`, a similar tiny elevation term, and
a ~0.12 m lateral `lookat` sway — all **< 1° / < 0.15 m** and phased at incommensurate
periods (12/17/19/23/29 s) so it never looks periodic. Terms are zero at the moment
the locked shot begins so it doesn't step off the orbit landing.

## Scene / lighting (why robots read on a dark stage)

`BASE_SCENE_XML` in `group_dance_v5.py`: dark glossy floor (reflectance 0.45), dark
blue→black gradient sky, haze, and a stage rig — dim headlight + warm key spot +
magenta/cyan opposing side washes + a cool **back-rim directional** + a cool
**front-top fill**. The near-black Unitree H1 (and H2) **must** be separated from the
dark floor by BOTH a rim and a fill light (rim alone only edges it); dedicated
`h1_fill`/`h2_fill` spots aim at their back-row slots so they never sink to a black
blob in dim camera phases. Post: `v5_post.sh` adds a mild vignette + 2-pass x264
crf18. Full rationale in `~/code/GMR/outputs/DESIGN_v5.md`.
