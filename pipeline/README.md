# robodance

Turn **any dance video** into a **cinematic video of a humanoid-robot troupe**
performing the same choreography on a lit stage.

A monocular clip goes through GVHMR (video → human motion), GMR + the ccrp
robot_retargeter (human motion → a fleet of different-sized humanoids), and a MuJoCo
cinematic renderer (lit stage, keyframed camera), then an ffmpeg pass composites the
source clip picture-in-picture with beat-aligned music.

**Start here:** [`CLAUDE.md`](CLAUDE.md) — architecture, the exact end-to-end command
sequence for a new video, the pkl format spec + per-robot DOF table, and the quality
gates. Per-lesson notes are in [`skills/`](skills/); the load-bearing scripts (copies)
and their index are in [`scripts/`](scripts/README.md).

This is a documentation/index project. The real code and outputs live in
`~/code/GMR`, `~/code/GVHMR`, and `~/code/robot_retargeter`; the scripts here embed
absolute paths into those repos.

## The troupe

10 robots (v6 layout, rows of 4): back row H2 · Kuavo · Tienkung 天工 · Unitree H1;
middle row Unitree G1 · ENGINEAI PM01 · Noetix N2 · Unitree G1; front-centre lead
pair of two AgiBot Lingxi X2. (The original v4 layout is 6 robots: four in a back
row + the two X2 in front.)

## Gallery — 7 produced videos

All in `~/code/GMR/outputs/humanoid_retargeting_export/` as
`robot_dance_<name>_final.mp4` (silent troupe render + picture-in-picture source clip
+ music), 1920×1080 @ 30 fps.

| video | source dance | length | notes |
|-------|--------------|--------|-------|
| `robot_dance_miku_final.mp4` | Hatsune Miku MMD dance | ~25 s | most dynamic (yaw std 67°); music = external "Crab Rave" aligned to the drop @74.97 s (MMD had no audio) |
| `robot_dance_kemusan_final.mp4` | 科目三 (Subject 3), short | ~26 s | source audio was silent; recovered "一笑江湖 DJ版" beat-aligned |
| `robot_dance_apt_final.mp4` | APT. dance | ~25 s | front X2 spread to 1.25 to clear a t≈9 s near-occlusion |
| `robot_dance_shuffle_final.mp4` | shuffle dance | ~28 s | side-profile source, faced-corrected |
| `robot_dance_kemusan_full_final.mp4` | full 科目三 routine | ~156 s | long-form phased camera (~4.4× 35 s cycles); 135 MB (compress+zip for Feishu) |
| `robot_dance_kemusan_boyband_final.mp4` | wedding-groomsmen 科目三 (2.56M views) | 56.8 s | camera-mimic: backs-to-camera entrance → 180° orbit reveal → locked front wide; motion **reused** from the full routine, aligned on motion-activity envelopes (audio was unusable) |
| `robot_dance_kemusan_flashmob_final.mp4` | suit flash-mob 科目三 | 35.6 s | v3: motion **extracted from the group video itself** by center-cropping to the C位; pan-reveal + suspense-freeze entrance |

Each also has a silent `robot_dance_<name>.mp4` and a `.gif` preview alongside.
