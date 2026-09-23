# robodance 🤖🕺

**Making 12 heterogeneous humanoid robots dance — from web dance videos to choreographed robot fleets, via monocular mocap and motion retargeting.**

https://github.com/junyuan-fang/robodance/raw/master/media/robot_dance_kemusan_flashmob.mp4

*12 different humanoid robots dancing 科目三 (Kemusan) in flashmob formation — 35s, 1080p, with the original dance in picture-in-picture. If the player above doesn't load, [click here](media/robot_dance_kemusan_flashmob.mp4).*

![teaser](media/teaser.gif)

## What is this?

An end-to-end pipeline that turns a dance video from the internet into a synchronized multi-robot performance:

```
web dance video
  → monocular human motion capture (SMPL)
  → cross-morphology motion retargeting (12 humanoid robots, 18–31 DoF)
  → whole-sequence trajectory optimization (GPU-batched)
  → cinematic multi-robot rendering (MuJoCo)
```

The fleet includes Unitree G1 / H1 / H2, AgiBot X2, Tienkung, Booster T1, PND Adam, EngineAI PM01, Kuavo, Noetix N2, LimX Oli and more — each with its own morphology, all dancing the same choreography.

## Notes

- Videos are rendered kinematically in MuJoCo from retargeted trajectories.
- Robot models belong to their respective vendors — get them from the official repos.
- This is a showcase repository (not actively maintained).

*More dances (APT, shuffle, Miku) coming soon.*

## Paper branch

Branch `paper` adds the Humanoids 2026 submission and its experiments:
`paper/` (LaTeX, submitted PDF, arXiv full version), `experiments/` (optimiser code, benchmark,
results, notes, env exports), `pipeline/` (the video-to-fleet pipeline docs and scripts).
