# Skill: sourcing dance videos

The pipeline is only as good as the clip you feed it. Bad source → bad extraction →
bad robots.

## Selection criteria

- **Front-facing.** GVHMR is a monocular human-mesh recoverer; a front (or
  documented, consistent) view gives the cleanest limbs. Side-profile and
  back-to-camera clips extract but need a facing correction downstream (handled by
  `prep_web_dance.py`, which rotates the clip's mean yaw to face the audience).
- **Full body in frame.** Cropped-off feet break FK grounding; cropped arms break
  the choreography read.
- **Static camera** (or a documented shot table). A moving source camera injects
  camera motion into the recovered root — `run_clip.sh` passes GVHMR `-s`
  (static_cam) which skips DPVO and assumes a fixed camera.
- **REAL audio.** Verify the audio stream actually carries the music — one source
  had a *silent* audio stream (empty ~3 kbps). Check RMS/levels:
  ```bash
  ffmpeg -i clip.mp4 -map 0:a -af astats=metadata=1 -f null - 2>&1 | grep -i rms
  ```
  If the source audio is silent or wrong, source the song separately and beat-align
  it (see `delivery.md`: miku used an external Crab Rave track; kemusan used a
  separately downloaded 一笑江湖 DJ track).
- **Single subject, or a clear C位.** For group videos see
  `multi-person-extraction.md` (center-crop to isolate the lead).

## Verify candidates — never trust titles

Extract a few frames and look before committing to a download/inference run:
```bash
ffmpeg -i candidate.mp4 -vf "fps=1,scale=320:-1" -frames:v 8 /tmp/f_%02d.png
```
Confirm it's actually the dance, actually front-facing, actually full-body. Record
the exact **trim window** (start/end seconds) you'll feed to ffmpeg — that window is
the reproducible provenance of the clip.

## Platform gotchas

- **YouTube** — the bot-gate is intermittent; a download that 403s may succeed on
  retry or with a fresh session. Not reliable for unattended runs.
- **Bilingual/Bilibili** — serves ~480p without login; the search API rate-limits
  hard (HTTP 412). Prefer direct video URLs over programmatic search.
- Downloaded raws are kept in `~/code/GMR/dance_videos/` (multiple candidates per
  dance, e.g. `apt_v1/v2`, `kemusan_boyband_1..4`); the chosen, trimmed, 30-fps clip
  is staged at `~/code/GVHMR/inputs/dance_clips/<name>.mp4`.
