# Skill: delivery — naming, music, and pushing the videos out

## Export naming convention

In `~/code/GMR/outputs/humanoid_retargeting_export/`:

| file | what it is |
|------|-----------|
| `robot_dance_<name>.mp4` | the **silent** polished troupe render (vignette + x264 crf18) |
| `robot_dance_<name>_final.mp4` | the shippable cut: silent render **+ PIP of the source clip + music** |
| `robot_dance_<name>.gif` | short preview loop (fps 12–15, scaled) |
| `source_<name>.mp4` | the trimmed source clip kept alongside for reference |

The render scripts (`render_v6.sh`, `render_kemusan_full.sh`) produce the silent
`.mp4` + `.gif` and copy them in. The `_final.mp4` composite is a separate ffmpeg
pass (owned historically by the "editor" role) — it must NOT be overwritten by a
re-render.

## PIP + music composite

`robot_dance_<name>_final.mp4` = silent render + a picture-in-picture of the source
dance clip (bottom-right, 512×288 16:9 box, 2 px white@0.35 border, 12 px margin;
portrait sources letterboxed on `0x1a1a1a`; the PIP **fades out over 0.4 s** when the
source clip ends and the 3 s formation hold begins) + music (aac 192k, 0.5 s end
fade). **Frame-aligned by construction:** render frame 0 == source clip t=0, both
30 fps. Apply the music with `-ss <offset>` on the audio input.

### Verified per-dance music offsets

- **kemusan (科目三)** — source clip's own audio is silent. Music =
  `dance_videos/kemusan_song.mp3` ("一笑江湖 DJ版", 130 BPM), beat-aligned to the
  on-beat footfalls (every 0.46 s) at **offset 88.352 s** (footfall-vs-beat error
  <0.03 beat across all 49 steps). The source dancer is back-to-camera vs the
  front-facing robots — that is correct, do not "fix" it.
- **apt** — `dance_videos/apt_v2.mp4` audio @ **101.2 s**.
- **shuffle** — `dance_videos/shuffle_v1.mp4` audio @ **8 s** (soft intro beat).
- **miku** — no source audio (MMD download is video-only). Music = Noisestorm
  **"Crab Rave"** (125 BPM) `dance_videos/miku_crabrave_track.mp3`, aligned so the
  dance starts on the main drop downbeat: **offset 74.97 s**.
- **boyband / flashmob** — use the source clip's **own** audio (identical timelines,
  no fade); PIP fills the box.

Clip durations used for the finals: miku 22+3 s, kemusan 23+3 s, apt 22+3 s,
shuffle 25+3 s, kemusan_full ~153+3 s, boyband 56.8 s, flashmob v3 35.6 s.

## Push to the user's machines

- **Windows box `10.10.31.38`** (`E:\humanoid_retargeting`): has ssh(22)+smb(445),
  no stored creds — the **user runs the scp/copy interactively** with their own
  credentials. Suggest the command; don't assume you can authenticate.
- **Feishu (飞书)** via `cc-send-safe` (`/home/a/.local/bin/cc-send-safe`, a
  throttle-backoff wrapper). **Sending an `.mp4` directly FAILS** with
  `code=230055` ("type of file upload does not match the type of message") — a
  Feishu media-type mapping bug, unrelated to path/size. **Workaround: `zip -0` the
  mp4 and send the zip** (`--file x.zip`), verified working. Keep it **≤ 30 MB** —
  compress to 720p ~1.2–2.4 Mbps first for larger videos (the 135 MB full routine
  needed this).

## Naming caveat (kemusan_flashmob)
The motion pkls are named `*_kemusan_flashmob` (self-extracted), but the composite PIP/audio SOURCE is `dance_videos/kemusan_boyband_2.mp4`. Identity map: render t == source t; dance starts t=5.5 (source frame 165).
