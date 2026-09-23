# Skill: aligning existing motion to a new video / audio

You have a motion (a set of pkls) and you want the robots to dance **in sync** with
a target video or its music. There are three regimes, in order of preference.

## Case A — motion extracted from the target video itself (identity map)

If you ran GVHMR on this exact clip, the mapping is trivial: robot render frame `k`
== source clip frame `k`, both 30 fps, offset only by whatever you trimmed. The
final composite is frame-aligned by construction (render frame 0 == source t=0).
No search. This is why self-extraction (`multi-person-extraction.md`) is the easy
path. Music: just pick the offset into the song where the dance should sit.

## Case B — reuse motion, align to a DIFFERENT video by AUDIO

When the target and your motion share the same song (e.g. two 科目三 covers), align
audio-to-audio:

1. Spectral-flux **onset envelope** of both audio tracks (~86 Hz), then a **2-D grid
   search** over tempo ratio `a ∈ [0.9,1.1]` and offset `b`, scoring **normalized
   cross-correlation (NCC)** of the two envelopes. The peak gives
   `source_time = a·target_time + b`.
2. Confirm with beat-lag NCC at 2–3 spot times (should all be ~0 lag, corr high).

Worked example (boyband _2, clean audio): same song/tempo →
`full1_time = 1.0000·boy_time + 13.9893` (a=1.0, b=+13.989); onset-NCC peak 0.87, a
clear global max; beat lag ≈ 0 at t=10/20/30 (corr .93/.88/.97).

Do the analysis in a **dedicated venv** (numpy/scipy/librosa), NOT the gmr env.

## Case C — audio is uninformative → align on MOTION activity

**Repetitive live-PA DJ tracks defeat audio alignment.** On the wedding-groomsmen
科目三 (`kemusan_boyband_4`), the 一笑江湖 DJ loop is harmonically uniform: chroma
similarity was ~0.94 at **every** offset (no peak), and the onset envelope was
buried in crowd noise. Chroma is uninformative; onsets are corrupted.

Fall back to **motion-activity cross-correlation** — align the *dance*, not the sound:

1. For both the target video and (a render of) your motion, compute a per-frame
   **activity envelope**: `ffmpeg fps=10, scale=64x36, gray`, then mean absolute
   frame-to-frame pixel difference. This is a 1-D "how much is moving" signal.
2. **Light smoothing, NO high-pass.** A high-pass filter kills the phrase-level
   structure that actually carries the alignment; keep it.
3. Cross-correlate the target's dance window against the motion's envelope → a
   **unique** peak where audio gave none.

Worked example: `full1_time = 0.978·boy4_time + 62.06`; dancing boy4 [17, 56.78] s →
motion frames [2330, 3498]. Tempo is soft (~±2%) but in-window mapped times stay
stable ±0.5 s. Region-confirmed on video (boy4 t=20 groomsmen arms-out == solo
full1 @81.6 s arms-out, ≠ the chroma-ambiguous full1 @22 s).

## Always visual-verify before rendering the full thing

Whatever method gives the mapping, **spot-check the pose at 2–3 timestamps** against
the source before committing to a multi-minute render — e.g. "at target t=20 s the
dancer's arms are out; does the mapped motion frame also have arms out?" Visual
sync is ground truth; nudge `b` on the actual robot render if needed. The automated
score only narrows the search.
