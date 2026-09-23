#!/usr/bin/env bash
# v5 post pass: mild vignette (draw the eye to center-stage) + two-pass
# libx264 -crf 18 for a clean high-bitrate final. No frame interpolation.
# Usage: v5_post.sh <in.mp4> <out.mp4>
set -euo pipefail
IN="${1:?usage: v5_post.sh in.mp4 out.mp4}"
OUT="${2:?usage: v5_post.sh in.mp4 out.mp4}"
VF="vignette=angle=PI/5"
PASSLOG="$(mktemp -u)"
ffmpeg -y -loglevel error -i "$IN" -vf "$VF" -c:v libx264 -preset slow \
       -b:v 12M -pass 1 -passlogfile "$PASSLOG" -an -f null /dev/null
ffmpeg -y -loglevel error -i "$IN" -vf "$VF" -c:v libx264 -preset slow \
       -b:v 12M -pass 2 -passlogfile "$PASSLOG" -crf 18 -pix_fmt yuv420p \
       -movflags +faststart "$OUT"
rm -f "${PASSLOG}"* 2>/dev/null || true
echo "[v5_post] wrote $OUT"
