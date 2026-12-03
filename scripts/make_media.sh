#!/usr/bin/env bash
# Convert the raw OpenCV mp4v demo into an H.264 MP4 and a small README GIF.
set -euo pipefail
FFMPEG=${FFMPEG:-ffmpeg}
IN=${1:-demo/demo_raw.mp4}
OUT_DIR=$(dirname "$IN")
"$FFMPEG" -y -loglevel error -i "$IN" -c:v libx264 -preset slow -crf 23 -pix_fmt yuv420p \
  -movflags +faststart "$OUT_DIR/demo.mp4"
# GIF: 8 fps, 640 px wide, 2x speed segment of the first ~20 s, palette-optimised
"$FFMPEG" -y -loglevel error -t 20 -i "$IN" \
  -vf "setpts=0.5*PTS,fps=8,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  "$OUT_DIR/demo.gif"
ls -lh "$OUT_DIR/demo.mp4" "$OUT_DIR/demo.gif"
