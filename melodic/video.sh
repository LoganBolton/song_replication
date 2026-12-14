#!/usr/bin/env bash
set -euo pipefail
ffmpeg -y -loglevel error -loop 1 -i Pulse-Spectrogram.png -i Pulse-AB.wav \
  -f lavfi -i 'color=white:size=4x186:rate=25' \
  -filter_complex "[0:v]drawtext=text='PLAYING  REFERENCE':enable='lt(t,8.57142857)':x=965:y=48:fontcolor=0x78dfcd:fontsize=22,drawtext=text='PLAYING  CODE SYNTH':enable='gte(t,8.57142857)':x=965:y=48:fontcolor=0xffd18b:fontsize=22[bg];[bg][2:v]overlay=x='102+1122*mod(t,8.57142857)/8.57142857':y='if(lt(t,8.57142857),125,359)'" \
  -t 17.142857 -pix_fmt yuv420p -c:v libx264 -preset veryfast -crf 16 -c:a aac -b:a 256k Pulse-AB.mp4
