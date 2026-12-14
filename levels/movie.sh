#!/usr/bin/env bash
set -euo pipefail
ffmpeg -y -loglevel error -loop 1 -i Levels-Spectrogram.png -i Levels-AB.wav \
 -f lavfi -i 'color=white:size=4x178:rate=30' -f lavfi -i 'color=white:size=2x86:rate=30' \
 -filter_complex "[0:v]fps=30,drawtext=text='ORIGINAL':enable='lt(t,7.61904762)':x=1030:y=36:fontcolor=0x6be7cf:fontsize=24,drawtext=text='SYNTH':enable='gte(t,7.61904762)':x=1030:y=36:fontcolor=0xffd182:fontsize=24[base];[base][2:v]overlay=x='93+1121*mod(t,7.61904762)/7.61904762':y='if(lt(t,7.61904762),136,361)'[moving];[moving][3:v]overlay=x='93+1121*mod(t,7.61904762)/7.61904762':y=590" \
 -t 15.23809524 -pix_fmt yuv420p -c:v libx264 -preset veryfast -crf 16 -c:a aac -b:a 288k Levels-AB.mp4
