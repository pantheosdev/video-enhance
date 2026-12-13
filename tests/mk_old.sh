#!/bin/bash
# Makes 2010-style test clips from one photo: an interlaced DVD-quality clip,
# an old phone clip shot in a dim room, and a tiny web video.
# Usage: mk_old.sh photo.png
set -euo pipefail
src="$1"
# 60 frames, 640x480, slow pan across the photo
ffmpeg -v error -y -loop 1 -i "$src" -vf "scale=-2:600,crop=640:480:'min(iw-640,t*40)':'(ih-480)/2',fps=30,format=yuv420p,setsar=1" -t 2 -c:v ffv1 old_clean.mkv
# DVD: dim, noisy, interlaced, MPEG-2 1.5 Mb/s, 4:3 pixels
# (fast pan at 60 fields a second, so the fields really differ)
ffmpeg -v error -y -loop 1 -i "$src" -vf "scale=-2:900,crop=640:480:'min(iw-640,t*200)':'(ih-480)/2',fps=60000/1001,eq=brightness=-0.08:gamma=0.75,noise=c0s=8:c0f=t,scale=720:240,tinterlace=merge,setsar=8/9,setfield=tff" -t 2 -r 30000/1001 -c:v mpeg2video -b:v 1500k -maxrate 2000k -bufsize 1835k -minrate 0 -flags +ilme+ildct -top 1 -an old_dvd.mpg
# 2010 phone: dark room, heavy noise, MPEG-4 Part 2
ffmpeg -v error -y -i old_clean.mkv -vf "eq=brightness=-0.15:gamma=0.6,noise=c0s=14:c0f=t+u" -c:v mpeg4 -q:v 12 -an old_phone.mp4
# web video: 320x240 at 150 kb/s
ffmpeg -v error -y -i old_clean.mkv -vf "scale=320:240" -c:v libx264 -b:v 150k -an old_web.mp4
