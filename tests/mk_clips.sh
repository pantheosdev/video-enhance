set -e
S=$1; N=$2   # source image, name
# clean: 16 frames panning, 862x454
ffmpeg -v error -y -loop 1 -i "$S" -vf "scale=1100:-2,setsar=1,crop=862:454:x='min(n*6\,iw-862)':y='min(n*2\,ih-454)',format=rgb24" -frames:v 16 -start_number 1 clean_$N/%04d.png
# normal light: mild noise + hard HEVC, 7.5 fps
ffmpeg -v error -y -framerate 7.5 -i clean_$N/%04d.png -vf "noise=alls=6:allf=t,format=yuv420p" -c:v libx265 -x265-params log-level=error -crf 38 -preset medium hevc_$N.mp4
# dark: gamma darken + strong noise + hard HEVC
ffmpeg -v error -y -framerate 7.5 -i clean_$N/%04d.png -vf "lutrgb=r='pow(val/255\,1.8)*255*0.45':g='pow(val/255\,1.8)*255*0.45':b='pow(val/255\,1.8)*255*0.45',noise=c0s=14:c1s=18:c2s=18:allf=t,format=yuv420p" -c:v libx265 -x265-params log-level=error -crf 36 -preset medium dark_$N.mp4
