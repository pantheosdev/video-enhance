#!/bin/bash
# Run in a new empty directory with the completed split motion fixture as argument.
set -eu
root="$HOME/video-enhance"
py="$root/venv/bin/python"
here=$(cd "$(dirname "$0")" && pwd)
fixture=$(cd "$1" && pwd)
export PYTORCH_ENABLE_MPS_FALLBACK=1
for mode in trial scene; do
 mkdir "$mode"
 (
 cd "$mode"
 for x in clean edge edge-motion gpu-motion gpu fp32-motion fp32 fp32-faces gpu-faces edge-faces timeline.json;do
    test -e "$fixture/$x"
    ln -s "$fixture/$x" "$x"
 done
 if test "$mode" = trial;then
   "$py" "$here/guard.py" --pair-only
 else
   "$py" "$here/guard.py"
 fi
 if test -n "$(find selected -name '*.png' -print -quit)";then
   /usr/bin/time -p "$py" "$root/upscale_esr.py" selected safe --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >up.log 2>&1
   for f in selected/*.png;do cmp "safe/${f##*/}" "gpu/${f##*/}";done
 fi
 cp "$here/../post.py" .
 bash "$here/../post.sh" safe >post.log 2>&1
 )
done
cd scene
"$py" "$here/audit.py"
