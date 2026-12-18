set -eu
base="$HOME/video-enhance"
for name in original filtered neural;do
 script=guard_audit.py; mode=gpu
 if test "$name" = original;then script=audit.py;fi
 if test "$name" = neural;then mode=ne;fi
 RECORD="$name.json" /usr/bin/time -p "$base/venv/bin/python" "$script" "$mode" --codeformer-dir "$base/tools/CodeFormer" --src-scale 1.5 --count 40 --detect-short 720 --device mps --anchor clean --anchor-size 1920 1080 --output "$name" >"$name.log" 2>&1
 tail -c 92 "$name.log"
done
