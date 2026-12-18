set -eu
base="$HOME/video-enhance"
export PYTORCH_ENABLE_MPS_FALLBACK=1
for name in "$@";do
 "$base/venv/bin/python" "$base/face_repair.py" "$name" --codeformer-dir "$base/tools/CodeFormer" --src-scale 1.5 --timeline timeline.json --detect-short 720 --device mps --anchor clean --anchor-size 1920 1080 --output "$name-faces" >"$name-face.log" 2>&1 || { tail -c 450 "$name-face.log"; exit 1; }
 tail -c 64 "$name-face.log"
 PYTHONPATH="$base" "$base/venv/bin/python" post.py "$name"
done
