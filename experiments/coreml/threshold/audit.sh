set -eu
root="$HOME/video-enhance"
export PYTORCH_ENABLE_MPS_FALLBACK=1
for mode in gpu ne; do
  test $(find "$mode" -name '*.png'|wc -l) -eq 41
  for common in 0 1; do
    label="$mode-$common"
    PLAN_ONLY=1 DETECT_COMMON="$common" RECORD="$label.json" "$root/venv/bin/python" audit.py "$mode" --codeformer-dir "$root/tools/CodeFormer" --src-scale 1.5 --count 40 --detect-short 720 --device mps --anchor clean --anchor-size 1920 1080 --output "$label-out" > "$label.log" 2>&1
  done
done
