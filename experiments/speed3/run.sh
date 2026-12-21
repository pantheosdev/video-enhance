export PATH=/opt/homebrew/bin:$PATH PYTORCH_ENABLE_MPS_FALLBACK=1
PY=~/video-enhance/venv/bin/python; S=${CLIPS:-clips}
for size in "c720.mp4 1280 720" "c1080.mp4 1920 1080"; do set -- $size
  echo "== $2x$3"
  $PY -W ignore compile_test.py $S/$1 $2 $3 2>&1 | grep -a "s/frame\|failed\|compile ("
  echo "-- with PYTORCH_MPS_FAST_MATH=1"; PYTORCH_MPS_FAST_MATH=1 $PY -W ignore compile_test.py $S/$1 $2 $3 eager 2>&1 | grep -a "s/frame\|failed"
  echo "-- with PYTORCH_MPS_PREFER_METAL=1"; PYTORCH_MPS_PREFER_METAL=1 $PY -W ignore compile_test.py $S/$1 $2 $3 eager 2>&1 | grep -a "s/frame\|failed"
done
