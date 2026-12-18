# prepare.sh ARCHIVE_FOLDER OUT more|dim LAB_PYTHON
# Clean and upscale every frame on the GPU, and the anchors also on the split path.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root="$HOME/video-enhance"
lab="$root/experiments/coreml"
v="$root/venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$v" "$here/inputs.py" "$1" "$2" "$3"
cd "$2/held"
"$v" "$root/restore.py" source clean --device mps --weights "$root/tools/restore/scunet_color_real_psnr.pth" >clean.log 2>&1
"$v" "$root/upscale_esr.py" clean gpu --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >gpu.log 2>&1
cd ..
mkdir -p sample/clean sample/gpu
"$v" - <<'PY'
import os
from pathlib import Path
clips = len(list(Path("held/source").glob("*.png"))) // 13
for kind in ("clean", "gpu"):
    for j in range(clips):
        for n in range(3):
            os.link(f"held/{kind}/{j*13+n*6+1:08d}.png", f"sample/{kind}/{j*3+n+1:08d}.png")
PY
cd sample
PYTHONPATH="$root:$lab:$lab/split" "$4" "$here/../../runner.py" edge >edge.log 2>&1
tail -1 edge.log
