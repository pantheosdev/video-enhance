set -eu
root="$HOME/video-enhance"
v="$root/venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$v" - "$1" <<'PY'
import json,os,sys
from pathlib import Path
Path('source').mkdir()
for j in range(10):
    for i in range(13):
        os.link(Path(sys.argv[1])/f'{j}-{i}.png', f'source/{13*j+i+1:08d}.png')
Path("timeline.json").write_text(json.dumps(dict(end=130,cuts=list(range(13,130,13)),eye_spacing=True)))
PY
"$v" "$root/restore.py" source clean --device mps --weights "$root/tools/restore/scunet_color_real_psnr.pth" >clean.log 2>&1
"$v" "$root/upscale_esr.py" clean gpu --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >gpu.log 2>&1
"$v" "$root/face_repair.py" gpu --codeformer-dir "$root/tools/CodeFormer" --src-scale 1.5 --timeline timeline.json --detect-short 720 --device mps --anchor clean --anchor-size 1920 1080 --output gpu-faces >gpu-face.log 2>&1
tail -c 100 gpu-face.log
