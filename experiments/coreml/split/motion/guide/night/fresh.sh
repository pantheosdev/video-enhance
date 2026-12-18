set -eu
here=$(cd "$(dirname "$0")" && pwd)
root="$HOME/video-enhance"
v="$root/venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p held/source sample/clean sample/gpu
"$v" - "$1" <<'PY'
from pathlib import Path
import sys, zipfile, numpy as np, cv2
base=Path(sys.argv[1])
for j,(archive,seq,start) in enumerate([
    ('night.zip','streetCornerAtNight',1498),('night.zip','streetCornerAtNight',4639),
    ('review/tram.zip','tramStation',2233),('review/tram.zip','tramStation',2248)]):
    with zipfile.ZipFile(base/archive) as z:
        for n in range(13):
            x=cv2.imdecode(np.frombuffer(z.read(f'{seq}/input/in{start+n:06d}.jpg'),np.uint8),1)
            h,w=x.shape[:2]
            s=min(1280/w,720/h)
            img=cv2.resize(x,(round(w*s),round(h*s)),interpolation=cv2.INTER_LANCZOS4)
            out=np.zeros((720,1280,3),np.uint8)
            y,x=(720-img.shape[0])//2,(1280-img.shape[1])//2
            out[y:y+img.shape[0],x:x+img.shape[1]]=img
            assert cv2.imwrite(f'held/source/{j*13+n+1:08d}.png',out)
PY
cd held
"$v" "$root/restore.py" source clean --device mps --weights "$root/tools/restore/scunet_color_real_psnr.pth" >clean.log 2>&1
"$v" "$root/upscale_esr.py" clean gpu --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >gpu.log 2>&1
cd ../sample
"$v" - <<'PY'
import os
for kind in ['clean','gpu']:
    for j in range(4):
        for n in range(3):
            os.link(f'../held/{kind}/{j*13+n*6+1:08d}.png',f'{kind}/{j*3+n+1:08d}.png')
PY
"$2" "$here/../../runner.py" edge >edge.log 2>&1
tail -1 edge.log
