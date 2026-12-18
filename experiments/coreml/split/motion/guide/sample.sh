set -eu
here=$(cd "$(dirname "$0")" && pwd)
root="$HOME/video-enhance"
v="$root/venv/bin/python"
mkdir sample
cd sample
"$v" - <<'PY'
import json,os
from pathlib import Path
for kind in ('clean','gpu'):
    Path(kind).mkdir()
    for j in range(10):
        for i in range(3):
            os.link(f'../held/{kind}/{13*j+i*6+1:08d}.png', f'{kind}/{3*j+i+1:08d}.png')
Path('timeline.json').write_text(json.dumps(dict(end=30,cuts=list(range(3,30,3)),eye_spacing=True)))
PY
"$1" "$here/../runner.py" edge >edge.log 2>&1
for name in gpu edge; do
 "$v" "$root/face_repair.py" "$name" --codeformer-dir "$root/tools/CodeFormer" --src-scale 1.5 --timeline timeline.json --detect-short 720 --device mps --anchor clean --anchor-size 1920 1080 --output "$name-faces" >"$name-face.log" 2>&1
 tail -c 130 "$name-face.log"
done
