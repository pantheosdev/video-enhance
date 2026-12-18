import shutil
import sys
from pathlib import Path

import cv2

import enhance

for name in sys.argv[1:]:
    w = Path(name + "-motion")
    w.mkdir()
    src = w / "input"
    src.mkdir()
    for i in range(24):
        path = Path(name + "-faces") / f"{i + 1:08d}.png"
        if not path.exists():
            path = Path(name) / path.name
        shutil.copyfile(path, src / path.name)
    frames = enhance.rife_run(src, 144, w, defer_crop=True)
    if len(frames) != 144 or enhance.FALLBACK["rife"]:
        raise RuntimeError("invalid trial")
    if name == "gpu":
        continue
    for i, slot in enumerate([206, 296, 365, 479]):
        errs = []
        for n in range(7):
            idx = 36 * i + 12 + n
            a, b = [
                cv2.imread(str(Path(k + "-motion") / "seg_out" / frames[idx].name))[
                    :1080
                ]
                for k in ["gpu", name]
            ]
            e = cv2.absdiff(a, b)
            errs.append((int(e.max()), int((e > 32).sum()), round(float(e.mean()), 4)))
        print(name, slot, errs, flush=True)
