"""Build 13-frame withheld-frame windows from the local CDnet night archives.

    inputs.py ARCHIVE_FOLDER OUT more    12 windows chosen by a fixed rule
    inputs.py ARCHIVE_FOLDER OUT dim     the same windows, darkened with added grain

The rule for "more" looks only at the source: split each sequence into six equal
stretches and take the window whose first and last frames differ most. Windows that
overlap the four clips in fresh.sh are skipped. No candidate output is involved.
"""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

SETS = [
    ("night.zip", "streetCornerAtNight", (1498, 4639)),
    ("review/tram.zip", "tramStation", (2233, 2248)),
]
N = 13


def load(z, seq, i, flag=cv2.IMREAD_COLOR):
    data = z.read(f"{seq}/input/in{i:06d}.jpg")
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


def choose(z, seq, used):
    count = sum(n.startswith(f"{seq}/input/in") for n in z.namelist())
    starts = np.arange(1, count - N + 2, N)
    best = []
    for part in np.array_split(starts, 6):
        scores = []
        for s in part:
            if any(abs(int(s) - u) < N for u in used):
                continue
            a, b = (load(z, seq, int(s) + k, 0)[::2, ::2] for k in (0, N - 1))
            scores.append((float(cv2.absdiff(a, b).mean()), int(s)))
        best.append(max(scores)[1])
    return best


def canvas(x):
    h, w = x.shape[:2]
    s = min(1280 / w, 720 / h)
    img = cv2.resize(x, (round(w * s), round(h * s)), interpolation=cv2.INTER_LANCZOS4)
    out = np.zeros((720, 1280, 3), np.uint8)
    y, x = (720 - img.shape[0]) // 2, (1280 - img.shape[1]) // 2
    out[y : y + img.shape[0], x : x + img.shape[1]] = img
    return out


def darken(x, rng):
    """About 2.5 stops less light, then sensor-like grain. Black borders stay black."""
    y = np.power(np.power(x / 255.0, 2.2) * 0.18, 1 / 2.2) * 255
    grain = rng.normal(0, 3.5, x.shape) * (x.max(axis=2, keepdims=True) > 0)
    return np.clip(np.rint(y + grain), 0, 255).astype(np.uint8)


def main(base, out, kind):
    if kind not in ("more", "dim"):
        raise ValueError(kind)
    folder = Path(out, "held/source")
    folder.mkdir(parents=True)
    rng, rows = np.random.default_rng(17), []
    for archive, seq, used in SETS:
        with zipfile.ZipFile(Path(base, archive)) as z:
            for start in choose(z, seq, used):
                for k in range(N):
                    img = canvas(load(z, seq, start + k))
                    if kind == "dim":
                        img = darken(img, rng)
                    name = f"{len(rows) * N + k + 1:08d}.png"
                    assert cv2.imwrite(str(folder / name), img)
                rows.append(f"{seq} {start}")
    Path(out, "clips.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(kind, rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
