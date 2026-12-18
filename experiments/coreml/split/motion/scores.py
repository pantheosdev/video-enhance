import sys
from pathlib import Path

import cv2
import numpy as np


def load(name, i, stage):
    ident = f"{i + 1:08d}.png"
    p = Path(name) / ident
    if stage == "motion":
        p = Path(name + "-motion") / "seg_out" / ident
    if stage == "faces" and (Path(name + "-faces") / ident).exists():
        p = Path(name + "-faces") / ident
    data = cv2.imread(str(p))
    if data is None or data.shape[0] < 1080 or data.shape[1] != 1920:
        raise RuntimeError(p)
    return data[:1080]


def measure(names, stage):
    slots = (206, 296, 365, 479)
    rows = {name: [] for name in names[1:]}
    for j, t in enumerate(slots):
        for i in (
            range(36 * j + 12, 36 * j + 19)
            if stage == "motion"
            else range(6 * j, 6 * j + 6)
        ):
            ref = load(names[0], i, stage)
            for name, row in rows.items():
                e = cv2.absdiff(ref, load(name, i, stage))
                row.append(
                    [
                        e.mean(),
                        e.max(),
                        (e > 32).sum(),
                        (e.astype(np.float32) ** 2).mean(),
                    ]
                )
    for name, data in rows.items():
        a = np.array(data)
        print(
            names[0],
            name,
            stage,
            round(a[:, 0].mean(), 6),
            int(a[:, 1].max()),
            int(a[:, 2].sum()),
            round(10 * np.log10(255**2 / a[:, 3].mean()), 3),
            a[:, 1].reshape(4, -1).max(1).astype(int).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    for stage in ("upscale", "faces", "motion"):
        measure(sys.argv[1:], stage)
