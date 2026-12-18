import sys
from pathlib import Path

import cv2
import numpy as np


def read(folder, i):
    p = folder / "seg_out" / f"{i + 1:08d}.png"
    x = cv2.imread(str(p))
    if x is None or x.shape[:2] != (1088, 1920):
        raise ValueError(p)
    return x[:1080]


for name in sys.argv[1:]:
    totals = []
    for i in range(144):
        if i % 6 == 0:
            for k in ("gpu", "edge"):
                assert np.array_equal(
                    read(Path(name) / k, i), read(Path("control") / k, i)
                )
        elif i // 6 % 6 != 5:
            x, y = [read(Path(name) / k, i) for k in ("edge", "gpu")]
            d = cv2.absdiff(x, y)
            totals.append((d.mean(), d.max(), (d > 32).sum()))
    r = np.array(totals)
    print(
        name,
        "MAE",
        r[:, 0].mean(),
        "peaks",
        r[:, 1].reshape(4, -1).max(1),
        "over32",
        r[:, 2].sum(),
        flush=True,
    )
