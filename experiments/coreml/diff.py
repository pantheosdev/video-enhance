import math
import sys
from pathlib import Path

import numpy as np


def diff(a, b):
    se = ab = total = neq = 0
    hist = np.zeros(256, dtype="int64")
    paths = sorted(a.glob("*.npy"))
    if not paths or [p.name for p in paths] != sorted(p.name for p in b.glob("*.npy")):
        raise ValueError("Missing or unmatched result frames")
    for f in paths:
        x = np.load(f).astype(np.int16)
        y = np.load(b / f.name).astype(np.int16)
        if x.shape != y.shape or x.shape[-1] != 3:
            raise ValueError(f"Unexpected frame dimensions at {f}")
        d = np.abs(x - y)
        hist += np.bincount(d.ravel(), minlength=256)
        total += d.size
        neq += np.any(d != 0, axis=2).sum()
    if total:
        ab = np.dot(hist, np.arange(256)) / total
        se = np.dot(hist, np.arange(256) ** 2) / total
        print(
            b,
            "pixels changed %",
            round(300 * neq / total, 3),
            "MAE",
            round(ab, 5),
            "PSNR",
            round(-10 * math.log10(se / 255**2), 3) if se else "Inf",
            "p999",
            np.searchsorted(hist.cumsum(), total * 0.999),
            "max",
            np.flatnonzero(hist)[-1],
        )


if __name__ == "__main__":
    for p in sys.argv[2:]:
        diff(Path(sys.argv[1]), Path(p))
