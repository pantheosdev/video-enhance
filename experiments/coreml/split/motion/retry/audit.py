from pathlib import Path

import cv2
import numpy as np


def read(k, i):
    p = Path(k) / "seg_out" / f"{i + 1:08d}.png"
    x = cv2.imread(str(p))
    if x is None:
        raise ValueError(p)
    return x[:1080]


def compare():
    a = ["gpu-motion", "fp32-motion"]
    b = ["edge-motion", "../trial/safe-motion", "safe-motion"]
    results = np.zeros((2, 3, 4, 4))
    for i in range(138):
        if i % 6 == 0 or i // 6 % 6 == 5:
            continue
        refs = [read(name, i) for name in a]
        for j, k in enumerate(b):
            x = read(k, i)
            for h, r in enumerate(refs):
                d = cv2.absdiff(r, x)
                row = results[h, j, i // 36]
                row[0] += d.mean() / 25
                row[1] = max(row[1], d.max())
                row[2] += (d > 32).sum()
                row[3] += int(d.any())
    for r, ref in zip(results, a):
        for mat, name in zip(r, b):
            print(
                ref,
                name,
                round(mat[:, 0].mean(), 5),
                mat[:, 1].astype(int).tolist(),
                int(mat[:, 2].sum()),
                mat[:, 3].astype(int).tolist(),
            )


if __name__ == "__main__":
    compare()
