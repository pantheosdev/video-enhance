from pathlib import Path
import cv2
import json
import numpy as np


def plans(name):
    return json.loads(Path(name + ".json").read_text())


def counts(name):
    return [len(f["plan"]) for f in plans(name)[:40]]


for name in ["original", "filtered", "neural"]:
    print(name, sum(counts(name)))
print("counts agree", counts("filtered") == counts("neural"))
for i in range(41):
    name = f"{i + 1:08d}.png"
    src, x, y = [
        cv2.imread(str(Path(folder) / name))
        for folder in ("gpu", "original", "filtered")
    ]
    change = cv2.absdiff(x, y)
    if change.any():
        rows, cols = np.where(np.any(change > 0, axis=2))
        print(
            "index",
            360 + i,
            "pixels",
            len(cols),
            "max",
            change.max(),
            "box",
            min(cols),
            min(rows),
            max(cols),
            max(rows),
        )
    if 8 <= i <= 14:
        for title, img in [("prior", x), ("filtered", y)]:
            delta = cv2.absdiff(src, img)[90:525, 410:910]
            print(360 + i, title, round(float(delta.mean()), 5), int(delta.max()))
