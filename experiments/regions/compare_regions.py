"""Check pixel containment and differences from all-face processing before encoding."""

from pathlib import Path

import cv2
import numpy as np

from region import inside, restrict, validate

for box in [(0, 0, 0, 1), (0, 1, 1, 0), (float("nan"), 0, 1, 1), (-0.1, 0, 1, 1)]:
    try:
        validate(box)
    except ValueError:
        continue
    raise ValueError("Invalid box accepted")
box = (0, 0, 0.5, 1)
assert inside(np.array([[1, 1], [49, 1]]), box, 100, 100)
assert not inside(np.array([[1, 1], [50, 1]]), box, 100, 100)
a = np.zeros((100, 100, 3), np.uint8)
b = restrict(a, a + 255, box)
assert not b[:, 50:].any() and b[50, 25, 0] == 255 and 0 < b[50, 49, 0] < 255
paths = sorted(Path("source").glob("*.png"))
assert len(paths) == 24
for mode in ("left", "right"):
    for i in (0, 12):
        n = 0
        changed = 0
        for f in paths[i : i + 12]:
            orig = cv2.imread(str(f))

            def read(name, f=f, orig=orig):
                path = Path(name) / f.name
                return cv2.imread(str(path)) if path.exists() else orig

            half = read(mode)
            all_faces = read("all")
            mid = orig.shape[1] // 2
            outside = slice(mid, None) if mode == "left" else slice(None, mid)
            within = slice(16, mid - 16) if mode == "left" else slice(mid + 16, -16)
            np.testing.assert_array_equal(orig[:, outside], half[:, outside])
            n += int(np.any(orig != half))
            changed += np.count_nonzero(
                half[16:-16, within] != all_faces[16:-16, within]
            )
        print(
            mode,
            i,
            "changed frames",
            n,
            "interior channel mismatches from full repair",
            changed,
        )
