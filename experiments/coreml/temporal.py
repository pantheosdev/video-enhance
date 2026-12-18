"""Measure the two head regions on the 99-frame Paris preview, including turns.

The windows also include hair and background. They are useful for a matched
comparison, not an identity or perceptual quality score.
"""

import sys
from collections import defaultdict

import cv2
import numpy as np

BOXES = {"left": (96, 7, 186, 109), "right": (317, 44, 415, 151)}
cv2.setNumThreads(2)


def frames(path):
    reader = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                return
            if frame.shape != (1080, 1920, 3):
                raise ValueError("Expected a 1080p Paris preview")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        reader.release()


def align(prev, cur):
    # Both clips share a flow field estimated symmetrically. Exclude pixels
    # with inconsistent forward and backward motion, including occlusions.
    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 19, 4, 5, 1.2, 0)

    h, w = cur.shape
    y, x = np.indices((h, w), dtype=np.float32)
    back = flow(cur, prev)
    coords = np.dstack((x, y)) + back
    reverse = cv2.remap(flow(prev, cur), coords, None, cv2.INTER_LINEAR)
    ok = (
        (np.linalg.norm(reverse + back, axis=2) < 0.75)
        & (coords[..., 0] >= 1)
        & (coords[..., 0] < w - 1)
        & (coords[..., 1] >= 1)
        & (coords[..., 1] < h - 1)
    )
    return coords, ok


def check(path_a, path_b):
    stats = {name: defaultdict(list) for name in BOXES}
    previous = {}
    count = 0
    for n, (a, b) in enumerate(zip(frames(path_a), frames(path_b), strict=True)):
        count += 1
        for name, (x, y, r, s) in BOXES.items():
            data = stats[name]
            full = [img[y * 4 : s * 4, x * 4 : r * 4] for img in (a, b)]
            data["luma_mae"].append(float(cv2.absdiff(*full).mean()))
            scaled = [
                cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                for img in full
            ]
            guide = cv2.addWeighted(scaled[0], 0.5, scaled[1], 0.5, 0)
            for tag, img in zip(("control", "candidate"), scaled):
                data[tag + "_contrast"].append(float(img.std()))
                data[tag + "_gradient"].append(
                    float(
                        np.mean(np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0)))
                        + np.mean(np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1)))
                    )
                )
            if name in previous:
                last, images = previous[name]
                coords, ok = align(last, guide)
                data["tracked_fraction"].append(float(ok.mean()))
                if ok.mean() < 0.5:
                    raise ValueError(f"Too little aligned coverage on {name} frame {n}")
                for tag, prev, img in zip(("control", "candidate"), images, scaled):
                    warp = cv2.remap(prev, coords, None, cv2.INTER_LINEAR)
                    diff = cv2.absdiff(warp, img)
                    data[tag + "_motion_residual"].append(float(diff[ok].mean()))
            previous[name] = guide, scaled
    if count != 99:
        raise ValueError(f"Expected 99 frames, got {count}")
    for name, data in stats.items():
        print(name)
        for key, values in data.items():
            print(
                key,
                "mean",
                round(float(np.mean(values)), 5),
                "p95",
                round(float(np.percentile(values, 95)), 5),
                "peak",
                round(max(values), 5),
                "at frame",
                int(np.argmax(values)) + count - len(values),
            )


if __name__ == "__main__":
    check(*sys.argv[1:])
