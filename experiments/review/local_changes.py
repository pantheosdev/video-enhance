"""Rank brief local differences between two aligned exports, including interpolated frames."""

import argparse
from collections import deque
from fractions import Fraction
import json
import subprocess

import numpy as np
from flicker import pictures, rate


def timeline(path):
    fps = rate(path)
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=time_base,width,height:frame=best_effort_timestamp",
                "-of",
                "json",
                path,
            ]
        )
    )
    video = data["streams"][0]
    tick = Fraction(video["time_base"])
    stamps = [int(f["best_effort_timestamp"]) for f in data["frames"]]
    if len(stamps) < 3 or any(
        abs(pts * tick - i / fps) > min(tick, 1 / (4 * fps))
        for i, pts in enumerate(stamps)
    ):
        raise ValueError("Missing or irregular frame times")
    return fps, video["width"], video["height"], len(stamps)


def peak(diff):
    # Adjacent frames suppress persistent differences. Average over 32 x 32 output pixels at 1080p.
    a, b, c = diff
    magnitude = np.abs(b - (a + c) * 0.5)
    cells = magnitude.reshape(33, 8, 60, 8).mean(axis=(1, 3))
    y, x = np.unravel_index(cells.argmax(), cells.shape)
    return float(cells[y, x]), int(x), int(y)


def shortlist(rows, spacing, limit):
    chosen = []
    for row in sorted(rows, key=lambda x: -x[0]):
        if row[0] <= 0:
            break
        if all(abs(row[1] - other[1]) >= spacing for other in chosen):
            chosen.append(row)
        if len(chosen) >= limit:
            break
    return chosen


def review(control, result):
    info = timeline(control)
    if info != timeline(result):
        raise ValueError("Need the same frame rate, dimensions and frame count")
    fps, w, h, n = info
    delta = deque(maxlen=3)
    rows = []
    with pictures(control, 1, 480, 264) as aa, pictures(result, 1, 480, 264) as bb:
        for i, (a, b) in enumerate(zip(aa, bb, strict=True)):
            delta.append(b - a)
            if i >= 2:
                score, x, y = peak(delta)
                rows.append((score, i - 1, x, y))
    if len(rows) != n - 2:
        raise ValueError("Incomplete decode")
    print(
        "Decoded", n, "aligned frames per file. Ranked differences, not defect labels."
    )
    for score, i, x, y in shortlist(rows, float(fps), 10):
        print(
            f"Frame {i} at {float(i / fps):.3f}s near ({round((x + 0.5) * w / 60)}, {round((y + 0.5) * h / 33)}) score {score:.2f}/255"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("result")
    args = parser.parse_args()
    review(args.control, args.result)
