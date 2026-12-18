"""Retrospective diagnostic for the aligned 4-to-24 fps 200s export only."""

import sys
from pathlib import Path

import cv2
from guard import score, thumbnail


def compare(reference, result):
    a, b = [cv2.VideoCapture(str(p)) for p in (reference, result)]
    flags = set()
    peaks = set()
    frames = []
    maximum = 0
    try:
        for i in range(4800):
            ok, x = a.read()
            valid, y = b.read()
            if not (ok and valid and x.shape == y.shape == (1080, 1920, 3)):
                raise ValueError(f"Unexpected pictures at {i}")
            frames.append(thumbnail(y))
            if i % 6:
                maximum = max(maximum, int(cv2.absdiff(x, y).max()))
            elif i:
                pair = i // 6 - 1
                if maximum >= 75:
                    peaks.add(pair)
                if score(frames) > 110:
                    flags.add(pair)
                frames = frames[-1:]
                maximum = 0
        if a.read()[0] or b.read()[0]:
            raise ValueError("Unexpected extra frames")
    finally:
        a.release()
        b.release()
    print("Flagged pairs", len(flags), "of 799")
    print("Affected ten-second parts", len({i // 40 for i in flags}))
    print("Flagged pairs with a peak at least 75", len(flags & peaks), "of", len(peaks))
    print("Missed pairs", sorted(peaks - flags))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
