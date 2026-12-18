"""Locate large decoded-channel differences in two timeline-verified exports."""

import sys
from pathlib import Path

import cv2
import numpy as np


def check(control, result):
    a, b = [cv2.VideoCapture(str(p)) for p in (control, result)]
    hist = np.zeros((6, 256), dtype=np.int64)
    peaks = []
    try:
        for i in range(4800):
            ok, x = a.read()
            ok2, y = b.read()
            if not (ok and ok2 and x.shape == y.shape == (1080, 1920, 3)):
                raise RuntimeError(f"Invalid pair at {i}")
            d = cv2.absdiff(x, y)
            bins = np.bincount(d.ravel(), minlength=256)
            hist[i % 6] += bins
            high = int(bins[33:].sum())
            if high:
                row, col, channel = np.unravel_index(int(d.argmax()), d.shape)
                peaks.append(
                    (
                        int(d[row, col, channel]),
                        i,
                        int(col),
                        int(row),
                        int(channel),
                        high,
                    )
                )
        if a.read()[0] or b.read()[0]:
            raise RuntimeError("Unexpected extra frame")
    finally:
        a.release()
        b.release()
    print(
        "Peak, frame, x, y, BGR index, channels over 32 in frame",
        sorted(peaks, reverse=True)[:10],
    )
    print(
        "Channels over 32 by frame offset",
        hist[:, 33:].sum(1).tolist(),
        "total",
        int(hist[:, 33:].sum()),
    )
    print("Frames with excursions", len(peaks))
    for h in (hist[0], hist[1:].sum(0)):
        print(
            "Average and maximum",
            float(h @ np.arange(256) / h.sum()),
            int(np.flatnonzero(h)[-1]),
        )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
