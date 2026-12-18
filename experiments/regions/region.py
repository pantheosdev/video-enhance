"""Experimental spatial selection in normalized top-left image coordinates."""

import numpy as np


def validate(box):
    l, t, r, b = box
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError("Choose an ordered rectangle within the frame.")
    return box


def inside(points, box, w, h):
    left, top, right, bottom = validate(box)
    return bool(
        np.all((points >= [w * left, h * top]) & (points < [w * right, h * bottom]))
    )


def restrict(original, modified, box):
    if (
        original.shape != modified.shape
        or original.dtype != np.uint8
        or modified.dtype != np.uint8
    ):
        raise ValueError("Expected matching 8-bit frames")
    h, w = original.shape[:2]
    left, top, right, bottom = validate(box)
    x, y = np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5
    edge = np.minimum(
        np.minimum(x - w * left, w * right - x),
        np.minimum(y - h * top, h * bottom - y)[:, None],
    )
    weight = np.clip(
        edge / min(16, max(1, min(w * (right - left), h * (bottom - top)) / 4)), 0, 1
    )[..., None]
    return np.rint(original + (modified.astype(np.float32) - original) * weight).astype(
        np.uint8
    )
