"""Keeps the AI upscaler faithful to the video.

AI upscalers draw fine texture and can reshape things: on camera footage Real-ESRGAN
turned faint stripes into heavy streaks across faces and changed the look of eyes and
brows. This puts the AI's picture back in line with the video, the same way face repair
already does for faces:

- Shapes and tones (anything coarser than about one pixel of the original video) come
  from the original frame, only enlarged, wherever the AI's version of them moved away
  from it. Where the two agree, the AI's cleaner version is kept.
- Finer detail comes from the AI, but never stronger than the original frame's own
  detail at that spot. Smooth skin stays smooth; real texture stays.

Measured on clean photos made to look like camera footage: detail went from about 3x
the original's strength to about 1.4x, and shapes matched the original as well as plain
resizing did, while staying sharper than plain resizing.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def faithful(src, ai, r=1.0, cap=1.0, tol=10.0, noise_aware=True):
    """src: the frame before the AI (HxWx3 uint8). ai: the AI's frame, already at the
    output size. Returns the output frame (uint8)."""
    H, W = ai.shape[:2]
    s = W / src.shape[1]
    ai = ai.astype(np.float32)
    up = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    sig = s * r
    ai_lo = cv2.GaussianBlur(ai, (0, 0), sig)
    up_lo = cv2.GaussianBlur(up, (0, 0), sig)
    diff = cv2.GaussianBlur(np.abs(ai_lo - up_lo).mean(axis=2), (0, 0), sig * 2)
    agree = np.exp(-(diff / tol) ** 2)[..., None]
    lo = up_lo + (ai_lo - up_lo) * agree
    detail = ai - ai_lo

    def energy(x):          # local strength of fine detail, at the original's own scale
        g = x.mean(axis=2)
        return cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), r)), (0, 0), 2.0)

    small = cv2.resize(ai, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    e_src = energy(src.astype(np.float32))
    # Camera noise is fine "detail" too, but it isn't texture the AI may build on: only
    # what stands out above the noise counts (the noise level is read in the calmest areas)
    if noise_aware:
        e_src = np.maximum(e_src - float(np.percentile(e_src, 15)), 0.0)
    k = np.clip(cap * (e_src + 0.5) / (energy(small) + 0.5), 0.0, 1.0)
    k = cv2.resize(k, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(lo + detail * k + 0.5, 0, 255).astype(np.uint8)


def frames(src_dir, ai_dir, out_dir, W, H, mix=1.0, free=False, workers=4):
    """For every frame: AI frame at W x H, made faithful to the source frame (unless
    `free`), then mixed with the plainly enlarged source when mix < 1."""
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(ai_dir) if f.endswith(".png"))

    def one(name):
        ai = cv2.imread(os.path.join(ai_dir, name), cv2.IMREAD_COLOR)
        src = cv2.imread(os.path.join(src_dir, name), cv2.IMREAD_COLOR)
        if ai is None or src is None:
            raise RuntimeError(f"Could not read frame {name}")
        interp = cv2.INTER_AREA if ai.shape[1] >= W else cv2.INTER_LANCZOS4
        ai = cv2.resize(ai, (W, H), interpolation=interp)
        out = ai if free else faithful(src, ai)
        if mix < 0.999:
            up = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
            out = cv2.addWeighted(out, mix, up, 1.0 - mix, 0)
        ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Could not write frame {name}")
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(buf.tobytes())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, names))
    return len(names)
