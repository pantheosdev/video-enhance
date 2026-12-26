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

    def energies(x):
        """Local strength of fine detail at the original's own scale: overall, sideways
        (vertical lines and stripes) and up-down (horizontal ones)."""
        g = x.mean(axis=2)
        h = g - cv2.GaussianBlur(g, (0, 0), r)
        dx = np.abs(np.diff(h, axis=1, append=h[:, -1:]))
        dy = np.abs(np.diff(h, axis=0, append=h[-1:, :]))
        return [cv2.GaussianBlur(v, (0, 0), 2.0) for v in (np.abs(h), dx, dy)]

    small = cv2.resize(ai, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    # The AI's detail may be no stronger than the original's: overall, and also in each
    # direction, so faint stripes or lines in the video can't be turned into strong ones
    # (overall alone allowed that: the original's own stripes counted as "detail")
    k = None
    for e_src, e_ai in zip(energies(src.astype(np.float32)), energies(small)):
        # Camera noise is fine "detail" too, but it isn't texture the AI may build on:
        # only what stands out above the noise counts (noise is read in the calmest areas)
        if noise_aware:
            e_src = np.maximum(e_src - float(np.percentile(e_src, 15)), 0.0)
        kk = np.clip(cap * (e_src + 0.5) / (e_ai + 0.5), 0.0, 1.0)
        k = kk if k is None else np.minimum(k, kk)
    k = cv2.resize(k, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    # Where the AI's detail is too strong, its broader changes are held back as well:
    # stripes a few pixels wide pass the shape blur and would otherwise slip through there
    lo = up_lo + (lo - up_lo) * k
    return np.clip(lo + detail * k + 0.5, 0, 255).astype(np.uint8)


PUT_RIGHT_FROM = 1.4        # enlarged less than this, the result would be little more than plain resizing


NOISE_OFF = 2.5             # differences up to this many times the frame's own noise are left as they are


def calm_noise(src):
    """The noise in the calmest areas of a frame, without black borders and burnt-out white, which have none."""
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = max(1, src.shape[1] // 8), max(1, src.shape[0] // 8)
    fine = cv2.resize(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0)), size, interpolation=cv2.INTER_AREA)
    light = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
    seen = fine[(light > 8) & (light < 247)]
    return float(np.percentile(seen, 15)) if seen.size else 0.0


def put_right(src, out):
    """What the enlarged picture got wrong shows when it is made small again: that difference is added back.
    Small lettering keeps its shape (the AI turned an 8 into a 6). Not for worn video: there the frame itself
    is less right than the AI's picture. Differences no larger than the noise are left out: with the clean-up off
    in the dark, the correction put the camera's noise back on faces, and brightening made it show."""
    H, W = out.shape[:2]
    off = cv2.subtract(src, cv2.resize(out, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA), dtype=cv2.CV_32F)
    t = (NOISE_OFF * calm_noise(src),) * 3
    off = cv2.max(cv2.subtract(off, t), 0.0) + cv2.min(cv2.add(off, t), 0.0)
    return cv2.add(out, cv2.resize(off, (W, H), interpolation=cv2.INTER_CUBIC), dtype=cv2.CV_8U)


def fit_frame(src, ai, W, H, mix, free):
    """Apply the same shape and detail limits to in-memory and file-based upscales.
    free: how much of the AI's own picture shows, 0 to 1 (True: all of it). Below 0: none, and the
    enlarged picture is put right, so that made small again it is the video's own frame."""
    interp = cv2.INTER_AREA if ai.shape[1] >= W else cv2.INTER_LANCZOS4
    ai = cv2.resize(ai, (W, H), interpolation=interp)
    free = float(free)
    out = ai if free >= 1 else faithful(src, ai)
    if 0 < free < 1:
        out = cv2.addWeighted(ai, free, out, 1.0 - free, 0)
    if free < 0 and W >= PUT_RIGHT_FROM * src.shape[1]:
        out = put_right(src, out)
    if mix < 0.999:
        up = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
        out = cv2.addWeighted(out, mix, up, 1.0 - mix, 0)
    return out


def frames(src_dir, ai_dir, out_dir, W, H, mix=1.0, free=False, workers=4, consume_ai=False, own=()):
    """For every frame: AI frame at W x H, made faithful to the source frame (unless
    `free`), then mixed with the plainly enlarged source when mix < 1.
    own: names of frames that are put right against the source whatever `free` says.
    Only consume_ai=True releases disposable upscaler PNGs as each output closes."""
    os.makedirs(out_dir, exist_ok=True)
    if consume_ai and (os.path.samefile(ai_dir, src_dir) or os.path.samefile(ai_dir, out_dir)):
        raise ValueError("Disposable AI frames must have their own directory")
    names = sorted(f for f in os.listdir(ai_dir) if f.endswith(".png") and not f.startswith("."))

    def one(name):
        ai = cv2.imread(os.path.join(ai_dir, name), cv2.IMREAD_COLOR)
        src = cv2.imread(os.path.join(src_dir, name), cv2.IMREAD_COLOR)
        if ai is None or src is None:
            raise RuntimeError(f"Could not read frame {name}")
        out = fit_frame(src, ai, W, H, mix, -1.0 if name in own else free)
        ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Could not write frame {name}")
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(buf.tobytes())
        if consume_ai:
            os.unlink(os.path.join(ai_dir, name))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, names))
    return len(names)
