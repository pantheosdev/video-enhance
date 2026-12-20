"""Combine frames: average every frame with its neighbours before the AI clean-up.

Noise changes from frame to frame and the scene doesn't, so a few aligned frames hold real detail
that one noisy frame has lost. Nothing is invented: every pixel is an average of recorded ones.
A neighbour only counts where it shows the same thing once the noise is allowed for. Moving things
are followed with optical flow, and where that fails the frame simply stays as it was.

Called by enhance.py with --combine. Reads raw planar 10-bit video and writes the same.
"""
import math

import cv2
import numpy as np

RADIUS = 2          # neighbours on each side
BLUR = 1.5          # frames are compared slightly blurred, or the noise would hide what matches
QUIET, NOISY = 1.0, 2.0     # below the first noise level frames stay untouched, above the second they combine fully
WHITE = math.sqrt(2) / (2 * BLUR * math.sqrt(math.pi))     # what that blur leaves of white noise in a difference


def noise_level(y):
    """Noise of a brightness picture, read from its calmest half (Immerkaer's filter)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    rough = cv2.blur(np.abs(cv2.filter2D(y, -1, k)), (15, 15))
    return float(np.percentile(rough, 30)) * math.sqrt(math.pi / 2) / 6


class Frame:
    """planes: float32 Y, U, V in 0..255. Comparison pictures are made once."""

    def __init__(self, planes):
        self.planes = planes
        self.soft = cv2.GaussianBlur(planes[0], (0, 0), BLUR)
        self.noise = noise_level(planes[0])


class Combiner:
    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.grid = None

    def neighbour(self, here, there):
        """The planes of `there` moved onto `here`, and how far to trust each pixel; None if unrelated."""
        a, b = here.soft, there.soft
        h, w = a.shape
        if self.grid is None or self.grid[0].shape != a.shape:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            self.grid = xx, yy
        gain = min(255 / max(float(np.percentile(a[::4, ::4], 99.5)), 1.0), 6.0)
        flow = self.flow.calc(*(np.clip(v * gain, 0, 255).astype(np.uint8) for v in (a, b)), None)
        mx, my = self.grid[0] + flow[..., 0], self.grid[1] + flow[..., 1]
        moved_b = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Compression makes noise coarser than white noise, so measure it too, within limits.
        # Another shot, a flash or a lamp switched on is far outside them.
        white = WHITE * here.noise
        seen = 1.4826 * float(np.median(np.abs(moved_b - a)[::2, ::2]))
        limit = 2 * white + 0.4
        if seen > limit:
            return None
        s = max(seen, white, 0.3)
        moved = np.sqrt(cv2.blur((moved_b - a) ** 2, (7, 7)))
        still = np.sqrt(cv2.blur((b - a) ** 2, (7, 7)))
        stay = still <= moved + 0.15 * s         # unmoved pixels are never resampled, so they stay sharp
        trust = np.exp(-(np.maximum(np.where(stay, still, moved) - 1.2 * s, 0) / (0.5 * s)) ** 2).astype(np.float32)
        planes = []
        for p in there.planes:
            ph, pw = p.shape
            if (ph, pw) == (h, w):
                x, y, keep = mx, my, stay
            else:
                fx, fy = w / pw, h / ph
                small = cv2.resize(flow, (pw, ph), interpolation=cv2.INTER_AREA)
                gy, gx = np.mgrid[0:ph, 0:pw].astype(np.float32)
                x, y = gx + small[..., 0] / fx, gy + small[..., 1] / fy
                keep = cv2.resize(stay.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
            planes.append(np.where(keep, p, cv2.remap(p, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)))
        return planes, trust

    def combine(self, here, others):
        amount = min(max((here.noise - QUIET) / (NOISY - QUIET), 0.0), 1.0)
        if not amount:
            return here.planes
        total = [p.copy() for p in here.planes]
        weights = [np.ones_like(p) for p in here.planes]
        for there in others:
            found = self.neighbour(here, there)
            if found is None:
                continue
            trust = found[1] * amount
            for i, p in enumerate(found[0]):
                t = trust if p.shape == trust.shape else cv2.resize(trust, p.shape[::-1], interpolation=cv2.INTER_AREA)
                total[i] += p * t
                weights[i] += t
        return [t / w for t, w in zip(total, weights)]


def stream(frames, repeats=None):
    """frames: an iterator of plane lists. repeats: '1' where a frame only repeats the one before it.
    Yields the combined planes in the same order. Repeats get the same result as the frame they repeat."""
    work = Combiner()

    def distinct():
        last = None
        for i, planes in enumerate(frames):
            if last is not None and repeats and repeats[i] == "1":
                last[1] += 1
                continue
            if last is not None:
                yield last
            last = [Frame(planes), 1]
        if last is not None:
            yield last

    window, at = [], 0         # distinct frames, and the next one to come out
    for item in distinct():
        window.append(item)
        if len(window) - at > RADIUS:
            yield from emit(work, window, at)
            at += 1
            if at > RADIUS:
                window.pop(0)
                at -= 1
    while at < len(window):
        yield from emit(work, window, at)
        at += 1


def emit(work, window, at):
    here, times = window[at]
    others = [f for i, (f, _) in enumerate(window) if i != at and abs(i - at) <= RADIUS]
    planes = work.combine(here, others)
    for _ in range(times):
        yield planes
