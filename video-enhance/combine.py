"""Combine frames: average every frame with its neighbours before the AI clean-up.

Noise changes from frame to frame and the scene doesn't, so a few aligned frames hold real detail
that one noisy frame has lost. Nothing is invented: every pixel is an average of recorded ones.
A neighbour only counts where it shows the same thing once the noise is allowed for. Moving things
are followed with optical flow, and where that fails the frame simply stays as it was.

Called by enhance.py with --combine. Reads raw planar 10-bit video and writes the same.
"""
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import local

import cv2
import numpy as np

RADIUS = 2          # neighbours on each side
TOGETHER = 3        # frames worked on at once, at most: 0.29 s a frame alone at 1080p, 0.16 s by three
BLUR = 1.5          # frames are compared slightly blurred, or the noise would hide what matches
QUIET, NOISY = 1.0, 2.0     # below the first noise level frames stay untouched, above the second they combine fully
REGION, SURE = 21, (0.3, 0.6)      # a pixel is blended if enough of what surrounds it can be
EVEN, SMOOTH = 1.5, 3               # even_grain: what counts as grain rather than an edge, and how far it smooths
EVEN_DARK, SMOOTH_DARK = 5.0, 5     # the same for video that is brightened after
EVEN_FLAT, SMOOTH_FLAT = 3.0, 10    # and there for flat places, like sky
STILL = 0.3         # calm: how many pixels of movement still count as none
FAINT = 1.0         # calm: and this many levels of difference as flicker
AREA = 4.0          # and once more over an area this wide
BENT, WRONG = (0.8, 1.2), 0.12     # bending: how much is too much at a point, and in which share of the picture for all of it
WHITE = math.sqrt(2) / (2 * BLUR * math.sqrt(math.pi))     # what that blur leaves of white noise in a difference


def together(pixels):
    """How many frames of this size to work on at once. Each takes about 370 bytes a pixel, 1.4 GB at 2560x1440:
    the extra ones get a twelfth of the memory, and each frame needs four of the cores."""
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return max(1, min(TOGETHER, (os.cpu_count() or 4) // 4, 1 + int(memory / 12 / (370 * pixels))))


def noise_level(y):
    """Noise of a brightness picture, read from its calmest half (Immerkaer's filter)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    rough = cv2.blur(np.abs(cv2.filter2D(y, -1, k)), (15, 15))
    return float(np.percentile(rough, 30)) * math.sqrt(math.pi / 2) / 6


def bending(flow):
    """How much the movement differs from one pixel to the next, around each point. Real movement stays below 0.6 nearly
    everywhere. A picture of another scene with a wall as pale as this one's was bent to fit the grain: coloured streaks."""
    across, down = np.zeros(flow.shape[:2], np.float32), np.zeros(flow.shape[:2], np.float32)
    across[:, :-1] = np.abs(np.diff(flow, axis=1)).max(axis=2)
    down[:-1] = np.abs(np.diff(flow, axis=0)).max(axis=2)
    return cv2.blur(np.maximum(across, down), (15, 15))


class Frame:
    """planes: float32 Y, U, V in 0..255. Comparison pictures are made once."""

    def __init__(self, planes):
        self.planes = planes
        self.soft = cv2.GaussianBlur(planes[0], (0, 0), BLUR)
        self.noise = noise_level(planes[0])
        self.tiny = cv2.resize(planes[0], (32, 18), interpolation=cv2.INTER_AREA)       # grain evens out in this

    def another_shot(self, other):
        """Whether the other picture shows something else altogether. A wall there can be as bright as the one here, and
        then only grain seems to differ. Too even a picture (fog, black) can't be told, and does no harm."""
        a, b = self.tiny - self.tiny.mean(), other.tiny - other.tiny.mean()
        return min(a.std(), b.std()) > 3 and float((a * b).mean()) < 0.5 * float(a.std() * b.std())


class Combiner:
    """grain: the video's grain in 8-bit levels, as enhance.py measured it between frames. noise_level hardly sees
    grain that a camera, tape or codec has smeared, and without it such frames looked unrelated and were left alone.
    dark: for video that is cleaned and then brightened (see even_grain).
    calm: for large night video, whose shadows flicker once they are brightened. Blends freely where nothing moves and
    strictly elsewhere. Apple's noise filter calms more, but blurred whatever moved fast (0.2 dB)."""

    def __init__(self, grain=0.0, calm=False, dark=False):
        self.grain = grain
        self.dark = dark
        self.calm = calm
        self.own = local()          # neighbours are lined up side by side, each thread with its own flow
        self.pool = ThreadPoolExecutor(2 * RADIUS * TOGETHER)
        self.grid = None

    def neighbour(self, here, there):
        """The planes of `there` moved onto `here`, how far to trust each pixel, and the differences
        over an area (for `alike`); None if unrelated."""
        if self.grain and here.another_shot(there):
            return None
        a, b = here.soft, there.soft
        h, w = a.shape
        if not hasattr(self.own, "flow"):
            self.own.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        gain = min(255 / max(float(np.percentile(a[::4, ::4], 99.5)), 1.0), 6.0)
        flow = self.own.flow.calc(*(np.clip(v * gain, 0, 255).astype(np.uint8) for v in (a, b)), None)
        mx, my = self.grid[0] + flow[..., 0], self.grid[1] + flow[..., 1]
        moved_b = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Compression makes noise coarser than white noise, so measure it too, within limits.
        # Another shot, a flash or a lamp switched on is far outside them.
        white = WHITE * here.noise
        seen = 1.4826 * float(np.median(np.abs(moved_b - a)[::2, ::2]))
        limit = max(2 * white + 0.4, 1.6 * self.grain)
        if seen > limit:
            return None
        s = max(seen, white, 0.3)
        # Where nothing changes (black bars) the running sum can end a hair below 0, and its root would blacken the frame
        moved = np.sqrt(np.maximum(cv2.blur((moved_b - a) ** 2, (7, 7)), 0))
        still = np.sqrt(np.maximum(cv2.blur((b - a) ** 2, (7, 7)), 0))
        stay = still <= moved + 0.15 * s         # unmoved pixels are never resampled, so they stay sharp
        strict = 0.25 if self.grain else 0.5
        trust = np.exp(-(np.maximum(np.where(stay, still, moved) - 1.2 * s, 0) / (strict * s)) ** 2).astype(np.float32)
        if self.grain:
            # Beyond the edge of the other picture there is nothing. Its last row, drawn out, fits a plain wall and
            # left streaks like hairs there
            away = np.maximum(np.maximum(-mx, mx - (w - 1)), np.maximum(-my, my - (h - 1)))
            trust = np.where(stay, trust, trust * np.clip(2 - away, 0, 1))
        slow = None
        if self.calm:           # where nothing moves, only the flicker of compression differs: blend that away freely
            slow = np.clip(2 - cv2.blur(np.abs(flow).max(axis=2), (31, 31)) / STILL, 0, 1)
            loose = max(s, FAINT)
            slow = slow, np.exp(-(np.maximum(np.where(stay, still, moved) - 1.2 * loose, 0) / (0.5 * loose)) ** 2).astype(np.float32)
        planes = []
        apart = [np.where(stay, b, moved_b) - a] if self.grain else []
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
            if self.grain and len(planes) > 1:
                apart.append(planes[-1] - here.planes[len(planes) - 1])
        # The same over an area, brightness and both colours: how much each point differs, and what is usual there
        wide = []
        for d in apart:
            d = np.abs(cv2.GaussianBlur(d, (0, 0), AREA * d.shape[1] / w))
            wide.append((d, 1.4826 * float(np.median(d))))
        return planes, trust, wide, slow, bending(flow) if self.grain else None

    def alike(self, found, shape):
        """Grain differs up and down and evens out over an area; another thing there differs one way. In the dark a red
        sleeve is as bright as the hair behind it, so colour is compared too, or the two are averaged into each other.
        What grain alone does is read from the neighbour that fits best: one that is lined up badly would excuse itself.
        A copy of the same picture (film stored at 30 frames a second) fits far too well and doesn't count for that."""
        most = max(f[2][0][1] for f in found)
        real = [f for f in found if f[2][0][1] > most / 3] or found         # (a still title: all are copies)
        usual = [max(min(f[2][i][1] for f in real), 0.05) for i in range(3)]
        usual[0] = min(usual[0], 0.8 * self.grain)
        for planes, trust, wide, slow, bent in found:
            for (d, _), u in zip(wide, usual):
                same = np.exp(-(np.maximum(d - 2.5 * u, 0) / u) ** 2).astype(np.float32)
                trust = trust * (same if d.shape == shape else cv2.resize(same, shape[::-1], interpolation=cv2.INTER_LINEAR))
            # Whole regions or nothing: single patches blended in something that moves too fast show up later
            sure = cv2.blur(cv2.erode(trust, np.ones((5, 5), np.uint8)), (REGION, REGION))
            trust = trust * np.clip((sure - SURE[0]) / (SURE[1] - SURE[0]), 0, 1)
            if (bent[trust > 0.5] > BENT[0]).mean() > WRONG if (trust > 0.5).any() else False:
                continue
            trust = trust * np.clip((BENT[1] - bent) / (BENT[1] - BENT[0]), 0, 1)
            if slow:
                trust = slow[0] * slow[1] + (1 - slow[0]) * trust
            yield planes, trust

    def combine(self, here, others):
        amount = 1.0 if self.grain else min(max((here.noise - QUIET) / (NOISY - QUIET), 0.0), 1.0)
        if not amount:
            return here.planes
        h, w = here.soft.shape
        if self.grid is None or self.grid[0].shape != (h, w):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            self.grid = xx, yy          # the same from every thread
        total = [p.copy() for p in here.planes]
        weights = [np.ones_like(p) for p in here.planes]
        squares = [np.ones_like(p) for p in here.planes]
        near = [f for f in self.pool.map(lambda there: self.neighbour(here, there), others) if f is not None]
        if self.grain and len(near) < 2 <= len(others):
            return here.planes          # the picture moves too fast here: a lone neighbour can't be checked
        near = list(self.alike(near, (h, w))) if self.grain and near else [f[:2] for f in near]
        if self.grain and len(near) < 2 <= len(others):
            return here.planes
        for planes, trust in near:
            trust = trust * amount
            for i, p in enumerate(planes):
                t = trust if p.shape == trust.shape else cv2.resize(trust, p.shape[::-1], interpolation=cv2.INTER_AREA)
                total[i] += p * t
                weights[i] += t
                squares[i] += t * t
        out = [t / w for t, w in zip(total, weights)]
        if self.grain and near:
            # In the dark only the brightness: smoothed colour grain stayed as faint blue and green stains in black hair
            out = [o if self.dark and i else even_grain(p, o, np.sqrt(s) / w, self.dark)
                   for i, (p, o, s, w) in enumerate(zip(here.planes, out, squares, weights))]
        return out


def even_grain(own, mixed, left, dark=False):
    """left: how much of the grain is left at each point. Where nothing could be blended all of it is, in a picture that
    is otherwise nearly clean, and the clean-up takes it for texture: it drew cracks on a plain ribbon that swept past.
    Those places are smoothed, except at edges, until they are as grainy as the rest.
    dark: a camera's shadows are up to 1.5 times as grainy as its middle tones, and brightening shows it. With one grain
    for the whole picture too much was left there: dark specks on a cheek that moved, light ones in black hair. So the
    grain is read by brightness, and smoothed more. In daylight that only cost detail (0.1 dB)."""
    usual = float(np.median(left))
    if usual > 0.9:
        return mixed
    done = left <= usual * 1.05
    grain = 1.4826 * float(np.median(np.abs(own - mixed)[done])) / math.sqrt(max(1 - usual ** 2, 0.05))
    if dark:
        grain = grain_by_light(own, mixed, done, usual, grain)
    even, wide = (EVEN_DARK, SMOOTH_DARK) if dark else (EVEN, SMOOTH)
    r = (2 * wide + 1,) * 2
    mean = cv2.boxFilter(mixed, -1, r)
    spread = np.maximum(cv2.boxFilter(mixed * mixed, -1, r) - mean * mean, 0)
    own_grain = (left * grain) ** 2
    keep = np.maximum(spread - even * own_grain, 0) / np.maximum(spread, 1e-3)     # an edge varies more than its grain
    smooth = cv2.boxFilter(keep, -1, r) * mixed + cv2.boxFilter((1 - keep) * mean, -1, r)
    if dark:        # what a small reach leaves in a flat sky looked like cracks to the clean-up
        far = (2 * SMOOTH_FLAT + 1,) * 2
        level = cv2.boxFilter(mixed, -1, far)
        vary = np.maximum(cv2.boxFilter(mixed * mixed, -1, far) - level * level, 0)
        some = np.maximum(vary - EVEN_FLAT * own_grain, 0) / np.maximum(vary, 1e-3)
        some = cv2.boxFilter(np.minimum(2 * some, 1), -1, far)
        smooth = some * smooth + cv2.boxFilter((1 - some) * level, -1, r)
    share = np.clip(1 - usual / left, 0, 1)
    return mixed + (smooth - mixed) * cv2.blur(share, (5, 5))


def grain_by_light(own, mixed, done, usual, grain):
    """The grain at each point, from how grainy the blended places of the same brightness were."""
    base = cv2.blur(mixed, (9, 9))
    some = np.s_[::3, ::3]          # every ninth point says as much
    seen = done[some]
    shade, off = base[some][seen], np.abs(own[some] - mixed[some])[seen]
    if len(shade) < 1000:
        return grain
    order = np.argsort(shade)
    parts = np.array_split(order, 12)
    light = [float(shade[p].mean()) for p in parts]
    found = [1.4826 * float(np.median(off[p])) / math.sqrt(max(1 - usual ** 2, 0.05)) for p in parts]
    table = np.interp(np.arange(256), light, found).astype(np.float32)
    return table[np.clip(base + 0.5, 0, 255).astype(np.uint8)]


def stream(frames, repeats=None, grain=0.0, calm=False, dark=False, leave=()):
    """frames: an iterator of plane lists. repeats: '1' where a frame only repeats the one before it.
    leave: numbers of frames that stay as they are (a clean shot between grainy ones: what moved in it was blended).
    Yields the combined planes in the same order. Repeats get the same result as the frame they repeat."""
    work = Combiner(grain, calm, dark)

    def distinct():
        last = None
        for i, planes in enumerate(frames):
            if last is not None and repeats and repeats[i] == "1":
                last[1] += 1
                continue
            if last is not None:
                yield last
            last = [Frame(planes), 1, i in leave]
        if last is not None:
            yield last

    window, at, waiting = [], 0, deque()         # distinct frames, the next one to come out, and those being made
    side_by_side, most = None, 1

    def start():
        here, times, as_is = window[at]
        others = [] if as_is else [f for i, (f, *_) in enumerate(window) if i != at and abs(i - at) <= RADIUS]
        waiting.append((side_by_side.submit((lambda f, _: f.planes) if as_is else work.combine, here, others), times))

    def ready(left):
        while len(waiting) > left:
            planes, times = waiting.popleft()
            planes = planes.result()
            for _ in range(times):
                yield planes

    try:
        for item in distinct():
            if side_by_side is None:
                most = together(item[0].soft.size)
                side_by_side = ThreadPoolExecutor(most)
            window.append(item)
            if len(window) - at > RADIUS:
                yield from ready(most - 1)
                start()
                at += 1
                if at > RADIUS:
                    window.pop(0)
                    at -= 1
        while at < len(window):
            yield from ready(most - 1)
            start()
            at += 1
        yield from ready(0)
    finally:
        if side_by_side:
            side_by_side.shutdown(cancel_futures=True)
