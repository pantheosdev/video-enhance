"""Faster's own network (1.51): it cleans the picture and makes it twice the size in one go, from five frames.

Trained for this app on the REDS videos (Nah et al., CC BY 4.0) with weak light, camera noise and compression laid
over them. Called by enhance.py through the image worker, a part at a time. It looks at two frames before and after each
one, never across a cut. The part's numbered frames are in job["in"], and the frames around the part in job["around"].
Dim video with little noise has weights of its own (1.52), and three small steps after them: faint_detail, settle, melt_steps.
Those weights also saw real low light (1.54): the BVI-RLV videos (University of Bristol, CC BY 4.0), each with a bright partner.

Every place in the picture is brought to the same strength inside each block (Even). Earlier designs without it could
feed themselves: patches of coloured garbage in 3% of the frames of a hard test. Done by the framework, that alone took
two fifths of the time, more than the convolutions; a small kernel does the same sums in a fraction of it.
"""
import hashlib
import json
import os
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

TOOLS = Path(os.environ.get("ENHANCE_TOOLS", Path(__file__).resolve().parent / "tools"))
WEIGHTS = TOOLS / "own" / "own80.pth"
DIGEST = "70c2bb7b395247eddc9b2b9a37697687cd0f124dc2615d63d31620576b93bf07"
DIM_WEIGHTS = TOOLS / "own" / "own80_dim.pth"        # trained on for dim video with little noise (1.52, real low light 1.54)
DIM_DIGEST = "fc462e5f4c20c6818ec63930499bce6455f0074195dc4b3679e1a5bf340dba25"
SOFT_WEIGHTS = TOOLS / "own" / "own80_soft.pth"      # trained on for soft video that isn't dim (1.55)
SOFT_DIGEST = "c6bb4e86d106d5fd984686e6f3f6590bbd0b75abdda49dc64f23d6436f3e5926"
AROUND = 2              # frames it looks at on each side
LEAST, MOST = 640 * 360, 1920 * 1088        # picture sizes it was tested on
SHOWN, NIGHT = 0.6, 0.4         # night with lamps is shown to it brighter: see light_of
DARKEST = 0.12
STEP, DEEP, BLACK = 2.2 / 255, (14 / 255, 26 / 255), 4 / 255        # see melt_steps
DRAWN = 0.04 / 255, 0.12 / 255          # see drawn
BACK, FAINT, TEXTURE = 0.4, 8 / 255, (0.12 / 255, 0.35 / 255)           # see faint_detail
HOLD, STILL, SLIGHT = 0.85, 2 / 255, 0.35 / 255         # see settle
WRITERS = 4

_EVEN_SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef device const packed_half4 *Four;
// Four pixels side by side at a time, in full precision. The last four may overlap the ones before: they get the same numbers.
kernel void even(device const half *x, device const half *w, device half *out, constant uint &size, constant uint &c,
                 uint i [[thread_position_in_grid]]) {
    const uint at = min(i * 4, size - 4);
    float4 sum = 0;
    for (uint k = 0; k < c; k++) { const float4 v = float4(half4(*(Four)(x + k * size + at))); sum += v * v; }
    const float4 g = rsqrt(sum / float(c) + 1e-3f);
    for (uint k = 0; k < c; k++)
        *(device packed_half4 *)(out + k * size + at) = packed_half4(half4(float4(half4(*(Four)(x + k * size + at))) * g * float(w[k])));
}
"""


def usual_even(x, w):
    import torch
    v = x.float()           # squared in full precision: half precision overflows above 255
    return x * torch.rsqrt((v * v).mean(1, keepdim=True) + 1e-3).to(x.dtype) * w


def quick_even(library, x, w):
    import torch
    size, out = x.shape[2] * x.shape[3], torch.empty_like(x, memory_format=torch.contiguous_format)
    library.even(x.contiguous(), w.contiguous(), out, size, x.shape[1], threads=(size + 3) // 4)
    return out


@lru_cache(maxsize=1)
def even_kernel():
    """The kernel, or None if this Mac can't build it or gets other numbers from it."""
    import torch
    if not hasattr(torch.mps, "compile_shader") or not torch.backends.mps.is_available():
        return None
    try:
        library = torch.mps.compile_shader(_EVEN_SOURCE)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(1)
            for strength in (0.02, 1, 400):         # 400: squares that half precision can't hold
                x, w = (torch.randn(1, 24, 7, 9) * strength).half(), torch.rand(1, 24, 1, 1).half() + 0.5
                usual = usual_even(x.float(), w.float())
                ours = quick_even(library, x.to("mps"), w.to("mps")).float().cpu()
                if not float((ours - usual).abs().max()) < 0.01:
                    return None
        return library
    except (RuntimeError, TypeError, AttributeError, ValueError, SyntaxError):
        return None


def network(width=80, blocks=(2, 3, 6)):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Even(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1, c, 1, 1))

        def forward(self, x):
            if x.device.type == "mps" and x.dtype == torch.half and len(x) == 1 and not torch.is_grad_enabled():
                library = even_kernel()
                if library is not None:
                    return quick_even(library, x, self.w)
            return usual_even(x, self.w)

    class Block(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.n, self.a, self.b = Even(c), nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

        def forward(self, x):
            return x + self.b(F.gelu(self.a(self.n(x))))

    class Own(nn.Module):
        """Five frames in, oldest first, 15 channels. The middle one comes out clean and twice the size. own_size: at its own
        size, each 2x2 pixels already averaged by the last layer. The same picture without making the large one first."""
        def __init__(self, c, n):
            super().__init__()
            many = lambda c, k: nn.Sequential(*[Block(c) for _ in range(k)])
            self.i = nn.Conv2d(60, c, 3, padding=1)
            self.d1, self.d2 = nn.Conv2d(c, c * 2, 2, 2), nn.Conv2d(c * 2, c * 4, 2, 2)
            self.e0, self.e1, self.m = many(c, n[0]), many(c * 2, n[1]), many(c * 4, n[2])
            self.f1, self.f0 = many(c * 2, n[1]), many(c, n[0])
            self.u2 = nn.Sequential(Even(c * 4), nn.Conv2d(c * 4, c * 8, 1))
            self.u1 = nn.Sequential(Even(c * 2), nn.Conv2d(c * 2, c * 4, 1))
            self.o = nn.Sequential(Even(c), nn.Conv2d(c, 48, 3, padding=1))

        def forward(self, x, own_size=False):
            a = self.e0(self.i(F.pixel_unshuffle(x, 2)))
            b = self.e1(self.d1(a))
            b = self.f1(b + F.pixel_shuffle(self.u2(self.m(self.d2(b))), 2))
            a = self.f0(a + F.pixel_shuffle(self.u1(b), 2))
            if own_size:
                even, last = self.o
                fold = lambda v: v.reshape(3, 2, 2, 2, 2, *v.shape[1:]).mean((2, 4)).flatten(0, 2)
                y = F.pixel_shuffle(F.conv2d(even(a), fold(last.weight), fold(last.bias), padding=1), 2)
                near = F.pad(x[:, 6:9], (1, 1, 1, 1), "replicate")          # the large one's smooth start, averaged as well
                near = 0.125 * near[..., :-2] + 0.75 * near[..., 1:-1] + 0.125 * near[..., 2:]
                return y + 0.125 * near[:, :, :-2] + 0.75 * near[:, :, 1:-1] + 0.125 * near[:, :, 2:]
            return F.pixel_shuffle(self.o(a), 4) + F.interpolate(x[:, 6:9], scale_factor=2, mode="bilinear")

    return Own(width, blocks)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def light_of(frames):
    """How bright a scene is, 0 to 1, from a few of its pictures (uint8): as a whole, and for its dark part. The network was
    trained on dark video shown at normal light. At night a few lamps are at full strength and everything else is dark:
    shown by the lamps, it left squares of compression in the shadows. There the second value is much lower, and each
    frame goes through twice: once for the lamps, once for the rest. Elsewhere both are the same."""
    import numpy as np
    top = np.concatenate([f.max(axis=-1).ravel() for f in frames]) / 255
    whole = float(np.clip(np.percentile(top, 99.5) / 0.97, 0.05, 1.0))
    dark = max(float(np.percentile(top, 80)) / SHOWN, DARKEST)
    return [round(whole, 3), round(dark, 3) if dark < NIGHT * whole else round(whole, 3)]


def tone_lum(torch, lum, t):
    """restore.tone_lum on the graphics chip."""
    import math
    b, w, k, top = t["black"], t["white"], t["k"], float(t.get("top", 1.0))
    span = max(w - b, 1e-3)
    curve = (lambda v: torch.log1p(k * v) / math.log1p(k)) if k > 1e-3 else (lambda v: v)
    x = ((lum - b) / span).clamp(min=0)
    y = curve(x.clamp(max=1)) * top
    if top < 1:
        last = max((1 - b) / span, 1 + 1e-3)
        y = torch.where(x > 1, top + (1 - top) * ((x - 1) / (last - 1)).clamp(max=1), y)
    if t.get("toe"):
        low = b + min(2 * b, 0.02)
        at = top * (math.log1p(k * (low - b) / span) / math.log1p(k) if k > 1e-3 else (low - b) / span)
        y = torch.where(lum < low, at * (lum.clamp(min=0) / low) ** t["toe"], y)
    return y


def apply_tone(torch, rgb, t):
    """restore.apply_tone on the graphics chip. rgb: 1x3xHxW."""
    lum = (rgb * torch.tensor([0.2126, 0.7152, 0.0722], device=rgb.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    y = tone_lum(torch, lum, t)
    ratio, power = y / lum.clamp(min=1e-4), t.get("colour", 0.5)
    if "vivid" in t:
        strong = (rgb - lum).square().sum(1, keepdim=True).sqrt() / lum.clamp(min=1e-3)
        power = power + (t["vivid"] - power) * ((strong - 0.65) / 0.25).clamp(0, 1)
    gain = torch.where(ratio > 1, ratio.clamp(min=1e-4) ** power, ratio)
    if t.get("shadow_grain"):
        gain = gain - (gain - gain.clamp(max=1.55)) * t["shadow_grain"] * ((0.28 - lum) / 0.17).clamp(0, 1)
    out = y + (rgb - lum) * gain * t.get("sat", 1.0)
    peak = out.amax(1, keepdim=True)
    ease = ((1 - y) / (peak - y).clamp(min=1e-4)).clamp(0, 1)
    return torch.where(peak > 1, y + (out - y) * ease, out).clamp(0, 1)


def write(cv2, target, bgr):
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Could not write frame {target}")
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(buf)
    os.replace(partial, target)


def load(models, night=False, soft=False):
    import torch
    name = "own_dim" if night else "own_soft" if soft else "own"
    if name not in models:
        state = torch.load(DIM_WEIGHTS if night else SOFT_WEIGHTS if soft else WEIGHTS, map_location="cpu", weights_only=True)
        net = network()
        net.load_state_dict(state, strict=True)
        models[name] = net.half().eval().to("mps")
    return models[name]


def neighbours(k, first, last, bounds):
    """The five places it looks at for frame k, kept inside the shot. bounds: where shots start."""
    lo = max((b for b in bounds if b <= k), default=first)
    hi = min((b - 1 for b in bounds if b > k), default=last)
    return [min(max(k + q, max(lo, first)), min(hi, last)) for q in range(-AROUND, AROUND + 1)]


def colour_drift(torch, F, now, y):
    """What to add so that large areas (about 32 pixels) keep the video's own colour; how light they are stays the network's.
    In dark areas it drifted: a grey wall in black-and-white security video went green, dark hair too."""
    n = 32
    h, w = now.shape[2:]
    small = F.avg_pool2d(y, y.shape[2] // h) if y.shape[2] > h else y
    fit = lambda v: F.avg_pool2d(F.pad(v, (0, -w % n, 0, -h % n), "replicate"), n)
    d = fit(now) - fit(small)
    d = d - d.mean(1, keepdim=True)
    d = F.avg_pool2d(F.pad(d, (1, 1, 1, 1), "replicate"), 3, 1)
    d = F.interpolate(d, scale_factor=n * (y.shape[2] // h), mode="bilinear", align_corners=False)
    return d[..., :y.shape[2], :y.shape[3]]


def around_each(F, v, down, across=None):
    """The mean over `down` rows and `across` columns on each side of every pixel."""
    across = down if across is None else across
    return F.avg_pool2d(F.pad(v, (across, across, down, down), "replicate"), (2 * down + 1, 2 * across + 1), 1)


def cells(F, v, down, across=None):
    """Every `down` rows and `across` columns averaged to one: what is wide and soft anyway is worked out on these."""
    across = down if across is None else across
    return F.avg_pool2d(F.pad(v, (0, -v.shape[3] % across, 0, -v.shape[2] % down), "replicate"), (down, across))


def spread(F, v, like, down, across=None):
    """Back from cells to the size of `like`, softly."""
    v = F.interpolate(v, scale_factor=(down, down if across is None else across), mode="bilinear", align_corners=False)
    return v[..., :like.shape[2], :like.shape[3]]


def nearly_black(lum):
    return ((DEEP[1] - lum) / (DEEP[1] - DEEP[0])).clamp(0, 1)


def faint_detail(torch, F, five, y):
    """Dim video: low-contrast texture (a lawn, bricks) that the network took for noise. Where nothing moves, the average of
    the five frames it looked at shows it with much less noise, and a good part of what is missing goes back. Not where the
    picture is plain: there the difference is noise and squares. five: oldest first, y is the middle one's result."""
    five = torch.cat(five)
    small = cells(F, five, 4)
    apart = F.max_pool2d((small - small[2:3]).abs().amax(1, keepdim=True), 3, 1, 1)
    same = torch.exp(-(apart / STILL) ** 2)             # 1 for the frame itself
    still = same.mean(0, keepdim=True)
    seen = (five.mean(1, keepdim=True) * spread(F, same, five, 4)).mean(0, keepdim=True) / spread(F, still, five, 4)
    times = y.shape[2] // five.shape[2]
    lum = (y if times == 1 else F.avg_pool2d(y, times)).mean(1, keepdim=True)
    gone = seen - lum
    gone = gone * (2 - gone.abs() / FAINT).clamp(0, 1)          # a lamp is no faint detail: it left a dark ring around it
    gone = gone - spread(F, around_each(F, cells(F, gone, 4), 2), gone, 4)         # fine things only: light and colour of an area stay
    fine = lum - around_each(F, around_each(F, lum, 2), 2)
    texture = around_each(F, around_each(F, cells(F, fine * fine, 4), 2), 2).clamp(min=0).sqrt()        # the chip's sums can end a hair below 0
    texture = ((texture - TEXTURE[0]) / (TEXTURE[1] - TEXTURE[0])).clamp(0, 1)
    back = gone * spread(F, BACK * still ** 2 * texture, gone, 4)
    return y + (back if times == 1 else F.interpolate(back, scale_factor=times, mode="bilinear", align_corners=False))


def drawn(torch, F, lum, grid):
    """Where something real is drawn in the nearly black places, 0 to 1, in cells of four: with edges that stand (slats,
    trunks), and with edges that lie. Squeezing leaves squares whose edges lie on every eighth row and column of the video;
    real things have edges anywhere. So only edges between those lines count, and only where they aren't far fewer than the
    ones on the lines. lum: at the video's own size; grid: how many columns and rows were cut off before the first ones."""
    dark, found = nearly_black(lum), []
    for way, at in ((3, grid[0]), (2, grid[1])):
        stands, long = way == 3, lum.shape[way]
        soft = around_each(F, lum, 1, 0) if stands else around_each(F, lum, 0, 1)
        edge = (soft.narrow(way, 1, long - 1) - soft.narrow(way, 0, long - 1)).abs().clamp(max=3 / 255)
        edge = F.pad(edge, (1, 0, 0, 0) if stands else (0, 0, 1, 0)) * dark
        place = (torch.arange(long, device=lum.device) + at) % 8           # 0: the first column or row of a square

        def mean(where):
            here = where.to(lum.dtype).view((1, 1, 1, -1) if stands else (1, 1, -1, 1))
            wide = lambda v: around_each(F, cells(F, v * here, 4), *((6, 3) if stands else (3, 6)))
            return wide(edge) / wide(dark).clamp(min=0.02)
        between, on = mean((place >= 3) & (place <= 5)), mean((place <= 1) | (place == 7))
        found.append(((between - DRAWN[0]) / (DRAWN[1] - DRAWN[0])).clamp(0, 1) * ((between / on.clamp(min=1e-5) - 0.3) / 0.3).clamp(0, 1))
    return found


def melt_steps(torch, F, y, times=1, grid=None):
    """Dark, squeezed video holds its darkest places in a handful of brightness steps, stored as flat squares. The network keeps
    them, and lifting the light shows them as blocks in a night sky. Where it is nearly black, differences of a step or two over
    about 25 pixels of the video are smoothed away; anything stronger, and everything lighter, stays as it is. The last few steps
    above black go down softly: their colour is only rounding, and noise can't go below black, which had left them too light.
    Real faint things (a fence at night, dark grass) are spared, and slats are smoothed along their length only. times: how
    much larger y is than the video. grid: see drawn; None where the video's squares can't be told from real things."""
    lum = y.mean(1, keepdim=True)
    dark = nearly_black(lum)
    if dark.amax().item() == 0:
        return y
    n = 4 * times
    share = cells(F, dark, n)           # lamps and lit things don't count, or each would get a ring
    total = around_each(F, share, 3).clamp(min=1e-3)
    near = lambda v: around_each(F, v, 3) / total
    m = near(cells(F, lum * dark, n))
    var = (near(cells(F, lum * lum * dark, n)) - m * m).clamp(min=0)
    melt = 1 - near(var / (var + STEP ** 2) * share)            # 0 where something strong is drawn
    calm = spread(F, near(near(cells(F, y * dark, n)) * share), y, n)
    if grid is None:
        y = torch.lerp(y, calm, spread(F, melt, y, n) * dark)
        return y * (y.mean(1, keepdim=True) / BLACK).clamp(0, 1)
    stands, lies = drawn(torch, F, lum if times == 1 else F.avg_pool2d(lum, times), grid)
    parts = torch.cat([melt * (1 - stands) * (1 - lies), melt * stands * (1 - lies), melt * lies * (1 - stands), torch.maximum(stands, lies)], 1)
    plain, down, across, real = spread(F, parts, y, n).split(1, 1)

    def along(a, b):            # over 12 pixels of the video on each side, in one direction
        wide = lambda v: around_each(F, cells(F, v, n if a else 1, n if b else 1), a, b)
        return spread(F, wide(y * dark) / wide(dark).clamp(min=1e-3), y, n if a else 1, n if b else 1)
    y = y * (1 - dark * (plain + down + across)) + dark * (plain * calm + down * along(3, 0) + across * along(0, 3))
    toe = (y.mean(1, keepdim=True) / BLACK).clamp(0, 1)
    return y * (toe + (1 - toe) * real)


def settle(torch, F, y, before):
    """Dim video: what stands still keeps most of the frame before, so that brightening doesn't show it flicker. before: the
    last result of the same shot, or None. Where even a faint thing moves (a step or two) the new frame counts, and light
    that changes over a larger area (about 65 pixels) comes through at once, but for a third of a step: in a slow fade
    nothing visibly lags, or jumps between parts."""
    if before is None:
        return y
    d = F.avg_pool2d(F.pad(y - before, (3, 3, 3, 3), "replicate"), 7, 1).abs().amax(1, keepdim=True)
    d = F.max_pool2d(d, 7, 1, 3)
    still = torch.exp(-(d / STILL) ** 2)
    wide = around_each(F, (y - before) * still, 32) / around_each(F, still, 32).clamp(min=1e-3)
    wide = wide - wide.clamp(-SLIGHT, SLIGHT)
    return y + (before + wide - y) * HOLD * still


def process(argv, models):
    """One part. job: in, around (folder with b1, b2 before and a1, a2 after; or None), clean, up, plain (or None), out size,
    cuts (frames of this part where a shot starts), light and tones (one per frame), zones, night (dim video with little noise),
    squares (dark video squeezed into squares, too blocky for night), grid (with either: see drawn)."""
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from restore import WHITE_16, lift_dark_zones
    job = json.loads(argv[0])
    net, (W, H) = load(models, bool(job.get("night")), bool(job.get("soft"))), job["out"]
    names = sorted(p for p in Path(job["in"]).glob("[!.]*.png"))
    around = Path(job["around"]) if job.get("around") else None
    side = lambda s: [p for p in (around / f"{s}{i}.png" for i in range(1, AROUND + 1)) if p.exists()] if around else []
    before, after = side("b")[::-1], side("a")       # b1 is the nearest
    paths = {-len(before) + i: p for i, p in enumerate(before)} | dict(enumerate(names)) | {len(names) + i: p for i, p in enumerate(after)}
    first, last = min(paths), max(paths)
    folders = {k: Path(job[k]) for k in ("up", "clean", "plain") if job.get(k)}
    for f in folders.values():
        f.mkdir(parents=True, exist_ok=True)
    zones, held, saving = job.get("zones"), {}, deque()

    def read(p):
        img = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read frame {p}")
        return img

    def give(img):
        x = torch.from_numpy(img if img.dtype == np.uint8 else img.astype(np.float32)).to("mps").float()
        return (x / (255.0 if img.dtype == np.uint8 else WHITE_16)).clamp(max=1).permute(2, 0, 1)[None].flip(1)

    def store(folder, name, rgb, size):
        """rgb: numpy, HxWx3. In float when zones are lifted here."""
        if zones:
            rgb = (lift_dark_zones(np, cv2, rgb, zones)[0] * 255 + 0.5).astype(np.uint8)
        if size and size != (rgb.shape[1], rgb.shape[0]):
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if rgb.shape[1] >= size[0] else cv2.INTER_LANCZOS4)
        write(cv2, folders[folder] / name, rgb[:, :, ::-1])

    def send(folder, name, x, t, size=None):
        x = apply_tone(torch, x, t) if t else x.clamp(0, 1)
        x = (x[0] if zones else (x[0] * 255).round_().byte()).permute(1, 2, 0).contiguous().cpu().numpy()
        while len(saving) >= WRITERS * 2 or saving and saving[0].done():
            saving.popleft().result()
        saving.append(writers.submit(store, folder, name, x, size))

    with ThreadPoolExecutor(max_workers=2) as reader, ThreadPoolExecutor(max_workers=WRITERS) as writers, torch.inference_mode():
        coming, calm = {}, None
        for k, path in enumerate(names):
            places = neighbours(k, first, last, job.get("cuts") or [])
            for q in range(k - AROUND, min(k + AROUND + 3, last + 1)):          # read ahead
                if q in paths and q not in held and q not in coming:
                    coming[q] = reader.submit(read, paths[q])
            for q in places:
                if q not in held:
                    held[q] = give(coming.pop(q).result())
            for q in [q for q in held if q < k - AROUND]:
                del held[q]
            now, light, t = held[k], job["light"][k], job["tones"][k]
            h, w = now.shape[2:]
            x = F.pad(torch.cat([held[q] for q in places], 1), (0, -w % 8, 0, -h % 8), "replicate")
            whole, dark = light
            same = W <= w and H <= h            # not enlarged: no need for the large picture
            times = 1 if same else 2

            def look(light):
                y = net((x / light).clamp(max=1.3).half(), same)[..., :times * h, :times * w].float()
                if not torch.isfinite(y).all().item():
                    raise RuntimeError("The network returned broken numbers")
                return y * light

            y = look(dark)
            if dark < whole:            # what is cut off there comes from the other look
                lamp = ((now.amax(1, keepdim=True) / dark - 0.8) / 0.3).clamp(0, 1)
                if lamp.amax().item() > 0:
                    lamp = F.avg_pool2d(F.max_pool2d(lamp, 7, 1, 3), 5, 1, 2, count_include_pad=False)
                    lamp = lamp if same else F.interpolate(lamp, scale_factor=2, mode="bilinear")
                    y = y * (1 - lamp) + look(whole) * lamp
            y = y.clamp(0, 1)
            y = (y + colour_drift(torch, F, now, y)).clamp(0, 1)
            if job.get("night"):
                y = faint_detail(torch, F, [held[q] for q in places], y).clamp(0, 1)
                calm = settle(torch, F, y, None if k in (job.get("cuts") or []) else calm)
                y = calm
            elif job.get("squares"):        # only the nearly black places: the rest stays as in any squeezed video
                calm = settle(torch, F, y, None if k in (job.get("cuts") or []) else calm)
                y = torch.lerp(y, calm, nearly_black(y.mean(1, keepdim=True)))
            if job.get("night") or job.get("squares"):
                y = melt_steps(torch, F, y, times, job.get("grid"))
                if not torch.isfinite(y).all().item():
                    raise RuntimeError("The steps after the network returned broken numbers")
            send("up", path.name, y, t, (W, H))
            if "clean" in folders:
                send("clean", path.name, y if same else F.avg_pool2d(y, 2), t)
            if "plain" in folders:
                send("plain", path.name, now, t)
            if (k + 1) % 5 == 0 or k + 1 == len(names):
                print(f"\r      cleaning and enlarging: frame {k + 1}/{len(names)}   ", end="", flush=True)
        while saving:
            saving.popleft().result()
    print(flush=True)
