#!/usr/bin/env python3
"""Picture restoration for a folder of video frames, before upscaling.

Called by enhance.py. Reads the PNG frames in IN_DIR and writes the same
names to OUT_DIR. Three things happen, in this order:

1. AI clean-up (optional): SCUNet removes compression speckles, blocks and
   sensor noise while keeping real detail.
2. Brightness (optional): one steady curve for the whole clip that lifts dark
   footage without crushing blacks or blowing out lights. It is worked out by
   enhance.py from the whole clip, so it never changes from frame to frame.
3. Dark zones (optional): areas darker than mid-grey are lifted, each as a whole,
   while areas that are already bright stay as they are, so a backlit room or a
   dark corner can be seen without the window turning white.

Usage:
  python restore.py IN_DIR OUT_DIR [--weights scunet.pth --strength 1.0]
                    [--tone '{"black":0.03,"white":0.9,"k":6,"sat":1.0}']
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import glob
import json
import os
import subprocess
import sys
import time


WHITE_16 = 65280.0      # FFmpeg's white in 16-bit frames is 255 * 256. Read as 65535, 10-bit and combined video came out up to 1 of 255 darker


def fail(msg):
    print(f"\n[restore] {msg}", file=sys.stderr)
    sys.exit(2)


def pick_device(torch, wanted):
    if wanted == "cpu":
        return torch.device("cpu")
    if wanted in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.zeros(1, device="mps") + 1
            return torch.device("mps")
        except Exception:
            pass
    if wanted in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tone_lum(np, lum, t):
    """The brightness curve itself, on luminance (0..1) only. enhance.py also uses it to
    see which areas would still be dark after it."""
    b, w, k = t["black"], t["white"], t["k"]
    lum = np.asarray(lum, np.float32)
    top = float(t.get("top", 1.0))
    span = max(w - b, 1e-3)
    x = np.clip((lum - b) / span, 0.0, None)
    xmax = max((1.0 - b) / span, 1.0 + 1e-3)
    xc = np.minimum(x, 1.0)
    y = (np.log1p(k * xc) / np.log1p(k)) if k > 1e-3 else xc
    y = y * top
    # Above the scene's usual brightest point (lamps, headlights): a gentle shoulder up to
    # pure white, so lights keep some shape instead of turning into flat white blobs
    over = x > 1.0
    if over.any() and top < 1.0:
        y[over] = top + (1.0 - top) * np.minimum((x[over] - 1.0) / (xmax - 1.0), 1.0)
    if t.get("toe"):
        # A soft landing for the shadows instead of a cut at `black`. The clean-up leaves deep shadows about half as bright
        # as they were, so below that point there is more than dirt: trees at dusk became flat black patches
        low = b + min(2 * b, 0.02)
        x = (low - b) / span
        at = top * (np.log1p(k * x) / np.log1p(k) if k > 1e-3 else x)
        y = np.where(lum < low, at * (np.maximum(lum, 0) / low) ** t["toe"], y).astype(np.float32)
    return y


def apply_tone(np, rgb, t):
    """rgb: float32 HxWx3 in 0..1. Lifts brightness by one fixed curve on luminance and
    keeps each pixel's colour; very bright colours are eased toward white instead of clipping."""
    sat = t.get("sat", 1.0)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y = tone_lum(np, lum, t)
    ratio = y / np.maximum(lum, 1e-4)
    # Lift the colour less than the brightness: a dark face lifted 5x with its colour
    # lifted 5x too looks sunburnt. Colour grows by the square root (about 2.2x for a 5x lift),
    # close to how the same scene looks when it was lit properly.
    # Without the colour noise ("colour" is set when the clean-up ran in full) more of it can come back: on dark
    # copies of known scenes the colours were then a third closer to the real ones.
    power = t.get("colour", 0.5)
    if "vivid" in t:
        # Skin in warm lamplight is recorded more colourful than any skin in daylight (0.8 to 0.95 here, against 0.75 at
        # most). It would come out sunburnt, so what is that vivid already gets a little less.
        c = rgb - lum[..., None]
        strong = np.sqrt(np.einsum("ijk,ijk->ij", c, c)) / np.maximum(lum, 1e-3)
        power = power + (t["vivid"] - power) * np.clip((strong - 0.65) / 0.25, 0, 1)
    cgain = np.where(ratio > 1.0, np.power(np.maximum(ratio, 1e-4), power), ratio)
    if t.get("shadow_grain"):
        # Steep lifts can turn residual sensor speckles into visible colour.
        strength = t["shadow_grain"] * np.clip((0.28 - lum) / 0.17, 0, 1)
        cgain -= (cgain - np.minimum(cgain, 1.55)) * strength
    out = y[..., None] + (rgb - lum[..., None]) * (cgain * sat)[..., None]
    # Keep colours inside the range by easing them toward grey, not by clipping
    peak = out.max(axis=2)
    hot = peak > 1.0
    if hot.any():
        yy = y[hot][:, None]
        c = (1.0 - yy) / np.maximum(peak[hot][:, None] - yy, 1e-4)
        out[hot] = yy + (out[hot] - yy) * np.clip(c, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def guided(cv2, I, p, r, eps):
    """Edge-aware smoothing of p, following the edges in I (He et al.'s guided filter)."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    a = (cv2.boxFilter(I * p, -1, k) - mI * mp) / (cv2.boxFilter(I * I, -1, k) - mI * mI + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def keep_texture(np, cv2, noisy, clean, part, start=0.15, reach=0.4):
    """The full clean-up where the cleaned picture is smooth; where it has texture, `part` of what was taken away comes back.
    The network wipes fine detail along with even grain, and grain hides in texture. start, reach: from how much texture, compared with the noise, and over what range."""
    size = max(noisy.shape[0] / 360, 0.5)
    light = np.array([0.2126, 0.7152, 0.0722], np.float32)
    seen, gone = clean @ light, (noisy - clean) @ light
    fine = seen - cv2.GaussianBlur(seen, (0, 0), 1.5 * size)
    texture = np.sqrt(cv2.GaussianBlur(fine * fine, (0, 0), 3 * size))
    noise = float(np.sqrt(np.percentile(cv2.GaussianBlur(gone * gone, (0, 0), 3 * size), 40)))
    much = np.clip((texture / max(noise, 1e-5) - start) / reach, 0, 1)
    return clean + (noisy - clean) * (part * much)[..., None]


NIGHT_TEXTURE = 0.5, 0.8        # keep_texture's start and reach for dark video


def calm_specks(np, cv2, full, half, lift=1.0):
    """Dark places: where most of the fine detail left after the full-size clean-up is missing from the half-size one, it is specks.
    full: the cleaned frame. half: the same frame cleaned at half size. The network takes coarse, squeezed grain for texture;
    at half size that grain is fine again and goes. Only as much of the half-size one is used as the place needs.
    lift: how much brighter the video ends up. What counts as dark is judged by that, not by the dim picture as filmed.
    In middling light (skin) only where nearly all of it is missing: grainy patches that came and went. Real texture stays."""
    light = np.array([0.2126, 0.7152, 0.0722], np.float32)
    h, w = full.shape[:2]
    half = cv2.resize(half, (w, h), interpolation=cv2.INTER_CUBIC)

    def soft(z, s):
        return cv2.GaussianBlur(z, (0, 0), s)
    seen = half @ light * lift
    level = soft(seen, 6)
    dark, middling = np.clip((0.40 - level) / 0.20, 0, 1), np.clip((0.80 - level) / 0.10, 0, 1)
    if not middling.any():
        return full
    extra = (full - half) @ light * lift
    middle = seen - soft(seen, 4)
    ratio = np.sqrt(soft(extra * extra, 3)) / (np.sqrt(soft(middle * middle, 4.5)) + 0.004)
    part = np.maximum(np.clip((ratio - 0.6) / 0.8, 0, 1) * dark, np.clip(ratio - 1.8, 0, 1) * middling)
    part = soft(part.astype(np.float32), 1.5)
    return full + (half - full) * part[..., None]


def clean_shadow_chroma(np, cv2, rgb, strength):
    """Reduce chroma speckling before denoising and lifting the picture."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    # Smooth the guide slightly so sensor grain does not protect itself as an edge.
    guide = cv2.GaussianBlur(ycc[..., 0], (3, 3), 0)
    radius = min(8, max(3, round(min(guide.shape) / 80)))
    blend = strength * np.clip((0.28 - guide) / 0.18, 0, 1)
    for c in (1, 2):
        chan = ycc[..., c]
        smooth = guided(cv2, guide, chan, radius, (4 / 255) ** 2)
        ycc[..., c] = chan + (smooth - chan) * blend
    return shadow_rgb(np, cv2, ycc)


def shadow_rgb(np, cv2, ycc):
    """Keep the requested luma when smoothed chroma would put a channel out of range."""
    lum = ycc[..., :1]
    chroma = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB) - lum
    limits = np.where(chroma >= 0, (1 - lum) / np.maximum(chroma, 1e-6),
                      lum / np.maximum(-chroma, 1e-6))
    return np.clip(lum + chroma * np.minimum(1, limits.min(axis=2, keepdims=True)), 0, 1)


def calm_shadow_grain(np, cv2, rgb, strength):
    """Calm residual luma grain ahead of a steep lift without smearing strong edges."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    lum = np.ascontiguousarray(ycc[..., 0])
    low = cv2.blur(lum, (5, 5))
    blend = strength * np.clip((0.25 - low) / 0.14, 0, 1)
    # Luma differences above the residual grain scale get little mixing.
    smooth = cv2.bilateralFilter(lum, 7, (3 + 4 * strength) / 255, 2.0)
    ycc[..., 0] = lum + (smooth - lum) * blend
    return shadow_rgb(np, cv2, ycc)


def zone_gain(np, cv2, small, z):
    """The lift for each area of a small (about 180 px tall) brightness picture, 0..1:
    areas darker than z["target"] as a whole get a lift that grows the darker they are,
    up to z["max"] times, scaled by z["weight"] (how sure the analysis is that the dark
    areas are shade, see shade_score; one value for the whole video, so it is steady).
    Returns the gain (1 = left alone), same size as small."""
    target, amount, gmax = z.get("target", 0.40), z.get("amount", 0.6), z.get("max", 3.0)
    # Areas about 1/5 of the picture tall: a whole head and body gets one lift, so hair
    # isn't lifted apart from the face (smaller areas changed how faces looked)
    r = max(2, int(round(min(small.shape) / z.get("size", 5))))
    base = guided(cv2, small, small, r, 0.004)
    gain = np.clip(np.power(target / np.maximum(base, 0.02), amount), 1.0, gmax)
    if z.get("local"):
        # A small patch of black clothing should not qualify. Look for a
        # neighbourhood mostly filled with dim, recoverable midtones. Smooth
        # transitions avoid switching the lift on/off as objects move past.
        dim = np.clip((small - .025) / .07, 0, 1) * np.clip((.34 - small) / .13, 0, 1)
        density = cv2.blur(dim, (2 * r + 1, 2 * r + 1))
        t = np.clip((density - .42) / .34, 0, 1)
        gain = 1 + (gain - 1) * t * t * (3 - 2 * t)
    return (1.0 + (gain - 1.0) * z.get("weight", 1.0)).astype(np.float32)


def shade_score(np, cv2, small, dark=0.25, size=5):
    """How bright the brightest things near the dark areas are (0..1), or None if there
    are no dark areas. In a well-lit room a black shirt or dark hair sits next to a face
    or a wall in full light (about 0.65 and up); in shade even the brightest things
    nearby (faces, white clothes) are dim (about 0.45). Lights and windows (near white)
    don't count, or a person in front of a window would never count as in shade."""
    r = max(2, int(round(min(small.shape) / size)))
    base = guided(cv2, small, small, r, 0.004)
    mask = base < dark
    if mask.mean() < 0.02:
        return None
    s = cv2.GaussianBlur(small, (0, 0), 1.5)
    s = np.where(s > 0.92, 0.0, s).astype(np.float32)
    rr = max(2, int(round(min(small.shape) / 4)))
    near = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
    near = cv2.blur(near, (rr, rr))
    return float(np.median(near[mask]))


def small_lum(np, cv2, lum):
    h, w = lum.shape
    f = max(1, int(round(min(h, w) / 180)))          # zones are worked out at about 180 px tall
    return cv2.resize(lum, (max(w // f, 8), max(h // f, 8)), interpolation=cv2.INTER_AREA)


def lift_dark_zones(np, cv2, rgb, z):
    """rgb: float32 HxWx3 in 0..1. Each area's own brightness is measured (smoothed, but
    not across strong edges such as a window frame, so bright areas don't leave a glow
    around them). Areas in shade (see zone_gain) get a lift that grows the darker they
    are, up to z["max"] times; well-lit areas are left alone, dark things in them too.
    Inside an area everything gets the same lift, so faces and shapes keep their own
    contrast."""
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    h, w = lum.shape
    gain = zone_gain(np, cv2, small_lum(np, cv2, lum), z)
    gain = cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR)
    if float(gain.max()) <= 1.01:
        return rgb, 1.0
    if z.get("local"):
        # Protect deep blacks and bright edges even after gain-map resizing.
        # Scale chroma less than luminance and never clip a colour channel.
        mask = np.clip((lum - .02) / .05, 0, 1) * np.clip((.42 - lum) / .16, 0, 1)
        gain = 1 + (gain - 1) * mask
        raised = (lum * gain)[..., None] + (rgb - lum[..., None]) * np.sqrt(gain[..., None])
        raised /= np.maximum(1.0, raised.max(axis=2, keepdims=True))
        return np.where((gain > 1)[..., None], raised, rgb), float(np.percentile(gain, 99))
    y = lum * gain
    # Never push anything into pure white: a soft shoulder near the top
    knee = 0.85
    y = np.where(y > knee, knee + (1 - knee) * np.tanh((y - knee) / (1 - knee)), y)
    ratio = y / np.maximum(lum, 1e-4)
    # Colour is lifted a little less than brightness (as in apply_tone, but closer to it:
    # these areas were lit, just less, and at the square root lifted areas looked washed out)
    cgain = np.where(ratio > 1.0, np.power(np.maximum(ratio, 1e-4), 0.8), ratio)
    out = y[..., None] + (rgb - lum[..., None]) * cgain[..., None]
    peak = out.max(axis=2)
    hot = peak > 1.0
    if hot.any():
        yy = y[hot][:, None]
        c = (1.0 - yy) / np.maximum(peak[hot][:, None] - yy, 1e-4)
        out[hot] = yy + (out[hot] - yy) * np.clip(c, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32), float(np.percentile(gain, 99))


WHOLE_FRAME = 1920     # Faster: pictures up to this long side, and 1088 high, in one piece (5.5 GB on the M6)


def enough_memory():
    try:
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) >= 16 * 1024**3
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def size_for(x, tile):
    """The tile size to use for this picture: whole frames only up to about 1920x1088."""
    if tile < WHOLE_FRAME:
        return tile
    h, w = x.shape[-2:]
    if max(h, w) <= WHOLE_FRAME and h * w <= WHOLE_FRAME * 1088:
        return WHOLE_FRAME
    return 768


def run_tiled(torch, net, x, tile, pad):
    """x: 1x3xHxW. Runs net on overlapping tiles so big frames fit in memory."""
    _, _, h, w = x.shape
    tile = size_for(x, tile)
    if max(h, w) <= tile:
        return net(x)
    out = torch.zeros_like(x)
    weight = torch.zeros_like(x[:, :1])
    step = tile - 2 * pad
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y0 + step + pad, h), min(x0 + step + pad, w)
            o = net(x[:, :, ya:yb, xa:xb])
            # use only the middle of each tile, so tile edges never show
            iy0, ix0 = y0 - ya, x0 - xa
            iy1, ix1 = iy0 + min(step, h - y0), ix0 + min(step, w - x0)
            out[:, :, y0:y0 + iy1 - iy0, x0:x0 + ix1 - ix0] += o[:, :, iy0:iy1, ix0:ix1]
            weight[:, :, y0:y0 + iy1 - iy0, x0:x0 + ix1 - ix0] += 1
    return out / weight.clamp(min=1)


def clean_half(torch, net, x, tile, pad):
    """Faster clean-up for 4K, and for small video that is enlarged (1.15). The network
    sees the picture at half size, about four times less work. Brightness detail too fine for that size comes from the frame itself, only where it
    stands out above the noise and the cleaned picture has structure too, so grain stays out.
    Compared with clean 4K originals it scored close to the full way. At 1080p it lost detail."""
    F = torch.nn.functional
    h, w = x.shape[2:]
    x = F.pad(x.float(), (0, w % 2, 0, h % 2), mode="replicate")
    size = x.shape[2:]

    def enlarge(v):
        return F.interpolate(v, size=size, mode="bicubic", align_corners=False)

    def mean(v):
        return F.avg_pool2d(F.pad(v, (3, 3, 3, 3), mode="reflect"), 7, 1)
    small = F.avg_pool2d(x, 2)
    clean = enlarge(run_tiled(torch, net, small.to(next(net.parameters()).dtype), tile, pad).float().clamp(0, 1))
    luma = torch.tensor([0.2126, 0.7152, 0.0722], device=x.device).view(1, 3, 1, 1)
    fine = ((x - enlarge(small)) * luma).sum(1, keepdim=True)
    energy = mean(fine * fine)
    calm = energy[:, :, ::4, ::4].flatten()
    noise = 1.6 * calm.kthvalue(max(1, int(0.3 * calm.numel()))).values     # read in the calmest areas
    y = (clean * luma).sum(1, keepdim=True)
    structure = (mean(y * y) - mean(y) ** 2).clamp(min=0)
    keep = (energy - noise).clamp(min=0) / (energy + 1e-8) * structure / (structure + 2 * noise + 1e-8)
    return (clean + fine * keep)[:, :, :h, :w]


def main(argv=None, models=None, on_clean=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("--weights", help="SCUNet weights; leave out to skip AI clean-up")
    ap.add_argument("--strength", type=float, default=1.0, help="0-1, how much of the AI clean-up to use")
    ap.add_argument("--night", action="store_true", help="with --texture: only what is clearly texture, dark video shows specks in faint one")
    ap.add_argument("--texture", type=float, default=0.0, help="0-1, with the full strength: how much stays where there is texture")
    ap.add_argument("--tone", help="JSON brightness curve worked out by enhance.py")
    ap.add_argument("--zones", help='JSON: lift dark zones, e.g. {"target":0.4,"amount":0.6,"max":3}')
    ap.add_argument("--tone-list", help="JSON file: one curve (or null) per frame, in frame order")
    ap.add_argument("--share-list", help="JSON file: how much of the clean-up each frame gets (0-1), in frame order")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--tile", type=int, default=768)
    ap.add_argument("--half-size", action="store_true",
                    help="clean a half-size picture and put fine detail back (for Faster)")
    ap.add_argument("--plain", help="also write each frame here with the same brightness changes but "
                                     "without the AI clean-up (face repair starts from these)")
    ap.add_argument("--quick", action="store_true",
                    help="Faster mode: the graphics chip's own attention routine, and whole frames up to "
                         "about 1920x1080 on Macs with 16 GB or more")
    ap.add_argument("--one-pass", action="store_true",
                    help="with --quick: do most of the network's work in one pass through memory")
    ap.add_argument("--repeat-edges", action="store_true",
                    help="fill the picture up to the network's size as before 1.21 (for unfinished jobs)")
    ap.add_argument("--windows", action="store_true",
                    help="with --one-pass: use the matrix units of an M5 or later")
    ap.add_argument("--deep", action="store_true",
                    help="with --windows: the network's deeper levels on the matrix units too")
    ap.add_argument("--full-precision", action="store_true",
                    help="don't use half precision on the graphics chip (slower; for checking)")
    args = ap.parse_args(argv)
    if models is None:
        models = {}

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import cv2
        import numpy as np
        import torch
    except ImportError as e:
        fail(f"A Python package is missing ({e.name}). Run install.sh again.")

    tone = json.loads(args.tone) if args.tone else None
    zones = json.loads(args.zones) if args.zones else None
    frames = sorted(glob.glob(os.path.join(glob.escape(args.indir), "*.png")))
    if not frames:
        fail(f"No frames found in {args.indir}")
    tones = None
    if args.tone_list:
        with open(args.tone_list) as f:
            tones = json.load(f)
        if len(tones) != len(frames):
            fail(f"Brightness list has {len(tones)} entries for {len(frames)} frames")
    shares = None
    if args.share_list:
        with open(args.share_list) as f:
            shares = json.load(f)
        if len(shares) != len(frames):
            fail(f"Clean-up list has {len(shares)} entries for {len(frames)} frames")
    os.makedirs(args.outdir, exist_ok=True)
    if args.plain:
        os.makedirs(args.plain, exist_ok=True)

    net = None
    device = torch.device("cpu")
    if args.weights:
        try:
            from restore_arch import SCUNet
        except ImportError as e:
            fail(f"A Python package is missing ({e.name}). Run install.sh again.")
        if not os.path.isfile(args.weights):
            fail(f"Missing model file {args.weights}. Run install.sh again.")
        device = pick_device(torch, args.device)
        key = ("cleanup", args.weights, device, args.full_precision)
        if key not in models:
            net = SCUNet(in_nc=3, config=[4, 4, 4, 4, 4, 4, 4], dim=64)
            half = device.type == "mps" and not args.full_precision
            try:
                state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=half)
            except (OSError, RuntimeError, ValueError):
                if not half:
                    raise
                # Legacy checkpoints or volumes may not support memory mapping.
                state = torch.load(args.weights, map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=True, assign=half)
            del state
            net.eval()
            if not half:
                net.to(device)
            # Half precision on the graphics chip: about twice as fast. Measured on the Mac:
            # results differ by under half of one brightness step (of 255) from full precision,
            # so nothing visible changes. Any frame that comes out broken is redone in full.
            net_half = None
            if half:
                import copy
                # Keep the full weights file-backed until a frame needs a retry.
                net_half = copy.deepcopy(net).to(device).half()
            models[key] = net, net_half
        net, net_half = models[key]
        if device.type == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            print("      clean-up: using the processor (slower)", flush=True)
    s = min(max(args.strength, 0.0), 1.0)
    clean = clean_half if args.half_size else run_tiled
    tile = args.tile
    if net is not None:
        import restore_arch
        # The worker stays open between parts, so set this every time
        restore_arch.FAST_ATTENTION = bool(args.quick)
        restore_arch.ONE_PASS = bool(args.one_pass)
        restore_arch.WINDOWS = bool(args.windows)
        restore_arch.DEEP = bool(args.deep)
        restore_arch.MIRROR = not args.repeat_edges
        # Faster also keeps the half-precision network's numbers in channels-last order: about 9%
        # quicker on the graphics chip, under a quarter of a level different. Not for 4K's half-size way.
        layout = (torch.channels_last if (args.one_pass or args.quick and not args.half_size) and device.type == "mps"
                  else torch.contiguous_format)
        if net_half is not None:
            net_half.to(memory_format=layout)
        if args.quick and device.type == "mps" and enough_memory():
            tile = max(tile, WHOLE_FRAME)

    def finish(dst, rgb, t, shadow_cleanup, plain=False):
        if shadow_cleanup:
            rgb = calm_shadow_grain(np, cv2, rgb, shadow_cleanup)
        if t:
            rgb = apply_tone(np, rgb, t)
            cb = t.get("chroma_blur", 0)
            if cb > 0:
                # Lifted night footage has blotchy colour noise; soften colour only, not detail
                ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
                if shadow_cleanup:
                    guide = np.ascontiguousarray(ycc[..., 0])
                    weight = shadow_cleanup * np.clip((0.7 - guide) / 0.34, 0, 1)
                    for c in (1, 2):
                        chan = ycc[..., c]
                        light = cv2.GaussianBlur(chan, (0, 0), cb)
                        broad = guided(cv2, guide, chan, 7, (16 / 255) ** 2)
                        ycc[..., c] = light + (broad - light) * weight
                    rgb = shadow_rgb(np, cv2, ycc)
                else:
                    ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), cb)
                    rgb = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)
        if zones:
            rgb, _ = lift_dark_zones(np, cv2, rgb, zones)
        out = (np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)[:, :, ::-1]
        ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            fail(f"Could not write frame {dst}")
        with open(dst + ".part", "wb") as f:
            f.write(buf.tobytes())
        os.replace(dst + ".part", dst)
        return out

    # Overlap per-frame CPU work with MPS. One reader and one writer bound
    # the number of extra pictures. Drain them before a fallback can retry.
    def load(path):
        img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        if img is None:
            fail(f"Could not read frame {path}")
        return img

    overlap = device.type == "mps" and 1 < len(frames) and args.tile <= 768
    with ThreadPoolExecutor(max_workers=2) if overlap else nullcontext() as pool:
        pending = ready = None
        reader = None
        start = time.time()
        done = 0
        for i, path in enumerate(frames, 1):
            dst = os.path.join(args.outdir, os.path.basename(path))
            plain = os.path.join(args.plain, os.path.basename(path)) if args.plain else None
            current, reader = reader, None
            if os.path.exists(dst) and (plain is None or os.path.exists(plain)):
                continue
            img = current.result() if current is not None else load(path)
            if pool and i < len(frames) and (args.half_size or img.size <= 3 * 1920 * 1088):
                reader = pool.submit(load, frames[i])
            # 10-bit video arrives as 16-bit frames, so the night lift spreads real shadow
            # steps instead of stretching 8-bit ones into visible bands
            rgb = img[:, :, ::-1].astype(np.float32) / (WHITE_16 if img.dtype == np.uint16 else 255.0)
            if img.dtype == np.uint16:
                np.minimum(rgb, 1.0, out=rgb)
            t = tones[i - 1] if tones is not None else tone
            shadow_cleanup = t.get("shadow_grain", 0.0) if t else 0.0
            if shadow_cleanup:
                rgb = clean_shadow_chroma(np, cv2, rgb, shadow_cleanup)
            if plain is not None:
                if pending is not None:
                    pending.result()
                    pending = None
                uncleaned = rgb.copy()
                if os.path.exists(dst) or not pool:
                    finish(plain, uncleaned, t, shadow_cleanup, plain=True)
                    if os.path.exists(dst):     # reused from the part before: only the plain copy was missing
                        continue
            # Clean first, then brighten: cleaning a dark picture and then lifting it keeps
            # the shadows smooth, while lifting first makes the noise louder for the AI to fight.
            # Very dark, grainy video is shown to the AI evenly brighter ("clean_at"), and darkened again after:
            # it was trained on normal light. That came 0.4 dB closer to the real scenes, with more fine detail.
            if shares is not None:
                s = min(max(shares[i - 1], 0.0), 1.0)
            if net is not None and s > 0:
                even = t.get("clean_at", 1.0) if t else 1.0
                seen = np.minimum(rgb * even, 1.0) if even > 1 else rgb
                x = torch.from_numpy(np.ascontiguousarray(seen.transpose(2, 0, 1))).unsqueeze(0).to(device)
                y = None
                with torch.no_grad():
                    if net_half is not None:
                        y = clean(torch, net_half, x if args.half_size else x.half().contiguous(memory_format=layout),
                                  tile, 32).float()
                        if not torch.isfinite(y).all():
                            y = None
                    if y is None:
                        if net_half is not None:
                            net.to(device)
                        y = clean(torch, net, x, tile, 32)
                    y = y.clamp_(0, 1)
                specks = None
                if t and t.get("specks") and not args.half_size and min(x.shape[2:]) >= 128:
                    small = torch.nn.functional.interpolate(x, scale_factor=0.5, mode="area")
                    with torch.no_grad():
                        if net_half is not None:
                            specks = run_tiled(torch, net_half, small.half().contiguous(memory_format=layout), tile, 32).float()
                        if specks is None or not torch.isfinite(specks).all():
                            net.to(device)
                            specks = run_tiled(torch, net, small, tile, 32)
                    specks = specks.clamp(0, 1).squeeze(0).permute(1, 2, 0).float().cpu().numpy()
                y = y.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
                if specks is not None:
                    y = calm_specks(np, cv2, y / even, specks / even, t["specks"]) * even
                if even > 1:            # lamps that were cut off there come from the frame itself
                    lamp = np.clip((rgb.max(axis=2, keepdims=True) * even - 0.9) / 0.1, 0, 1)
                    y = y / even * (1 - lamp) + rgb * lamp
                if args.texture > 0 and s >= 0.999:
                    y = keep_texture(np, cv2, rgb, y, min(args.texture, 1.0), *(NIGHT_TEXTURE if args.night else ()))
                rgb = y * s + rgb * (1.0 - s) if s < 0.999 else y
            if pending is not None:
                pending.result()
                pending = None
            # The writer brightens and saves this frame while the graphics chip upscales the one before
            if pool and (args.half_size or img.size <= 3 * 1920 * 1088):
                def both(dst=dst, plain=plain, rgb=rgb, raw=uncleaned if plain is not None else None, t=t, sc=shadow_cleanup):
                    if plain is not None:
                        finish(plain, raw, t, sc, plain=True)
                    return finish(dst, rgb, t, sc)
                pending = pool.submit(both)
                if on_clean is not None:
                    if ready is not None:
                        on_clean(ready[0], ready[1].result())
                    ready = dst, pending
            else:
                out = finish(dst, rgb, t, shadow_cleanup)
                if on_clean is not None:
                    on_clean(dst, out)
            done += 1
            if net is not None and (i % 5 == 0 or i == len(frames)):
                took = max(time.time() - start, 1e-6)
                speed = f"{done / took:.1f} frames/s" if done / took >= 0.5 else f"{took / done:.1f} s per frame"
                print(f"\r      clean-up: frame {i}/{len(frames)} ({speed})   ", end="", flush=True)
        if pending is not None:
            pending.result()
        if ready is not None:
            on_clean(ready[0], ready[1].result())
    if net is not None:
        print(f"\r      clean-up: {len(frames)} frames ({device.type})                 ", flush=True)


if __name__ == "__main__":
    main()
