#!/usr/bin/env python3
"""Enhance old videos: clean up, AI upscale, face repair, smoother motion, better sound.

Normally started through enhance.sh (or the `enhance-video` command that
install.sh sets up). Run with --help to see all options.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import collections
import contextlib
import errno
import hashlib
import fcntl
import itertools
import unicodedata
import json
import math
import os
import platform
import re
import shlex
import shutil
import select
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

VERSION = "2.5.5"
LIGHT_LEVELS = "l_lo", "l_mid", "l_p90", "l_hi"
SOFTER = 0.7            # --softer-colors: brightened night video had 1.2 to 1.9 times the real colour of skin
SKIN_MOST = 0.65        # colour as a part of the light: real faces in 28 known pictures had 0.15 to 0.67
GRAIN_SEEN = 1.0        # from here on large, otherwise clean video is blended with its neighbours: 1 to 3 dB closer, below 0.7 nothing gained
TEXTURE = 0.4           # how much of what the full clean-up takes away stays where the picture has texture, see keep_texture in restore.py
TEXTURE_BITS, TEXTURE_EVEN = 1.2, 0.58      # only for grain that compression left whole; old film, tape and dark video came out worse
GRAIN_LIGHT, GRAIN_FULL, GRAIN_DARK = 1.5, 3.0, 0.6       # see grain_level: where light and full clean-up came closest to the real picture
HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get("ENHANCE_TOOLS", HERE / "tools"))
ESR_BIN = TOOLS / "realesrgan" / "realesrgan-ncnn-vulkan"
ESR_MODELS = TOOLS / "realesrgan" / "models"
RIFE_BIN = TOOLS / "rife" / "rife-ncnn-vulkan"
RIFE_MODEL = TOOLS / "rife" / "rife-v4.6"
RIFE_NEW = TOOLS / "rife" / "rife-v4.25"     # run by rife.py; only on trial, see state["rife_new"]
MOTION_BIN = TOOLS / "faster" / "motion"    # Apple's in-between frames, for Faster (macOS 15.4)
STEADY_BIN = TOOLS / "faster" / "steady"      # Apple's noise filter over time, for Combine frames (macOS 26)
CODEFORMER = TOOLS / "CodeFormer"
DICFACE = TOOLS / "DicFace" / "bfr_100k.pth"          # optional: repairs five frames of a face at once
FACE_SCRIPT = HERE / "face_repair.py"
BACKUP_SCRIPT = HERE / "upscale_torch.py"
BACKUP_WEIGHTS = TOOLS / "backup" / "RealESRGAN_x2plus.pth"
RESTORE_SCRIPT = HERE / "restore.py"
VSR_SCRIPT = HERE / "upscale_vsr.py"
ESR_TORCH_SCRIPT = HERE / "upscale_esr.py"
ESR_TORCH_WEIGHTS = TOOLS / "upscale" / "RealESRGAN_x4plus.pth"
LIGHT_WEIGHTS = TOOLS / "upscale" / "realesr-general-x4v3.pth"      # Faster: the lighter upscaler
# Up to this much enlargement the 2x network is used: about 4x faster, and on test clips
# it kept faces at least as well (a 4x result shrunk this much gains nothing over it)
ESR_X2_MAX = 2.25
# Areas in shade: lifting starts when at least DARK_ZONE_MIN of the picture would be
# lifted by more than DARK_ZONE_GAIN. The settings go to restore.py (see zone_gain there).
# Whether dark areas are shade or dark things in a lit room (black clothes, dark hair) is
# decided once for the video from how bright the things near them are (shade_score):
# up to SHADE_NEAR[0] it is shade and gets the full lift, from SHADE_NEAR[1] it is a lit
# room and gets none, and in between part of it. In mixed light, also check
# for broad dim areas hidden by bright surroundings.
DARK_ZONE_MIN, DARK_ZONE_GAIN = 0.05, 1.1
SHADE_NEAR = (0.50, 0.60)
SHADED_FACE = 0.40      # a face darker than this is in the shade: see spare_silhouettes
LOCAL_SHADE = {"local": True, "target": 0.32, "amount": 0.75, "max": 1.95, "size": 6}
ZONES = {"auto": {"target": 0.42, "amount": 0.7, "max": 3.0},
         "strong": {"target": 0.5, "amount": 0.9, "max": 4.0}}
# The whole-picture (night) lift is for video that is dark all over. When the brightest
# tenth of the picture is at least this bright, the scene is lit and its dark parts are
# dark things (clothes, hair, a sofa) or shade; between the two values the lift fades out.
LIT_P90 = (0.45, 0.58)
ESR_STALL_SECONDS = 180   # no new frame for this long: the graphics chip is stuck, use the ncnn program
PRORES_BYTES = 0.55        # a pixel, the most ProRes 422 HQ aims for
SPEEDS = {2: "half", 4: "quarter"}
SILENT_SECONDS = 1800      # the other steps report every few frames, also on a slow processor
COMBINE_PIXELS = 2560 * 1440     # Combine frames: up to this size
HALF_CLEAN_PIXELS = 6_000_000   # Faster: from about 4K up, noise removal works on a half-size picture
SCUNET_WEIGHTS = TOOLS / "restore" / "scunet_color_real_psnr.pth"
VSR_WEIGHTS = TOOLS / "restore" / "RealBasicVSR_x4.pth"
REBUILD_WEIGHTS = TOOLS / "rebuild"      # Rebuild (rebuild.py): wan.safetensors 10 GB, flash.safetensors 0.1 GB
MIX = (0.5, 320 * 180), (0.35, 640 * 360)      # small, grainy or night video: how much of the result is Rebuild's picture, see mix_share
NIGHT = 0.18            # middle grey of a night video, before it is brightened
PLAIN_STEP, PLAIN_SIDE = 0.75, 0.12
SHARP, CRISP, SOFT = 0.55, 0.55, 0.75     # edge_blur: what sharp video reads; up to here nothing needs sharpening; from here a video is soft
MIX_PIXELS = 1024 * 576 # the largest source that gets it
REBUILD_MEMORY = 20e9    # bytes the Mac needs: the networks and their work take 12 to 16 GB
VSR_MAX_SIDE = 1000      # the video upscaler is for small sources; bigger ones use the photo upscaler
GPU_ERRORS = ("vkcreateinstance", "invalid gpu", "vkcreatedevice", "no vulkan", "vk_error")
INITIAL_BACKENDS = {"esr": os.environ.get("ENHANCE_FORCE_BACKUP") == "1", "rife": os.environ.get("ENHANCE_RIFE_CPU") == "1", "rife_new": None, "bend": None, "vsr": False,
            "restore_cpu": False, "esr_torch": os.environ.get("ENHANCE_NO_TORCH_UPSCALE") == "1",
            "esr_cpu": False}
FALLBACK = INITIAL_BACKENDS.copy()

COPY_AUDIO = ("aac", "mp3", "alac", "ac3", "eac3")    # sound formats an MP4 can hold as they are

STANDARD_RATES = [Fraction(x) for x in ("12", "15", "24000/1001", "24", "25", "30000/1001", "30",
                                         "48", "50", "60000/1001", "60", "90", "100", "120000/1001",
                                         "120", "144", "200", "240000/1001", "240")]


# ----------------------------------------------------------------- helpers

class Stop(Exception):
    """A problem we can explain to the user in plain words."""


def say(msg=""):
    print(msg, flush=True)


class Output:
    """The program's messages. If the app reading them is gone, stop like Stop does, but once the
    movie is saved still write its report and clean up."""
    saved = False

    def __init__(self, stream):
        self.stream = stream

    def _try(self, action, *args):
        try:
            return action(*args)
        except BrokenPipeError:
            os.dup2(os.open(os.devnull, os.O_WRONLY), self.stream.fileno())
            if not Output.saved and threading.current_thread() is threading.main_thread():
                raise KeyboardInterrupt from None

    def write(self, text):
        return self._try(self.stream.write, text)

    def flush(self):
        return self._try(self.stream.flush)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def step(msg):
    say(f"  • {msg}")


LOG = None


def log(text):
    if LOG:
        try:
            with open(LOG, "a", errors="replace") as f:
                f.write(text if text.endswith("\n") else text + "\n")
        except OSError:
            pass  # a full disk must not obscure the original failure


def run(cmd, what, capture=False, check=True, cwd=None):
    """Run a tool. Output goes to the log; on failure show the last lines."""
    cmd = [str(c) for c in cmd]
    log("\n$ " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if not capture else subprocess.PIPE,
                       stdin=subprocess.DEVNULL, cwd=cwd)
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace") if capture else ""
    log(out[-20000:])
    if err:
        log(err[-20000:])
    if check and p.returncode != 0:
        if "no space left on device" in (out + err).lower():
            raise Stop(f"{what} ran out of disk space. Free space on the output drive and retry.")
        tail = "\n".join((out + err).strip().splitlines()[-12:])
        raise Stop(f"{what} failed.\n--- last lines from the tool ---\n{tail}")
    return (out, err) if capture else out


def need_file(path, fix="Run install.sh again."):
    if not Path(path).exists():
        raise Stop(f"Missing {path}. {fix}")


def ffprobe(path):
    out, _ = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_chapters", "-show_format", path],
                 "Reading the video file", capture=True)
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise Stop("ffprobe could not read this file. Is it a video?")


def frac(s, default="0"):
    try:
        f = Fraction(s or default)
        return f
    except (ValueError, ZeroDivisionError):
        return Fraction(default)


def snap_rate(r):
    """The nearest standard rate (30 stays 30, 29.97 stays 29.97), if one is within 2%."""
    best = min(STANDARD_RATES, key=lambda s: abs(float(r) - float(s)) / float(s))
    if abs(float(r) - float(best)) / float(best) < 0.02:
        return best
    return Fraction(r).limit_denominator(1001)


def fmt_rate(r):
    return f"{float(r):.3f}".rstrip("0").rstrip(".")


def fmt_time(sec):
    if 0 < sec < 9.95:
        return f"{sec:.1f}s"                 # short clips: 0.4s, not 0s
    sec = int(round(sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}h {m:02d}m" if h else (f"{m}m {s:02d}s" if m else f"{s}s")


def even(x):
    return max(2, int(round(x / 2.0)) * 2)


def have_filter(name, _cache={}):
    if not _cache:
        out = run(["ffmpeg", "-hide_banner", "-filters"], "Listing ffmpeg filters")
        _cache["list"] = set(re.findall(r"^\s*\S+\s+(\S+)\s", out, re.M))
    return name in _cache["list"]


def frame_files(d):
    """The frames in a folder, in order. On drives such as exFAT, macOS puts a hidden
    "._" companion next to every file, and those are not frames."""
    return sorted(Path(d).glob("[!.]*.png"))


def frame_path(d):
    """ffmpeg's name for the numbered frames in a folder. A % in the folder's own name is doubled."""
    return str(d).replace("%", "%%") + "/%08d.png"


def remove_tree(d):
    """Delete a working folder. Removing a file on exFAT also removes its "._" companion,
    so something already gone isn't a problem."""
    def failed(_, path, exc):
        if not isinstance(exc, FileNotFoundError):
            raise exc
    shutil.rmtree(d, onexc=failed)


def drop_companions(d):
    """RIFE and the ncnn upscaler read every .png in a folder, companions too, so remove those."""
    for f in Path(d).glob("._*.png"):
        f.unlink(missing_ok=True)


def count_files(d):
    return len(frame_files(d))


# --------------------------------------------------------------- analysis

def np_mod():
    try:
        import numpy as np
        return np
    except ImportError:
        raise Stop("Python package numpy is missing. Run install.sh again.")


def side_by_side():
    """The largest frame, in pixels, that a few FFmpegs may decode at the same time. 4K on Macs with 16 GB
    or more: about 0.5 GB each. One at a time, sample frames took 18 s of every 4K export."""
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        memory = 0
    return 4096 * 2304 if memory >= 16 * 1024**3 else 1920 * 1080


def grab_frames(src, times, vf, pix, w, h, window, stream="v:0"):
    """Grab single frames at the given times as numpy arrays."""
    np = np_mod()
    chans = {"gray": 1, "yuv444p": 3, "rgb24": 3}[pix]

    def sample(t):
        cmd = ["ffmpeg", "-v", "error", *seek_to(t)] + window["in"] + ["-i", src, "-map", f"0:{stream}", "-frames:v", "1"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = w * h * chans
        if len(p.stdout) >= size:
            a = np.frombuffer(p.stdout[:size], np.uint8)
            if chans == 1:
                return a.reshape(h, w)
            return a.reshape(h, w, 3) if pix == "rgb24" else a.reshape(3, h, w)
        return None

    # Keep independent seeks and their original order, including missing
    # samples. Cap concurrent decoders and avoid extra large raw frames.
    times = list(times)
    workers = min(3, os.cpu_count() or 1, len(times))
    if workers < 2 or w * h * chans > 3 * side_by_side() or window.get("serial_samples"):
        return [a for a in map(sample, times) if a is not None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(sample, times))
    # A decoder may run short of resources under concurrency. Retry only
    # missing samples serially, keeping the position of each successful seek.
    for i, frame in enumerate(frames):
        if frame is None:
            frames[i] = sample(times[i])
    return [frame for frame in frames if frame is not None]


def seek_to(t):
    """Start reading at t seconds. Even "-ss 0" makes FFmpeg skip the first full picture of many
    AVI and FLV files, which damages everything up to the next one."""
    return ["-ss", f"{t:.3f}"] if t > 0 else []


def analysis_frames(src, times, window, stream, views):
    """Decode each timestamp once for the three independent analysis filters."""
    def separate():
        return tuple(grab_frames(src, times, *view, window, stream) for view in views)

    # Avoid additional decoder buffers for large sources, non-POSIX systems
    # and extreme aspect ratios. Retain the original three-pass fallback.
    if (os.name != "posix" or window.get("serial_samples") or not times
            or any(w * h > side_by_side() for _, _, w, h in views)):
        return separate()
    np = np_mod()
    (_, _, fw, fh), (_, _, w, h), _ = views
    size = 3 * w * h

    def sample(t):
        # Keep the two small planes in private, automatically removed files.
        # Independent output descriptors cannot interleave, unlike one pipe.
        with tempfile.TemporaryFile() as yuv, tempfile.TemporaryFile() as rgb:
            fds = (yuv.fileno(), rgb.fileno())
            cmd = ["ffmpeg", "-nostdin", "-v", "error", *seek_to(t)] + window["in"] + ["-i", src]
            for (vf, pix, _, _), fd in zip(views, (1, *fds)):
                cmd += ["-map", f"0:{stream}", "-frames:v", "1"]
                if vf:
                    cmd += ["-vf", vf]
                cmd += ["-f", "rawvideo", "-pix_fmt", pix, f"pipe:{fd}"]
            run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, pass_fds=fds)
            if run.returncode or len(run.stdout) != fw * fh:
                return None
            yuv.seek(0)
            rgb.seek(0)
            a, b = yuv.read(size + 1), rgb.read(size + 1)
            if len(a) != size or len(b) != size:
                return None
            return (np.frombuffer(run.stdout, np.uint8).reshape(fh, fw),
                    np.frombuffer(a, np.uint8).reshape(3, h, w),
                    np.frombuffer(b, np.uint8).reshape(h, w, 3))

    try:
        with ThreadPoolExecutor(max_workers=min(3, os.cpu_count() or 1, len(times))) as pool:
            rows = list(pool.map(sample, times))
    except OSError:
        return separate()
    if any(row is None for row in rows):
        return separate()
    return tuple(map(list, zip(*rows)))


def picture_area(np, grays):
    """(x, y, w, h) of the picture between black bars, or None. Bars are flat black in every sample and about
    equal on both sides; a dark scene has grain, and one dark edge is part of the picture."""
    if len(grays) < 2:
        return None
    H, W = grays[0].shape
    rows = np.max([np.percentile(g, 99.5, axis=1) for g in grays], axis=0)
    cols = np.max([np.percentile(g, 99.5, axis=0) for g in grays], axis=0)

    def inside(line):
        lit = np.flatnonzero(line > 6)
        if not len(lit):
            return None
        lo, hi, n = int(lit[0]), int(lit[-1]) + 1, len(line)
        bar = min(lo, n - hi)
        if bar < 0.03 * n or abs(lo - (n - hi)) > 0.02 * n or hi - lo < 0.25 * n:       # an upright phone video in a wide frame fills 0.32 of it
            return 0, n
        return lo, hi
    y, x = inside(rows), inside(cols)
    if y is None or x is None or (y == (0, H) and x == (0, W)):
        return None
    # A little further in: the edge of a bar is soft
    y0, y1 = (y[0] + (y[0] > 0) * 2, y[1] - (y[1] < H) * 2)
    x0, x1 = (x[0] + (x[0] > 0) * 2, x[1] - (x[1] < W) * 2)
    return x0, y0, x1 - x0, y1 - y0


def noise_sigma(gray):
    """Immerkaer's fast noise estimate (in 8-bit levels)."""
    np = np_mod()
    g = gray.astype(np.float32)
    k = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
         - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    hh, ww = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(k).sum() / (6.0 * (ww - 2) * (hh - 2)))


def edge_blur(np, cv2, gray):
    """How soft the picture is, as a round blur in pixels, from its own sharpest edges: the light on both sides of an
    edge against its steepest slope. Sharp video reads 0.25 to 0.5; blurs of 0.8 to 1.6 read within 0.12 of the truth,
    also under grain or strong compression. None with too few clear edges: only a step from one even area to another
    counts, because grass, gravel or waves have gentle slopes however sharp they are."""
    y = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.5)
    gx, gy = cv2.Sobel(y, 5, 1, 0, scale=1 / 8), cv2.Sobel(y, 5, 0, 1, scale=1 / 8)
    slope = np.hypot(gx, gy)
    near = np.ones((13, 13), np.uint8)
    step = cv2.dilate(y, near) - cv2.erode(y, near)
    v, u = np.nonzero((slope >= cv2.dilate(slope, np.ones((5, 5), np.uint8))) & (step > 40) & (slope > 4))
    if len(v) < 200:
        return None
    thin = -(-len(v) // 30000)      # OpenCV takes 32766 places at most; HD video of water or leaves has more
    v, u = v[::thin], u[::thin]
    s, high = slope[v, u], step[v, u]
    at = lambda d: cv2.remap(y, (u + d * gx[v, u] / s).astype(np.float32)[None], (v + d * gy[v, u] / s).astype(np.float32)[None],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
    lo, hi = at(-4), at(4)
    even = (hi - lo > PLAIN_STEP * high) & (abs(at(-7) - lo) < PLAIN_SIDE * high) & (abs(at(7) - hi) < PLAIN_SIDE * high)
    if even.sum() < 60:
        return None
    width = np.percentile(high[even] / (s[even] * math.sqrt(2 * math.pi)), 10)
    return math.sqrt(max(float(width) ** 2 - 0.65, 0.0))        # less what the measuring itself blurs

def unblur_filter(blur):
    """ffmpeg filters that undo a round blur of so many pixels in the brightness, held back where little is left to
    bring back (0.08). Against known originals, 22 of 22 soft clips came closer: up to 0.9 dB."""
    np = np_mod()
    f = np.fft.rfftfreq(1024)
    g = np.exp(-2 * (np.pi * blur * f) ** 2)
    r = np.fft.irfft(g * 1.08 / (g * g + 0.08))
    n = min(24, math.ceil(6 * blur) + 2)
    taps = np.round(np.concatenate([r[-n:], r[:n + 1]]) * 4096).astype(int)
    one = ",".join(f"convolution=0m='{' '.join(map(str, taps))}':0mode={way}:0rdiv={1 / taps.sum():.10f}" for way in ("row", "column"))
    return "format=yuv444p16le," + one


def frame_noise(np, cv2, frames):
    """(grain, fine) in 8-bit levels: what differs between neighbouring frames after lining them up. Texture stays the
    same, also when the camera moves; grain doesn't. grain: in the calmest quarter of the picture, coarse grain included
    (a camera, tape or codec smears it over several pixels, and noise_sigma then reads almost nothing). fine: from
    pixel to pixel, over the whole picture, which still shows in the dark, where most of it is cut off at black."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = frames[0].shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    s = 12
    rows, cols = h // s, w // s
    if rows * cols < 40:
        return 0.0, 0.0
    cut = lambda z: z[:rows * s, :cols * s].reshape(rows, s, cols, s)
    coarse = lambda d: cut(d - cv2.GaussianBlur(d, (0, 0), 2)).std((1, 3))
    corner = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    pixel = lambda d: cut(np.abs(cv2.filter2D(d, -1, corner))).mean((1, 3))
    light = lambda z: cv2.GaussianBlur(z, (0, 0), 8) + 2
    grain = fine = 0.0
    steps = 0
    for a, b in zip(frames[:-1], frames[1:]):
        if np.abs(b[::3, ::3] - a[::3, ::3]).mean() < 0.05:
            continue                        # the same picture shown again
        steps += 1
        if steps > 3:
            break
        gain = min(230 / max(float(np.percentile(a[::4, ::4], 99)), 1.0), 8.0)
        f = flow.calc(*(np.clip(cv2.GaussianBlur(z, (0, 0), 1.2) * gain, 0, 255).astype(np.uint8) for z in (a, b)), None)
        moved = cv2.remap(b, xx + f[..., 0], yy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        here = light(a)                     # a flickering lamp isn't grain
        d0, d1 = ((z * (here / light(z)) - a) / math.sqrt(2) for z in (b, moved))
        # Lining up softens grain a little: where nothing moved, compare the frames as they are
        still = cut(d0 * d0).mean((1, 3)) <= 1.05 * cut(d1 * d1).mean((1, 3))
        mean = cut(a).mean((1, 3))
        use = (mean > 8) & (mean < 238)     # grain is cut off near black and white
        if use.sum() > 20:
            grain = max(grain, float(np.percentile(np.where(still, coarse(d0), coarse(d1))[use], 25)))
        fine = max(fine, float(np.where(still, pixel(d0), pixel(d1)).mean()) * math.sqrt(math.pi / 2) / 6)
    return grain, fine


def grain_level(src, times, vf, size, area, window, stream):
    """The grain and fine noise of the video (frame_noise), each the middle one of a few moments, and the most fine
    noise at any of the darker moments. On known clips grain was 1.4 at most when clean, 0.8 to 2.1 with
    light grain, 3.9 and up for old camera and tape recordings."""
    try:
        import cv2
    except ImportError:
        return {}
    np = np_mod()
    w, h = size
    if area:
        x, y, w, h = area
        vf = f"{vf + ',' if vf else ''}crop={w}:{h}:{x}:{y}:exact=1"
    cw, ch = min(w, 1280), min(h, 720)      # the middle is enough, and quick for 4K
    vf = f"{vf + ',' if vf else ''}crop={cw}:{ch}:exact=1"

    def moment(t):
        # 14 frames: a camera that stores 5 pictures a second in a 30 fps file shows each one six times
        cmd = (["ffmpeg", "-nostdin", "-v", "error", *seek_to(t)] + window["in"] + ["-i", src, "-map", f"0:{stream}", "-frames:v", "14",
               "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        n = len(raw) // (cw * ch)
        if n < 2:
            return None
        frames = np.frombuffer(raw[:n * cw * ch], np.uint8).reshape(n, ch, cw).astype(np.float32)
        return (*frame_noise(np, cv2, frames), float(np.median(frames[0])) / 255)
    with ThreadPoolExecutor(max_workers=1 if window.get("serial_samples") else 3) as pool:
        found = [m for m in pool.map(moment, times) if m]
    if not found:
        return {}
    # (0 means that no dark moment was seen; a dark one without any grain is 0.01)
    middle = lambda i: round(sorted(m[i] for m in found)[len(found) // 2], 2)
    return {"grain": middle(0), "dark_grain": round(max((max(m[1], 0.01) for m in found if m[2] < 0.3), default=0.0), 2)}


def parse_idet(text):
    m = re.findall(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)", text)
    if not m:
        return 0, 0, 0
    return tuple(int(x) for x in m[-1])


def film_cadence(src, video_map, start, dur, vs):
    """Film (24 pictures a second) stored as interlaced video shows every fourth or so field twice: once an
    upper and once a lower one in every five frames. All of several places have to look like that."""
    rate = frac(vs.get("r_frame_rate"), "0")
    if not Fraction(29) < rate < Fraction(31) or dur < 1.5:
        return False
    part = min(6.0, dur)
    for at in ({0.0} if dur <= 8 else {(dur - part) * f for f in (.05, .3, .5, .7, .95)}):
        out, err = run(["ffmpeg", "-hide_banner", "-nostats", *seek_to(start + at), "-i", src, "-t", f"{part:.3f}",
                        "-map", video_map, "-vf", "idet", "-f", "null", "-"], "Checking for film", capture=True, check=False)
        m = re.findall(r"Repeated Fields: Neither:\s*(\d+)\s*Top:\s*(\d+)\s*Bottom:\s*(\d+)", out + err)
        neither, top, bottom = map(int, m[-1]) if m else (0, 0, 0)
        n = neither + top + bottom
        if n < 30 or not (.12 <= top / n <= .26 and .12 <= bottom / n <= .26):
            return False
    return True


def uneven_rhythm(src, video_map, start, dur, vs):
    """20, 24 or 25 pictures a second stored at 30 by showing some twice, or 24, 48 or 50 stored at 60: the movement stops for
    a moment again and again. (Stored pictures in one round, real ones among them), or None. The whole video has to be like
    that, since the others are left out. Nothing is said by scenes that hardly move, nor by drawings that
    stand still for several pictures."""
    np = np_mod()

    def rounds(at, length):
        w, h = 160, 96
        cmd = ["ffmpeg", "-v", "error", *apple_decoder(vs), *seek_to(at), "-i", str(src), "-t", f"{length:.3f}", "-map", video_map,
               "-vf", f"scale={w}:{h}:flags=area,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
        change, prev = [], None
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            while len(raw := proc.stdout.read(w * h)) == w * h:
                cur = np.frombuffer(raw, np.uint8).astype(np.int16)
                if prev is not None:
                    change.append(float(np.abs(cur - prev).mean()))
                prev = cur
        change = np.array(change)
        for every, real in kinds:
            whole = change[:len(change) // every * every].reshape(-1, every)
            low = np.sort(whole, axis=1)
            copy, new = low[:, every - real - 1], low[:, every - real]
            moves = new > 0.15                      # everything else in this round is a new picture
            if moves.sum() < max(8, 0.2 * len(whole)):
                continue
            trace = copy / np.maximum(new, 0.01)      # strong compression changes a copy a little too
            places = np.sort(np.argsort(whole, axis=1)[:, every - real:], axis=1)       # of the new pictures
            as_next = (places[1:] == places[:-1]).all(1)
            steady = np.append(as_next, True) | np.append(True, as_next)
            wrong = moves & ~((trace < 0.6) & steady)
            if np.median(trace[moves]) < 0.25 and wrong.sum() <= max(1, 0.03 * len(wrong)) and not (wrong[1:] & wrong[:-1]).any():
                return every, real
        return None
    rate = frac(vs.get("r_frame_rate"), "0")
    kinds = (((3, 2), (5, 4), (6, 5)) if Fraction(29) < rate < Fraction(31) else
             ((5, 2), (5, 4), (6, 5)) if Fraction(59) < rate < Fraction(61) else ())
    if not kinds or dur < 1.2:
        return None
    if dur > 20:                                    # a short look first: nearly every video ends here
        looks = {rounds(start + dur * f, 5.0) for f in (.15, .5, .8)} - {None}
        if len(looks) != 1:
            return None
    return rounds(start, dur)


FILM_VF = "fieldmatch=order={parity}:combmatch=full,yadif=deint=interlaced,decimate"


def frame_rate_from_times(src, start, dur, stream, nominal=Fraction(0)):
    """The rate that keeps every real frame of a variable-rate video. Cameras that
    switch between rates (30 fps in daylight, 12 at night) would lose real frames at
    the average rate, so when there is a clearly faster rate in the mix, use that."""
    np = np_mod()
    out, _ = run(["ffprobe", "-v", "error", "-select_streams", str(stream), "-read_intervals",
                  f"{start:.3f}%+{dur:.3f}", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
                  src], "Reading frame times", capture=True, check=False)
    t = []
    for line in out.splitlines():
        try:
            t.append(float(line.strip().strip(",")))
        except ValueError:
            pass
    iv = np.diff(np.sort(np.array(t)))
    iv = iv[iv > 1e-4]
    if iv.size < 10:
        return None
    mean, fast = float(iv.mean()), float(np.percentile(iv, 10))
    # A phone that skipped a few frames still films at the file's own rate. The average is lower, and
    # at that rate real pictures were thrown away and the motion became uneven. (Files store times
    # rounded to a millisecond.)
    if 0 < nominal <= 240 and fast > .75 / float(nominal) and np.mean(abs(iv - 1 / float(nominal)) < max(.0012, .04 / float(nominal))) >= .5:
        return nominal
    if fast < mean / 1.25:          # a clearly faster rate in the mix (not just timing jitter)
        return Fraction(1 / fast).limit_denominator(1001)
    return Fraction(1 / mean).limit_denominator(1001)


SAR_FIX = ("scale=w='if(gte(sar,1),trunc(iw*sar/2)*2,iw)':h='if(gte(sar,1),ih,trunc(ih/sar/2)*2)'"
           "{flags},setsar=1")    # make the short side bigger, so no source pixels are thrown away

# Normal white in HDR video is 203 nits (ITU-R BT.2408). Up to half of it nothing changes, brighter light is
# squeezed into what is left, up to about 1000 nits. (100 nits and "hable" made white light grey, all of it dim.)
# The colour kind is named first: it can be marked in the file only, not in the frames.
HDR_VF = ("setparams=color_trc={trc}:color_primaries={pri}:colorspace={mat}:range={rng},"
          "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
          "tonemap=tonemap=mobius:param=0.6:desat=0:peak=5,zscale=t=bt709:m=bt709:r=tv,format={fmt}")
# Normal video in wider colours than HD: the same colours, written the HD way
WIDE_VF = ("setparams=color_trc=bt709:color_primaries={pri}:colorspace={mat}:range={rng},"
           "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,zscale=t=bt709:m=bt709:r=tv,format={fmt}")
WIDE = ("bt2020", "smpte431", "smpte432")


def remembered(src, what, make):
    """Numbers measured from a large video, kept for its next preview, estimate or export. Only numbers are
    kept, under a name that says nothing about the video. A changed video, tool or question is measured again.
    make returns the numbers, or None if it failed."""
    folder = Path(os.environ.get("ENHANCE_CACHE") or "~/Library/Caches/video-enhance").expanduser()
    try:
        s, tool = os.stat(src), os.stat(shutil.which("ffmpeg"))
        name = hashlib.sha256(json.dumps([1, str(Path(src).resolve()), s.st_size, s.st_mtime_ns, s.st_ino, tool.st_size, tool.st_mtime_ns,
                                          [str(w) for w in what]]).encode()).hexdigest()[:32] + ".json"
    except (OSError, TypeError):
        return make()
    try:
        kept = json.loads((folder / name).read_text())["numbers"]
        os.utime(folder / name)
        return kept
    except (OSError, ValueError, KeyError, TypeError):
        pass
    began = time.monotonic()
    numbers = make()
    if numbers is not None and time.monotonic() - began > 1:      # quick ones aren't worth a file
        try:
            folder.mkdir(parents=True, exist_ok=True)
            part = folder / f".{name}.{os.getpid()}"
            part.write_text(json.dumps({"numbers": numbers}))
            os.replace(part, folder / name)
            for old in sorted(folder.glob("*.json"), key=lambda f: f.stat().st_mtime)[:-200]:
                old.unlink(missing_ok=True)
        except OSError:
            pass
    return numbers


def apple_decoder(vs):
    """Apple's video decoder gives the same pictures. It wins for HEVC and 10-bit video of 1440p or more; for the
    rest the processor is quicker."""
    large = int(vs.get("width") or 0) * int(vs.get("height") or 0) >= 2560 * 1440
    return ["-hwaccel", "videotoolbox"] if large and vs.get("codec_name") == "hevc" and sys.platform == "darwin" else []


def odd_pixels(vs):
    """True when the pixels are clearly not square (1% or more)."""
    sar = frac((vs.get("sample_aspect_ratio") or "1:1").replace(":", "/"), "1")
    return sar != 0 and abs(float(sar) - 1.0) > 0.01


def scrolls(src, video_map, start, vs):
    """True when what looks interlaced is whole pictures of something that scrolls, such as credits.
    Give every second line to the next picture. Whole pictures then change equally whichever lines moved.
    With real fields one way brings two moments closer and the other takes them further apart."""
    np = np_mod()
    w, h = 640, int(vs.get("height") or 0) // 2 * 2
    if h < 16:
        return False
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-map", video_map, "-frames:v", "60",
                        "-vf", f"crop=iw:{h}:0:0,scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, stdin=subprocess.DEVNULL)
    x = np.frombuffer(r.stdout, np.uint8)
    x = x[:len(x) // (w * h) * w * h].reshape(-1, h, w).astype(np.int16)
    if len(x) < 10:
        return False

    def combing(f):
        up, down = f[:, 1:-1] - f[:, :-2], f[:, 1:-1] - f[:, 2:]
        return float((np.minimum(abs(up), abs(down)) * (up * down > 0)).mean())
    mixed = []
    for first in (0, 1):
        f = x[:-1].copy()
        f[:, first::2] = x[1:, first::2]
        mixed.append(combing(f) + 0.01)
    own, least, most = combing(x[:-1]) + 0.01, min(mixed), max(mixed)
    # Heavy noise hides the difference; then all three are alike and the first answer stands
    return least > 0.9 * most and not 0.7 < own / least < 3


def analyse_video(src, info, vs, window, args):
    """Measure the source so the clean-up can be matched to it."""
    np = np_mod()
    a = {"video_index": vs["index"]}
    video_map = f"0:{vs['index']}"
    dur = window["dur"]
    start = window["start"]

    # Interlacing
    mid = start + dur * 0.3
    fo = (vs.get("field_order") or "").lower()
    if int(vs.get("height") or 0) > 1152 and fo not in ("tt", "bb", "tb", "bt"):
        tff = bff = prog = 0          # no interlaced format is that tall, and looking takes long
    else:
        out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{mid:.3f}", "-i", src, "-t", f"{min(dur, 20):.3f}",
                        "-map", video_map, "-vf", "idet", "-f", "null", "-"], "Checking for interlacing", capture=True)
        tff, bff, prog = parse_idet(out + err)
    combed = tff + bff
    dom, other = max(tff, bff), min(tff, bff)
    steady_parity = dom >= 3 * max(other, 1)      # real interlacing keeps one field order
    if fo in ("tt", "bb", "tb", "bt"):            # the file says it's interlaced
        interlaced = combed > prog
    elif fo == "progressive":                     # the file says it isn't: needs strong proof
        interlaced = steady_parity and dom >= max(30, 6 * prog)
    else:
        interlaced = steady_parity and dom >= max(10, 3 * prog)
    if interlaced and scrolls(src, video_map, mid, vs):
        log("not interlaced: whole pictures that scroll")
        interlaced = False
    a["interlaced"] = interlaced
    a["film"] = bool(interlaced and not args.evidence and film_cadence(src, video_map, start, dur, vs))
    a["parity"] = "tff" if tff >= bff else "bff"
    a["idet"] = [tff, bff, prog]

    # Frame rate and variable frame rate
    r = frac(vs.get("r_frame_rate"), "30")
    avg = frac(vs.get("avg_frame_rate"), str(r))
    if avg <= 0:
        avg = r
    look = ["ffmpeg", "-hide_banner", "-nostats", *apple_decoder(vs), *seek_to(start), "-i", src,
            "-t", f"{min(dur, 60):.3f}", "-map", video_map, "-vf", "vfrdet", "-f", "null", "-"]

    def uneven():
        m = re.findall(r"VFR:([\d.]+)", "".join(run(look, "Checking the frame rate", capture=True)))
        return float(m[-1]) if m else 0.0
    vfr_ratio = remembered(src, look, uneven)
    a["vfr"] = vfr_ratio > 0.05 or (r > 0 and abs(float(r) - float(avg)) / float(r) > 0.02)
    rate = r
    if a["vfr"]:
        rate = frame_rate_from_times(src, start, dur, vs["index"], r) or avg
    # A known constant rate is already an exact clock. Snapping 29.5 to
    # 29.97 inserts pictures, and the old 60 fps cap discarded real ones.
    # Keep a bound on implausible rates reported by malformed timestamps.
    if rate <= 0:
        rate = avg if avg > 0 else Fraction(30)
    if rate > 240:
        a["rate_limited"] = str(rate)
        rate = Fraction(240)
    elif not a["vfr"] and r == avg and r.denominator <= 1001:
        rate = r
    else:
        rate = snap_rate(rate)
    a["src_fps"] = str(rate)
    # "keep" promises the file's own rate, an evidence copy every stored picture
    a["pulled"] = (uneven_rhythm(src, video_map, start, dur, vs)
                   if not (interlaced or a["vfr"] or args.evidence or args.fps == "keep") else None)

    # Colour matrix of the source
    cs = (vs.get("color_space") or "").lower()
    h = int(vs.get("height", 0))
    if "709" in cs:
        a["matrix"] = "bt709"
    elif cs in ("smpte170m", "bt470bg", "bt601"):
        a["matrix"] = "bt601"
    else:
        a["matrix"] = "bt709" if h > 576 or int(vs.get("width", 0)) >= 1280 else "bt601"
    a["range"] = "pc" if (vs.get("color_range") == "pc" or vs.get("pix_fmt", "").startswith("yuvj")) else "tv"
    trc = (vs.get("color_transfer") or "").lower()
    a["hdr"] = trc in ("smpte2084", "arib-std-b67")
    a["bits"] = 10 if re.search(r"p(9|10|12|14|16)", vs.get("pix_fmt") or "") else 8
    if getattr(args, "hevc10", False):
        # Packed and semi-planar 10+ bit inputs lack the usual planar suffix.
        if (re.match(r"(?:p[024](?:10|12|16)|gray(?:10|12|14|16)|rgb48|bgr48|rgba64|bgra64|x2rgb10|x2bgr10)",
                     vs.get("pix_fmt") or "") or (finite(vs.get("bits_per_raw_sample")) or 0) > 8):
            a["bits"] = 10
    fmt = "yuv420p10le" if a["bits"] > 8 else "yuv420p"
    # Everything after this first filter is normal-range (TV) video, so every later
    # step reads the levels the same way. Full-range cameras (yuvj, "pc") are converted
    # once, here; HDR is turned into normal colours before anything is measured.
    a["range_src"] = a["range"]
    primaries = (vs.get("color_primaries") or "").lower()
    yuv_matrix = cs if cs in ("bt709", "smpte170m", "bt470bg", "bt2020nc", "bt2020c") else ""
    yuv = (vs.get("pix_fmt") or "").startswith(("yuv", "p0", "p2", "p4", "nv"))
    head = ""
    a["hdr_ok"] = False
    if a["hdr"] and have_filter("zscale"):
        head = HDR_VF.format(fmt=fmt, trc=trc, pri=primaries if primaries in WIDE else "bt2020", mat=yuv_matrix or "bt2020nc", rng=a["range"])
        a["hdr_ok"] = True
        a["matrix"] = "bt709"
    elif primaries in WIDE and yuv and have_filter("zscale"):
        head = WIDE_VF.format(fmt=fmt, pri=primaries, mat=yuv_matrix or {"bt601": "smpte170m"}.get(a["matrix"], "bt709"), rng=a["range"])
        a["matrix"] = "bt709"
        a["wide"] = primaries
    elif re.match(r"(gbr|rgb|bgr|argb|abgr|0rgb|0bgr|pal8|x2rgb|x2bgr)", vs.get("pix_fmt") or ""):
        # Screen recordings and animations: name the colour formula, or FFmpeg uses the SD one
        head = f"scale=out_color_matrix={a['matrix']}:out_range=tv,format={fmt}"
    elif a["range"] == "pc":
        head = f"scale=in_range=pc:out_range=tv,format={fmt}"
    a["head_vf"] = head
    a["range"] = "tv"

    # Sample frames (after deinterlacing, so field combing doesn't count as noise)
    deint = f"bwdif=mode=send_frame:parity={a['parity']}:deint=all," if interlaced else ""
    sar_fix = SAR_FIX.format(flags="") + "," if odd_pixels(vs) else ""
    probe_vf = ((head + "," if head else "") + deint + sar_fix).rstrip(",")
    # Work out the frame size after that chain
    out, err = run(["ffmpeg", "-hide_banner", "-ss", f"{start + dur * 0.5:.3f}", "-i", src, "-map", video_map, "-frames:v", "1"]
                   + (["-vf", probe_vf] if probe_vf else []) + ["-f", "rawvideo", "-pix_fmt", "gray", "-"],
                   "Reading a test frame", capture=True)
    m = re.findall(r"Video: rawvideo.*?, (\d+)x(\d+)", err)
    if m:
        fw, fh = int(m[-1][0]), int(m[-1][1])
    else:
        fw, fh = int(vs["width"]), int(vs["height"])
    times = [start + dur * (i + 0.5) / 10 for i in range(10)]
    small = f"{probe_vf + ',' if probe_vf else ''}scale=320:-2"
    sh = even(320 * fh / fw)
    rgb_vf = (f"{probe_vf + ',' if probe_vf else ''}scale=320:{sh}:in_color_matrix={a['matrix']}"
              f":in_range={a['range']}:flags=area,format=rgb24")
    grays, yuvs, rgbs = analysis_frames(src, times, window, vs["index"], (
        (probe_vf, "gray", fw, fh),
        (small, "yuv444p", 320, sh),
        (rgb_vf, "rgb24", 320, sh),
    ))
    # Black bars are not part of the picture: they made it look darker, cleaner and more squeezed than it is
    area = picture_area(np, grays)
    if area:
        x, y, w, h = a["area"] = area
        grays = [g[y:y + h, x:x + w] for g in grays]
        q = fw / 320, fh / sh
        box = slice(math.ceil(y / q[1]), int((y + h) / q[1])), slice(math.ceil(x / q[0]), int((x + w) / q[0]))
        yuvs = [f[:, box[0], box[1]] for f in yuvs]
        rgbs = [f[box] for f in rgbs]
    if grays:
        sig = sorted(noise_sigma(g) for g in grays)
        a["noise"], a["noise_peak"] = sig[len(sig) // 2], sig[-1]
        import cv2
        soft = [b for b in (edge_blur(np, cv2, g) for g in grays) if b is not None]
        a["soft"] = min(soft) if soft else None         # the sharpest scene decides
        a.update(grain_level(src, times[1::2], probe_vf, (fw, fh), area, window, vs["index"]))
    else:
        a["noise"] = 0.0

    # Brightness, contrast and colour cast, on small copies
    if yuvs:
        st = np.stack(yuvs).astype(np.float32)
        Y, U, V = st[:, 0], st[:, 1], st[:, 2]
        a["y_lo"], a["y_hi"] = float(np.percentile(Y, 0.5)), float(np.percentile(Y, 99.5))
        if grays:
            # Black and white points from the full-size frames: on small copies, dark and
            # bright details are averaged away, so a well-exposed picture looked washed out
            # and got stretched, crushing its real shadows. (ffmpeg's grey frames are
            # full range, so they're turned back into TV levels here.)
            G = np.stack([g[::2, ::2] for g in grays])
            lo, hi = np.percentile(G, [0.2, 99.8])
            a["y_lo"], a["y_hi"] = 16 + float(lo) * 219 / 255, 16 + float(hi) * 219 / 255
            a["l_top"] = float(max(np.percentile(g, 99.98) for g in G)) / 255      # even a small far lamp
        a["y_mean"] = float(Y.mean())
        # Colour cast: look at the most neutral-looking midtone pixels (walls, clothes, sky
        # haze). In a clean picture they sit near grey; a cast shifts all of them.
        midtones = (Y > 50) & (Y < 200)
        if midtones.sum() > 1000:
            cu, cv = U[midtones] - 128, V[midtones] - 128
            mag = np.hypot(cu, cv)
            calm = mag <= np.percentile(mag, 20)
            a["u_off"] = float(cu[calm].mean())
            a["v_off"] = float(cv[calm].mean())
            a["calm_mag"] = float(mag[calm].mean())    # high = no grey things in the scene at all
        else:
            a["u_off"] = a["v_off"] = 0.0
            a["calm_mag"] = 99.0
        C = np.sqrt((U - 128) ** 2 + (V - 128) ** 2)
        a["chroma"] = float(C.mean())
        a["chroma_hi"] = float(np.percentile(C, 99))   # the most colourful things in the scene
    else:
        a.update(y_lo=16, y_hi=235, y_mean=120, u_off=0, v_off=0, chroma=20)

    # Compression blocks
    a["block"] = 0.0
    if have_filter("blockdetect"):
        look = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start + dur * 0.4:.3f}", "-i", src,
                "-t", f"{min(dur, 8):.3f}", "-map", video_map, "-vf",
                deint + (sar_fix + "crop={2}:{3}:{0}:{1},".format(*a["area"]) if a.get("area") else "")
                + "blockdetect=period_min=8:period_max=8", "-f", "null", "-"]

        def blocks():
            m = re.findall(r"block mean:\s*([\d.]+)", "".join(run(look, "Checking for compression blocks", capture=True, check=False)))
            return float(m[-1]) if m else None
        a["block"] = remembered(src, look, blocks) or 0.0
    # Brightness on the same RGB picture the AI steps will see
    if rgbs:
        lum = np.stack(rgbs).astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) / 255.0
        a["l_lo"], a["l_mid"], a["l_p90"], a["l_hi"] = (float(v) for v in np.percentile(lum, [0.5, 50, 90, 99.8]))
        # How colourful the brightest tenth is: near 0 where something is white, 0.2 and up in a sunset (see tone_plan)
        glow = np.stack(rgbs)[lum >= a["l_p90"]].mean(0)
        a["l_glow"] = float((glow.max() - glow.min()) / max(float(glow.max()), 1e-3))
        a["zone_share"], a["shade_near"], a["local_share"] = zone_share(np, lum)
    else:
        a.update(l_lo=0.05, l_mid=0.45, l_p90=0.8, l_hi=0.95, zone_share=0.0, shade_near=None)

    # How hard the video was squeezed: bits per pixel per frame. Phone and camera footage
    # at a sensible size is about 0.1-0.3; cheap security cameras are often far lower.
    a["codec"] = (vs.get("codec_name") or "?").lower()
    br = 0
    try:
        br = int(vs.get("bit_rate") or 0)
    except ValueError:
        br = 0
    if not br:
        try:
            br = int((info.get("format") or {}).get("bit_rate") or 0)
        except ValueError:
            br = 0
        for st in info["streams"]:          # whole-file rate: take the sound off
            if st.get("codec_type") == "audio":
                try:
                    br -= int(st.get("bit_rate") or 0)
                except ValueError:
                    pass
    if br <= 0:                             # no rate stored: work it out from size and length
        try:
            fmt = info.get("format") or {}
            br = int(int(fmt.get("size") or 0) * 8 / float(fmt.get("duration") or 0)) - 64000 * bool(
                [s_ for s_ in info["streams"] if s_.get("codec_type") == "audio"])
        except (ValueError, ZeroDivisionError):
            br = 0
    fps_f = float(frac(vs.get("avg_frame_rate"), "0")) or float(frac(vs.get("r_frame_rate"), "30"))
    pixels = int(vs.get("width", 0) or 0) * int(vs.get("height", 0) or 0)
    if a.get("area"):
        pixels *= a["area"][2] * a["area"][3] / (fw * fh)
    a["bpp"] = round(br / (pixels * fps_f), 4) if (br > 0 and pixels and fps_f) else None
    a["size"] = (fw, fh)
    return a


def solve_lift(m, target):
    """Strength k of the curve log(1+k*x)/log(1+k) that takes brightness m to target."""
    if m <= 0 or m >= target:
        return 0.0
    lo, hi = 1e-6, 400.0
    for _ in range(60):
        k = (lo + hi) / 2
        v = math.log1p(k * m) / math.log1p(k)
        lo, hi = (k, hi) if v < target else (lo, k)
    return (lo + hi) / 2


def curve(x, k):
    return math.log1p(k * x) / math.log1p(k) if k > 1e-3 else x


def zone_share(np, lum):
    """(share, near, local): the share of the picture (0..1) that the shade lift would brighten
    by more than DARK_ZONE_GAIN, and how bright the things near the dark areas are
    (restore.shade_score; None if there are none), and median local shade coverage across samples.
    lum: frames x H x W, 0..1."""
    try:
        import cv2
        sys.path.insert(0, str(HERE))
        from restore import zone_gain, small_lum, shade_score
    except ImportError:
        return 0.0, None, 0.0
    shares, near, local = [], [], []
    for l in lum:
        small = small_lum(np, cv2, np.ascontiguousarray(l, np.float32))
        shares.append(float((zone_gain(np, cv2, small, ZONES["auto"]) > DARK_ZONE_GAIN).mean()))
        local.append(float((zone_gain(np, cv2, small, LOCAL_SHADE) > DARK_ZONE_GAIN).mean()))
        v = shade_score(np, cv2, small)
        if v is not None:
            near.append(v)
    return (round(float(np.mean(shares)), 4), round(float(np.median(near)), 3) if near else None,
            round(float(np.median(local)), 4))


def shade_weight(a):
    """How much of the shade lift to use (0..1), one value for the whole video."""
    near = a.get("shade_near")
    if near is None:
        return 0.0
    t = min(max((SHADE_NEAR[1] - near) / (SHADE_NEAR[1] - SHADE_NEAR[0]), 0.0), 1.0)
    return round(t * t * (3 - 2 * t), 3)


def dark_zone_share(a, tone=None):
    return a.get("zone_share") or 0.0


def lifted_grain(a, phases=None, least=GRAIN_DARK, by=1.8):
    """Whether a dark video, or a dark part of it, has grain that brightening would turn into plain noise. In the dark
    it measures small; after the lift it is two to seven times stronger. phases: see light_phases."""
    if a.get("dark_grain", 0.0) < least:
        return False
    for part in [dict(a, **{k: ph[k] for k in LIGHT_LEVELS if k in ph}) for ph in phases or []] or [a]:
        lift = tone_plan(part, auto_grain=False)
        if lift and lift["mid_after"] >= by * lift["mid_before"]:
            return True
    return False


def faces_from_source(plan):
    """Whether face repair should start from the video before AI clean-up.

    That keeps more of the real face, but it takes strong noise for colour and hair. On 28 clips
    with a known face it won below these limits and lost, or left coloured blotches, above them.
    Brightening makes noise and compression damage far more visible."""
    a = plan["analysis"]
    if plan.get("worn"):
        return False
    if plan.get("tone") or plan.get("shadow_grain"):
        return a["noise"] < 2 and (a.get("bpp") or 0) >= 0.05
    return a["noise"] < 6


EVEN_WHITE, EVEN_MID, EVEN_MOST = 0.09, 0.42, 0.55      # weak but even light: see tone_plan
WEAK_EVEN = 0.38, 0.48       # how bright its white is in weak light: below it the middle tones need no lift of their own
WEAK_TOP, WEAK_WHITE = (0.66, 0.76), 0.96      # nothing in the video is brighter than this; where its white then goes
GLOW = 0.12, 0.20      # colour of the brightest tenth: below it something is white, above it nothing is


def tone_plan(a, cleaned=False, auto_grain=True, washed=False):
    """One fixed brightness curve for the whole clip, or None if the clip isn't dark.
    Aims for a natural night look: people and surroundings readable, blacks still
    black, lights not blown out, colours not pushed, noise not blown up.
    When the AI clean-up runs first, most of the noise is gone before the lift,
    so a very dark clip may be lifted further.
    washed: at least the light clean-up runs. a["l_top"]: the brightest thing in the whole video, not only in this part."""
    cap = 7.0 if cleaned else 4.5
    lo, mid, hi = a["l_lo"], a["l_mid"], a["l_hi"]
    p90 = a.get("l_p90", 0.0)
    brightest = max(a.get("l_top", hi), hi)
    # Where even the brightest parts have a colour, nothing says how bright they were: a dim sunset went to 0.55 and was
    # 0.42, 7 to 20 dB further from the original
    white_seen = min(max((GLOW[1] - a.get("l_glow", 0.0)) / (GLOW[1] - GLOW[0]), 0.0), 1.0)
    # Something white, and nothing bright in the whole video: the light was too weak, also where the middle isn't dark.
    # Then white goes back to white and the rest along with it. 836 dimmed copies of 209 scenes came out 5.7 dB closer to
    # their originals; real night scenes have lamps or no white, and pictures without any grain are drawings.
    grain = a.get("dark_grain", 0.0)
    grainy = max(grain / 0.3, a.get("grain") or 0.0)
    short = (min(max((WEAK_TOP[1] - brightest) / (WEAK_TOP[1] - WEAK_TOP[0]), 0.0), 1.0)
            * min(max(2 * grainy - 1, 0.0), 1.0)
            # Of a video in parts, only those about as light as the lightest: a lamp switched off stays seen
            * (min(max((hi / max(brightest, 1e-3) - 0.70) / 0.15, 0.0), 1.0) if a.get("parts") else 1.0))
    weak = short * white_seen
    if (mid >= 0.35 or p90 >= LIT_P90[1]) and not weak:
        return None                          # not dark, or a lit scene with dark things in it
    # Only haze has no real black. Taking a little off where the blacks were fine left dark hair and clothes at three
    # quarters of their light (the rest of the picture at nine tenths). A steep lift needs it all the same: without it,
    # what compression leaves in pure black shows (29 of 255 in black bars)
    haze, steep = (lo - 0.025) / 0.025, 0.92 / max(hi, 1e-3) - 3
    black = min(max(lo * 0.6, 0.0) * min(max(haze, steep, 0.0), 1.0), 0.08)
    # Lamps in a night scene are far brighter than the rest. Where a tenth of the picture is nearly as bright as its
    # brightest point, the light was only too weak: white things were white, and grey ones made it look flat
    even = min(max((p90 / max(hi, 1e-3) - 0.6) / 0.12, 0.0), 1.0) * min(max((0.35 - mid) / 0.10, 0.0), 1.0)
    # Something bright in another part of the video means that the camera could take it: then the dark part really is dark
    # (a lamp switched off, a night after a day), and must not come out as bright as the rest.
    dim = min(max((0.42 - brightest) / 0.12, 0.0), 1.0)
    if a.get("parts"):
        even *= dim
    # Only with the grain that weak light gives, so clean dark drawings and dark pictures made on purpose stay as they
    # were. Many cameras smooth that grain nearly away: a trace of it is enough where nothing at all is bright, which
    # a picture made dark on purpose hardly ever is.
    if grain < GRAIN_DARK:
        even *= max(min(max(grain / GRAIN_DARK - 0.5, 0.0) * 2, 1.0) if cleaned else 0.0,
                    min(max((grain - 0.05) / 0.10, 0.0), 1.0) * dim if cleaned or washed else 0.0)
        cap = max(cap, 4.5 + 2.5 * even)     # little noise to show, so as far as after the clean-up
    elif not cleaned:
        even = 0.0
    white = min(max(hi, black + 0.30 - EVEN_WHITE * even), 1.0)
    span = white - black
    m = (mid - black) / span
    # Night should still look like night: aim lower the darker it was. Between 0.25 and
    # 0.35 the lift fades out, so a slightly darker clip never ends up brighter.
    target = 0.32 if mid < 0.18 else 0.34
    target += (EVEN_MID - target) * even
    if mid > 0.25:
        target = target + (mid - target) * min((mid - 0.25) / 0.10, 1.0)
    target = max(target, mid)
    if p90 > LIT_P90[0]:                     # partly lit: lift less
        target = mid + (target - mid) * (LIT_P90[1] - p90) / (LIT_P90[1] - LIT_P90[0])
    top = 0.92 + (WEAK_WHITE - 0.92) * weak if white < 0.97 else 1.0     # the brightest part of the scene lands here
    target *= 1 + (WEAK_WHITE / 0.92 - 1) * weak * even      # the shadows go up with the white
    top = min(top, cap * span)              # a plain stretch mustn't multiply noise more than about 4.5x
    # A dim indoor clip may go a little brighter than a night clip by stretching alone
    allow = target if mid < 0.18 else max(target, 0.42)
    allow += max(EVEN_MOST - allow, 0.0) * even * white_seen      # the most is for white things that came out grey
    allow += (1.0 - allow) * weak
    # Weak light took the same share from everything, so white back at white puts the rest right as well. Lifted on top of
    # that, middle tones came out up to 40% too bright. 260 such cases came 1.8 dB closer, 4 of them lost 1 to 4 and stay good.
    # The same without anything white in it (sunsets, coloured walls): 133 cases 4.8 dB closer, 3 lost 1 to 4
    # Up to this white only: cameras that darken the shadows themselves need the lift, and they leave white brighter
    target -= max(target - m * top, 0.0) * short * min(max((WEAK_EVEN[1] - hi) / (WEAK_EVEN[1] - WEAK_EVEN[0]), 0.0), 1.0)
    if m * top >= target:                    # stretching alone is enough: no extra curve
        k = 0.0
        if m * top > allow:                  # too bright: lower the top instead of over-brightening
            top = min(top, max(allow / max(m, 1e-3), 0.6))
    else:
        k = solve_lift(m, target / top)
    # Cap the gain in the deepest shadows (curve slope x stretch x top) at about 4.5x,
    # because past that the lift mostly shows noise.
    def shadow_gain(kk):
        return (kk / math.log1p(kk) if kk > 1e-3 else 1.0) * top / span
    while k > 0.05 and shadow_gain(k) > cap:
        k *= 0.9
    mid_after = top * curve(min(m, 1.0), k)
    if k < 0.3 and white > 0.97 and black < 0.01 and abs(mid_after - mid) < 0.02:
        return None
    if mid >= 0.22 and mid_after - mid < 0.04 * (1 - weak):
        return None                          # only a little dim: not worth changing the look
    if mid_after - mid < 0.02:
        return None                          # partly lit (see LIT_P90): the lift faded out
    gain = mid_after / max(mid, 1e-3)        # how much the middle tones were lifted overall
    sat = 1.0          # colour is lifted less than brightness in restore.py itself
    t = {"black": round(black, 4), "white": round(white, 4), "k": round(k, 3), "top": round(top, 3),
         "sat": round(sat, 3), "chroma_blur": 1.5 if gain > 2 else 0.0,
         "mid_before": round(mid, 3), "mid_after": round(mid_after, 3)}
    # Colour noise is what holds the colour back (see apply_tone). It's gone after the full clean-up, and a video measured
    # to have next to no grain never had it: at the usual half such video kept 68% of its skin colour and looked grey.
    # 0 can mean that no dark moment was measured. At 1 some scenes got too much colour.
    # Cameras that also darken the shadows make colours stronger: their skin comes out too warm (x1.17 on average, x1.5 at
    # worst). 0.80 cured that and turned the other kind grey (x0.91 to x0.71); nothing in the picture tells them apart.
    if cleaned or 0 < a.get("dark_grain", 0.0) < GRAIN_DARK:
        t["colour"], t["vivid"] = 0.93, 0.85
    elif washed and gain < 2.6:
        # The light clean-up leaves some of it, but a lift to twice the light doesn't bring it out: at the usual half, dim
        # phone video at 1080p came out grey (colour 7.4 off, 4.8 with this). Fades out, so scenes don't jump
        t["colour"] = round(0.5 + 0.43 * min((2.6 - gain) / 0.6, 1.0), 3)
        t["vivid"] = min(t["colour"], 0.85)
    if cleaned:
        if a.get("dark_grain", 0.0) >= GRAIN_DARK and mid_after >= 1.8 * mid:
            t["clean_at"] = round(min(2.0, max(1.0, 0.9 / white)), 3)
        if a.get("dark_grain", 0.0) >= GRAIN_DARK / 2 and mid_after >= 1.5 * mid:
            t["specks"] = round(max(1.0, 1.25 / white), 3)      # see calm_specks in restore.py
            if black > 0:
                t["toe"] = 1.25                                 # see tone_lum in restore.py
    # Restrict extra grain cleanup to steep lifts of genuinely dark, noisy footage.
    # Ramp the strength so adjacent lighting phases do not get radically different treatment.
    noise = a.get("noise", 0.0)
    exposure = min(max((0.16 - mid) / 0.08, 0.0), 1.0)
    noise_weight = min(max((noise - 3.5) / 5.0, 0.0), 1.0)
    lift = min(max((gain - 1.5) / 1.5, 0.0), 1.0)
    highlight_weight = min(max((0.48 - p90) / 0.13, 0.0), 1.0)
    amount = round(exposure * noise_weight * lift * highlight_weight, 3)
    if auto_grain and amount:
        t["shadow_grain"] = amount
    return t


# How much picture a codec gets out of each bit, compared with H.264
CODEC_CREDIT = {"hevc": 1.8, "h265": 1.8, "av1": 2.0, "vp9": 1.6, "h264": 1.0,
                "mpeg4": 0.7, "mpeg2video": 0.6, "mjpeg": 0.4, "mpeg1video": 0.5}


def block_score(a):
    """The block measurement, trusted only when the video was squeezed enough to have
    blocks. Sharp straight edges (text, tiles, test patterns) in well-fed video can look
    like blocks to the detector."""
    bpp = a.get("bpp")
    ebpp = bpp * CODEC_CREDIT.get(a.get("codec"), 1.0) if bpp is not None else None
    if ebpp is not None and ebpp >= 0.15:
        return min(a["block"], 1.5)
    return a["block"]


def cleanup_plan(a, args, w, h, phases=None):
    """How much AI clean-up (compression speckles, blocks, noise) the source needs."""
    if args.cleanup == "off":
        return None, "off"
    if args.cleanup in ("light", "full"):
        return (0.6 if args.cleanup == "light" else 1.0), args.cleanup
    return automatic_cleanup(a, w, h, not args.no_color, phases)


def clean_night(a, w, h):
    """Dark video without heavy blocks or noise. Night takes few bits by itself, which isn't damage: the full
    clean-up wiped grass, hair and hands that were really there. The light one kept them, and came up to 0.3 dB closer
    to the original in 10 of 11 clips at 720p and 1080p. Alone it left more flicker in still shadows (4.6 times the
    original's movement, was 3.6), so its frames are combined first (`calm` in combine.py): below 3.1, and closer too.
    Small video: 0.1 dB closer. There the cheapest security cameras keep the full one."""
    if max(w, h) <= 1000 and a.get("bpp") is not None and a["bpp"] * CODEC_CREDIT.get(a.get("codec"), 1.0) < 0.06:
        return False
    # Leaves and gravel count as noise too (1.3 to 2.1), but hardly as grain: 0.05 to 0.5, real noise 1 to 2.4.
    # The full one took up to a tenth of such detail and was 0.2 to 2.2 dB further from the original (12 clips at 1080p)
    texture = max(w, h) > 1000 and a["noise"] < 3 and 0 < a.get("dark_grain", 0.0) < 0.6 and a.get("grain", 0.0) < 0.45
    return a["l_mid"] < 0.30 and block_score(a) < 2.2 and (a["noise"] < 1.2 or texture)


def black_squares(a):
    """Dark video squeezed so hard that its nearly black places are flat squares. Too blocky for clean_night, so the own
    network treats it as any squeezed video, and it keeps the squares: brightening showed them in night skies (since 1.51)."""
    return a["l_mid"] < 0.30 and block_score(a) >= 2.2


def automatic_cleanup(a, w, h, lifted=True, phases=None):
    """The automatic setting shared by processing and estimate guidance."""
    bpp = a.get("bpp")
    ebpp = bpp * CODEC_CREDIT.get(a.get("codec"), 1.0) if bpp is not None else None   # H.264-equivalent
    small = max(w, h) <= 1000
    dark = a["l_mid"] < 0.30
    starved = ebpp is not None and ebpp < 0.06       # cheap security cameras live here
    low = ebpp is not None and ebpp < (0.30 if small else 0.15)
    blk = block_score(a)
    damage = blk >= 1.6 or a["noise"] >= 1.2       # damage you can measure in the picture
    grain = a.get("grain", 0.0)
    if grain >= GRAIN_FULL or lifted and lifted_grain(a, phases):
        return 1.0, "full"
    if clean_night(a, w, h):
        return 0.6, "light"
    # Noisier than that and brightened, 720p and up: the light one left specks and blotches on skin and hair. Small
    # video gained next to nothing, and one small sunset then came out far too bright (the full one allows more light)
    if lifted and dark and not small and a["noise"] >= 1.2 and a.get("dark_grain", 0.0) >= GRAIN_DARK and tone_plan(a, auto_grain=False):
        return 1.0, "full"
    # A low bit rate alone isn't damage: a still, clean scene needs very few bits
    if ((starved and (damage or small or dark)) or blk >= 2.2 or a["noise"] >= 3.5
            or (dark and ebpp is not None and ebpp < 0.12) or (small and ebpp is not None and ebpp < 0.10)):
        return 1.0, "full"
    if not (damage or dark or small):
        return None, "off"          # big, bright and clean: AI clean-up would only wipe texture
    if low or a["noise"] >= 1.6 or dark or small and grain >= GRAIN_LIGHT:
        return 0.6, "light"
    return None, "off"


def setting_suggestions(plan, args):
    """Offer guidance for this estimate only. Never change or persist a choice."""
    if args.evidence:
        return []
    a = plan["analysis"]
    hints = []
    if plan.get("tone_phases") and not args.no_color and all("l_mid" in p for p in plan["tone_phases"]):
        phases = plan["tone_phases"]
        darkest = min(phases, key=lambda p: p["l_mid"])
        t = max(0.0, darkest["t0"])
        hints.append(f"Lighting changes. Preview the darker section from {fmt_time(t)} "
                     "and check faces and highlights before exporting.")
    elif plan.get("shadow_grain") and not args.no_color:
        hints.append("Deep shadows contain grain. Try Automatic shadows before Strong "
                     "and check whether skin texture survives the lift.")
    elif plan.get("shade_hint"):
        hints.append("Part of the picture is in shade. Compare Gentle shadows in a preview. Dark hair and clothes get lighter too.")
    elif plan.get("zones") and args.shadows == "auto" and not args.no_color:
        hints.append(f"Keep Automatic shadows for uneven lighting. About "
                     f"{plan['dark_share']:.0%} of the picture is in shade.")
    if plan.get("ai_model") == "realbasicvsr" and (plan.get("tone") or a["l_mid"] < 0.30):
        hints.append("Compare Photo detail on this dark footage. The Video model can smear faces in low light.")
    if (plan.get("worn") and str(plan.get("ai_model")).startswith("realesrgan") and math.prod(plan["src_size"]) <= 640 * 480 and not plan.get("mix")
            and rebuild_problem() is None):
        hints.append("Small and grainy or very dark. Rebuild under Upscaling often draws faces and hair clearer here. Compare both in a preview.")
    if args.denoise == "auto":
        # Reuse the planner, including its codec and compression safeguards.
        _, level = automatic_cleanup(a, *plan["src_size"], not args.no_color, plan.get("tone_phases"))
        rebuilding = plan.get("ai_model") == "relayvsr"
        if rebuilding:
            level = "light" if plan.get("rough") else "off"
        advise = not hasattr(args, "combine")        # not to somebody who has already decided
        if level == "off" and rebuilding:
            reason = "Rebuild removes noise and compression damage by itself."
        elif level == "off" and plan.get("combine"):
            reason = "The sample has light grain. Blending nearby frames takes it out and keeps the texture."
        elif level == "off":
            reason = "The sample shows little damage. Skipping AI cleanup saves time and protects texture."
        elif a["noise"] >= 3.5 or a.get("grain", 0.0) >= GRAIN_FULL:
            reason = ("The sample is noisy. Check hair and fine edges for smoothing." if plan.get("combine") or not advise else
                      "The sample is noisy. Combine frames may recover detail. Check hair and fine edges.")
        elif (a["noise"] >= 2.5 and a["l_mid"] < 0.12 or plan.get("worn")) and not plan.get("combine") and advise:
            # Brightening makes this noise far more visible than it measures now
            reason = "The picture is very dark and noisy. Combine frames may recover detail."
        elif block_score(a) >= 1.6:
            reason = "Compression blocks are visible in the measurements. Check sharp edges in a preview."
        elif a["l_mid"] < 0.30:
            reason = "The picture is dim. Check the darkest areas for noise after brightening."
        else:
            reason = "The source size or compression level suggests checking fine detail in a preview."
        verb = "Keep" if args.cleanup == level else "Try"
        if (plan.get("cleanup") or {}).get("left"):
            pass        # Faster leaves this noise to its upscaler: the plan says so
        elif args.cleanup == "auto":
            hints.append(f"Automatic noise removal selects {level.capitalize()}. {reason}")
        else:
            hints.append(f"{verb} {level.capitalize()} for noise removal. {reason}")
    if plan.get("interp") and not plan.get("slow") and not plan["analysis"].get("pulled"):
        hints.append(f"Choose Keep original at {fmt_rate(frac(plan['base_fps']))} fps to skip frame-rate conversion "
                     "if you do not need a higher frame rate.")
    return hints[:3]


def analyse_audio(src, astream, window):
    """Look for mains hum and measure the steady background hiss.

    Hum counts only when it is really there: a clear peak at 50 or 60 Hz that is also
    loud enough to hear. Hiss is measured per frequency in the quietest moments
    (minimum statistics), so steady music or a held note is not mistaken for noise."""
    np = np_mod()
    res = {"hum": None, "hum_harmonics": [], "noise_floor": None, "snr": None}
    dur = window["dur"]
    take = min(dur, 120)
    start = window["start"] + max(0, (dur - take) / 2)
    sr = 16000
    p = subprocess.run(["ffmpeg", "-v", "error", *seek_to(start), "-i", src, "-t", f"{take:.3f}",
                        "-map", f"0:{astream['index']}", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    x = np.frombuffer(p.stdout, np.float32).astype(np.float64)
    if x.size < sr:
        return res
    # Hum: 1-second spectra (1 Hz steps). A sine of amplitude A shows as A*n/4 with this window.
    n = sr
    if x.size >= n:
        segs = x[: (x.size // n) * n].reshape(-1, n)
        spec = np.abs(np.fft.rfft(segs * np.hanning(n), axis=1)).mean(axis=0) + 1e-12
        db = 20 * np.log10(spec)
        level = 20 * np.log10(spec * 4 / n)       # dBFS of a steady tone at each frequency

        def prominence(f):
            f = int(round(f))
            if f + 10 >= db.size:
                return 0.0, -200.0
            around = np.concatenate([db[f - 10:f - 2], db[f + 3:f + 11]])
            return float(db[f - 1:f + 2].max() - np.median(around)), float(level[f - 1:f + 2].max())

        best = None
        for base in (50, 60):
            harm = [prominence(base * k) for k in range(1, 5)]
            score = max(harm[0][0], harm[1][0])
            loud = max(harm[0][1], harm[1][1])
            if loud > -70 and (best is None or score > best[0]):
                best = (score, base, harm)
        if best and best[0] > 10:
            res["hum"] = best[1]
            res["hum_harmonics"] = [best[1] * (k + 1) for k, (pr, lv) in enumerate(best[2])
                                    if pr > 6 and lv > -75] or [best[1]]
    # Hiss: per-frequency floor in the quietest 10% of moments, then the broad floor
    # under any notes: in each 250 Hz band, the 20th percentile of its frequencies. A
    # window with very low leakage (Blackman-Harris) keeps loud clean notes from spilling
    # into their neighbours and looking like hiss. Hum (below 150 Hz, and its narrow
    # overtones) doesn't count as hiss, nor as the loud part.
    m, hop = 2048, 1024
    if x.size >= m * 8:
        t = np.arange(m) / m
        win = (0.35875 - 0.48829 * np.cos(2 * np.pi * t) + 0.14128 * np.cos(4 * np.pi * t)
               - 0.01168 * np.cos(6 * np.pi * t))
        idx = np.arange(0, x.size - m, hop)
        frames = np.stack([x[i:i + m] for i in idx]) * win
        pw = np.abs(np.fft.rfft(frames, axis=1)) ** 2 * 2 / (m * (win ** 2).sum())
        lo_bin, hi_bin = int(150 * m / sr), int(7000 * m / sr)
        band = pw[:, lo_bin:hi_bin]
        floor = np.percentile(band, 10, axis=0) / 0.105     # 10th percentile of noise is 9.8 dB under its mean
        step = int(250 * m / sr)
        hiss = sum(float(np.percentile(floor[k:k + step], 20)) * floor[k:k + step].size
                   for k in range(0, floor.size, step))
        noise_db = 10 * np.log10(hiss + 1e-12)
        loud = float(np.percentile(10 * np.log10(band.sum(axis=1) + 1e-12), 95))
        res["noise_floor"], res["snr"] = noise_db, loud - noise_db
    return res


# ----------------------------------------------------------------- planning

def light_phases(src, a, vs, base, bwdif_mode, whole):
    """Splits the video where the lighting really changes (a lamp switched on or off, a
    camera going from day to night) and measures each part, so each gets its own
    brightness setting. Someone walking past the camera isn't a lighting change: the
    split looks at the brighter part of the picture (walls, lights), and only at changes
    that last. At a cut to another scene a part can be as short as the shot: in edited video dark shots stayed
    dark, or a normal shot next to them went white. Returns None when the lighting stays the same."""
    np = np_mod()
    fps = min(float(base), 15.0)
    w, h = 96, 54
    vf = [f for f in (a.get("head_vf"), f"bwdif=mode=send_frame:parity={a['parity']}:deint=all" if bwdif_mode or a.get("film") else None,
                      SAR_FIX.format(flags="") if odd_pixels(vs) else None) if f]
    crop = ["crop={2}:{3}:{0}:{1}".format(*a["area"])] if a.get("area") else []
    vf += [f"fps={fps:.4f}", *crop, f"scale={w}:{h}:in_color_matrix={a['matrix']}:in_range={a['range']}:flags=area",
           "format=rgb24"]
    cmd = ["ffmpeg", "-v", "error"] + apple_decoder(vs) + whole["in"] + ["-i", str(src), "-map", f"0:{vs['index']}", "-vf", ",".join(vf),
                                                                         "-f", "rawvideo", "-"]
    lvl, alike = [], []
    wts = np.array([0.2126, 0.7152, 0.0722], np.float32)

    def levels():
        last = None
        log("\n$ " + " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = w * h * 3
        while len(buf := proc.stdout.read(size)) == size:
            lum = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.float32) @ wts / 255.0
            lvl.append(float(np.percentile(lum, 80)))
            # The same scene keeps its shapes when the light goes on or off; another scene has others
            small = lum.reshape(h // 3, 3, w // 3, 3).mean((1, 3))
            small = (small - small.mean()) / (small.std() + 1e-4)
            alike.append(1.0 if last is None else round(float((small * last).mean()), 3))
            last = small
        return [lvl, alike] if proc.wait() == 0 else None
    lvl, alike = remembered(src, [*cmd, "cuts"], levels) or (lvl, alike)
    n = len(lvl)
    hold, short = int(round(fps * 1.5)), fps * 4.0
    if n < fps:
        return None
    v = np.log(np.array(lvl) + 0.02)
    T = math.log(1.8)
    cuts, start, i = [], 0, int(fps)
    while i < n - hold:
        ref = float(np.median(v[max(start, i - int(fps * 3)):i]))
        d = v[i:i + hold] - ref
        if np.all(d > T) or np.all(d < -T):
            lo = max(start + 1, i - int(fps))
            j = lo + int(np.argmax(np.abs(np.diff(v[lo - 1:i + 1]))))   # the biggest jump nearby
            cuts.append(j)
            start, i = j, j + int(fps)
            continue
        i += 1
    if n < short * 2:
        cuts = []
    # Cuts to another scene with clearly other light
    here = {i for i in range(2, n - 2) if alike[i] < 0.6 and alike[i] < min(alike[i - 1], alike[i + 1]) - 0.2}
    # A lamp that goes on or off from one frame to the next is as sharp a change, if it stays so for a second
    lamp = {i for i in range(2, n - 2) if abs(v[i + 1] - v[i - 2]) > math.log(1.6)
            and abs(v[i] - v[i - 1]) > 0.8 * abs(v[i + 1] - v[i - 2])} - here
    here = sorted(here | lamp)
    while here:
        # First those go that change the light least, then one side of every shot too short to matter
        ends = [0, *here, n]
        change = [abs(float(np.median(v[x:i]) - np.median(v[i:y]))) for x, i, y in zip(ends, here, ends[2:])]
        k = int(np.argmin(change))
        if change[k] > math.log(1.4):
            brief = [j for j, (x, i, y) in enumerate(zip(ends, here, ends[2:])) if min(i - x, y - i) < fps * (1.0 if i in lamp else 0.4)]
            if not brief:
                break
            k = min(brief, key=lambda j: change[j])
        del here[k]
    hard = set(here)
    cuts = sorted(hard | {j for j in cuts if all(abs(j - i) > fps for i in hard)})
    if not cuts:
        return None
    parts = [[s, e] for s, e in zip([0] + cuts, cuts + [n])]
    # Parts too short to be a real lighting change (a flash, the camera settling) join
    # the neighbour that looks most like them
    while len(parts) > 1:
        # (a whole shot between two cuts is long enough whatever its length)
        lens = [short if s in hard | {0} and e in hard | {n} else e - s for s, e in parts]
        k = int(np.argmin(lens))
        if lens[k] >= short:
            break
        med = [float(np.median(v[s:e])) for s, e in parts]
        nb = [x for x in (k - 1, k + 1) if 0 <= x < len(parts)]
        t = min(nb, key=lambda x: abs(med[x] - med[k]))
        s0, e0 = min(parts[k][0], parts[t][0]), max(parts[k][1], parts[t][1])
        parts[min(k, t)] = [s0, e0]
        del parts[max(k, t)]
    if len(parts) < 2:
        return None
    # Measure each part the same way the whole video is measured
    out = []
    t0w = whole["start"]
    for s, e in parts:
        t0, t1 = t0w + s / fps, t0w + e / fps
        some = 8 if len(parts) <= 12 else 3
        times = [t0 + (t1 - t0) * (k + 0.5) / some for k in range(some)]
        fw, fh = a["size"]
        sh = even(320 * fh / fw)
        fw, fh = a["area"][2:] if a.get("area") else (fw, fh)
        sh = even(320 * fh / fw)
        probe = ",".join(vf[:-3 - len(crop)] + crop)
        rgb_vf = (f"{probe + ',' if probe else ''}scale=320:{sh}:in_color_matrix={a['matrix']}"
                  f":in_range={a['range']}:flags=area,format=rgb24")
        rgbs = grab_frames(src, times, rgb_vf, "rgb24", 320, sh, whole, vs["index"])
        if not rgbs:
            return None
        lum = np.stack(rgbs).astype(np.float32) @ wts / 255.0
        lo, mid, p90, hi = (float(x) for x in np.percentile(lum, [0.5, 50, 90, 99.8]))
        out.append({"t0": round(t0, 3), "t1": round(t1, 3), "l_lo": lo, "l_mid": mid, "l_p90": p90, "l_hi": hi})
    out[0]["t0"], out[-1]["t1"] = -1e9, 1e9
    return out


def phase_tones(plan, slots, base, start):
    """The brightness setting for each frame slot (None: leave as it is)."""
    ph = plan.get("tone_phases")
    if not ph:
        return [plan.get("tone")] * len(slots)
    res = []
    for sl in slots:
        t = start + sl / float(base)
        res.append(next((p["tone"] for p in ph if p["t0"] <= t < p["t1"]), ph[-1]["tone"]))
    return res


def part_cleanup(src, a, phases, vs, base, bwdif_mode, whole):
    """The clean-up each part would get as a video of its own, for parts that aren't brightened. The grain of a dark shot
    decided for the whole video, and the normal shots around it lost the fine lines of hands and pale markings to it."""
    np = np_mod()
    w, h = a["size"]
    vf = ",".join(f for f in (a.get("head_vf"), f"bwdif=mode=send_frame:parity={a['parity']}:deint=all" if bwdif_mode or a.get("film") else None,
                              SAR_FIX.format(flags="") if odd_pixels(vs) else None) if f)
    for ph in phases:
        if ph["tone"]:
            continue
        t0, t1 = max(ph["t0"], whole["start"]), min(ph["t1"], whole["start"] + whole["dur"])
        times = [t0 + (t1 - t0) * k for k in (0.2, 0.5, 0.75)]
        grays = grab_frames(src, times, vf, "gray", w, h, whole, vs["index"])
        found = grain_level(src, times, vf, (w, h), a.get("area"), whole, vs["index"])
        if not grays or not found:
            continue
        if a.get("area"):
            x, y, aw, ah = a["area"]
            grays = [g[y:y + ah, x:x + aw] for g in grays]
        noise = sorted(noise_sigma(g) for g in grays)
        own = dict(a, **{k: ph[k] for k in LIGHT_LEVELS if k in ph}, **found, noise=noise[len(noise) // 2])
        ph["share"] = automatic_cleanup(own, *a["size"], lifted=False)[0] or 0.0


def light_at_cuts(plan, cuts, base, start):
    """Move each change of the brightness setting to the very frame of the cut it belongs to. The changes are looked for in
    fewer frames than the video has, and one frame with the setting of the other scene flashes."""
    ph = plan.get("tone_phases") or []
    for before, after in zip(ph, ph[1:]):
        near = min(cuts, key=lambda i: abs(start + i / float(base) - after["t0"]), default=None)
        if near is not None and abs(start + near / float(base) - after["t0"]) <= 0.15:
            before["t1"] = after["t0"] = start + (near - 0.5) / float(base)


def phase_shares(plan, slots, base, start):
    """How much of the clean-up each frame slot gets, or None when all get the same."""
    ph, usual = plan.get("tone_phases"), (plan.get("cleanup") or {}).get("strength")
    if not ph or not usual or not any(p.get("share", usual) < usual for p in ph):
        return None
    at = [start + sl / float(base) for sl in slots]
    return [min(usual, next((p for p in ph if p["t0"] <= t < p["t1"]), ph[-1]).get("share", usual)) for t in at]


def build_plan(src, info, args, window):
    vstreams = [s for s in info["streams"] if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")]
    if not vstreams:
        raise Stop("This file has no video picture in it.")
    vs = vstreams[0]
    if getattr(args, "hevc10", False):
        wide = "2020" in (vs.get("color_space") or "") or vs.get("color_primaries") == "bt2020"
        if wide and vs.get("color_transfer") not in ("smpte2084", "arib-std-b67"):
            raise Stop("10-bit export cannot safely convert BT.2020 without PQ or HLG transfer metadata. "
                       "Use a correctly tagged HDR or standard BT.709 source.")
        caps = run(["ffmpeg", "-hide_banner", "-h", "encoder=libx265"], "Checking HEVC support", check=False)
        if "yuv420p10le" not in caps.split():
            raise Stop("This FFmpeg lacks 10-bit libx265 support. Turn off 10-bit HEVC or install ffmpeg-full.")
    astreams = [s for s in info["streams"] if s.get("codec_type") == "audio"]

    say("Measuring the video…")
    # Measure the whole video even for a preview, so the preview looks like the full run will
    whole = {"start": 0.0, "dur": float(window.get("full_dur") or window["dur"]), "limited": False,
             "in": window["in"], "serial_samples": int(vs["width"]) * int(vs["height"]) > side_by_side()}
    a = analyse_video(src, info, vs, whole, args)
    plan = {"analysis": a, "notes": []}
    notes = plan["notes"]
    if len(vstreams) > 1:
        notes.append(f"multiple video tracks → using the first picture track (stream {vs['index']})")

    # --- frame rate decisions
    src_fps = Fraction(a["src_fps"])
    want = args.fps
    if a.get("rate_limited"):
        notes.append(f"measured rate {fmt_rate(Fraction(a['rate_limited']))} fps exceeds 240 fps, "
                     "so some frames will be dropped")
    elif src_fps > 60:
        notes.append(f"preserving the high source rate of {fmt_rate(src_fps)} fps increases processing time")
    bwdif_mode = None
    if a.get("film"):
        base = src_fps * 4 / 5
        notes.append(f"film stored as interlaced video → its {fmt_rate(base)} real pictures a second")
    elif a.get("pulled"):
        every, real = a["pulled"]
        base = src_fps * real / every
        notes.append(("some pictures are stored twice, others three times" if every - real > 1 else
                      f"every {every}{'rd' if every == 3 else 'th'} picture is only a copy") + f" → its {fmt_rate(base)} real pictures a second")
    elif a["interlaced"]:
        # Each field becomes a frame: true, smooth motion straight from the source.
        bwdif_mode = ("send_frame" if want in ("25", "30", "keep") and getattr(args, "slow", 1) == 1 else "send_field")
        base = src_fps * 2 if bwdif_mode == "send_field" else src_fps
        notes.append(f"interlaced video → deinterlaced to {fmt_rate(base)} fps")
    else:
        base = src_fps
    ntsc = base.denominator == 1001
    slow = getattr(args, "slow", 1)
    real, base = base, base / slow      # slow motion: the real pictures come this many times slower
    if want == "keep":
        target = real
    elif want == "auto":
        smooth = Fraction(235, 10)
        # Slow motion: the lowest smooth rate that still shows every real picture
        target = (base * math.ceil(smooth / base) if slow > 1 else base if base >= smooth
                  else Fraction(30000, 1001) if ntsc else Fraction(30))
    else:
        t = Fraction(int(want))
        if ntsc and t in (24, 30, 60):
            t = t * 1000 / 1001
        target = t if t > base else base
        if t < base:
            notes.append(f"source is already {fmt_rate(base)} fps{' at this speed' if slow > 1 else ''}; not lowering it")
    interp = target > base * Fraction(101, 100)
    if not interp:
        target = base  # don't speed the movie up without making new frames
    ratio = Fraction(target) / Fraction(base) if interp else Fraction(1)
    if interp and ratio.denominator > 50:
        ratio = ratio.limit_denominator(50)
        target = base * ratio
    base = real
    plan.update(bwdif=bwdif_mode, base_fps=str(base), out_fps=str(target), interp=interp, ratio=str(ratio),
                # Frames the camera skipped get in-between frames even when the frame rate
                # stays the same (an evidence copy repeats the last real picture instead)
                fill_gaps=not args.evidence)
    if slow > 1:
        plan["slow"] = slow
    if getattr(args, "prores", False):
        plan["prores"] = True

    # --- size decisions (frame size after deinterlace + square pixels)
    w, h = a["size"]
    if args.scale:
        s = float(args.scale)
    else:
        res = int(args.res)
        long_px = round(res * 16 / 9)
        bw, bh = (long_px, res) if w >= h else (res, long_px)
        s = min(bw / w, bh / h)
    s = max(s, 1.0)
    W, H = even(w * s), even(h * s)
    ai = None
    model = args.model
    if model == "auto":
        # The photo upscaler is the default. The video upscaler (RealBasicVSR) is about 3x
        # faster on an Apple M6 graphics chip, but on a dark, noisy test clip it painted
        # dark blotches over faces and smeared clothing, so it stays opt-in.
        model = "real"
    elif model == "lanczos":
        notes.append("no AI upscaler: plain (Lanczos) resizing, nothing is invented")
    elif model == "rebuild":
        problem = rebuild_problem()
        if problem:
            raise Stop(problem)
        notes.append("Rebuild: AI draws new detail, so faces and small text can change")
    elif model == "video" and not VSR_WEIGHTS.exists():
        notes.append("the video upscaler isn't installed, so the photo upscaler is used")
        model = "real"
    elif model == "video" and max(w, h) > VSR_MAX_SIDE:
        notes.append("big source, so the photo upscaler is used instead of the video one")
        model = "real"
    if model == "rebuild":
        import rebuild
        ai = ("relayvsr", 4)        # also at the same size, to repair damage
        plan["feed"] = rebuild.feed_size(w, h, W, H)
        if args.sharpen == 0.3:
            args = argparse.Namespace(**{**vars(args), "sharpen": 0.0})     # its picture is crisp already
    elif s > 1.05 and model != "lanczos":
        if model == "video":
            ai = ("realbasicvsr", 4)
        elif model == "real":
            ai = (("realesrgan-x2plus", 2) if s <= ESR_X2_MAX and not args.ai_4x and BACKUP_WEIGHTS.exists()
                  else ("realesrgan-x4plus", 4))
        elif model == "anime":
            ai = ("realesrgan-x4plus-anime", 4)
        else:
            f = 2 if s <= 2 else (3 if s <= 3 else 4)
            ai = (f"realesr-animevideov3-x{f}", f)
        if s > 4.01 and model != "rebuild":
            notes.append(f"needs {s:.1f}× enlargement; AI does 4×, the rest is regular scaling")
    plan.update(src_size=[w, h], out_size=[W, H], ai_model=ai[0] if ai else None, ai_scale=ai[1] if ai else 1)

    # --- clean-up filters (all applied before the AI step)
    pre = []
    if a["hdr"]:
        if not a.get("hdr_ok"):
            # Working on HDR as if it were normal video gives wrong colours, and the
            # brightness steps would act on numbers that don't mean what they think
            raise Stop("This is an HDR video (newer phones record these). The ffmpeg on this Mac can't turn HDR\n"
                       "into normal colours, so the result would have wrong colours. One-time fix, in Terminal:\n"
                       "   brew install ffmpeg-full\n"
                       "then run the same enhance-video command again: the tool finds it by itself.")
        notes.append("HDR video → converted to normal (SDR) colours")
    elif a.get("wide"):
        notes.append("wide colours (" + ("BT.2020" if a["wide"] == "bt2020" else "P3") + ") → converted to HD colours")
    elif a.get("range_src") == "pc":
        notes.append("full-range camera video → levels read correctly")
    if a.get("head_vf"):
        pre.append(a["head_vf"])
    phases = None if args.no_color else light_phases(src, a, vs, base, bwdif_mode, whole)
    strength, clean_level = cleanup_plan(a, args, w, h, phases)
    if model == "rebuild":
        # It removes noise and compression damage by itself, but out of strong grain it draws texture and coloured
        # blotches that were never there. Cleaned lightly first: +0.4 to 0.8 dB on faces in old, tape and dark video
        plan["rough"] = bool(a.get("grain", 0.0) >= GRAIN_FULL or not args.no_color and lifted_grain(a, phases))
        if args.cleanup == "auto":
            strength, clean_level = (0.6, "light") if plan["rough"] else (None, "off")
    # Soft video: undo its blur first, by as much as it measures, then the full clean-up, which also takes away the
    # compression marks this brings out. Grainy video is left alone: its clean-up sharpens by itself. So is dark video with
    # any grain that gets brightened: compression smears it until the video reads as soft, and sharpened it became white specks on everything dark
    soft = a.get("soft")
    plan["unblur"] = None
    if (soft and soft >= SOFT and args.cleanup == "auto" and args.sharpen == 0.3 and args.model in ("auto", "real", "video") and model != "rebuild"
            and a.get("grain", 0.0) < GRAIN_LIGHT and (args.no_color or a["l_mid"] >= NIGHT and not lifted_grain(a, phases, 0.15, 1.5)) and have_filter("convolution")):
        plan["unblur"] = round(math.sqrt(min(soft, 2.0) ** 2 - SHARP ** 2), 2)
        strength, clean_level = 1.0, "full"
    # The fixed sharpening helps where the clean-up leaves grainy video soft. Sharp video came up to 1.1 dB closer without it
    elif soft is not None and soft < CRISP and a.get("grain", 0.0) < GRAIN_FULL and args.sharpen == 0.3:
        args = argparse.Namespace(**{**vars(args), "sharpen": 0.0})
    plan["cleanup"] = {"strength": strength, "level": clean_level}
    # Large video that is clean but for its grain kept it: the AI would cost 2 s a frame at 1080p and wipe texture.
    # Blending alone comes as close to the real picture (0.1 to 0.3 dB) in a tenth of the time. 720p gains 1 to 2 dB,
    # smaller video nothing certain: it was 0.3 dB closer in one scene and 0.6 further off in another
    plan["blend_only"] = bool(args.cleanup == "auto" and not strength and model != "rebuild" and max(plan["src_size"]) > 1000 and a.get("grain", 0.0) >= GRAIN_SEEN)
    plan["clean_night"] = bool(args.cleanup == "auto" and strength == 0.6 and model != "rebuild" and clean_night(a, w, h))
    plan["squares"] = black_squares(a) and not plan["clean_night"]
    # The full clean-up leaves nothing for the extra care with dark, grainy shadows to do. That only took their colour:
    # without it 19 of 19 very dark, noisy clips came closer to the real scene (1 dB, 4 dB in the colours of dark places)
    thorough = strength == 1.0 and model != "rebuild"
    tone_options = {"cleaned": bool(strength) and strength >= 1.0 or plan["clean_night"] or model == "rebuild" and (bool(strength) or not plan["rough"]), "auto_grain": args.denoise == "auto" and not thorough, "washed": bool(strength)}
    tone = None if args.no_color else tone_plan(a, **tone_options)
    plan["tone_phases"] = None
    if not args.no_color:
        if phases:
            top = max([a.get("l_top", 0.0), a["l_hi"]] + [ph.get("l_hi", 0.0) for ph in phases])
            for ph in phases:
                ph["tone"] = tone_plan(dict(a, **{k: ph[k] for k in LIGHT_LEVELS if k in ph}, l_top=top, parts=True),
                                       **tone_options)
            lit = [ph for ph in phases if ph["tone"]]
            if lit and len(lit) < len(phases) or len({json.dumps(ph["tone"]) for ph in lit}) > 1:
                plan["tone_phases"] = phases
                if strength == 1.0 and args.cleanup == "auto" and model != "rebuild" and not plan["unblur"]:
                    part_cleanup(src, a, phases, vs, base, bwdif_mode, whole)
                # for the choices below that only ask "is anything lifted": the darkest part
                tone = min(lit, key=lambda ph: ph["l_mid"])["tone"]
            elif not lit:
                tone = None
    # Grain that needed the full clean-up: face repair then works differently (face_repair.py --worn)
    plan["worn"] = bool(strength == 1.0 and (a.get("grain", 0.0) >= GRAIN_FULL
                                             or not args.no_color and lifted_grain(a, phases)))
    # and starts from the cleaned picture enlarged plainly: the upscaler sharpens the clean-up's mistakes in eyes and mouths
    plan["worn_plain"] = plan["worn"]
    active_tones = [ph["tone"] for ph in plan["tone_phases"]] if plan["tone_phases"] else [tone]
    plan["shadow_grain"] = any(t and t.get("shadow_grain") for t in active_tones)
    if plan["shadow_grain"]:
        notes.append("very dark, grainy footage → extra shadow grain cleanup around the brightness lift")
    plan["tone"] = tone
    plan["zones"] = None
    plan["dark_share"] = dark_zone_share(a, tone)
    # Video that is dark all over gets the whole-picture lift above, which is made for it;
    # this is for light that is uneven (a backlit room, a corner the light doesn't reach).
    # On top of the night lift it changed how faces looked in testing, so only on request.
    # Only when the dark areas are shade, not dark things in a lit room (shade_weight).
    weight = 1.0 if args.shadows == "strong" else shade_weight(a)
    if args.shadows in ("auto", "strong") and not args.no_color and (
            args.shadows == "strong" or (not tone and plan["dark_share"] >= DARK_ZONE_MIN and weight >= 0.3)):
        plan["zones"] = dict(ZONES[args.shadows], weight=weight)
    elif args.shadows == "gentle" and not args.no_color and not tone:
        plan["zones"] = dict(LOCAL_SHADE)
        plan["dark_share"] = a.get("local_share", 0)
    elif (args.shadows == "auto" and not args.no_color and not tone
          and a["l_mid"] >= .32 and a["l_p90"] >= .65
          and a.get("local_share", 0) >= DARK_ZONE_MIN):
        # Black hair and dark clothes look the same as shade here. Lifted by itself, this turned them grey in
        # well-lit video (kids clip 31.5 dB from its original without the lift, 28.0 with it), so it is only offered.
        plan["shade_hint"] = True
    deblock = None
    # The AI clean-up removes blocks far better than the old filter, which only blurs them
    if args.denoise != "off" and not strength:
        # blockdetect: about 1.0-1.3 for clean video, 2-4 for blocky DVD/MPEG-2, far more for heavy JPEG
        blk = block_score(a)
        if blk >= 4.0:
            deblock = "deblock=filter=strong:block=8"
        elif blk >= 2.2:
            deblock = "deblock=filter=weak:block=8"
    if deblock:
        pre.append(deblock)
        notes.append("compression blocks found → deblocking")
    if a.get("film"):
        pre.append(FILM_VF.format(parity=a["parity"]))
    if bwdif_mode:
        pre.append(f"bwdif=mode={bwdif_mode}:parity={a['parity']}:deint=all")
    if odd_pixels(vs):
        pre.append(SAR_FIX.format(flags=":flags=lanczos"))
        notes.append("non-square pixels → fixed aspect ratio")
    # A preview is cut out of the middle: count frame slots from the cut point, so a camera
    # that only sends a picture every few slots doesn't make the preview start late
    fps_vf = f"fps={base}" + (f":start_time={window.get('v_lead', 0.0):.6f}" if window["limited"] else "")
    if a.get("pulled"):
        # Every stored picture in its slot, so that a gap in the times can't shift the rounds, then the copies out.
        # (The usual step after that would lose the very last picture.)
        fps_vf = f"{fps_vf.replace(f'fps={base}', f'fps={src_fps}')},decimate=cycle={a['pulled'][0]}" + (",decimate=cycle=2" if a["pulled"][1] == 2 and a["pulled"][0] == 5 else "")
    pre.append(fps_vf)
    pre.append("setpts=N/FRAME_RATE/TB")
    # What decides which picture lands in each frame slot, to find frames the camera dropped
    # (cheap cameras skip frames in low light and repeat the last one instead). Not for
    # interlaced video, whose frames are rebuilt from fields and never repeat exactly.
    plan["slot_filters"] = None if bwdif_mode or a.get("film") or args.evidence else ",".join(
        [f for f in (a.get("head_vf"), SAR_FIX.format(flags="") if odd_pixels(vs) else None) if f]
        + [fps_vf, "setpts=N/FRAME_RATE/TB"])
    plan["stab_detect"] = None
    if args.stabilize:
        if have_filter("vidstabdetect") and have_filter("vidstabtransform"):
            # Two passes: measure the shake, then smooth the camera path. The file name is
            # relative because these filters can't take paths with spaces or quotes.
            plan["stab_detect"] = ",".join(pre + ["vidstabdetect=shakiness=6:accuracy=15:result=shake.trf"])
            pre.append("vidstabtransform=input=shake.trf:smoothing=20:optzoom=1:interpol=bicubic")
            notes.append("shaky camera → steadied")
        elif have_filter("deshake"):
            # Homebrew's ffmpeg has no vidstab: use ffmpeg's own steadying, then zoom in a
            # little so the moving edges don't show
            w0, h0 = a["size"]
            # With its own small blocks and high contrast limit it loses soft pictures and leaves the shake in
            pre.append(f"deshake=rx=32:ry=32:blocksize=32:contrast=40:edge=mirror,crop={even(w0 * 0.94)}:{even(h0 * 0.94)},"
                       f"scale={w0}:{h0}:flags=lanczos")
            notes.append("shaky camera → steadied (basic)")
        else:
            notes.append("steadying isn't available in this ffmpeg; skipped")
    if a["vfr"]:
        notes.append(f"variable frame rate → made constant at {fmt_rate(base)} fps")

    level = args.denoise
    if level == "auto":
        n = a["noise"]
        level = "off" if n < 1.6 else "light" if n < 3.5 else "medium" if n < 7 else "strong"
        if strength:
            # The AI clean-up does this job; the old filter would only smear detail first
            level = "off"
    dn = {"off": None, "light": "hqdn3d=1.5:1.2:3:3", "medium": "hqdn3d=3:2.5:5:4",
          "strong": "hqdn3d=5:4:7:6"}[level]
    if dn:
        pre.append(dn)
    plan["denoise"] = level

    color_desc = []
    colfx = []       # colour fixes; after the AI clean-up when that runs, so they don't boost speckles
    if not args.no_color:
        lo_t, hi_t = 16, 235     # measured on frames ffmpeg already turned into TV range
        y_lo = a["y_lo"]
        if plan.get("zones"):
            # With dark areas to lift, the black point stays put: moving it down (to clear
            # haze) crushes the detail in those areas, and the lift can't bring it back
            y_lo = min(y_lo, lo_t + 4)
        span = max(a["y_hi"] - y_lo, 1)
        # Only faded video (greyish blacks: haze, an old tape, a washed-out web copy) gets
        # its range stretched. When the blacks are already black, a picture with no white
        # in it is simply a scene with no white things: stretching it made faces paler.
        # Whites must be dull too: a scene with bright whites and no true black (a charcoal shirt
        # before a white wall) isn't faded, and stretching it crushed the shirt to black.
        faded = y_lo > lo_t + 6 and a["y_hi"] < 218
        gain = min((hi_t - lo_t) / span, 1.25) if faded else 1.0
        exprs = {}
        early = not strength or plan.get("zones")       # these run before the AI, at the source's own depth
        k = 4 if early and a.get("bits", 8) > 8 else 1   # 10-bit numbers are four times as large
        if not tone and faded and (gain > 1.04 or y_lo > lo_t + 10):
            gain = max(gain, 1.0)
            new_lo = lo_t + max(0.0, (hi_t - lo_t) - gain * span) / 2
            exprs["y"] = f"clip((val-{y_lo * k:.2f})*{gain:.4f}+{new_lo * k:.2f},{lo_t * k},{hi_t * k})"
            color_desc.append("levels")
        du, dv = a["u_off"], a["v_off"]
        # At night the colour of the light (street lamps) is part of the scene, so leave it
        # A real cast moves all the greyest things the same way. In a colourful scene the least colourful things
        # just have weak colours of their own (a warm wall), and "correcting" them tinted it green.
        same_way = math.hypot(du, dv) > 0.8 * a.get("calm_mag", 99)
        if not tone and a["chroma"] > 3 and math.hypot(du, dv) > 5 and a.get("calm_mag", 99) < 14 and same_way:
            # Only part of the way, so real colours (sunsets, lamplight) aren't wiped out
            cu, cv = max(min(-du * 0.5, 8), -8), max(min(-dv * 0.5, 8), -8)
            exprs["u"] = f"clip(val{cu * k:+.2f},{16 * k},{240 * k})"
            exprs["v"] = f"clip(val{cv * k:+.2f},{16 * k},{240 * k})"
            color_desc.append("colour cast")
        if exprs:
            colfx.append("lutyuv=" + ":".join(f"{k}='{v}'" for k, v in exprs.items()))
        if not tone and 3 < a["chroma"] < 9 and a.get("chroma_hi", 0) < 20:
            # gentle: only clearly washed-out colour gets a small boost. A scene of white
            # walls with one bright shirt is low on colour on average but isn't faded, so the
            # most colourful things must be weak too
            more = 1.12 if a["chroma"] < 6 else 1.06
            # eq only works with 8 bits
            colfx.append(f"eq=saturation={more}" if k == 1 else
                         "lutyuv=" + ":".join(f"{c}='clip((val-512)*{more}+512,64,960)'" for c in "uv"))
            color_desc.append("faded colours")
    plan["color"] = color_desc
    if not strength or plan.get("zones"):
        # (with dark areas to lift, the colour fixes come first, so they can't darken the
        # lifted areas again)
        if colfx:
            pre.append("format=yuv420p10le" if a.get("bits", 8) > 8 else "format=yuv420p")
        pre += colfx
        colfx = []
    if plan["unblur"]:
        fix = unblur_filter(plan["unblur"])
        if a.get("area") and not args.stabilize:        # not across the border with black bars: it would glow in them
            x, y, cw, ch = a["area"]
            fix = (f"format=yuv444p10le,split[whole][part];[part]crop={cw}:{ch}:{x}:{y},{fix},format=yuv444p10le[clear];"
                   f"[whole][clear]overlay={x}:{y}:format=yuv444p10")
        pre.append(fix)
        plan["unblur_filter"] = fix
    pre.append("format=yuv420p10le" if a.get("bits", 8) > 8 else "format=yuv420p")
    plan["pre_filters"] = ",".join(pre)

    # --- finishing filters (after AI, on the final-size frames)
    post = ["scale=out_color_matrix=bt709:out_range=tv:flags=lanczos", "format=yuv444p"] + colfx
    if have_filter("deband") and not args.evidence:
        post.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    if getattr(args, "softer_colors", False):       # in 10 bits, so weak colours don't step
        post.append("format=yuv444p10le,lutyuv=" + ":".join(f"{c}='(val-512)*{SOFTER}+512'" for c in "uv"))
        color_desc.append("softer colours")
    if mix_wanted(plan, args):
        plan["mix"] = round(mix_share(plan) * args.ai_mix, 3)          # AI detail turned down: Rebuild's as well
        if args.sharpen == 0.3:
            args = argparse.Namespace(**{**vars(args), "sharpen": 0.0})    # Rebuild's half is crisp already
            plan["sharpen_alone"] = f"format=yuv444p16le,cas={0.3:.2f}" if have_filter("cas") else "unsharp=5:5:0.45"
    if args.sharpen > 0:
        # In 16 bits: cas rounds down, which in 8 bits took half a level of each, so 1 of light and 1.5 of red and blue
        post.append(f"format=yuv444p16le,cas={args.sharpen:.2f}" if have_filter("cas") else f"unsharp=5:5:{args.sharpen * 1.5:.2f}")
    if args.grain > 0:
        post.append(f"noise=c0s={args.grain:.0f}:c0f=t")
    post.append("format=yuv422p10le" if getattr(args, "prores", False) else "format=yuv420p")
    plan["post_filters"] = ",".join(post)
    if args.evidence:
        notes.append("evidence copy: no AI, no clean-up, no colour, brightness or audio enhancement")
        if a["hdr"] or a["interlaced"]:
            notes.append("evidence copy: the steps above for HDR or interlaced video are still needed for a "
                         "normal MP4, so keep the original file as the real evidence")

    # --- audio
    plan["audio"] = None
    if astreams and not args.no_audio:
        # The track the file marks as its main one (several may be marked)
        ast = next((s for s in astreams if (s.get("disposition") or {}).get("default")), astreams[0])
        try:
            low = float(ast.get("sample_rate") or 48000) < 16000
        except ValueError:
            low = False
        if args.keep_audio:
            plan["audio"] = {"index": ast["index"], "clean": False, "codec": ast.get("codec_name")}
            try:
                aligned = abs(float(ast["start_time"]) - float(vs["start_time"])) < 0.001
            except (KeyError, TypeError, ValueError):
                aligned = False
            plan["audio"]["bitrate"] = "128k" if ast.get("channels") == 1 else "192k"
            plan["audio"]["copy"] = (aligned and slow == 1 and not window["limited"] and window.get("v_lead", 0) < .001
                                      and (ast.get("codec_name") or "").lower() in COPY_AUDIO
                                      and not (ast.get("codec_name") == "mp3" and low))   # not allowed in an MP4
            if (ast.get("codec_name") or "").lower() not in COPY_AUDIO:
                notes.append(f"sound ({ast.get('codec_name')}) can't go into an MP4 as it is, so it is converted "
                             "to AAC: same sound, not the same file data")
            elif not plan["audio"]["copy"]:
                notes.append("sound converted to AAC for accurate timing, without cleaning")
        else:
            say("Measuring the sound…")
            # The whole video, like the picture, so a preview sounds like the full run will
            aa = analyse_audio(src, ast, whole)
            chain = ["highpass=f=40"]
            for f in aa["hum_harmonics"]:
                chain.append(f"bandreject=f={f}:width_type=q:w=25")
            nr = 0
            if aa["snr"] is not None and aa["noise_floor"] is not None and aa["noise_floor"] > -75:
                snr = aa["snr"]
                # Gentle: strong hiss removal makes voices sound watery
                nr = 15 if snr < 12 else 10 if snr < 20 else 6 if snr < 30 else 0
            if nr:
                nf = max(-80.0, min(-20.0, aa["noise_floor"]))
                chain.append(f"afftdn=nr={nr}:nf={nf:.0f}:tn=1")
            plan["audio"] = {"index": ast["index"], "clean": True, "chain": ",".join(chain),
                             "hum": aa["hum"], "nr": nr, "analysis": aa}
        if not plan["audio"].get("copy"):
            _, err = run(["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-map", f"0:{ast['index']}", "-t", "1", "-f", "null", "-"],
                         "Checking the sound", capture=True, check=False)
            if "decoder" in err.lower() and "not found" in err.lower() or "no decoder" in err.lower():
                raise Stop(f"This video's sound ({ast.get('codec_name') or 'unknown format'}) can't be read. "
                           "Set Audio to Mute (--no-audio) to export the picture.")
    plan["faces"] = bool(args.faces) and not args.no_faces
    # Keep older checkpoints on their original detector geometry across parts.
    if plan["faces"]:
        plan["eye_spacing"] = True
    # Cleaned of strong grain, the video's own detail is weak and the limit on the AI's holds back the right detail too.
    # Against the real picture: half free +0.8 dB (old film) and +0.9 (tape), a third free +0.2 in the dark
    if plan["worn"] and str(plan["ai_model"]).startswith("realesrgan"):
        plan["ai_share"] = 0.5 if a.get("grain", 0.0) >= GRAIN_FULL else 0.3
    # Everything else is put right against the video's own frame: 0.5 to 1.3 dB closer to the real picture, less flicker.
    # Kept in the plan, so that an export stopped in an older version goes on looking the same
    plan["worn_full"] = plan["worn"]         # Faster keeps the full upscaler here: up to 0.2 dB closer for a tenth more time
    plan["put_right"] = not plan["worn"] and str(plan["ai_model"]).startswith("realesrgan")
    # Even grain in well-lit video with bits to spare: part of it stays in the textured places, with the detail in it.
    # Faces 0.2 to 0.4 dB closer to the real ones, 720p 0.2 to 0.7, a little less flicker
    if (args.cleanup == "auto" and strength == 1.0 and model != "rebuild" and math.prod(plan["src_size"]) < HALF_CLEAN_PIXELS
            and (a.get("bpp") or 0) >= TEXTURE_BITS and a["noise"] >= TEXTURE_EVEN * a.get("grain", 0.0)
            and not (plan.get("tone") or plan.get("tone_phases") or plan.get("zones") or plan.get("shadow_grain"))):
        plan["texture"] = TEXTURE
    # Dark video without much noise: squeezing hides its noise from the measurement, and the brightening then showed it as
    # specks on skin and walls. The full clean-up where the picture is plain, the light one where it has texture: 40%
    # fewer specks, and up to 0.3 dB closer in dim clips, at most 0.1 further in finely detailed ones (the full one: 0.4)
    if plan["clean_night"] and math.prod(plan["src_size"]) < HALF_CLEAN_PIXELS:
        plan["texture"], plan["night_texture"] = TEXTURE, True
    # Grainy video is combined without asking: 0.2 to 0.5 dB closer to the real picture. Since 1.30 with Faster too: leaving
    # it out was what cost Faster its quality there (0.6 to 1.0 dB), and it is still done in half the time
    if getattr(args, "combine", plan.get("rough") or plan["worn"] or plan["blend_only"] or plan["clean_night"]) and combine_problem(plan) is None:
        plan["combine"] = True
        if max(a.get("grain", 0.0), a.get("dark_grain", 0.0)) >= GRAIN_LIGHT or plan["worn"] or plan.get("rough") or plan["blend_only"] or plan["clean_night"]:
            plan["combine_grain"] = max(0.3 if plan["clean_night"] else 0.0, a.get("grain", 0.0), a.get("dark_grain", 0.0))
    return plan


# ----------------------------------------------------------------- processing

def repeated_frames(src, window, plan, n_frames):
    """A '1' for every frame slot that only repeats the picture before it, a '0' for a
    real new picture; None if it can't be worked out exactly."""
    if not plan.get("slot_filters"):
        return None
    # Hash every plane at native resolution. A thumbnail loses small details
    # and a greyscale comparison cannot see changes in chroma.
    cmd = ["ffmpeg", "-v", "error", *seek_to(window["start"]), "-i", str(src)]
    if window["limited"]:
        cmd += ["-t", f"{window['dur']:.3f}"]
    cmd += ["-map", f"0:{plan['analysis']['video_index']}", "-vf", plan["slot_filters"], "-f", "framehash",
            "-hash", "sha256", "-"]
    log("\n$ " + " ".join(cmd))
    flags, prev = [], None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        for line in proc.stdout:
            if line.startswith(b"#"):
                continue
            cur = line.rsplit(b",", 1)[-1].strip()
            flags.append("1" if cur == prev else "0")
            prev = cur
        if proc.wait():
            return None
    if len(flags) != n_frames:
        log(f"repeated frames: counted {len(flags)} slots but the video has {n_frames}; not used")
        return None
    return "".join(flags)


def unsteadied(src, window, plan, prep):
    """A small copy of the video as it was filmed, picture for picture like `prep`. Steadying moves every picture a little
    differently, also those that only repeat the one before, and then nothing looks repeated any more."""
    small = Path(prep).parent / "filmed.mkv"
    w, h = plan["out_size"]
    k = min(1.0, 640 / max(w, h))
    w, h = (max(16, round(s * k / 16) * 16) for s in (w, h))
    cmd = ["ffmpeg", "-v", "error", "-y", *seek_to(window["start"]), "-i", str(src)]
    if window["limited"]:
        cmd += ["-t", f"{window['dur']:.3f}"]
    run([*cmd, "-map", f"0:{plan['analysis']['video_index']}", "-vf", f"{plan['slot_filters']},scale={w}:{h}:flags=area",
         "-fps_mode", "passthrough", "-an", "-c:v", "ffv1", small], "Looking for repeated frames", capture=True)
    return small


def near_repeats(prep, repeats, size):
    """`repeats` with a '1' as well for pictures that are the same but for traces of compression, as in film
    stored at 30 fps, which shows every fourth picture twice. Not one 16x16 patch may differ, and the video has to move
    clearly just before and after, so a slow pan, a fade or a still scene is never thinned out."""
    np = np_mod()
    w, h = size
    k = min(1.0, 640 / max(w, h))
    w, h = (max(16, round(s * k / 16) * 16) for s in (w, h))
    mean, patch, prev = [0.0], [0.0], None
    cmd = ["ffmpeg", "-v", "error", "-i", str(prep), "-vf", f"scale={w}:{h}:flags=area,format=yuv444p", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while len(raw := proc.stdout.read(w * h * 3)) == w * h * 3:
            cur = np.frombuffer(raw, np.uint8).reshape(3, h, w).astype(np.float32)
            if prev is not None:
                d = np.abs(cur - prev)
                mean.append(float(d[0].mean()))
                patch.append(float(d.reshape(3, h // 16, 16, w // 16, 16).mean((2, 4)).max()))
            prev = cur
        if proc.wait() or len(mean) != len(repeats):
            return repeats
    def same(i, limit):
        around = i - 1, i + 1
        return (2 <= i < len(mean) - 1 and all(repeats[j] == "0" for j in (*around, i)) and patch[i] < limit and mean[i] < 0.6
                and min(mean[j] for j in around) > 4 * mean[i] and min(patch[j] for j in around) > max(8, 4 * patch[i]))
    flags = list(repeats)
    for i in range(len(flags)):
        # Every fifth picture is film stored at 30 fps. Where that rhythm shows, stronger traces of compression may differ too.
        if same(i, 2.5) or same(i, 6) and (same(i - 5, 6) or same(i + 5, 6)):
            flags[i] = "1"
    return "".join(flags)


SLOW_RATE = 20, 25      # up to this many real pictures a second, in a file of at least this many


def stored_doubled(prep, repeats, size, base):
    """Slow video (15 or 10 pictures a second, as webcams and dark phones record) in a file of 25 frames a second or more,
    each picture stored two, three or four times. `repeats` with a '1' for each copy, or None. An exact copy is known already;
    compressed again, the copies differ by a trace, up to a sixth of what a new picture brings. Cartoons keep their rhythm:
    where nothing moves, a new drawing is the same as the last, while a new recording differs everywhere."""
    if base < SLOW_RATE[1] or len(repeats) < 12:
        return None
    np = np_mod()
    w, h = size
    k = min(1.0, 640 / max(w, h))
    w, h = (max(16, round(s * k / 16) * 16) for s in (w, h))
    mean, patch, calm, prev = [0.0], [0.0], [0.0], None
    cmd = ["ffmpeg", "-v", "error", "-i", str(prep), "-vf", f"scale={w}:{h}:flags=area,format=gray", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while len(raw := proc.stdout.read(w * h)) == w * h:
            cur = np.frombuffer(raw, np.uint8).reshape(h, w).astype(np.int16)
            if prev is not None:
                d = np.abs(cur - prev).astype(np.float32).reshape(h // 8, 8, w // 8, 8).mean((1, 3))
                mean.append(float(d.mean()))
                patch.append(float(d.max()))
                calm.append(float(np.percentile(d, 25)))
            prev = cur
        if proc.wait() or len(mean) != len(repeats):
            return None
    mean, patch, calm = np.array(mean), np.array(patch), np.array(calm)
    n, copy, moving = len(mean), np.zeros(len(mean), bool), np.zeros(len(mean), bool)
    for i in range(1, n):
        at = slice(max(1, i - 8), i + 9)       # at least three new pictures, also when each is stored four times
        usual = np.percentile(mean[at], 86)
        moving[i] = usual > 1
        copy[i] = moving[i] and mean[i] < 0.3 * usual and patch[i] < 0.4 * np.percentile(patch[at], 86)
    real = [i for i in range(n) if not copy[i]]
    steps = [(a, b) for a, b in zip(real, real[1:]) if moving[a + 1:b + 1].all()]
    found = set()
    for every in (2, 3, 4):
        if base / every > SLOW_RATE[0]:
            continue
        # Stretch by stretch: a phone slows down only while the scene is dark. Nine steps in a row, one of them may differ
        right = [b - a == every for a, b in steps]
        size = min(9, len(steps))
        held = [k for k in range(len(steps) - size + 1) if size >= 4 and sum(right[k:k + size]) >= size - (size >= 7)
                and steps[k + size - 1][1] - steps[k][0] <= every * size + 4]
        inside = sorted({x for k in held for x in range(k, k + size) if right[x]})
        for first in [x for x in inside if x - 1 not in inside and x - 2 not in inside]:
            last = first
            while last + 1 in inside or last + 2 in inside:
                last += 1
            run = [steps[x] for x in range(first, last + 1) if x in inside]
            if float(np.median(calm[[b for a, b in run]])) >= 0.15:
                found |= {i for a, b in run for i in range(a + 1, b)}
                tail = [i for i in range(run[-1][1] + 1, n) if copy[i]]         # the copies after the very last picture
                if run[-1][1] == real[-1]:
                    found |= set(tail)
    if not found:
        return None
    return "".join("1" if i in found or repeats[i] == "1" else "0" for i in range(n))


def frozen_frames(prep, repeats, size):
    """The places where a recorder saved the old picture again because it lost the new one. A real new picture brings new
    noise and movement; this one brings only traces of compression, and after it the movement jumps by the steps that are
    missing. Film pictures and drawings shown twice come in a steady rhythm or go on without a jump, and a still scene
    has no movement to miss: those are left alone, and so is everything in doubt."""
    np = np_mod()
    import cv2
    w, h = size
    k = min(1.0, 640 / max(w, h))
    w, h = (max(16, round(s * k / 16) * 16) for s in (w, h))
    n = len(repeats)

    def pictures():
        cmd = ["ffmpeg", "-v", "error", "-i", str(prep), "-vf", f"scale={w}:{h}:flags=area,format=gray", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            while len(raw := proc.stdout.read(w * h)) == w * h:
                yield np.frombuffer(raw, np.uint8).reshape(h, w)
            proc.wait()
    mean, patch, prev = [0.0], [0.0], None
    for cur in pictures():
        if prev is not None:
            d = cv2.absdiff(cur, prev).astype(np.float32)
            mean.append(float(d.mean()))
            patch.append(float(d.reshape(h // 8, 8, w // 8, 8).mean((1, 3)).max()))
        prev = cur
    if len(mean) != n:
        return set()
    known = [r == "1" for r in repeats]
    # Another scene says nothing about this one, and across a cut there is nothing to fill
    cuts = {i for i in range(1, n) if mean[i] > 10 and mean[i] > 4 * np.median(mean[max(1, i - 6):i] + mean[i + 1:i + 7] or [0.0])}
    scene = np.cumsum([i in cuts for i in range(n)])
    still, likely, weaker = set(), set(), set()
    for i in range(1, n):
        near = [j for j in range(max(1, i - 6), min(n, i + 7)) if j != i and not known[j] and j not in cuts and scene[j] == scene[i]]
        if not known[i] and len(near) >= 4:
            # Strong compression changes a copy more, but nowhere as much as something that moves
            whole, place = (x[i] / max(float(np.percentile([x[j] for j in near], 75)), 1e-3) for x in (mean, patch))
            if whole < 0.15 and place < 0.4:
                still.add(i)
            elif whole < 0.5 and place < 0.35:
                weaker.add(i)
                if whole < 0.45 and place < 0.2 and mean[i] < 0.9 and patch[i] < 10:        # traces, not slower movement
                    likely.add(i)
    alike = still | weaker | {i for i in range(n) if known[i]}
    likely = {i for i in likely if not any(             # one in every so many, with new pictures in between: a film
        {i + a * every, i + b * every} <= alike and not alike & {i + s for s in range(1 - every, every) if s}
        for every in range(3, 7) for a, b in ((-1, 1), (1, 2), (-1, -2)))}
    # Apart, so that a doubtful picture never makes the clear ones look like the rhythm of a film
    found = lost_among(still, known, cuts, scene, pictures)
    return found | lost_among(still | likely, known, cuts, scene, pictures) if likely else found


def lost_among(still, known, cuts, scene, pictures):
    """Which of these unchanged pictures stand where a new one was lost: see frozen_frames."""
    if not still:
        return set()
    np = np_mod()
    import cv2
    n = len(known)
    same = [known[i] or i in still for i in range(n)]
    real = [i for i in range(n) if not same[i]]
    runs = [(a, b) for a, b in zip(real, real[1:]) if b - a > 1 and scene[a] == scene[b] and any(i in still for i in range(a + 1, b))]

    def rhythm(at):
        """Every second to sixth picture shown again, for a while: film or drawings, not a loss."""
        for every in range(3, 7):               # three in a row at the same distance, and nothing in between
            for first in (at - 2 * every, at - every, at):
                if first > 0 and first + 2 * every < n - 1 and all(
                        same[i] == ((i - first) % every == 0) for i in range(first - 1, first + 2 * every + 2)):
                    return True
        return any(sum(same[i] for i in places) >= 0.7 * len(places) for every in range(2, 7)
                   if len(places := [i for i in range(at - 6 * every, at + 6 * every + 1, every) if 0 < i < n and i != at]) >= 4)
    steady = {(a, b) for a, b in runs if any(rhythm(i) for i in range(a + 1, b))}
    # How far things move from one real picture to the next, only around those places
    pairs = {(a, b) for x, y in runs for a, b in zip(real, real[1:])
             if abs(b - y) <= 8 and scene[a] == scene[b] == scene[y] and (b - a == 1 or b == y)}
    ends = {b: a for a, b in pairs}
    flow, held, moved = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST), {}, {}
    wanted = {i for pair in pairs for i in pair}
    for i, cur in enumerate(pictures() if runs else ()):
        if i not in wanted:
            continue
        held[i] = cv2.resize(cv2.GaussianBlur(cur, (0, 0), 2.5), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        if i in ends:
            a, b = held[ends[i]], held[i]
            gain = min(max(200 / max(float(np.percentile(a, 99)), 1.0), 1.0), 8.0)        # dark video moves just as far
            v = flow.calc(*(np.clip(z * gain, 0, 255).astype(np.uint8) for z in (a, b)), None)
            moved[i] = float(np.percentile(np.hypot(v[..., 0], v[..., 1]), 90))
        for j in [j for j in held if j < i - 40]:
            del held[j]
    lost, jumps = set(), {}
    for a, b in runs:
        step = [moved[y] for x, y in pairs if y - x == 1 and abs(y - b) <= 8 and scene[y] == scene[b] and y in moved]
        usual = float(np.median(step)) if len(step) >= 3 else 0.0
        jumps[a, b] = moved.get(b, 0.0) / usual if usual > 0.3 else 0.0
        if (a, b) not in steady and jumps[a, b] > 1.4:
            lost |= {i for i in range(a + 1, b) if i in still}
    # A recorder can also lose every sixth picture. In film shown in such a rhythm the movement just goes on; here it
    # jumps, nearly every time: one jump alone could be a movement that gets faster
    for a, b in steady:
        near = [jumps[r] for r in steady if abs(r[1] - b) <= 40 and scene[r[1]] == scene[b]]
        if jumps[a, b] > 1.4 and len(near) >= 4 and sum(j > 1.6 for j in near) >= 0.8 * len(near):
            lost |= {i for i in range(a + 1, b) if i in still}
    return lost


def chapter_file(info, start, length, slow, path):
    """The source's chapters at their times in the result, or None if none is left."""
    lines = [";FFMETADATA1"]
    for c in info.get("chapters") or []:
        t0, t1 = ((float(c[k]) - start) * slow for k in ("start_time", "end_time"))
        t0, t1 = max(0.0, t0), min(length, t1)
        if t1 - t0 > 0.01:
            title = re.sub(r"([=;#\\\n])", r"\\\1", (c.get("tags") or {}).get("title", ""))
            lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(t0 * 1000)}", f"END={round(t1 * 1000)}", f"title={title}"]
    if len(lines) == 1:
        return None
    path.write_text("\n".join(lines) + "\n")
    return path


def slices(w, h):
    """Four slices help the speed, but ffv1 can't cut a side of 4n+3 pixels that way."""
    return [] if w % 4 == 3 or h % 4 == 3 else ["-slices", "4"]


def held_gaps(np, pictures, repeats):
    """Which gaps not to fill, as the places where the next picture starts. A camera that skips frames shows
    moving things on both sides of the gap. A clock, a slide or a screen recording stands still, and then
    another picture is simply there: anything in between would never have existed.
    pictures: small grey frames, one per slot."""
    real = [i for i, r in enumerate(repeats) if i == 0 or r == "0"]
    signed = [pictures[b] - pictures[a] for a, b in zip(real, real[1:])]
    change = [np.abs(c) for c in signed]
    size = [float(c.mean()) for c in change]
    spreads = [float((c > 1.5).mean()) for c in change]      # the part of the picture that is different
    held = []

    def wide(c):
        """The clearly changed places with a rim of one, so a digit counts as one place however it changes."""
        m = np.pad(c > max(4, 6 * float(np.median(c))), 1)        # the middle value is what noise alone does
        return (m[:-2, 1:-1] | m[2:, 1:-1] | m[1:-1, 1:-1]) | (m[1:-1, :-2] | m[1:-1, 2:]) | (m[:-2, :-2] | m[2:, 2:] | m[:-2, 2:] | m[2:, :-2])

    def travels(j):
        """Whether something small moves here: the changes shift steadily across the picture, and as much is
        uncovered behind it as is covered ahead. A clock changes on the spot, and typed text only adds."""
        rows, cols = np.indices(change[0].shape)
        for reach in (3, 6):        # the longer look is for slow movement, which shows only over more pictures
            near = [n for n in range(max(0, j - reach), min(len(change), j + reach + 1)) if spreads[n] > 0]
            if j not in near or len(near) < reach:
                continue
            weight = [change[n] * (change[n] > 1.5) for n in near]
            place = np.array([[(w * cols).sum(), (w * rows).sum()] / w.sum() for w in weight])
            when = np.array([real[n] + real[n + 1] for n in near], float) / 2
            when -= when.mean()
            place -= place.mean(0)
            speed = when @ place / (when @ when)
            steady = 1 - ((place - np.outer(when, speed)) ** 2).sum() / max((place ** 2).sum(), 1e-9)
            added = np.median([abs((signed[n] * (change[n] > 1.5)).sum()) / w.sum() for n, w in zip(near, weight)])
            if np.hypot(*speed) * np.ptp(when) > 0.5 and steady > (0.9 if reach == 3 else 0.8) and added < 0.5:
                return True
            # Several things that move each their own way: together they keep reaching new places
            spots = [wide(change[n]) for n in near]
            if added < 0.5 and np.any(spots, axis=0).sum() > 1.6 * np.median([s.sum() for s in spots]) > 0:
                return True
        return False
    for j, (a, b) in enumerate(zip(real, real[1:])):
        gap = b - a
        if gap < 2:
            continue
        # How much the picture changes per frame just before and after the gap
        near = [size[n] / (real[n + 1] - real[n]) for n in (j - 1, j + 1) if 0 <= n < len(size)]
        lone = size[j] > 6 * gap * max(near, default=0) and size[j] > 0.05
        if lone or (spreads[j] < 0.15 and not travels(j)):
            held.append(b)
    return held


def small_pictures(prep, w=64, h=36):
    np = np_mod()
    small = Path(prep).parent / "gaps.gray"
    try:
        run(["ffmpeg", "-v", "error", "-y", "-i", prep, "-vf", f"scale={w}:{h}:flags=area,format=gray", "-fps_mode", "passthrough",
             "-f", "rawvideo", small], "Checking the gaps", capture=True)
        data = np.fromfile(small, np.uint8)
    finally:
        small.unlink(missing_ok=True)
    return data[:len(data) // (w * h) * w * h].reshape(-1, h, w).astype(np.float32)


FLICKER = (0.0035, 0.007)     # how surely the light goes up and down again from frame to frame: below, nothing is done; above, all of it
# Lamps that flicker and the dark bands phones record under them: 0.0071 and up (8 clips). 205 others, also strongly shaken ones: 0.0013 at most.


def light_track(pictures, scale=1.0):
    """The light of each frame, or None if it doesn't flicker: (logarithm of what to multiply every strip by, the strips' side).
    A lamp changes a whole strip of the picture alike, also under things that move, so the middle change of a strip counts."""
    np = np_mod()
    n = len(pictures)
    if n < 8:
        return None
    best = None
    for side in (1, 2):              # strips across, and down: phones held upright turn the bands
        strips = pictures.shape[side]
        step, rough = np.zeros((2, n, strips), np.float32)
        light = None
        for i in range(n):           # one at a time: an hour has 100,000
            was, light = light, np.log((pictures[i] if side == 1 else pictures[i].T) * scale + 4.0)
            if was is None:
                continue
            change = light - was
            step[i] = np.median(change, 1)
            rough[i] = np.median(np.abs(change - step[i][:, None]), 1)
        cut = np.abs(np.median(step, 1)) > 0.7                      # another scene, or a flash: starts anew
        if cut.sum() > max(3, 0.05 * n):
            return None                                             # flashing on purpose
        step[cut] = 0
        track = np.cumsum(step, 0)
        there = np.zeros((n, strips), np.float32)
        # Up and down again. Movement that comes in uneven steps goes one way,
        # and a shaking camera changes a strip unevenly
        sure = np.sign(step) * np.maximum(np.abs(step) - rough, 0)
        there[1:-1] = np.sqrt(np.maximum(-sure[1:-1] * sure[2:], 0))
        there[0], there[-1] = there[1], there[-2]
        if best is None or there.mean() > best[1].mean() * 1.3:
            best = track, there, side, np.cumsum(cut)
    track, there, side, scene = best
    # Only the parts of the video where it goes on for a second or so, and in most strips
    usual = np.array([np.percentile(there[max(0, i - 12):i + 13].mean(0), 30) for i in range(n)])
    share = np.clip((usual - FLICKER[0]) / (FLICKER[1] - FLICKER[0]), 0, 1)
    if not share.any():
        return None
    at = np.arange(n)
    even = np.empty_like(track)
    for i in range(n):               # a straight line through the frames around it, so fades and slow changes stay
        near = np.flatnonzero((np.abs(at - i) <= 12) & (scene == scene[i]))
        x, weight = (near - i).astype(np.float32), np.exp(-0.5 * ((near - i) / 4.0) ** 2)
        a, b, c = weight.sum(), (weight * x).sum(), (weight * x * x).sum()
        weight = weight * (c - b * x) / (a * c - b * b) if a * c - b * b > 1e-3 * a * a else weight / a
        even[i] = weight @ track[near]
    gain = np.clip(even - track, -0.7, 0.7) * share[:, None]
    smooth = np.pad(gain, ((0, 0), (1, 1)), "edge")
    return (smooth[:, :-2] + 2 * smooth[:, 1:-1] + smooth[:, 2:]) / 4, side


def even_light(prep, size, fps, matrix_range, n_frames):
    """Take the flicker of a lamp out of the lossless copy, before anything compares its frames. Returns whether there was any."""
    np = np_mod()
    import cv2
    w, h = size
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(prep), "-vf", "scale=32:24:flags=area,format=gray16le", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    pictures = np.frombuffer(raw[:len(raw) // 1536 * 1536], np.uint16).reshape(-1, 24, 32)
    found = light_track(pictures, 1 / 257) if len(pictures) == n_frames else None
    free = free_space(prep.parent)
    if found is None or free is not None and free < 2 * prep.stat().st_size + 1e9:
        return False
    gains, side = found
    dest = prep.with_name("prep_even.mkv")
    cw, ch = (w + 1) // 2, (h + 1) // 2
    sizes = [(h, w), (ch, cw), (ch, cw)]
    length = 2 * sum(math.prod(s) for s in sizes)
    black = 64 if matrix_range == "tv" else 0
    same = f"scale=in_range={matrix_range}:out_range={matrix_range},format=yuv420p10le"
    read = ["ffmpeg", "-v", "error", "-i", str(prep), "-vf", same, "-f", "rawvideo", "-"]
    write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{w}x{h}", "-r", str(fps),
             "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", *slices(*size), str(dest)]
    log("\n$ " + " ".join(read) + " | even light | " + " ".join(write))
    done = 0
    try:
        with (open(LOG or os.devnull, "a") as lf, subprocess.Popen(read, stdout=subprocess.PIPE, stderr=lf, stdin=subprocess.DEVNULL) as source,
              subprocess.Popen(write, stdin=subprocess.PIPE, stderr=lf) as sink):
            while len(data := source.stdout.read(length)) == length:
                gain = gains[done] if done < len(gains) else gains[-1]
                if np.abs(gain).max() > 0.002:
                    planes, at = [], 0
                    for k, (ph, pw) in enumerate(sizes):
                        plane = np.frombuffer(data, np.uint16, ph * pw, at).reshape(ph, pw).astype(np.float32)
                        at += 2 * ph * pw
                        strip = np.exp(gain).astype(np.float32)
                        strip = cv2.resize(strip[:, None] if side == 1 else strip[None], (1, ph) if side == 1 else (pw, 1), interpolation=cv2.INTER_LINEAR)
                        zero = 512 if k else black
                        planes.append(np.clip((plane - zero) * strip + zero + 0.5, 0, 1023).astype(np.uint16).tobytes())
                    data = b"".join(planes)
                sink.stdin.write(data)
                done += 1
            sink.stdin.close()
        if source.returncode or sink.returncode or done != n_frames:
            raise OSError("the evened copy is not complete")
        os.replace(dest, prep)
    except OSError as e:
        log(f"light not evened: {e}")
        return False
    finally:
        dest.unlink(missing_ok=True)
    return True


def compact_frames(d, keep):
    """Keep only the frames at the given 0-based places and number them 1, 2, 3…"""
    files = frame_files(d)
    keep_set = set(keep)
    for i, f in enumerate(files):
        if i not in keep_set:
            f.unlink()
    for j, i in enumerate(keep, 1):
        files[i].rename(d / f"{j:08d}.png")


def expand_frames(d, pos, total):
    """The opposite of compact_frames: fill every slot again, repeating the last picture."""
    files = frame_files(d)
    full = d.with_name(d.name + "_full")
    shutil.rmtree(full, ignore_errors=True)
    full.mkdir()
    j = 0
    for slot in range(total):
        while j + 1 < len(pos) and pos[j + 1] <= slot:
            j += 1
        link_or_copy(files[j], full / f"{slot + 1:08d}.png")
    return full


def can_steady(size):
    """Whether this Mac has Apple's noise filter for this picture size."""
    try:
        return STEADY_BIN.exists() and subprocess.run([str(STEADY_BIN), "check", *map(str, size)], timeout=60, stdin=subprocess.DEVNULL,
                                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class SteadyStopped(Exception):
    """Apple's noise filter gave up; the frames can still be combined without it."""


def combine_frames(prep, dest, size, fps, matrix_range, n_frames, repeats, steady=False, grain=0.0, area=None, calm=False, dark=False, leave=()):
    """Combine frames: the lossless copy again, each frame averaged with its neighbours (combine.py).
    steady: then through Apple's noise filter, which takes out more of the flicker.
    area: (x, y, w, h) of the picture between black bars. Only that is combined: what is usual in a frame is read from
    its middle value, and bars pulled that to zero, so with a quarter of bars most of the gain was lost."""
    import combine
    np = np_mod()
    w, h = size
    cw, ch = (w + 1) // 2, (h + 1) // 2
    sizes = [(h, w), (ch, cw), (ch, cw)]
    length = 2 * sum(math.prod(s) for s in sizes)
    inner = None
    if area:
        x0, y0, x1, y1 = (area[0] + 1) // 2 * 2, (area[1] + 1) // 2 * 2, (area[0] + area[2]) // 2 * 2, (area[1] + area[3]) // 2 * 2
        if x1 - x0 >= 32 and y1 - y0 >= 32:
            inner = [(slice(y0 // k, y1 // k), slice(x0 // k, x1 // k)) for k in (1, 2, 2)]
    whole = collections.deque()         # frames as they were, for the bars
    # Only the bit depth changes, so name the same range on both sides
    same = f"scale=in_range={matrix_range}:out_range={matrix_range},format=yuv420p10le"
    read = ["ffmpeg", "-v", "error", "-i", str(prep), "-vf", same, "-f", "rawvideo", "-"]
    write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{w}x{h}", "-r", str(fps),
             "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", *slices(*size), str(dest)]
    again = dest.with_suffix(".repeats")
    if steady:
        again.write_text(repeats or "")
    between = [str(STEADY_BIN), str(w), str(h), "0.5", matrix_range, str(again)]
    log("\n$ " + " ".join(read) + " | combine | " + (" ".join(between) + " | " if steady else "") + " ".join(write))
    started = time.monotonic()
    with open(LOG, "a") as lf, contextlib.ExitStack() as programs:
        source = programs.enter_context(subprocess.Popen(read, stdout=subprocess.PIPE, stderr=lf, stdin=subprocess.DEVNULL))
        if steady:
            target = programs.enter_context(subprocess.Popen(between, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf))
            saving = programs.enter_context(subprocess.Popen(write, stdin=target.stdout, stdout=lf, stderr=lf))
            target.stdout.close()        # or the filter would never hear that saving stopped
        else:
            target = saving = programs.enter_context(subprocess.Popen(write, stdin=subprocess.PIPE, stdout=lf, stderr=lf))

        def frames():
            while data := source.stdout.read(length):
                if len(data) != length:
                    raise Stop("Combining frames stopped early.")
                values, at, planes = np.frombuffer(data, "<u2"), 0, []
                for s in sizes:
                    planes.append(values[at:at + math.prod(s)].reshape(s).astype(np.float32) / 4)
                    at += math.prod(s)
                if inner:
                    whole.append(planes)
                    planes = [p[i].copy() for p, i in zip(planes, inner)]
                yield planes
        done = 0
        try:
            for planes in combine.stream(frames(), repeats, grain, calm, dark, leave):
                if inner:
                    mixed, planes = planes, whole.popleft()
                    for p, i, m in zip(planes, inner, mixed):
                        p[i] = m
                for p in planes:
                    target.stdin.write(np.clip(p * 4 + 0.5, 0, 1023).astype("<u2").tobytes())
                done += 1
                if done % 25 == 0 or done == n_frames:
                    print(f"\r      combining: frame {done}/{n_frames}   ", end="", flush=True)
            target.stdin.close()
        except BaseException as exc:
            source.kill()
            gave_up = isinstance(exc, BrokenPipeError) and steady and target.wait() not in (0, 4)    # 4: saving failed
            target.kill()
            saving.kill()
            try:
                target.stdin.close()         # or leaving this block raises again and hides the reason
            except BrokenPipeError:
                pass
            if gave_up:
                raise SteadyStopped from exc
            if isinstance(exc, BrokenPipeError):
                raise Stop("Could not save the combined frames. The disk may be full.") from exc
            raise
        finally:
            print(flush=True)
            again.unlink(missing_ok=True)
        if steady and target.wait() not in (0, 4):
            raise SteadyStopped
        if source.wait() or target.wait() or saving.wait() or done != n_frames:
            raise Stop(f"Combining frames stopped early ({done} of {n_frames} frames). Details are in {LOG}.")
    log(f"combined {done} frames in {time.monotonic() - started:.1f} s")


def rebuild_problem():
    """Why Rebuild can't run on this Mac, or None if it can."""
    missing = [n for n in ("wan.safetensors", "flash.safetensors") if not (REBUILD_WEIGHTS / n).is_file()]
    if missing:
        return (f"Rebuild needs its AI files (10 GB), and {' and '.join(missing)} can't be found in {REBUILD_WEIGHTS}.\n"
                "Choose another Upscaling setting, or run install.sh --rebuild to download them.")
    try:
        memory = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return "Rebuild only works on a Mac with an Apple chip. Choose another Upscaling setting."
    if memory < REBUILD_MEMORY:
        return f"Rebuild needs a Mac with 24 GB of memory. This one has {memory / 2**30:.0f} GB. Choose another Upscaling setting."
    return None


def mix_wanted(plan, args):
    """Small, grainy or night video gets a share of Rebuild's picture mixed in. The two make different mistakes, so the mix
    is closer to the real picture than either: 0.5 dB on small old, tape and night clips, with eyes, teeth and hair back
    that the clean-up wipes. At 640x360 and up the numbers hardly change (0.04 dB against sharp originals), but faces do
    to the eye. At 1280x720 it is less visible and took over 3 times as long, so it stops before that. Rebuild works
    from a small picture here, which was as good in the mix: an export takes about 3 times as long and not ten."""
    tones = [p["tone"] for p in plan.get("tone_phases") or [plan]]
    # Night: brightening shows what the clean-up smeared, also where compression has wiped the grain. At dusk it gained nothing.
    dark = (plan.get("cleanup") or {}).get("strength") and any(t and t["mid_before"] < NIGHT for t in tones)
    return bool(args.model == "auto" and (plan["worn"] or dark) and str(plan["ai_model"]).startswith("realesrgan") and args.cleanup == "auto"
                and not args.evidence and not args.ai_free and args.ai_mix > 0 and math.prod(plan["src_size"]) <= MIX_PIXELS and rebuild_problem() is None)


def mix_share(plan):
    """Half at 320x180, a third from 640x360 up, and in between by the number of pixels. The larger the video, the more
    of its own detail is real: there a third came 0.15 dB closer than half on 13 of 13 old, tape and night clips, and
    0.1 to 0.25 dB on faces, with fewer lines made up (eyes on sunglasses). On tiny video half stays 0.05 dB closer."""
    (most, small), (least, large) = MIX
    return most + (least - most) * min(max((math.prod(plan["src_size"]) - small) / (large - small), 0.0), 1.0)


def mix_feed(plan):
    """How large a picture Rebuild gets for the mix: half the width and height is enough."""
    import rebuild
    return rebuild.feed_size(*plan["src_size"], *plan["out_size"], most=max(320 * 180, math.prod(plan["src_size"]) / 4))


def mix_frames(sized, made, share, pos=None, slots=None, own=()):
    """Blend Rebuild's frames into the finished ones, in place. pos: the slots kept when repeated frames were left out.
    slots: the slot of each of Rebuild's frames, when it made only some. own: slots that stay as they are."""
    import cv2
    ours, theirs = frame_files(sized), frame_files(made)
    if slots is not None:
        at = list(range(len(ours))) if pos is None else pos
        if len(theirs) != len(slots) or len(at) != len(ours):
            raise Stop(f"The two pictures to mix have {len(ours)} and {len(theirs)} frames. The finished parts are kept.")
        theirs = dict(zip(slots, theirs))
        pairs = [(f, theirs[i]) for f, i in zip(ours, at) if i in theirs and i not in own]
        ours, theirs = [f for f, _ in pairs], [f for _, f in pairs]
    elif pos is not None:
        theirs = [theirs[i] for i in pos]
    if len(ours) != len(theirs):
        raise Stop(f"The two pictures to mix have {len(ours)} and {len(theirs)} frames. The finished parts are kept.")

    def one(pair):
        a, b = (cv2.imread(str(f)) for f in pair)
        if a is None or b is None or a.shape != b.shape:
            raise Stop(f"Could not read frame {pair[0].name} for mixing. The finished parts are kept.")
        part = pair[0].with_suffix(".part.png")
        if not cv2.imwrite(str(part), cv2.addWeighted(a, 1 - share, b, share, 0), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise Stop(f"Could not write frame {pair[0].name}. The disk may be full. The finished parts are kept.")
        os.replace(part, pair[0])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, zip(ours, theirs)))


def upscale_rebuild(indir, outdir, plan, first, stretches, images, mix=1.0, needed=True):
    """Rebuild: key frames by a large AI, every frame by a small one. Makes frames of the final size.
    needed: stop the export if it can't be done. Otherwise returns False."""
    n = sum(hi - lo for *_, lo, hi in stretches)
    job = json.dumps({"weights": str(REBUILD_WEIGHTS), "first": first, "stretches": stretches,
                      "feed": plan["feed"], "size": plan["out_size"], "mix": mix, "rough": bool(plan.get("rough"))})
    for attempt in (1, 2):
        shutil.rmtree(outdir, ignore_errors=True)
        outdir.mkdir(parents=True)
        log(f"\nrebuild {indir} {outdir} {job}")
        with open(LOG, "a") as lf:
            if images.run("rebuild", [str(indir), str(outdir), job], lf, outdir, n):
                return True
        if not needed and attempt == 2:
            return False
        if attempt == 1:
            say("      Rebuild had a problem. Trying this part once more…")
    raise Stop(f"Rebuild failed. The finished parts are kept, so you can continue later.\n"
               f"Close other large apps first: it needs up to 16 GB of memory. Details are in {LOG}.")


def scene_cuts(prep, fps, n_frames):
    """Frames that start a new scene. ffmpeg's score depends on brightness, so a cut between two dark
    scenes stays under the fixed limit, and the in-between frame melted them together. A weaker jump
    also counts if it stands out from the frames around it and the picture really is another one. Noise
    hides such a jump from ffmpeg, but not from tiny averaged pictures."""
    import numpy as np
    w, h = 32, 18
    small = Path(prep).parent / "cuts.gray"
    try:
        out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", prep, "-filter_complex",
                        "[0:v]split[a][b];[a]scale=256:-2,select='gte(scene,0)',metadata=print,nullsink;"
                        f"[b]scale={w}:{h}:flags=area,format=gray16le[small]",
                        "-map", "[small]", "-fps_mode", "passthrough", "-f", "rawvideo", small],
                       "Finding scene changes", capture=True)
        pictures = np.fromfile(small, "<u2")
    finally:
        small.unlink(missing_ok=True)
    found = re.findall(r"pts_time:([\d.]+)\s.*?scene_score=([\d.]+)", out + err, re.S)
    index = [int(round(float(t) * float(fps))) for t, _ in found]
    score = np.array([float(s) for _, s in found])
    pictures = pictures[:len(pictures) // (w * h) * w * h].reshape(-1, w * h).astype(np.float32) / 256
    shapes = pictures - pictures.mean(axis=1, keepdims=True)
    moved = np.zeros(len(shapes))
    moved[1:] = abs(np.diff(shapes, axis=0)).mean(axis=1)
    cuts = set()
    for k, i in enumerate(index):
        if not 0 < i < n_frames:
            continue
        cut = score[k] > 0.32
        if not cut and score[k] > 0.015 and k and len(pictures) == len(score):
            around = [*range(max(1, k - 4), k), *range(k + 1, min(k + 5, len(score)))]
            near = max((score[j] for j in around), default=1.0)
            calm = max((moved[j] for j in around), default=1000.0)
            lone = moved[k] / max(calm, 0.02) if moved[k] > 0.4 else 0
            if score[k] > 2 * near or lone > 3.6:
                # The more the two pictures have in common, the more the jump has to stand out. Looser
                # limits found a few more real cuts, but also "found" some in fast pans.
                match, changed = picture_match(np, pictures[k - 1], pictures[k])
                cut = changed > 0.5 and (match < 0.2 or match < 0.5 and (score[k] > 3 * near or lone > 6)
                                         or match < 0.7 and lone > 7.5 or match < 0.85 and score[k] > 20 * near)
        if cut:
            cuts.add(i)
    return sorted(cuts)


def picture_match(np, a, b):
    """How alike two small pictures are at any brightness (1 the same, around 0 unrelated), and the share
    of the picture that changed: a small thing moving over a plain background isn't a new scene."""
    a, b = a - a.mean(), b - b.mean()
    size = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if size < 1e-6:
        return 1.0, 0.0
    return float((a * b).sum()) / size, float((abs(a - b) > 0.25 * max(a.std(), b.std())).mean())


def frame_count(path):
    out = run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
               "stream=nb_read_packets", "-of", "csv=p=0", path], "Counting frames")
    try:
        return int(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise Stop("Could not count the frames of the cleaned-up video.")


def chunk_list(n, fps, ratio, cuts, seconds, repeats=None):
    q = Fraction(ratio).denominator
    L = max(q, int(float(fps) * seconds) // q * q)
    chunks = []
    cutset = set(cuts)
    a = 0
    while a < n:
        b = min(a + L, n)
        if repeats:
            # Start the next part on a real picture, not on one the camera only repeated,
            # so the in-between frames across the join come from the right two pictures
            c = b
            while c < n and repeats[c] == "1" and c - b < L:
                c += q
            if c < n and repeats[c] == "0":
                b = c
            b = min(b, n)
        inner = [c - a for c in cuts if a < c < b]
        overlap = b < n and b not in cutset
        chunks.append({"start": a, "end": b, "cuts": inner, "overlap": overlap, "starts_at_cut": a in cutset})
        a = b
    return chunks


def picture_window(area, src, out, edge=16):
    """The part of the frame worth the AI's time when the picture has black bars: (x, y, w, h) in the source and
    the same in the result, or None. Even pixels on both sides, to within 0.16 of a pixel (854 made 1920 never
    fits exactly), so nothing shifts; a little of the bars stays in, so the AI sees the edge it always saw."""
    found = []
    for lo, length, n, N in ((area[0], area[2], src[0], out[0]), (area[1], area[3], src[1], out[1])):
        unit = Fraction(N, n)
        fits = [v for v in (*range(0, n, 2), n) if v in (0, n) or abs(v * unit - 2 * round(v * unit / 2)) <= Fraction(16, 100)]
        a = max(v for v in fits if v <= max(0, lo - edge))
        b = min(v for v in fits if v >= min(n, lo + length + edge))
        found.append((a, b - a, round(a * unit), round(b * unit) - round(a * unit)))
    (x, w, X, W), (y, h, Y, H) = found
    return None if w * h > 0.92 * src[0] * src[1] else [[x, y, w, h], [X, Y, W, H]]


def bars_to_skip(plan, args):
    """picture_window for this job, if there are bars and an AI step to spare them."""
    area = plan["analysis"].get("area")
    if not area or args.evidence or not (plan["ai_model"] or plan["faces"] or (plan.get("cleanup") or {}).get("strength")):
        return None
    return picture_window(area, plan["src_size"], plan["out_size"])


def between_bars(plan, found):
    """The plan for only the picture between the bars. They are put back when a part is saved."""
    (W, H), (_, _, *inner), (X, Y, *placed) = plan["out_size"], *found
    first, grain, rest = plan["post_filters"].partition(",noise=")      # film grain covers the bars as well
    plan = {**plan, "src_size": inner, "out_size": placed, "post_filters": f"{first},pad={W}:{H}:{X}:{Y}:black{grain}{rest}"}
    if plan.get("feed"):
        import rebuild
        plan["feed"] = list(rebuild.feed_size(*inner, *placed))
    return plan


def bars_are_black(prep, size, window, rng):
    """Is everything outside the window flat black in every frame? Subtitles there, or one taller scene, say no."""
    (x, y, w, h), (W, H) = window, size
    strips = [s for s in ((W, y, 0, 0), (W, H - y - h, 0, y + h), (x, h, 0, y), (W - x - w, h, x + w, y)) if s[0] * s[1]]
    low, high = (0, 6) if rng == "pc" else (12, 21)       # black, with the ripples compression leaves
    # The brightest and darkest level of each strip, one line of text a frame
    parts = [f"[s{i}]crop={a}:{b}:{c}:{d}:exact=1,signalstats,metadata=mode=print:file=-[o{i}]" for i, (a, b, c, d) in enumerate(strips)]
    graph = f"[0:v]format=yuv420p,split={len(strips)}" + "".join(f"[s{i}]" for i in range(len(strips))) + ";" + ";".join(parts)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "error", "-i", str(prep), "-filter_complex", graph]
    for i in range(len(strips)):
        cmd += ["-map", f"[o{i}]", "-f", "null", "-"]
    limits = {"YMIN": (low, 255), "YMAX": (0, high), "UMIN": (124, 255), "UMAX": (0, 132), "VMIN": (124, 255), "VMAX": (0, 132)}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
        seen, good = 0, True
        for line in p.stdout:
            m = re.match(r"lavfi\.signalstats\.([YUV]M(?:IN|AX))=([\d.]+)", line)
            if m:
                a, b = limits[m[1]]
                seen += 1
                if not a <= float(m[2]) <= b:
                    good = False
                    p.kill()
                    break
    return good and p.returncode == 0 and seen > 0


def extract(prep, start, count, fps, matrix, rng, outdir, deep=False, window=None, simple=False):
    """simple: colours converted the plain way, as in the own network's training. It takes its cues from there: from
    the finer conversion it brought back a third less detail."""
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y"]
    if start > 0:
        cmd += ["-ss", f"{(start - 0.5) / float(fps):.6f}"]
    # passthrough: after a seek ffmpeg would otherwise pad time 0 with an extra copy of the
    # first picture, so every part after the first started with a repeated frame
    cmd += ["-i", prep, "-frames:v", str(count), "-fps_mode", "passthrough", "-vf",
            ("crop={2}:{3}:{0}:{1}:exact=1,".format(*window) if window else "") +
            f"scale=in_color_matrix={matrix}:in_range={rng}:flags={'bicubic' if simple else 'lanczos+accurate_rnd+full_chroma_int'},format={'rgb48be' if deep else 'rgb24'}",
            "-compression_level", "1", "-start_number", "1", frame_path(outdir)]
    run(cmd, "Taking frames out of the video")
    got = count_files(outdir)
    if got != count:
        raise Stop(f"Expected {count} frames but got {got} while taking frames out of the video.")


def gpu_problem(out):
    low = out.lower()
    return any(e in low for e in GPU_ERRORS)


def process_image_part(stage, argv, helper, models, boundary):
    # A motion part ends with a lookahead that usually starts the next
    # part. Only reuse a byte-identical input with the same fixed options.
    src, dst = map(Path, argv[:2])
    files = frame_files(src)
    opts = tuple(argv[2:])
    cacheable = bool(files) and "--tone-list" not in opts and "--share-list" not in opts
    last = boundary.pop(stage, None)
    if cacheable and last and last[0] == opts and last[1] == files[0].read_bytes():
        target = dst / files[0].name
        if not target.exists():
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(last[2])
            os.replace(partial, target)
            print(f"      {stage}: reused verified overlap frame", flush=True)
    helper.main(argv, models)
    if cacheable:
        f = files[-1]
        boundary[stage] = (opts, f.read_bytes(), (dst / f.name).read_bytes())


def image_worker_main():
    import restore
    import upscale_esr
    models = {}
    boundary = {}
    for line in sys.stdin:
        stage, argv = json.loads(line)
        if stage == "faster":
            import faster
            faster.process(argv, restore, models)
        elif stage == "own":
            import own
            own.process(argv, models)
        elif stage == "rebuild":
            import rebuild
            rebuild.process(argv, models)
        elif stage == "motion":
            import rife
            rife.process(argv, models)
        elif stage == "lost":
            import rife
            rife.fill(argv, models)
        else:
            helper = {"cleanup": restore, "upscale": upscale_esr}[stage]
            process_image_part(stage, argv, helper, models, boundary)
        # Return temporary working buffers before another model uses the GPU.
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print("PART_COMPLETE", flush=True)


class ImageWorker:
    """One process for both networks. Retain weights and one boundary frame per stage."""
    def __init__(self):
        self.proc = None

    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            p.stdin.close()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            finally:
                p.stdout.close()

    def run(self, stage, argv, stderr, outdir, n):
        if self.proc is None:
            self.proc = subprocess.Popen([sys.executable, "-u", __file__, "--image-worker"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=stderr, bufsize=0)
        p = self.proc
        try:
            request = memoryview((json.dumps([stage, argv]) + "\n").encode())
            while request:
                request = request[p.stdin.write(request):]
            last, seen = time.monotonic(), 0
            heard = last
            check_at = last + 2
            pending = b""
            while True:
                if select.select([p.stdout], [], [], 2)[0]:
                    data = p.stdout.read(4096)
                    if not data:
                        break
                    pending += data.replace(b"\r", b"\n")
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        if line == b"PART_COMPLETE":
                            if count_files(outdir) == n:
                                return True
                            self.close()
                            return False
                        if line:
                            print(line.decode(errors="replace"), end="\r" if b"frame " in line else "\n", flush=True)
                    heard = time.monotonic()
                now = time.monotonic()
                if stage != "upscale" and now - heard > SILENT_SECONDS:
                    log(f"Image worker stopped answering during {stage}")
                    p.kill()
                    break
                if stage == "upscale" and now >= check_at:
                    check_at = now + 2
                    got = count_files(outdir)
                    if got != seen:
                        last, seen = now, got
                    elif now - last > ESR_STALL_SECONDS:
                        log("Image worker stalled while upscaling")
                        p.kill()
                        break
        except BrokenPipeError:
            pass
        self.close()
        return False


def upscale_torch_esr(indir, outdir, n, weights, scale, device="mps", images=None, fit=None):
    """Real-ESRGAN x4plus (or x2plus) through PyTorch, on the graphics chip (device "mps") or
    the processor ("cpu"): x4plus is the same network and weights as the ncnn program, about
    twice as fast on a Mac. True if it did every frame; False if anything went wrong."""
    cmd = [sys.executable, str(ESR_TORCH_SCRIPT), str(indir), str(outdir), "--weights", str(weights),
           "--scale", str(scale), "--device", device] + (["--require-gpu"] if device == "mps" else [])
    if FALLBACK.get("units") and device == "mps":
        cmd.append("--units")
    if FALLBACK.get("light"):
        cmd.append("--light")
    if fit:
        width, height, mix, free = fit
        cmd += ["--fit", str(width), str(height), "--mix", str(mix)]
        if free:
            cmd += ["--free", str(float(free))]
    log("\n$ " + " ".join(cmd))
    with open(LOG, "a") as lf:
        if images is not None:
            if images.run("upscale", cmd[2:], lf, outdir, n):
                return True
        else:
            p = subprocess.Popen(cmd, stdout=None, stderr=lf, stdin=subprocess.DEVNULL)
            last, seen = time.monotonic(), -1
            while p.poll() is None:
                try:
                    p.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    pass
                got = count_files(outdir)
                if got != seen:
                    last, seen = time.monotonic(), got
                elif device != "cpu" and time.monotonic() - last > ESR_STALL_SECONDS:
                    # The graphics chip stopped answering (seen once while testing on a Mac).
                    # The processor is only slow: one frame can take minutes on an older Mac.
                    p.kill()
                    try:
                        p.wait(timeout=60)    # a process stuck inside the graphics driver can be slow to go
                    except subprocess.TimeoutExpired:
                        pass
                    log(f"torch upscaler: no new frame for {ESR_STALL_SECONDS} s, stopped")
                    break
            if p.returncode == 0 and count_files(outdir) == n:
                return True
    if device == "mps":
        FALLBACK["esr_torch"] = True
    else:
        FALLBACK["esr_cpu_failed"] = True
    shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(parents=True, exist_ok=True)
    return False


def upscale(indir, outdir, model, scale, images=None, fit=None):
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir)
    torch_weights = {"realesrgan-x4plus": ESR_TORCH_WEIGHTS, "realesrgan-x2plus": BACKUP_WEIGHTS}.get(model)
    light = bool(torch_weights and FALLBACK.get("light"))
    if light:
        torch_weights = LIGHT_WEIGHTS
    if (torch_weights and not FALLBACK["esr_torch"] and not FALLBACK["esr"]
            and torch_weights.exists() and ESR_TORCH_SCRIPT.exists()):
        if upscale_torch_esr(indir, outdir, n, torch_weights, scale, images=images, fit=fit):
            return bool(fit)
    if ((model == "realesrgan-x2plus" or light) and not FALLBACK["esr"] and not FALLBACK.get("esr_cpu_failed")
            and torch_weights.exists() and ESR_TORCH_SCRIPT.exists()):
        # The same network on the processor: the same picture, just slower. (The ncnn
        # program has only the 4x network, which draws a little more of its own detail.)
        if not FALLBACK["esr_cpu"]:
            say("\n      upscaler: the graphics chip isn't available to it, using the processor for the rest of this video (slower, same picture)…")
        FALLBACK["esr_cpu"] = True
        if upscale_torch_esr(indir, outdir, n, torch_weights, scale, device="cpu"):
            return
        FALLBACK["esr_cpu"] = False
    if torch_weights and not FALLBACK["esr"] and not FALLBACK.get("ncnn_said"):
        FALLBACK["ncnn_said"] = True
        say("\n      upscaler: switching to the standard upscaler program for the rest of this video…")
    if model == "realesrgan-x2plus":
        # The ncnn program has no 2x model of this kind: it does 4x, and the next step
        # shrinks that to the right size
        model, scale = "realesrgan-x4plus", 4
    if not FALLBACK["esr"]:
        drop_companions(indir)
        out = run([ESR_BIN, "-i", indir, "-o", outdir, "-n", model, "-s", scale, "-m", ESR_MODELS, "-f", "png"],
                  "AI upscaling (Real-ESRGAN)", check=False)
        got = count_files(outdir)
        if got == n:
            return
        if not (gpu_problem(out) and BACKUP_WEIGHTS.exists()):
            hint = "\nThe upscaler could not use the Mac's graphics chip." if gpu_problem(out) else ""
            raise Stop(f"AI upscaling stopped early ({got} of {n} frames).{hint}\n"
                       f"--- last lines ---\n" + "\n".join(out.strip().splitlines()[-8:]))
        FALLBACK["esr"] = True
        say("      upscaler: the graphics chip isn't available to it, switching to the backup upscaler (slower)…")
        shutil.rmtree(outdir, ignore_errors=True)
        outdir.mkdir(parents=True, exist_ok=True)
    upscale_backup(indir, outdir, n)


def ncnn_model(m):
    """The ncnn program's model that stands in for `m` (it has no 2x x2plus, and the video
    upscaler falls back to the photo one)."""
    return "realesrgan-x4plus" if m in ("realbasicvsr", "realesrgan-x2plus") else m


def upscale_backup(indir, outdir, n):
    need_file(BACKUP_WEIGHTS)
    base = [sys.executable, BACKUP_SCRIPT, indir, outdir, "--weights", BACKUP_WEIGHTS]
    for device in ("auto", "cpu"):
        log("\n$ " + " ".join(map(str, base + ["--device", device])))
        with open(LOG, "a") as lf:
            p = subprocess.run([str(c) for c in base + ["--device", device]], stderr=lf, stdout=lf,
                               stdin=subprocess.DEVNULL)
        if p.returncode == 0 and count_files(outdir) == n:
            return
    raise Stop(f"The backup upscaler failed. Details are in {LOG}.")


def torch_step(script_args, what, out_dir, n, devices=("auto", "cpu"), images=None):
    """Run one of the PyTorch helpers, first on the graphics chip, then on the processor."""
    for device in devices:
        cmd = [sys.executable] + [str(c) for c in script_args] + ["--device", device]
        log("\n$ " + " ".join(cmd))
        with open(LOG, "a") as lf:
            if images is not None and device == "auto":
                ok = images.run("cleanup", cmd[2:], lf, out_dir, n)
            else:
                ok = subprocess.run(cmd, stderr=lf, stdin=subprocess.DEVNULL).returncode == 0
        if ok and count_files(out_dir) == n:
            return device
        if device == "auto" and len(devices) > 1:
            say(f"      {what}: the graphics chip had a problem, trying again on the processor (slower)…")
    return None


def restore(indir, outdir, plan, tones=None, images=None, up=None, half=False, quick=False, one_pass=False, windows=False, deep=False,
            plain=None, shares=None):
    """AI clean-up (SCUNet) and the night brightness curve, before upscaling.
    tones: one brightness setting per frame, when the lighting changes in the video.
    up: Faster mode puts the upscaled frames here at the same time. False if it couldn't.
    half: Faster mode for 4K and small video. The AI sees a half-size picture and fine detail is put back.
    quick: Faster mode's noise removal (the graphics chip's attention routine, whole frames).
    one_pass: with quick, most of the network's work in one pass through memory (1.8.4).
    windows: with one_pass, on the matrix units of an M5 or later (1.8.5). deep: all levels (1.10.0).
    plain: also write the frames here with the brightness changes but no AI clean-up, for face repair.
    shares: how much of the clean-up each frame gets (see part_cleanup)."""
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir)
    c = plan["cleanup"]
    args = [RESTORE_SCRIPT, indir, outdir]
    if c["strength"]:
        args += ["--weights", SCUNET_WEIGHTS, "--strength", f"{1.0 if plan.get('night_texture') and not half else c['strength']:.2f}"]
        if half:
            args.append("--half-size")
        elif plan.get("texture"):
            args += ["--texture", f"{plan['texture']:.2f}"] + (["--night"] if plan.get("night_texture") else [])
        if quick:
            args.append("--quick")
            if one_pass:
                args.append("--one-pass")
                if windows:
                    args.append("--windows")
                    if deep:
                        args.append("--deep")
        if plain is not None:
            args += ["--plain", plain]
        if "worn" not in plan:
            args.append("--repeat-edges")       # a job begun before 1.21 ends the way it started
    if tones is not None and len({json.dumps(t) for t in tones}) > 1:
        tl = outdir.parent / "tones.json"
        tl.write_text(json.dumps(tones))
        args += ["--tone-list", tl]
    elif tones is not None:
        if tones and tones[0]:
            args += ["--tone", json.dumps(tones[0])]
    elif plan["tone"]:
        args += ["--tone", json.dumps(plan["tone"])]
    if shares and c["strength"]:
        sl = outdir.parent / "shares.json"
        sl.write_text(json.dumps(shares))
        args += ["--share-list", sl]
    if plan.get("zones"):
        args += ["--zones", json.dumps(plan["zones"])]
    if up is not None:
        up.mkdir()
        import faster
        try:
            light = bool(FALLBACK.get("light"))
            model, shape = faster.prepare(plan, light, bool(FALLBACK.get("units")))
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            log(f"Faster: could not prepare the Neural Engine copy: {e}")
            remove_tree(up)
            remove_tree(outdir)
            return False
        job = {"scale": plan["ai_scale"], "model": str(model), "shape": list(shape), "out": list(plan["out_size"])}
        if ai_freedom(plan):
            job["free"] = ai_freedom(plan)
        if own_frames(plan, shares, indir):
            job["own"] = own_frames(plan, shares, indir)
        if FALLBACK.get("units"):
            clean = bool(c.get("strength"))
            job["units"], job["share"] = True, faster.LIGHT_SHARE["half" if half else clean] if light else faster.SHARE[plan["ai_scale"], clean]
        if light:
            job["light"] = True
        cmd = [str(c) for c in args[1:]] + ["--device", "mps", "--faster-job", json.dumps(job)]
        log("\nfaster " + " ".join(cmd))
        with open(LOG, "a") as lf:
            if images.run("faster", cmd, lf, outdir, n) and count_files(up) == n:
                return True
        remove_tree(up)
        remove_tree(outdir)
        return False
    dev = torch_step(args, "clean-up", outdir, n, ("cpu",) if FALLBACK["restore_cpu"] else ("auto", "cpu"), images=images)
    if dev is None:
        raise Stop(f"The AI clean-up failed. Details are in {LOG}.\n"
                   "You can run again with --cleanup off to skip it.")
    if dev == "cpu":
        FALLBACK["restore_cpu"] = True


VIDEO_MODELS = ("realbasicvsr", "relayvsr")      # these look at neighbouring frames
VSR_CONTEXT = 4     # frames taken from the neighbouring parts, so each part starts with history


def trim_frames(d, head, tail):
    """Drop helper frames from both ends of a numbered frame folder and renumber from 1."""
    if not head and not tail:
        return
    files = frame_files(d)
    keep = files[head:len(files) - tail]
    for f in files[:head] + files[len(files) - tail:]:
        f.unlink()
    for i, f in enumerate(keep, 1):
        f.rename(d / f"{i:08d}.png")


def upscale_video(indir, outdir, head=0, tail=0):
    """Multi-frame AI upscaling (RealBasicVSR). The first `head` and last `tail` frames
    are only there to help their neighbours. Falls back to the photo upscaler."""
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir) - head - tail
    if not FALLBACK["vsr"]:
        cmd = [sys.executable, str(VSR_SCRIPT), str(indir), str(outdir), "--weights", str(VSR_WEIGHTS),
               "--device", "auto", "--context", str(VSR_CONTEXT), "--skip-head", str(head),
               "--skip-tail", str(tail)]
        log("\n$ " + " ".join(cmd))
        with open(LOG, "a") as lf:
            p = subprocess.run(cmd, stderr=lf, stdin=subprocess.DEVNULL)
        if p.returncode == 0 and count_files(outdir) == n:
            return
        FALLBACK["vsr"] = True
        say("      the video upscaler couldn't run here, so the photo upscaler is used instead…")
        shutil.rmtree(outdir, ignore_errors=True)
        outdir.mkdir(parents=True, exist_ok=True)
    upscale(indir, outdir, "realesrgan-x4plus", 4)
    trim_frames(outdir, head, tail)


def ai_freedom(plan):
    """How much of the AI's own picture shows (see faithful.fit_frame): below 0, none and the result is put right."""
    return plan.get("ai_share", 0.0) or (-1.0 if plan.get("put_right") else 0.0)


def own_frames(plan, shares, folder):
    """The names of the frames whose shot needed less clean-up than the rest of the video. They aren't grainy, so they are
    upscaled as clean video is: true to their own shapes and detail, and without Rebuild's part."""
    if not shares:
        return []
    return [f.name for f, s in zip(frame_files(folder), shares) if s < plan["cleanup"]["strength"]]


def keep_faithful(src_dir, ai_dir, out_dir, W, H, args, free=0.0, own=()):
    """AI frames to the final size, kept faithful to the video: shapes from the video
    itself, AI detail no stronger than the video's own (see faithful.py)."""
    sys.path.insert(0, str(HERE))
    try:
        import faithful
    except ImportError as e:
        raise Stop(f"A Python package is missing ({e.name}). Run install.sh again.")
    try:
        faithful.frames(str(src_dir), str(ai_dir), str(out_dir), W, H, mix=args.ai_mix, free=free,
                        consume_ai=True, own=own)
    except (RuntimeError, OSError, cv2_error()) as e:
        raise Stop(f"Fitting the AI frames to the video failed: {e}")


def cv2_error():
    try:
        import cv2
        return cv2.error
    except ImportError:
        return RuntimeError


def resize(indir, outdir, W, H, mix_src=None, mix=1.0):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-start_number", "1", "-i", frame_path(indir)]
    if mix_src is not None and mix < 0.999:
        cmd += ["-start_number", "1", "-i", frame_path(mix_src), "-filter_complex",
                f"[0:v]scale={W}:{H}:flags=lanczos,format=gbrp[a];"
                f"[1:v]scale={W}:{H}:flags=lanczos,format=gbrp[b];"
                f"[a][b]blend=all_expr='A*{mix:.3f}+B*{1 - mix:.3f}',format=rgb24"]
    else:
        cmd += ["-vf", f"scale={W}:{H}:flags=lanczos,format=rgb24"]
    cmd += ["-compression_level", "1", "-start_number", "1", frame_path(outdir)]
    run(cmd, "Resizing frames")


class FaceWorker:
    """One isolated model process per video, with one request in flight."""
    def __init__(self):
        self.proc = None

    def run_part(self, argv, stderr):
        if self.proc is None:
            self.proc = subprocess.Popen([sys.executable, "-u", FACE_SCRIPT, "--worker"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=stderr, text=True)
        p, watch = self.proc, None
        try:
            p.stdin.write(json.dumps(argv) + "\n")
            p.stdin.flush()

            def expect():
                nonlocal watch
                if watch:
                    watch.cancel()
                watch = threading.Timer(SILENT_SECONDS, p.kill)
                watch.daemon = True
                watch.start()
            expect()
            for line in p.stdout:
                expect()
                if line.strip() == "PART_COMPLETE":
                    return True
                if line.strip():
                    print("\r" + line.rstrip(), end="\n" if "repaired" in line else "", flush=True)
        except BrokenPipeError:
            pass
        finally:
            if watch:
                watch.cancel()
        self.close()
        return False

    def close(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        finally:
            p.stdout.close()


def five_frames(plan):
    return plan["ai_model"] != "relayvsr" and DICFACE.is_file() and DICFACE.stat().st_size == 929937246


def much_lifted(plan):
    """Is a dark part of this video brightened to almost twice its light or more?"""
    tones = [ph["tone"] for ph in plan["tone_phases"]] if plan.get("tone_phases") else [plan.get("tone")]
    return any(t and t["mid_after"] >= 1.8 * t["mid_before"] for t in tones)


def faces(framedir, args, workdir, src_scale, part=0, anchor=None, count=0, src_short=640,
          worker=None, timeline=None, anchor_size=None, from_anchor=False, half=False, neural=False, worn=False, worn_plain=False, rebuilt=False, lifted=False, five=False):
    stats = workdir / "faces.json"
    track_state = framedir.parent / "faces_state.npz"
    previous_state = workdir / f"faces_state_{part - 1:05d}.npz"
    final_state = workdir / f"faces_state_{part:05d}.npz"
    base = [sys.executable, FACE_SCRIPT, framedir, "--codeformer-dir", CODEFORMER,
            "--fidelity", f"{args.face_fidelity}", "--stats", stats, "--src-scale", f"{src_scale:.4f}",
            "--state", track_state, "--count", str(count), "--detect-short", str(max(640, int(src_short)))]
    if anchor is not None:
        base += ["--anchor", anchor]
        if anchor_size:
            base += ["--anchor-size", *anchor_size]
        if from_anchor:
            base.append("--from-anchor")
    if rebuilt:
        # Two AIs that make different mistakes: half of each face from each. From the video alone the repair draws
        # leftover grain as scratches and stubble, from Rebuild's face alone it keeps that one's mistakes
        base += ["--worn", "--from-anchor", "--anchor-share", "0.5", "--blend", "0", "--crisp", "0.4"]
    elif worn and args.face_fidelity <= 0.8:      # a higher fidelity asks for the video's own shapes
        base.append("--worn")
        if lifted:
            base.append("--only-seen")
        if worn_plain and anchor is not None and not from_anchor:
            base.append("--from-anchor")
    if five:
        base += ["--dicface", DICFACE]
    if half:
        base.append("--half")
        if neural:
            base.append("--neural")
    if timeline is not None:
        metadata = framedir.parent / "faces_timeline.json"
        metadata.write_text(json.dumps(timeline))
        base += ["--timeline", metadata]
    log("\n$ " + " ".join(map(str, base)))
    # Keep the input unchanged for retries. Only repaired frames are
    # staged, so a clip with no eligible faces needs no second copy.
    changed = framedir.parent / "changed_faces"
    base += ["--output", changed]
    # Retry or rebuild from the same previous committed chunk, never its lookahead.
    saved_state = previous_state.read_bytes() if part > 0 and previous_state.is_file() else None
    for device in ("auto", "cpu"):
        if changed.exists():
            remove_tree(changed)
        changed.mkdir()
        stats.unlink(missing_ok=True)
        if saved_state is not None:
            track_state.write_bytes(saved_state)
        else:
            track_state.unlink(missing_ok=True)
        with open(LOG, "a") as lf:
            cmd = [str(c) for c in base + ["--device", device]]
            if worker is not None and device == "auto":
                ok = worker.run_part(cmd[2:], lf)
            else:
                ok = subprocess.run(cmd, stderr=lf, stdin=subprocess.DEVNULL).returncode == 0
        if ok:
            if not stats.is_file() or not track_state.is_file():
                raise Stop("Face repair did not finish writing its results. Retry the unfinished part.")
            result = json.loads(stats.read_text())
            for path in frame_files(changed):
                os.replace(path, framedir / path.name)
            changed.rmdir()
            os.replace(track_state, final_state)
            return result
        if device == "auto":
            say("      faces: the graphics chip had a problem, trying again on the processor (slower)…")
    raise Stop(f"Face repair failed. Details are in {LOG}.\nYou can run again without --faces to skip it.")


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


MOTION_PIXELS = 1280 * 720 * 0.95   # below this RIFE was more accurate
MOTION_RATE = 20      # up to this many pictures a second things move so far in between that Apple's way tears titles apart


def quick_motion(args, base):
    """Whether Faster makes the in-between frames Apple's way."""
    return bool(getattr(args, "faster", False) and MOTION_BIN.exists() and float(base) > MOTION_RATE)
RIFE_STEP = 64  # RIFE makes striped garbage when the width isn't a multiple of 32


def frames_filter(src, dst, vf, what, start=1, count=None):
    dst.mkdir(parents=True, exist_ok=True)
    limit = ["-frames:v", str(count)] if count is not None else []
    run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-start_number", str(start), "-i", frame_path(src),
         *limit, "-vf", vf + ",format=rgb24", "-compression_level", "1", "-start_number", str(start),
         frame_path(dst)], what)


def trim_motion_frames(files, cut, width, height):
    """Bound duplicate storage to 24 frames or about 96 MiB of RGB, whichever is smaller."""
    batch = max(1, min(24, (96 << 20) // (3 * width * height)))
    trimmed = []
    for offset in range(0, len(files), batch):
        block = files[offset:offset + batch]
        frames_filter(block[0].parent, cut, f"crop={width}:{height}:0:0", "Trimming in-between frames",
                      start=offset + 1, count=len(block))
        outputs = [cut / frame.name for frame in block]
        if not all(f.is_file() and f.stat().st_size for f in outputs):
            raise Stop("Trimming in-between frames stopped early. Retry the unfinished part.")
        for frame in block:
            frame.unlink()
        trimmed.extend(outputs)
    return trimmed


def link_or_copy(a, b):
    try:
        os.link(a, b)        # RIFE only reads regular files (not symlinks), so use hard links
    except OSError:
        shutil.copyfile(a, b)


def newer_rife(indir, numframe, segout):
    """RIFE 4.25 (rife.py) in the worker that keeps the AI loaded. True if it made every frame."""
    worker = FALLBACK["rife_new"]
    if worker is None or FALLBACK["rife"]:
        return False
    log(f"\nRIFE 4.25: {indir} -> {numframe} frames")
    with open(LOG, "a") as lf:
        if worker.run("motion", [str(indir), str(segout), numframe, str(RIFE_NEW)], lf, segout, numframe):
            return True
    say("      motion: the newer AI had a problem, using the older one for the rest of this video…")
    FALLBACK["rife_new"] = None
    shutil.rmtree(segout, ignore_errors=True)
    segout.mkdir()
    return False


def rife_run(indir, numframe, workdir, defer_crop=False, gap=False):
    """Runs RIFE on a folder of frames numbered from 1 and returns its output frames
    (numframe of them, evenly spaced from the first frame towards the last).
    gap: frames are missing here, so things move far. Apple's way then tore a still title apart and showed people twice."""
    segout = workdir / "seg_out"
    for d in (segout, workdir / "seg_pad", workdir / "seg_cut"):
        shutil.rmtree(d, ignore_errors=True)
    segout.mkdir()
    # Give RIFE a frame whose sides are multiples of 64 (edges stretched to fill),
    # then cut its frames back to the real size
    first = frame_files(indir)[0]
    W, H = png_size(first)
    if FALLBACK.get("apple_motion") and W * H >= MOTION_PIXELS and not gap:
        drop_companions(indir)
        out = run([MOTION_BIN, indir, segout, numframe], "Making in-between frames", check=False)
        got = frame_files(segout)
        if len(got) == numframe and all(f.stat().st_size for f in got):
            return got
        FALLBACK["apple_motion"] = False
        say("      motion: the quicker way isn't available for this video, using the standard one.")
        shutil.rmtree(segout, ignore_errors=True)
        segout.mkdir()
    if newer_rife(indir, numframe, segout):
        return frame_files(segout)          # already at the real size
    PW, PH = -(-W // RIFE_STEP) * RIFE_STEP, -(-H // RIFE_STEP) * RIFE_STEP
    padded = (PW, PH) != (W, H)
    rife_in = indir
    if padded:
        rife_in = workdir / "seg_pad"
        fill = f"pad={PW}:{PH}:0:0"
        if PW > W or PH > H:
            fill += f",fillborders=right={PW - W}:bottom={PH - H}:mode=smear"
        frames_filter(indir, rife_in, fill, "Preparing frames for in-between frames")
    drop_companions(rife_in)
    cmd = [RIFE_BIN, "-i", rife_in, "-o", segout, "-m", RIFE_MODEL, "-n", numframe, "-f", "%08d.png"]
    # The 1080p RIFE worker spends appreciable time writing PNGs. Keep the
    # same two inference threads. Only expand I/O on the tested Mac class.
    io = []
    if (sys.platform == "darwin" and not FALLBACK["rife"] and
            (W, H) == (1920, 1080) and numframe >= 48 and (os.cpu_count() or 1) >= 8):
        try:
            if int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) >= 24 * 1024**3:
                io = ["-j", "2:2:6"]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    out = run(cmd + (["-g", "-1"] if FALLBACK["rife"] else io), "Making in-between frames (RIFE)", check=False)
    got = frame_files(segout)
    if len(got) < numframe and not FALLBACK["rife"] and gpu_problem(out):
        FALLBACK["rife"] = True
        say("      motion: the graphics chip isn't available to it, using the processor instead (slower)…")
        shutil.rmtree(segout, ignore_errors=True)
        segout.mkdir()
        out = run(cmd + ["-g", "-1"], "Making in-between frames (RIFE, processor)", check=False)
        got = frame_files(segout)
    if len(got) < numframe:
        raise Stop("Making in-between frames stopped early.\n--- last lines ---\n"
                   + "\n".join(out.strip().splitlines()[-8:]))
    if padded:
        # The GPU and its possible CPU retry have finished reading padded inputs.
        remove_tree(rife_in)
        if not defer_crop:
            got = trim_motion_frames(got, workdir / "seg_cut", W, H)
    return got


def bent_gaps(gaps, files, pos, base_fps, held, workdir):
    """Lost frames with a real picture before and after the gap's own two: made along the path these show (rife.bend).
    gaps: {(ia, ib): {(m, K), ...}}. Returns {(ia, ib, m, K): file}; whatever isn't in it is made the usual way."""
    worker = FALLBACK.get("bend")
    if worker is None or FALLBACK["rife"]:
        return {}
    work, where = [], {}
    folder = workdir / "seg_made_bent"
    for (ia, ib), steps in sorted(gaps.items()):
        if ia == 0 or ib + 1 >= len(files):
            continue
        gap, sides = pos[ib] - pos[ia], (pos[ia] - pos[ia - 1], pos[ib + 1] - pos[ib])
        # Far apart, what the pictures on either side show has nothing to do with the gap any more
        if not 1 < gap <= 8 or max(sides) > 8 or max(gap, *sides) / float(base_fps) > 0.5 or held & {pos[ia], pos[ib], pos[ib + 1]}:
            continue
        make = []
        for m, K in sorted(steps):
            name = f"{len(where) + 1:08d}.png"
            where[ia, ib, m, K] = folder / name
            make.append((m / K, name))
        work.append({"pictures": [str(files[i]) for i in (ia - 1, ia, ib, ib + 1)], "gap": gap, "sides": sides, "make": make})
    if not work:
        return {}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    todo = workdir / "gaps.json"
    todo.write_text(json.dumps(work))
    log(f"\nLost frames along their path: {len(work)} gaps, {len(where)} frames")
    with open(LOG, "a") as lf:
        if worker.run("lost", [str(todo), str(folder), str(RIFE_MODEL)], lf, folder, len(where)):
            return where
    log("Lost frames along their path: not available, made the usual way")
    FALLBACK["bend"] = None
    return {}


def steps_per_gap(ratio, gap):
    """How finely the time between two real frames `gap` slots apart is divided."""
    r = Fraction(ratio)
    return gap * (r.numerator if r.numerator <= 12 else 2 * math.ceil(r))


def aligned_motion(files, start, ratio, count, segin, workdir, defer_crop=False):
    # RIFE samples input position i * (input count / output count).
    # Align each scene to the global clock with repeated edge frames.
    # Rounding a per-scene output count changes the sample spacing,
    # and starting every cut at zero loses its fractional offset.
    q = ratio.denominator
    left = start % q
    right = -(left + len(files)) % q
    row = [files[0]] * left + files + [files[-1]] * right
    for i, f in enumerate(row, 1):
        link_or_copy(f, segin / f"{i:08d}.png")
    offset = math.ceil(left * ratio)
    got = rife_run(segin, int(len(row) * ratio), workdir, defer_crop=defer_crop)
    return got[offset:offset + count]


def can_defer_motion_crop(chunk, pos, width, height):
    """Crop once at encode when every scene comes from padded RIFE output."""
    if pos is not None or (width % RIFE_STEP == 0 and height % RIFE_STEP == 0):
        return False
    # The newer AI and Apple's way give the real size. If one fails partway, the older program must match it.
    if FALLBACK["rife_new"] is not None or (FALLBACK.get("apple_motion") and width * height >= MOTION_PIXELS):
        return False
    # A one-frame scene is copied directly, so its size would differ from
    # interpolated frames. Only the last scene can use a lookahead frame.
    start = 0
    for cut in chunk["cuts"]:
        if cut - start < 2:
            return False
        start = cut
    return chunk["end"] - chunk["start"] + int(chunk["overlap"]) - start >= 2


def interpolate(framedir, outdir, chunk, ratio, base_fps, workdir, pos=None, defer_crop=False, held=()):
    """Make extra in-between frames with RIFE, never across a scene change.
    pos: the place (frame slot in this part) of each picture in framedir. Slots with no
    picture are frames the camera dropped: they are made from the real frames on either
    side, at the right moment, so motion stays even instead of stopping and jumping.
    held: places after a gap that isn't filled, because nothing moved there (see held_gaps)."""
    outdir.mkdir(parents=True, exist_ok=True)
    files = frame_files(framedir)
    if pos is None:
        pos = list(range(len(files)))
    ratio = Fraction(ratio)
    n = chunk["end"] - chunk["start"]
    a0 = chunk["start"]
    bounds = [0] + chunk["cuts"] + [n]
    k = 0  # next output number
    for si in range(len(bounds) - 1):
        s, e = bounds[si], bounds[si + 1]
        last = si == len(bounds) - 2
        use_overlap = last and chunk["overlap"]
        j0 = math.ceil((a0 + s) * ratio)
        j1 = math.ceil((a0 + e) * ratio)
        M = j1 - j0
        if M <= 0:
            continue
        top = e + (1 if use_overlap else 0)
        idx = [i for i, p in enumerate(pos) if s <= p < top]
        seg_files = [files[i] for i in idx]
        seg_pos = [pos[i] - s for i in idx]
        if not seg_files:
            continue
        if len(seg_files) == 1:
            for _ in range(M):
                k += 1
                link_or_copy(seg_files[0], outdir / f"{k:08d}.png")
            continue
        segin = workdir / "seg_in"
        shutil.rmtree(segin, ignore_errors=True)
        segin.mkdir()
        if seg_pos == list(range(top - s)):
            # A gap elsewhere in the movie doesn't require running the model
            # on untouched slots when the frame rate stays the same.
            if ratio == 1:
                for f in seg_files[:M]:
                    k += 1
                    link_or_copy(f, outdir / f"{k:08d}.png")
                remove_tree(segin)
                continue
            got = aligned_motion(seg_files, a0 + s, ratio, M, segin, workdir, defer_crop)
            for frame in got:
                k += 1
                os.replace(frame, outdir / f"{k:08d}.png")
        else:
            # Some frames were dropped by the camera. Work out, for every output frame, the
            # two real frames around its moment and how far between them it lies.
            plan_out = []          # ("file", f) or ("mid", ia, ib, m, K)
            for i in range(M):
                p = Fraction(j0 + i) / ratio - (a0 + s)
                ia = max([t for t, q in enumerate(seg_pos) if q <= p], default=0)
                if seg_pos[ia] >= p or ia == len(seg_pos) - 1:
                    plan_out.append(("file", seg_files[ia]))
                    continue
                ib = ia + 1
                gap, since = seg_pos[ib] - seg_pos[ia], seg_pos[ia]
                if seg_pos[ib] + s in held:
                    if p <= seg_pos[ib] - 1:
                        plan_out.append(("file", seg_files[ia]))
                        continue
                    gap, since = 1, seg_pos[ib] - 1
                if gap / float(base_fps) > 1.0:
                    # The camera froze for over a second: too much happens in between to
                    # make up honestly, so the last real picture is held instead
                    plan_out.append(("file", seg_files[ia]))
                    continue
                K = steps_per_gap(ratio, gap)
                m = int(round((p - since) / gap * K))
                if m <= 0:
                    plan_out.append(("file", seg_files[ia]))
                elif m >= K:
                    plan_out.append(("file", seg_files[ib]))
                else:
                    plan_out.append(("mid", ia, ib, m, K))
            # One dropped slot used to force a 5x run for the *entire*
            # scene at 24 -> 30 fps. Sample ordinary pairs on the output
            # clock instead, reserving the fine grid for the actual gaps.
            # For frequent drops the sparse pair batch can still be cheaper.
            ordinary = [i for i, x in enumerate(plan_out)
                        if x[0] == "mid" and seg_pos[x[2]] == seg_pos[x[1]] + 1]
            pairs = {plan_out[i][1] for i in ordinary}
            if (1 < ratio.denominator and ratio.numerator <= 12
                    and len(pairs) * ratio.numerator > (top - s + 2 * (ratio.denominator - 1)) * ratio):
                row = []
                for slot, path in zip(seg_pos, seg_files):
                    row.extend([row[-1] if row else path] * (slot - len(row)))
                    row.append(path)
                row.extend([row[-1]] * (top - s - len(row)))
                got = aligned_motion(row, a0 + s, ratio, M, segin, workdir)
                for i in ordinary:
                    # Preserve these before the next RIFE call clears seg_out.
                    dst = outdir / f"{k + i + 1:08d}.png"
                    os.replace(got[i], dst)
                    plan_out[i] = ("saved",)
            lost = {}
            for x in plan_out:
                if x[0] == "mid":
                    lost.setdefault(x[1:3], set()).add(x[3:])
            made = bent_gaps(lost, seg_files, seg_pos, base_fps, {h - s for h in held}, workdir)
            for K in sorted({x[4] for x in plan_out if x[0] == "mid" and x[1:] not in made}):
                pairs = sorted({(x[1], x[2]) for x in plan_out if x[0] == "mid" and x[4] == K and x[1:] not in made})
                order, where = [], {}
                for ia, ib in pairs:      # one row of frames; pairs that follow on share a frame
                    if not order or order[-1] != ia:
                        order.append(ia)
                    where[(ia, ib)] = len(order) - 1
                    order.append(ib)
                shutil.rmtree(segin, ignore_errors=True)
                segin.mkdir()
                for i, t in enumerate(order, 1):
                    link_or_copy(seg_files[t], segin / f"{i:08d}.png")
                # RIFE spreads its n input frames over all its outputs, so asking for n*K
                # puts output w*K+m exactly m/K of the way from input w to input w+1
                got = rife_run(segin, len(order) * K, workdir, gap=any(seg_pos[ib] - seg_pos[ia] > 1 for ia, ib in pairs))
                keep = workdir / f"seg_made_{K}"
                shutil.rmtree(keep, ignore_errors=True)
                keep.mkdir()
                for (ia, ib), w in where.items():
                    for m in range(1, K):
                        g = got[w * K + m]
                        dst = keep / f"{ia}_{ib}_{m}.png"
                        os.replace(g, dst)
                        made[(ia, ib, m, K)] = dst
            for x in plan_out:
                k += 1
                if x[0] == "saved":
                    continue
                if x[0] == "file":
                    link_or_copy(x[1], outdir / f"{k:08d}.png")
                else:
                    link_or_copy(made[x[1:]], outdir / f"{k:08d}.png")
            for d in workdir.glob("seg_made_*"):
                shutil.rmtree(d, ignore_errors=True)
        for d in (segin, workdir / "seg_out", workdir / "seg_pad", workdir / "seg_cut"):
            shutil.rmtree(d, ignore_errors=True)
    return k


def timescale(fps):
    """An MP4 clock that counts every frame exactly (no drift over long videos)."""
    fps = Fraction(fps)
    return fps.numerator * max(1, 90000 // fps.numerator)


def encode_command(inputs, count, fps, filters, crf, out, matrix="bt709"):
    # Name the colours on the pictures themselves: straight from video to video (plain resizing) they still carry
    # the source's names, and those win over the options below
    filters = f"{filters},setparams=range=limited:colorspace={matrix}:color_primaries={matrix}:color_trc={matrix}"
    if Path(out).suffix == ".mov":       # --prores
        return ["ffmpeg", "-hide_banner", "-nostats", "-y", *inputs, "-frames:v", str(count), "-vf", filters,
                "-c:v", "prores_ks", "-profile:v", "hq", "-vendor", "apl0", "-pix_fmt", "yuv422p10le",
                "-colorspace", matrix, "-color_primaries", matrix, "-color_trc", matrix, "-color_range", "tv",
                "-video_track_timescale", str(timescale(fps)), "-an", out]
    return ["ffmpeg", "-hide_banner", "-nostats", "-y", *inputs,
         "-frames:v", str(count), "-vf", filters,
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-profile:v", "high",
         "-pix_fmt", "yuv420p", "-colorspace", matrix, "-color_primaries", matrix, "-color_trc", matrix,
         "-color_range", "tv", "-video_track_timescale", str(timescale(fps)), "-an", out]


def encode(inputs, count, fps, filters, crf, out, matrix="bt709"):
    run(encode_command(inputs, count, fps, filters, crf, out, matrix), "Encoding video")


def encode_evidence(prep, start, count, fps, size, matrix, crf, out, hevc10=False):
    # Stay in YUV to avoid clipping saturated colours and resampling chroma
    # through RGB. The preparation pass already normalized range and HDR.
    inputs = ["-ss", f"{(start - 0.5) / float(fps):.6f}"] if start else []
    inputs += ["-i", prep, "-r", str(fps)]
    w, h = size
    pix_fmt = "yuv420p10le" if hevc10 else "yuv420p"
    filters = (f"setpts=N/({fps})/TB,scale={w}:{h}:in_range=tv:out_range=tv:"
               f"flags=lanczos+accurate_rnd,format={pix_fmt}")
    colour = "smpte170m" if matrix == "bt601" else "bt709"
    # Rare kinds of colour are converted. Unnamed ones aren't: FFmpeg would take HD for SD and change its colours.
    rare = {"smpte240m": "smpte240m", "bt2020nc": "bt2020", "fcc": "fcc"}
    named = next((s.get("color_space") for s in ffprobe(prep)["streams"] if s.get("codec_type") == "video"), None)
    if named in rare:
        filters = filters.replace("flags=", f"in_color_matrix={rare[named]}:out_color_matrix={'bt601' if colour == 'smpte170m' else 'bt709'}:flags=")
    if hevc10:
        filters += (
            f",setparams=range=limited:colorspace={colour}:"
            f"color_primaries={colour}:color_trc={colour}")
        run(["ffmpeg", "-hide_banner", "-nostats", "-y", *inputs, "-frames:v", str(count),
             "-vf", filters, "-c:v", "libx265", "-profile:v", "main10", "-crf", str(crf),
             "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-video_track_timescale",
             str(timescale(fps)), "-an", out], "Encoding 10-bit HEVC")
    else:
        encode(inputs, count, fps, filters, crf, out, colour)


def audio_stretch(slow):
    """Slow motion: the sound is slowed with the picture, at the same pitch."""
    return ("" if slow == 1 else f",rubberband=tempo={1 / slow}" if have_filter("rubberband")
            else ",atempo=0.5" * round(math.log2(slow)))


def audio_sync(lead, slow=1):
    return f"aresample=async=1:first_pts=0,atrim=start={lead:.4f},asetpts=PTS-STARTPTS" + audio_stretch(slow)


def process_audio(src, plan, window, workdir):
    aplan = plan["audio"]
    out = workdir / "audio.m4a"
    # FFmpeg's AAC encoder can loop forever on mono sound at 192k when it starts with silence
    channels, _ = run(["ffprobe", "-v", "error", "-select_streams", str(aplan["index"]), "-show_entries",
                       "stream=channels", "-of", "csv=p=0", src], "Reading the sound", capture=True, check=False)
    rate = "128k" if channels.strip().split(",")[0] == "1" else "192k"
    lead = float(window.get("v_lead") or 0.0)
    base = ["ffmpeg", "-hide_banner", "-nostats", "-y", *seek_to(window["start"]), "-i", src]
    if window["limited"]:
        base += ["-t", f"{window['dur'] * plan.get('slow', 1) + lead:.3f}"]
    base += ["-map", f"0:{aplan['index']}", "-vn"]
    # Line the sound up with the first picture: fill a late start with silence, drop sound
    # from before the picture starts, and pad the end so it is never shorter than the picture
    # (the final join cuts it to the picture's exact length).
    sync = audio_sync(lead)
    slow = plan.get("slow", 1)
    stretch = audio_stretch(slow)
    if not aplan["clean"]:
        sync += stretch
        if lead < 0.001 and aplan["copy"]:
            # Map this exact stream from the original at mux time. Seeking to
            # zero and copying via Matroska can discard the negative-PTS AAC
            # priming packet and shift every remaining audio timestamp.
            return Path(src), None
        run(base + ["-af", sync + ",apad=pad_dur=3", "-c:a", "aac", "-b:a", aplan["bitrate"], out], "Converting the sound")
        return out, None
    chain = sync + "," + aplan["chain"] + stretch
    o, e = run(base + ["-af", chain + ",loudnorm=I=-16:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
               "Measuring loudness", capture=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", o + e, re.S)
    stats = json.loads(m.group(0)) if m else None
    target = -16.0
    if stats and stats.get("input_i") not in ("-inf", "inf") and float(stats["input_i"]) > -70:
        # How far quiet sound may be lifted depends on how much of it is background noise:
        # clean sound all the way, noisy sound at most 20 dB, sound that is mostly noise at
        # most 10 dB (lifting near-silence all the way mostly makes the noise loud)
        snr = ((aplan.get("analysis") or {}).get("snr"))
        most = 99.0 if (snr is None or snr >= 25) else 20.0 if snr >= 10 else 10.0
        target = min(-16.0, round(float(stats["input_i"]) + most, 1))
        # Near-silent sound can come back with "inf" or "-inf" in the measurement; loudnorm
        # refuses those, so they are left out (it then measures for itself) or set to 0
        meas = {k: finite(stats.get(k)) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}
        ln = f"loudnorm=I={target}:TP=-1:LRA=11"
        if None not in meas.values():
            ln += (f":measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:measured_LRA={meas['input_lra']}"
                   f":measured_thresh={meas['input_thresh']}:offset={finite(stats.get('target_offset')) or 0}"
                   ":linear=true")
        chain = chain + "," + ln + ":print_format=json"
    # The loudnorm flush can jump ahead just before its last three seconds.
    # Input gaps and leading silence were already handled by aresample.
    # Clock the filtered samples consecutively, including the limiter retry.
    finish_audio = ",apad=pad_dur=3,asettb=1/sr,asetpts=N"
    o, e = run(base + ["-af", chain + finish_audio, "-ar", "48000", "-c:a", "aac", "-b:a", rate, out],
               "Cleaning the sound", capture=True)
    after = measure_loudness(out)
    # loudnorm can fall short of the target (very quiet sound with a few loud peaks, or
    # short clips). Then lift the rest of the way with a plain gain and a peak limiter.
    # Near-silent sound is too quiet for it to measure at all ("-inf"): then it changed
    # nothing, and the level it started from is used instead
    before_i = finite((stats or {}).get("input_i"))
    now_i = finite((after or {}).get("input_i"))
    if now_i is None:
        now_i = before_i
    if before_i is not None and before_i > -70 and now_i is not None and abs(now_i - target) > 1.5:
        gain = max(min(target - now_i, 20.0), -20.0)
        run(base + ["-af", chain + f",volume={gain:.2f}dB,alimiter=limit=0.89:level=disabled" + finish_audio,
                    "-ar", "48000", "-c:a", "aac", "-b:a", rate, out], "Evening out the loudness", capture=True)
        after = measure_loudness(out)
    if after:
        after = dict(after, output_i=after.get("input_i"))
    return out, {"before": stats, "after": after, "target": target}


def finite(v):
    """A measured number, or None if it is missing, not a number, or infinite."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def measure_loudness(path):
    """Loudness of a finished sound file, as loudnorm measures it."""
    o, e = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "loudnorm=print_format=json",
                "-f", "null", "-"], "Measuring loudness", capture=True, check=False)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", o + e, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


# ----------------------------------------------------------------- main job

class StepTimer:
    """Adds up how long each kind of work takes across all parts, for the summary."""
    NAMES = [("clean", "clean-up"), ("upscale", "upscale"), ("faces", "faces"), ("motion", "in-between frames"),
             ("encode", "encoding"), ("other", "other")]

    def __init__(self, state):
        self.t = state.setdefault("step_times", {})

    def add(self, key, since):
        self.t[key] = self.t.get(key, 0.0) + time.monotonic() - since
        return time.monotonic()


def time_breakdown(times, total):
    """'clean-up 2m 10s, upscale 1m 05s, …' for the summary; the rest counts as other."""
    times = dict(times or {})
    known = sum(v for k, v in times.items() if k != "other")
    times["other"] = max(total - known, 0.0)
    parts = [f"{label} {fmt_time(times[k])}" for k, label in StepTimer.NAMES if times.get(k, 0) >= 1]
    return ", ".join(parts)


# Seconds per million pixels on the M6. Small inputs have proportionally
# more padding and setup work. Keep the older allowance for other models.
EST_CLEANUP, EST_X2, EST_X4, EST_ENCODE = 1.0, 1.05, 4.6, 0.012
EST_COMBINE = 0.2
EST_REBUILD = 0.3      # per million pixels of its own 4x picture
FASTER_HALF, FASTER_CLEAN = 0.88, 0.6   # share of the clean-up time Faster saves
EST_OWN = 0.13          # Faster's own network, cleaning and enlarging together
EST_LIGHT = 0.25        # Faster's lighter upscaler, for 2x and 4x: 0.18 to 0.21 s for a 720p frame
UNITS_SAVE = 0.45       # share of the upscaling time the matrix units save


def estimate_motion(plan, W, H, n_out, apple=False):
    """Seconds for in-between frames. RIFE takes about 0.085 s per frame of a standard HD export, Apple's way
    0.035 (0.075 at 4K)."""
    mp = W * H / 1e6
    seconds = (0.02 + 0.0065 * mp if apple else min(0.06 * mp, 0.02 + 0.032 * mp)) * n_out
    # Without a higher frame rate it only works where the camera skipped frames, if it did
    return seconds if plan["interp"] else seconds * 0.3 if plan.get("fill_gaps") else 0


def estimate_seconds(plan, window, W, H, base, out_fps):
    """A rough time for the whole job, from the measured speeds above."""
    n_in = float(window["dur"]) * float(base)
    n_out = float(window["dur"]) * float(out_fps) * plan.get("slow", 1)
    mp_in = plan["src_size"][0] * plan["src_size"][1] / 1e6
    mp_out = W * H / 1e6
    t = 0.0
    if (plan.get("cleanup") or {}).get("strength"):
        # Rebuild also needs the key frames before each part cleaned: about 40 frames for each 10 s
        ahead = 40 * max(0.0, float(window["dur"]) / 10 - 1) if plan["ai_model"] == "relayvsr" else 0
        t += EST_CLEANUP * mp_in * (n_in + ahead)
    if plan.get("combine"):
        t += EST_COMBINE * mp_in * n_in
    model = plan["ai_model"]
    if model == "relayvsr":
        t += (EST_REBUILD * 16 * math.prod(plan["feed"]) / 1e6 + 0.03 * mp_out) * n_in + 12
    elif model:
        rate = {"realesrgan-x2plus": EST_X2, "realesrgan-x4plus": EST_X4}.get(model, 6.0)
        t += rate * mp_in * n_in
    if plan.get("mix"):
        # Its own clean-up at half size, about 40 frames more for each 10 s, and loading the AI
        t += EST_CLEANUP / 4 * mp_in * (n_in + 40 * max(0.0, float(window["dur"]) / 10 - 1))
        t += (EST_REBUILD * 16 * math.prod(mix_feed(plan)) / 1e6 + 0.05 * mp_out) * n_in + 12
    t += estimate_motion(plan, W, H, n_out)
    setup = 5 if mp_in < 0.5 and not plan.get("faces") else 10
    return t + EST_ENCODE * mp_out * n_out + setup


def pending_frames(chunks, done):
    """Assume saved parts will verify. Add damaged parts back as they are found."""
    saved = set(done)
    return sum(c["end"] - c["start"] for i, c in enumerate(chunks) if i not in saved)


def resume_frame_estimate(state):
    """Project remaining frame work from saved part timings, excluding downtime."""
    chunks = state.get("chunks") or []
    done = state.get("done") or []
    times = state.get("step_times") or {}
    if not chunks or not done or not times:
        return None
    remaining = pending_frames(chunks, done)
    completed = chunks[-1]["end"] - remaining
    elapsed = sum(times.get(key, 0) for key, _ in StepTimer.NAMES if key != "other")
    if completed > 0 and remaining > 0 and elapsed > 0:
        return elapsed * remaining / completed
    return None


def combined_space(plan, base, duration):
    """Bytes for the second lossless copy that Combine frames makes."""
    return math.prod(plan["src_size"]) * 1.2 * float(base) * duration


def estimate_space(plan, duration, base, out_fps, part_frames, evidence):
    """Approximate bytes for the lossless file, working frames and one export."""
    w, h = plan["src_size"]
    W, H = plan["out_size"]
    src, dst = w * h, W * H
    depth = 2 if plan["analysis"].get("bits", 8) > 8 else 1
    prep = src * 0.5 * depth * float(base) * duration
    if plan.get("combine"):
        prep += combined_space(plan, base, duration)
        depth = 2
    frames = 0
    if not evidence:
        # Stages discard earlier PNGs. Estimate the largest simultaneous set.
        peak = src * depth + dst
        if plan["ai_model"]:
            peak = max(peak, src * (1 + plan["ai_scale"] ** 2) + dst)
        if plan["faces"]:
            peak = max(peak, dst * (3 if plan["ai_model"] else 2))
        if plan["interp"] or plan.get("fill_gaps"):
            peak = max(peak, dst * (1 + float(out_fps / base * plan.get("slow", 1))))
        frames = part_frames * 3 * 0.6 * peak
    duration *= plan.get("slow", 1)
    export = dst * (PRORES_BYTES if plan.get("prores") else 0.15) * float(out_fps) * duration
    if plan["audio"]:
        export += duration * 24000
    return prep, frames, export


def format_space(size):
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    return f"{math.ceil(size / 1e6)} MB"


def half_clean(plan, args):
    """Faster mode: the AI clean-up works on a half-size picture. For 4K and up, and since 1.15 for small
    video that the lighter upscaler enlarges."""
    if not getattr(args, "faster", False) or not (plan.get("cleanup") or {}).get("strength"):
        return False
    return math.prod(plan["src_size"]) >= HALF_CLEAN_PIXELS or half_small(plan, args)


def half_small(plan, args):
    """Measured in real exports against the original at 1080p, half size compared with whole: small text the
    same, faces and noisy clips up to 0.4 dB less, no difference to the eye except the faintest lines. Dark
    video lost up to 0.7 dB, and part of a guitar string once brightened, so it keeps the whole size. So do
    1080p sources (0.8 dB less on small text), Combine frames and a full setting made by hand."""
    if (math.prod(plan["src_size"]) >= 1920 * 1080 or not light_upscale(plan, args) or args.cleanup == "full"
            or plan.get("combine") or plan.get("unblur")):
        return False
    lifted = plan.get("tone") or plan.get("tone_phases") or plan.get("zones") or plan.get("shadow_grain")
    return bool(not lifted and plan["analysis"]["l_p90"] >= LIT_P90[0])


@lru_cache(maxsize=1)
def matrix_units():
    """Apple M5 or later: its graphics cores have matrix units."""
    try:
        name = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    except OSError:
        return False
    chip = re.match(r"Apple M(\d+)", name)
    return bool(chip) and int(chip[1]) >= 5


def quick_upscale(plan, args):
    """Real-ESRGAN on the matrix units, for any size: closer to full precision than the usual way."""
    return bool(matrix_units() and plan.get("ai_model") in ("realesrgan-x2plus", "realesrgan-x4plus"))


def light_upscale(plan, args):
    """Faster mode: the lighter upscaler (1.13), about three times as fast at 2x and more at 4x."""
    if not getattr(args, "faster", False) or args.ai_4x or plan.get("worn_full") or plan.get("ai_model") not in ("realesrgan-x2plus", "realesrgan-x4plus"):
        return False
    try:
        import faster
        return digest(LIGHT_WEIGHTS) == faster.LIGHT_DIGEST
    except (ImportError, OSError):
        return False


def leave_noise(plan, args):
    """Faster mode: light noise in well-lit video is left to the lighter upscaler, which smooths it by itself
    (1.14). About half the time. Measured on four real clips against the original, at 1.5x:
    - noise below 1.8: as close or closer, at most 9% more flicker. From 2.1 on flicker could grow by a quarter and more.
    - compression: as close or closer down to 0.04 bits a pixel, up to 0.6 dB worse below that.
    Dark video keeps the separate step (23% more flicker without), and so does a full setting made by hand."""
    c, a = plan.get("cleanup") or {}, plan["analysis"]
    if not c.get("strength") or args.cleanup == "full" or plan.get("combine") or not light_upscale(plan, args):
        return False
    lifted = plan.get("tone") or plan.get("tone_phases") or plan.get("zones") or plan.get("shadow_grain")
    bits = a.get("bpp")
    if bits is not None and bits * CODEC_CREDIT.get(a.get("codec"), 1.0) < 0.06:
        return False
    return bool(not lifted and a["l_p90"] >= LIT_P90[0] and a["noise"] < 1.8 and a.get("noise_peak", 99) < 3
                and a.get("grain", 0.0) < GRAIN_FULL
                and block_score(a) < 2.2)


def look_at_faces(plan, src, window, tones, a):
    """(how colourful, how light) each face is in a few frames, after the brightening in tones."""
    script, repo = HERE / "face_colour.py", Path(CODEFORMER)
    if not script.is_file() or not (repo / "weights/facelib/detection_Resnet50_Final.pth").is_file():
        return None
    first, last = window["start"], window["start"] + window["dur"]
    w, h = plan["src_size"]
    small = min(1.0, 720 / min(w, h))
    w, h = even(w * small), even(h * small)
    vf = ",".join([f for f in (a.get("head_vf"),) if f] + [f"scale={w}:{h}:in_color_matrix={a['matrix']}:in_range={a['range']}:flags=area,format=rgb24"])
    used, data = [], []
    for ph in tones:
        t0, t1 = max(ph["t0"], first), min(ph["t1"], last)
        n = max(2, 6 // len(tones))
        for frame in grab_frames(src, [t0 + (t1 - t0) * (k + 0.5) / n for k in range(n)], vf, "rgb24", w, h, window, a["video_index"]):
            used.append(ph["tone"])
            data.append(frame.tobytes())
    told = json.dumps({"width": w, "height": h, "tones": used}).encode() + b"\n"
    p = subprocess.run([sys.executable, "-W", "ignore", str(script), str(repo)], input=told + b"".join(data), capture_output=True, timeout=180)
    said = p.stdout.decode(errors="replace")
    light = re.search(r"^light (\[.*\])$", said, re.M)
    return json.loads(re.search(r"^faces (\[.*\])$", said, re.M).group(1)), json.loads(light.group(1)) if light else []


def ease_colours(plan, src, args, window):
    """Dark video whose faces would come out more colourful than skin ever is: ease all colours by the same amount.
    How much colour is right can't be told from the light alone, and a fixed lower setting turned other video grey."""
    tones = [ph for ph in plan["tone_phases"] if ph["tone"]] if plan.get("tone_phases") else [{"tone": plan["tone"], "t0": -1e9, "t1": 1e9}]
    a = plan["analysis"]
    try:
        seen = look_at_faces(plan, src, window, tones, a)
        if not seen:
            return
        found = seen[0]
    except Exception as e:                      # only a finer choice of colour: the export goes on without it
        log(f"\nThe colour of faces wasn't measured: {e!r}")
        return
    log(f"\nColour of the faces after brightening: {found}")
    much = statistics.median(found) if len(found) >= 2 else 0.0
    if much > SKIN_MOST * 1.03:
        for ph in tones:
            ph["tone"]["sat"] = round(max(SKIN_MOST / much, 0.6), 3)
        plan["notes"].append("faces would come out too colourful → colours eased")


def spare_silhouettes(plan, src, window):
    """Automatic lifts areas in shade for the people in them. Rocks before a sunset, trees or furniture measure the same,
    and lifted they only turned from black to grey: so without a face in the shade it stays off, and is suggested."""
    try:
        seen = look_at_faces(plan, src, window, [{"tone": None, "t0": -1e9, "t1": 1e9}], plan["analysis"])
    except Exception as e:                      # the lift stays, as before
        log(f"\nFaces in the shade weren't looked for: {e!r}")
        return
    if seen is None:
        return
    log(f"\nLight of the faces before lifting the shade: {seen[1]}")
    if not any(v < SHADED_FACE for v in seen[1]):
        plan["zones"], plan["shade_hint"] = None, True


def new_plan(src, info, args, window):
    """The plan of a new job. It is saved with the job, so one that was begun before keeps its own."""
    plan = build_plan(src, info, args, window)
    if plan.get("zones") and args.shadows == "auto":
        spare_silhouettes(plan, src, window)
    if much_lifted(plan) and not args.dry_run:
        ease_colours(plan, src, args, window)
    if plan.get("unblur") and own_network(plan, args):
        plan["pre_filters"] = plan["pre_filters"].replace(plan.pop("unblur_filter") + ",", "")
        plan["unblur"] = None
        try:
            import own
            plan["soft"] = not plan.get("clean_night") and digest(own.SOFT_WEIGHTS) == own.SOFT_DIGEST      # without them the general weights do it, as in 1.54
        except OSError:
            plan["soft"] = False
    if not plan.get("unblur") and leave_noise(plan, args):
        plan["cleanup"] = {"strength": None, "level": plan["cleanup"]["level"], "left": True}
    return plan


def quick_clean(plan, args):
    """Faster mode: quicker noise removal, for any size."""
    return bool(getattr(args, "faster", False) and (plan.get("cleanup") or {}).get("strength"))


def own_network(plan, args):
    """Faster mode: this app's own network cleans and enlarges in one go (1.51), for the video whose clean-up took longest:
    noisy dark, dim (since 1.52, with weights of its own), soft (its own since 1.55) or squeezed. On 8 scenes of these kinds it had never seen it kept more of the real structure than the
    standard way (88.2 of 100 against 86.9) and came 0.2 dB closer, at most 0.1 further. Clean video, strong
    grain in good light (old film, tape), small and 10-bit video, and AI detail turned down keep the way they had."""
    if (not getattr(args, "faster", False) or args.evidence or args.ai_4x or args.ai_free or args.ai_mix != 1 or args.cleanup in ("off", "full")
            or plan.get("ai_model") not in ("realesrgan-x2plus", "realesrgan-x4plus", None) or hasattr(args, "combine") and args.combine
            or not any((plan.get("cleanup") or {}).get(k) for k in ("strength", "left"))       # nothing to clean: it sharpened what was filmed out of focus, and saves no time
            or plan.get("worn") and not (plan.get("tone") or plan.get("tone_phases"))      # strong grain in good light: twice the flicker
            or plan.get("mix") or plan["analysis"].get("bits", 8) > 8 or args.denoise not in ("auto", "off")):
        return False
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import own
        weights, wanted = (own.DIM_WEIGHTS, own.DIM_DIGEST) if plan.get("clean_night") else (own.WEIGHTS, own.DIGEST)
        if not own.LEAST <= math.prod(plan["src_size"]) <= own.MOST or digest(weights) != wanted:
            return False
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) >= 16 * 1024**3
    except (ImportError, OSError, ValueError, subprocess.SubprocessError):
        return False


def shot_lights(prep, size, n_frames, fps, cuts, color_range, area=None):
    """How light each shot is, for the own network: [first frame, [whole, dark part]]. One value for a whole shot, so nothing pumps."""
    import own
    crop = "crop={2}:{3}:{0}:{1}:exact=1,".format(*area) if area else ""       # without black bars
    w, h = area[2:] if area else size
    small = min(1.0, 180 / min(w, h))
    w, h = even(w * small), even(h * small)
    starts, found = [0] + [c for c in cuts if 0 < c < n_frames], []
    for a, b in zip(starts, starts[1:] + [n_frames]):
        n = max(3, min(12, int((b - a) / float(fps))))
        times = [(a + (b - a) * (k + 0.5) / n) / float(fps) for k in range(n)]
        seen = []
        for t in times:
            p = subprocess.run(["ffmpeg", "-v", "error", *seek_to(t), "-i", str(prep), "-frames:v", "1", "-vf",
                                f"{crop}scale={w}:{h}:in_range={color_range}:flags=area,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
            if len(p.stdout) == w * h * 3:
                seen.append(np_mod().frombuffer(p.stdout, np_mod().uint8).reshape(h, w, 3))
        found.append([a, own.light_of(seen) if seen else [1.0, 1.0]])
    return found


def stored_grid(plan, window):
    """Where the squares of the stored video begin in the frames the own network gets: columns and rows cut off before them,
    or None if the video was steadied or stretched first, and its squares no longer lie on every eighth line."""
    if any(f in plan["pre_filters"] for f in ("scale=", "deshake=", "vidstabtransform=", "unsharp=", "perspective=")):
        return None
    return [int(v) % 8 for v in window[0][:2]] if window else [0, 0]


def own_part(tmp, plan, state, ch, count, pos, head, tail, tones, faces, images):
    """One part through the own network: frames in tmp/in, the result in tmp/up, already at the final size. The first
    `head` and last `tail` frames only show it what comes before and after. False if it couldn't."""
    files, around = frame_files(tmp / "in"), tmp / "around"
    around.mkdir()
    for i, f in enumerate(reversed(files[:head]), 1):
        f.rename(around / f"b{i}.png")
    for i, f in enumerate(files[len(files) - tail:] if tail else [], 1):
        f.rename(around / f"a{i}.png")
    for i, f in enumerate(files[head:len(files) - tail], 1):
        f.rename(tmp / "in" / f"{i:08d}.png")
    if pos is not None:
        compact_frames(tmp / "in", pos)
    slots = pos if pos is not None else list(range(count))
    cuts = [next((i for i, q in enumerate(slots) if q >= c), len(slots)) for c in ch["cuts"]]
    lights = [next(v for a, v in reversed(state["own_light"]) if a <= ch["start"] + q) for q in slots]
    clean = tmp / ("clean" if faces else "none")
    job = {"in": str(tmp / "in"), "around": str(around), "up": str(tmp / "up"), "clean": str(clean) if faces else None,
           "plain": str(tmp / "plain") if faces else None, "out": list(plan["out_size"]), "cuts": cuts,
           "light": lights, "tones": tones, "zones": plan.get("zones"), "night": bool(plan.get("clean_night")), "soft": bool(plan.get("soft")), "squares": bool(plan.get("squares")), "grid": stored_grid(plan, state["window"])}
    log(f"\nown network: {len(slots)} frames, light {sorted(set(map(tuple, lights)))}, cuts {cuts}, around {head} and {tail}")
    with open(LOG, "a") as lf:
        done = images.run("own", [json.dumps(job)], lf, tmp / "up", len(slots))
    remove_tree(around)
    if not done:
        for d in ("up", "clean", "plain"):
            if (tmp / d).exists():
                remove_tree(tmp / d)
    return done


def combine_problem(plan):
    """Why Combine frames can't be used for this video, or None if it can."""
    if not (plan.get("cleanup") or {}).get("strength") and not plan.get("blend_only"):
        return "it needs noise removal on"
    if math.prod(plan["src_size"]) > COMBINE_PIXELS:
        return "it only does video up to 2560×1440"
    if not (HERE / "combine.py").is_file():
        return "its file is missing"
    return None


def faster_problem(plan, args, shared_worker, sizes=True, both=False, light=False):
    """Why Faster mode can't be used for this job, or None if it can."""
    try:
        import faster
    except ImportError:
        return "its files are missing or damaged"
    return faster.unsuitable(plan, args, shared_worker, digest, sizes, both, light)


def show_estimates(plan, window, base, out_fps, args, parent):
    duration = window["dur"]
    full, found = plan, bars_to_skip(plan, args)
    if found:
        plan = between_bars(plan, found)
    seconds = estimate_seconds(plan, window, *plan["out_size"], base, out_fps)
    if plan["ai_model"] == "relayvsr":
        args = argparse.Namespace(**{**vars(args), "faster": False})     # its own networks, Faster has nothing to change
    if own_network(plan, args):
        rate = {None: 0, "realesrgan-x4plus": EST_X4}.get(plan["ai_model"], EST_X2)
        mp = math.prod(plan["src_size"]) / 1e6 * float(base) * duration
        strong = bool((plan.get("cleanup") or {}).get("strength"))
        seconds -= ((EST_CLEANUP if strong else 0) + (EST_COMBINE if plan.get("combine") else 0)
                    + rate - EST_OWN) * mp
        args = argparse.Namespace(**{**vars(args), "faster": False, "own": True})
    if getattr(args, "own", False):
        pass
    elif half_clean(plan, args):
        # Measured with whole half-size frames: 33 s against 180 s of clean-up, then 30% less in one
        # pass and 24% less by windows
        seconds -= FASTER_HALF * EST_CLEANUP * math.prod(plan["src_size"]) / 1e6 * float(base) * duration
    elif quick_clean(plan, args):
        # Measured: 1.24 s against 1.78 s for a 1080p frame, 0.59 s against 0.81 s at 720p, then 30%
        # less in one pass and 24% less by windows
        seconds -= FASTER_CLEAN * EST_CLEANUP * math.prod(plan["src_size"]) / 1e6 * float(base) * duration
    if getattr(args, "own", False):
        pass
    elif light_upscale(plan, args):
        rate = EST_X4 if plan["ai_scale"] == 4 else EST_X2
        seconds -= (rate - EST_LIGHT) * math.prod(plan["src_size"]) / 1e6 * float(base) * duration
    elif getattr(args, "faster", False) and not half_clean(plan, args) and faster_problem(plan, args, True, both=quick_upscale(plan, args)) is None:
        # The Neural Engine. Measured: about 60% of the upscaling time is hidden behind the clean-up, or saved
        # by sharing the frames when there is none
        rate = EST_X4 if plan["ai_scale"] == 4 else EST_X2
        seconds -= 0.6 * rate * math.prod(plan["src_size"]) / 1e6 * float(base) * duration
    elif quick_upscale(plan, args):
        # Measured: 0.48 s against 0.89 s for a 720p frame
        rate = EST_X4 if plan["ai_scale"] == 4 else EST_X2
        seconds -= UNITS_SAVE * rate * math.prod(plan["src_size"]) / 1e6 * float(base) * duration
    if quick_motion(args, base) and math.prod(plan["out_size"]) >= MOTION_PIXELS:
        n_out = float(out_fps) * duration * plan.get("slow", 1)
        seconds -= estimate_motion(plan, *plan["out_size"], n_out) - estimate_motion(plan, *plan["out_size"], n_out, True)
    if plan["faces"]:
        # M6 conversation benchmark, rounded. No detection pass during a dry run.
        per_face = 0.40 * float(base) * duration
        seconds += per_face
        say(f"  Estimated total on a recent Mac with one face per frame: {fmt_estimate(seconds)}"
            f" (two faces: {fmt_estimate(seconds + per_face)}).")
    else:
        say(f"  Estimated total on a recent Mac: {fmt_estimate(seconds)}.")
    if seconds > 7200:
        say("  For a shorter test use --preview. Keep the Mac plugged in for the full run.")
    q = Fraction(plan["ratio"]).denominator
    part = max(q, int(float(base) * args.chunk_seconds) // q * q)
    count = min(math.ceil(duration * float(base)), part + 1)
    prep, frames, export = estimate_space(full, duration, base, out_fps, count, args.evidence)
    # During joining, the encoded parts coexist with the final file.
    peak = prep + export + max(frames, export)
    free = free_space(parent)
    say(f"  Estimated peak disk use: {format_space(peak)} including the output"
        f" (about {format_space(export)}). " + ("The drive doesn't say how much is free." if free is None
                                                else f"Free now: {format_space(free)}."))
    if free is not None and peak > free:
        hint = "Try a smaller --chunk-seconds value." if frames > export and part > float(base) else "Try a shorter preview."
        say(f"  The full estimate exceeds free space. {hint}")


def fmt_estimate(sec):
    if sec < 60:
        return f"about {max(5, 5 * round(sec / 5))} s"
    if sec < 3600:
        return f"{max(1, round(sec / 60))} min"
    h = sec / 3600
    rounded = round(h, 1) if h < 10 else round(h)
    return "1 hour" if rounded == 1 else f"{rounded:g} hours"


def free_space(path):
    """Free bytes, or None when the drive doesn't say. Some network drives report a size of 0."""
    usage = shutil.disk_usage(path)
    return usage.free if usage.total > 0 else None


def free_or_endless(path):
    free = free_space(path)
    return math.inf if free is None else free


def disk_check(path, need_bytes, hint="Free up space, or use --chunk-seconds 4 to use less temporary space."):
    free = free_space(path)
    if free is not None and free < need_bytes:
        raise Stop(f"Not enough free disk space. This needs about {need_bytes / 1e9:.1f} GB free "
                   f"next to the output file, and there are {free / 1e9:.1f} GB.\n{hint}")


def jobs_for(args):
    """Reserve all inputs and planned outputs before processing any file."""
    def identity(path):
        return unicodedata.normalize("NFD", str(path.resolve())).casefold()

    sources = []
    for name in args.videos:
        if not Path(name).expanduser().exists():
            name = name.strip().strip("'\"")
        sources.append(Path(name).expanduser().absolute())
    reserved = {identity(src) for src in sources}
    suffix = ("_preview" if args.preview else "_enhanced") + (".mov" if getattr(args, "prores", False) else ".mp4")
    jobs = []
    for src in sources:
        out = Path(args.out).expanduser().absolute() if args.out else src.with_name(src.stem + suffix)
        for dest in (out, out.with_suffix(".summary.txt")):
            key = identity(dest)
            if key in reserved or dest.is_symlink() or (dest.exists() and
                    (not dest.is_file() or any(src.exists() and dest.samefile(src) for src in sources))):
                raise Stop(f"Input or output path conflict: {dest}. Choose another destination.")
            if dest.exists() and not args.overwrite and not args.dry_run:
                raise Stop(f"Already exists: {dest}. Choose another name or use --overwrite.")
            reserved.add(key)
        jobs.append((src, out))
    return jobs


def settle(path):
    """Ask the drive to really store a file, so a power cut can't leave it empty."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", 51))
    except OSError:
        try:
            os.fsync(fd)
        except OSError:
            pass
    finally:
        os.close(fd)


def publish(tmp, dest, overwrite):
    settle(tmp)
    if overwrite:
        os.replace(tmp, dest)
    else:
        # Exclusive creation even if another export finished after preflight.
        try:
            os.link(tmp, dest)
        except OSError as exc:
            if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS):
                raise
            # External volumes such as exFAT may lack hard links. Reserve the name with an empty
            # file, closed again because network drives can refuse to replace an open one.
            dest.open("xb").close()
            try:
                os.replace(tmp, dest)
            except OSError:
                if tmp.exists() and dest.lstat().st_size == 0:
                    dest.unlink()
                raise
        else:
            tmp.unlink()


def stream_length(stream):
    """How long the file says a track is, in seconds, or None."""
    length = finite(stream.get("duration"))
    if length is None:       # Matroska keeps it in a tag, as 00:01:02.500
        m = re.fullmatch(r"(\d+):(\d+):([\d.]+)", str((stream.get("tags") or {}).get("DURATION", "")))
        if m:
            length = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    return length


TEXT_SUBTITLES = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


def more_tracks(info, plan, args):
    """The other sound tracks and the subtitles that an MP4 or MOV can hold, and how many it can't."""
    streams = info["streams"]
    main = (plan["audio"] or {}).get("index")
    sounds = [] if args.no_audio or main is None else [s for s in streams if s.get("codec_type") == "audio" and s.get("index") != main]
    titles = [s for s in streams if s.get("codec_type") == "subtitle"]
    keep = ([s for s in sounds if s.get("codec_name") not in (None, "", "none", "unknown") and s.get("channels")],
            [s for s in titles if s.get("codec_name") in TEXT_SUBTITLES])
    return *keep, len(sounds) - len(keep[0]), len(titles) - len(keep[1])


def lost_tracks(sounds, titles):
    """Notices for the ones that can't be kept."""
    found = []
    if sounds:
        found.append(f"{sounds} other sound track{'s' * (sounds > 1)} can't be kept and {'are' if sounds > 1 else 'is'} not in this export.")
    if titles:
        found.append(f"{titles} subtitle track{'s' * (titles > 1)} can't be kept and {'are' if titles > 1 else 'is'} not in this export.")
    return found


def shift_titles(text, start, slow, end):
    """Subtitles (SRT) on the clock of the finished video: a preview starts later, slow motion runs longer."""
    clock = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"
    cues = list(re.finditer(rf"^(?:\d+[ \t]*\n)?{clock} --> {clock}.*$", text.replace("\r", ""), re.M))
    text, out = text.replace("\r", ""), []

    def stamp(s):
        ms = round(s * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    for i, m in enumerate(cues):
        n = [int(x) for x in m.groups()]
        a, b = ((h * 3600 + mi * 60 + s + ms / 1000 - start) * slow for h, mi, s, ms in (n[:4], n[4:]))
        a, b = max(a, 0.0), min(b, end)
        words = text[m.end():cues[i + 1].start() if i + 1 < len(cues) else len(text)].strip("\n")
        if b - a > 0.001 and words.strip():
            out.append(f"{len(out) + 1}\n{stamp(a)} --> {stamp(b)}\n{words}\n")
    return "\n".join(out)


def prepare_tracks(src, info, plan, window, args, workdir, length):
    """The other sound tracks and the subtitles, each in a file of its own and on the finished video's clock.
    They are never cleaned. One that can't be read is left out and reported; it must not cost the export."""
    sounds, titles, _, _ = more_tracks(info, plan, args)
    slow, lead = plan.get("slow", 1), float(window.get("v_lead") or 0.0)
    kept, failed = [], {"audio": 0, "subtitle": 0}
    for s in sounds + titles:
        kind = s["codec_type"]
        made = workdir / f"track_{s['index']}.{'m4a' if kind == 'audio' else 'srt'}"
        try:
            if kind == "audio":
                base = ["ffmpeg", "-hide_banner", "-nostats", "-y", *seek_to(window["start"]), "-i", src]
                if window["limited"]:
                    base += ["-t", f"{window['dur'] * slow + lead:.3f}"]
                channels = int(s["channels"])
                run(base + ["-map", f"0:{s['index']}", "-vn", "-af", audio_sync(lead, slow) + ",apad=pad_dur=3", "-c:a", "aac",
                            "-b:a", "128k" if channels == 1 else f"{max(192, 64 * channels)}k", made], "Keeping another sound track")
                if not any(x.get("codec_type") == "audio" for x in ffprobe(made)["streams"]):
                    raise Stop("empty")
            else:
                run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", src, "-map", f"0:{s['index']}", "-c:s", "srt", made], "Keeping the subtitles")
                text = shift_titles(made.read_text("utf-8", "replace"), window["start"] + lead, slow, length)
                if not text:
                    continue            # nothing is said in this part of the video
                made.write_text(text, "utf-8")
        except (Stop, OSError, ValueError):
            failed[kind] += 1
            continue
        kept.append((kind, s, made))
    return kept, failed


def sound_end(end):
    """MP4 uses the last packet duration to trim encoder padding. A plain
    -t drops later packets but can keep a fraction of an extra block."""
    return f"setts=duration='if(gt(DURATION,0),max(1,min(DURATION,round({end:.9f}/TB)-PTS)),DURATION)'"


def track_options(kept, first_input, sounds_before, length):
    """FFmpeg's options for joining them in."""
    at, count, inputs = {"audio": sounds_before, "subtitle": 0}, 0, []
    cmd = ["-disposition:a:0", "default"] if sounds_before and any(k == "audio" for k, *_ in kept) else []
    for kind, s, made in kept:
        letter, n = kind[0], at[kind]
        inputs += ["-i", made]
        cmd += ["-map", f"{first_input + count}:0", f"-c:{letter}:{n}", "copy" if kind == "audio" else "mov_text"]
        if kind == "audio":
            cmd += [f"-bsf:a:{n}", sound_end(length)]
        tags, how = s.get("tags") or {}, s.get("disposition") or {}
        for key, value in (("language", tags.get("language")), ("title", tags.get("title")), ("handler_name", tags.get("title") or tags.get("handler_name"))):
            if value:
                cmd += [f"-metadata:s:{letter}:{n}", f"{key}={value}"]
        marks = [d for d in ("default", "forced", "hearing_impaired", "visual_impaired", "comment") if how.get(d) and not (kind == "audio" and d == "default")]
        cmd += [f"-disposition:{letter}:{n}", "+".join(marks) or "0"]
        at[kind] += 1
        count += 1
    return inputs, cmd


def left_out(info, plan, window, args, picture_end):
    """Parts of the source that the finished video won't have, so nothing disappears unannounced."""
    found = []
    sounds = any(s.get("codec_type") == "audio" for s in info["streams"])
    if sounds and not args.no_audio:
        used = next((s for s in info["streams"] if s.get("index") == (plan["audio"] or {}).get("index")), None)
        length = stream_length(used) if used else None
        if length and picture_end is not None and not window["limited"]:
            zero = finite((info.get("format") or {}).get("start_time")) or 0.0     # some recordings start at 1000 s
            begins = finite(used.get("start_time"))
            after = (0.0 if begins is None else begins - zero) + length - picture_end
            if after > 1:
                found.append(f"The sound goes on for {fmt_time(after)} after the picture ends. That part is left out.")
    return found + lost_tracks(*more_tracks(info, plan, args)[2:])


def missing_picture(vs, picture_start, window, n_frames, base):
    """Seconds of picture the file promises but doesn't contain, as in a half-finished copy or
    download. 0 when nothing is missing, or when the file doesn't say how long its picture is."""
    length = stream_length(vs)
    if length is None:
        return 0.0
    promised = min(window["dur"], picture_start + length - window["start"]) - window.get("v_lead", 0.0)
    missing = promised - n_frames / float(base)
    return missing if missing > max(1.0, 2 / float(base)) else 0.0


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_unchanged(src, original):
    """Check for edits, a replaced path or a missing drive between processing stages."""
    try:
        current = src.stat()
    except OSError:
        current = None
    if (current is None or not os.path.samestat(original, current)
            or original.st_size != current.st_size or original.st_mtime_ns != current.st_mtime_ns):
        raise Stop("The source changed or became unavailable. The destination was left untouched. "
                   "Restore the original file to resume, or use a new output name for a new source.")


def work_place(src, out, args, st):
    """The job's identity and its hidden folder beside the output."""
    options = {k: v for k, v in vars(args).items()
               if k not in ("sources", "videos", "out", "overwrite", "dry_run", "keep_temp", "work_folder")}
    job = json.dumps([VERSION, str(src.resolve()), st.st_size, st.st_mtime_ns,
                      str(out), options], sort_keys=True)
    token = hashlib.sha256(job.encode()).hexdigest()
    return token, out.parent / f".enhance-{token[:24]}.work"


def job_note(src, out, args):
    """What a hidden folder is for, so it can be found again after its source changed or went missing."""
    options = {k: v for k, v in vars(args).items()
               if k not in ("sources", "videos", "out", "overwrite", "dry_run", "keep_temp", "work_folder")}
    return json.loads(json.dumps({"source": str(src.resolve()), "output": str(out), "options": options}))


def lock_job(token, marker):
    """Reserve a job, or raise BlockingIOError if it is running. Some network drives accept every
    lock or none, so this Mac's own disk holds a second one. Keep the returned file open."""
    try:
        fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOLCK, errno.ENOSYS, errno.EBADF):
            raise
    folder = Path(tempfile.gettempdir()) / f"video-enhance-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    local = (folder / f"{token[:24]}.lock").open("a")
    try:
        fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        local.close()
        raise
    return local


def unfinished_work(src, out, args):
    """The folder an interrupted job left, or None if there is none or it isn't ours.
    Raises BlockingIOError if the job is running."""
    places = []
    if src.is_file():
        places.append(work_place(src, out, args, src.stat())[1])
    note = job_note(src, out, args)
    for work in sorted(out.parent.glob(".enhance-*.work")):
        try:
            if work not in places and json.loads((work / "job.json").read_text()) == note:
                places.append(work)
        except (OSError, ValueError):
            pass
    for work in places:
        marker = work / ".owner"
        if work.is_symlink() or not work.is_dir() or marker.is_symlink() or not marker.is_file():
            continue
        with marker.open() as lock:
            token = lock.read()
            if work.name != f".enhance-{token[:24]}.work":
                continue
            with lock_job(token, lock):
                return work
    return None


def enhance_one(src, out, args):
    global LOG
    LOG = None
    Output.saved = False
    st = src.stat() if src.is_file() else None
    if st is None:
        raise Stop(f"Can't find the file: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    token, work = work_place(src, out, args, st)
    try:
        work.mkdir(mode=0o700)
        created = True
    except FileExistsError:
        created = False
    marker = work / ".owner"
    if work.is_symlink() or not work.is_dir() or marker.is_symlink():
        raise Stop(f"Unsafe work folder: {work}")
    if not created and not marker.is_file():
        raise Stop(f"Unrecognized work folder: {work}")
    if created:
        # Closed at once: a network drive only stores a file when it is closed, and without its
        # marker a job can't be resumed after a dropped connection
        with marker.open("x") as f:
            f.write(token)
    with marker.open() as lock:
        try:
            local = lock_job(token, lock)
        except BlockingIOError:
            raise Stop("This job is already running.")
        if lock.read() != token:
            raise Stop(f"Unrecognized work folder: {work}")
        if any(work.resolve() in path.resolve().parents for path in args.sources):
            raise Stop("A video is inside the work folder. Move it before processing.")
        worker = FaceWorker()
        images = ImageWorker()
        encoder = PartEncoder()
        unreadable = False
        note = work / "job.json"
        if not note.exists() and not note.is_symlink():
            note.write_text(json.dumps(job_note(src, out, args)))
        try:
            process_job(src, out, args, work, not created, worker, images, st, encoder)
        except Exception as exc:
            unreadable = created and not (work / "state.json").exists()
            # Whatever step tripped over it, a full disk is the reason to give. Looked at before the
            # frames of the unfinished part are deleted below.
            left = [free_space(p) for p in (work, out.parent)]
            if any(f is not None and f < 50e6 for f in left) and "space" not in str(exc).lower():
                raise Stop("The disk is full. Free up space, then export again with the same settings: finished parts are kept.") from exc
            raise
        finally:
            try:
                encoder.close()
            finally:
                images.close()
                worker.close()
                # Frames of an unfinished part are always made again, so don't keep them
                if not args.keep_temp:
                    for name in ("tmp", "encoding"):
                        if not (work / name).is_symlink():
                            shutil.rmtree(work / name, ignore_errors=True)
                local.close()
                if (created and args.dry_run or unreadable) and not args.keep_temp:
                    shutil.rmtree(work, ignore_errors=True)      # a stopped estimate or unreadable file has nothing to resume
    # A finished job deletes its folder, but network drives can keep the marker while it is open
    if work.is_dir() and not any(f.name not in (".owner", "job.json") and not f.name.startswith("._")
                                 for f in work.iterdir()):
        shutil.rmtree(work, ignore_errors=True)


class PartEncoder:
    """Encode one finished part while the next part's AI work starts.

    The main thread alone records a part, after checking its length. FFmpeg runs in its own
    session, so stopping the app lets the finished part be saved instead of losing it.
    """
    STOP_SECONDS = 20

    def __init__(self):
        self.job = None

    def start(self, cmd, scratch, record):
        self.collect()
        log("\n$ " + " ".join(map(str, cmd)))
        output = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            output.close()
            raise
        self.job = proc, output, scratch, record

    def collect(self, wait=True, timeout=None):
        """Record the pending part. With wait=False, return at once if it is still encoding."""
        if self.job is None:
            return
        proc, output, scratch, record = self.job
        if not wait and proc.poll() is None:
            return
        proc.wait(timeout)
        self.job = None
        with output:
            output.seek(0)
            text = output.read().decode("utf-8", "replace")
        log(text[-20000:])
        if proc.returncode != 0:
            if "no space left on device" in text.lower():
                raise Stop("Encoding video ran out of disk space. Free space on the output drive and retry.")
            tail = "\n".join(text.strip().splitlines()[-12:])
            raise Stop(f"Encoding video failed.\n--- last lines from the tool ---\n{tail}")
        record()
        shutil.rmtree(scratch, ignore_errors=True)

    def close(self):
        """After a stop or an error, keep the finished part if it can still be saved."""
        if self.job is None:
            return
        proc, output, _, _ = self.job
        try:
            self.collect(timeout=self.STOP_SECONDS)
        except (Exception, KeyboardInterrupt) as exc:
            log(f"The part being encoded was not saved: {exc!r}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            output.close()
            self.job = None


def process_job(src, out, args, work, work_existed, worker, images, st, encoder):
    global LOG
    t0 = time.monotonic()
    if not src.is_file():
        raise Stop(f"Can't find the file: {src}")
    try:
        info = ffprobe(src)
    except Stop as exc:
        raise Stop(f"Cannot read {src.name}. Check that it plays locally and is fully downloaded.\n{exc}") from exc
    container = info.get("format", {})
    vs0 = next((s for s in info["streams"] if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")), None)
    if vs0 is None:
        raise Stop("This file has no video picture in it.")
    # Seeks are relative to the container start. Bound the preview to the first
    # picture stream when its end is known, even if another track keeps playing.
    file_start = finite(container.get("start_time")) or 0.0
    video_start = finite(vs0.get("start_time"))
    picture_start = max(0.0, video_start - file_start) if video_start is not None else 0.0
    picture_duration = finite(vs0.get("duration"))
    fmt_dur = (picture_start + picture_duration if picture_duration is not None and picture_duration > 0
               else finite(container.get("duration")) or 0.0)
    if fmt_dur <= 0:
        raise Stop("Could not tell how long this video is.")

    # Which part of the video to work on
    if args.preview:
        start = args.start if args.start is not None else max(0.0, fmt_dur / 3 - args.preview_seconds / 2)
        if start >= fmt_dur:
            raise Stop(f"Preview starts beyond the video. Choose --start below {fmt_dur:.3f} seconds.")
        dur = min(args.preview_seconds, fmt_dur - start)
        if start + dur <= picture_start:
            raise Stop(f"Preview ends before the first picture. Choose --start at or after {picture_start:.3f} seconds.")
        window = {"start": start, "dur": dur, "limited": True}
    else:
        window = {"start": 0.0, "dur": fmt_dur, "limited": False}
    window["in"] = []
    window["full_dur"] = fmt_dur
    # Some cameras start the sound before the picture.
    window["v_lead"] = max(0.0, picture_start - window["start"])

    LOG = work / "log.txt"
    log(f"==== enhance {VERSION} {time.ctime()} ====\n{src}\nargs: {vars(args)}")

    say(f"\n▶ {src.name}")
    say(f"  {int(vs0.get('width', 0))}×{int(vs0.get('height', 0))}, "
        f"{fmt_rate(frac(vs0.get('avg_frame_rate'), '0'))} fps, {fmt_time(fmt_dur)}"
        + (f"  (preview: {window['dur']:.0f} s from {fmt_time(window['start'])})" if args.preview else ""))

    # Reuse earlier work if the same job was interrupted
    source_unchanged(src, st)
    key = {"v": VERSION, "src": str(src.resolve()), "size": st.st_size, "mtime": int(st.st_mtime),
           "start": window["start"], "dur": window["dur"],
           "opts": {k: getattr(args, k) for k in ("res", "scale", "fps", "model", "cleanup", "stabilize", "no_faces", "faces",
                                                   "evidence",
                                                   "keep_audio", "no_audio",
                                                   "face_fidelity",
                                                   "ai_mix", "ai_free", "ai_4x", "shadows", "grain", "denoise", "no_color", "sharpen",
                                                   "chunk_seconds", "crf")}}
    hevc10 = getattr(args, "hevc10", False)
    if hevc10:
        key["opts"]["hevc10"] = True
    if getattr(args, "faster", False):
        key["opts"]["faster"] = True
    if hasattr(args, "combine"):
        key["opts"]["combine"] = args.combine
    if getattr(args, "slow", 1) > 1:
        key["opts"]["slow"] = args.slow
    if getattr(args, "prores", False):
        key["opts"]["prores"] = True
    if getattr(args, "softer_colors", False):
        key["opts"]["softer_colors"] = True
    if args.evidence:
        if vs0.get("color_space") not in ("bt709", "smpte170m", "bt470bg"):
            key["opts"]["colours"] = 2       # 1.23.0 reads unnamed HD colours right: don't mix with parts from before
    ending = "mov" if getattr(args, "prores", False) else "mp4"
    state_file = work / "state.json"
    time_before = 0.0

    def save_state():
        state["time_spent"] = time_before + time.monotonic() - t0
        state["esr_fallback"] = state.get("esr_fallback") or FALLBACK["esr"]
        if FALLBACK["esr_torch"]:
            state["esr_torch_fallback"] = True
        part = state_file.with_name("state.json.part")
        part.write_text(json.dumps(state, indent=1))
        settle(part)
        if state_file.exists():
            os.replace(state_file, backup)
        os.replace(part, state_file)          # never a half-written file if the Mac stops mid-write
    state, backup = None, state_file.with_name("state.json.bak")
    for saved in (state_file, backup):
        try:
            state = json.loads(saved.read_text())
            break
        except (OSError, ValueError):
            pass
    # The work directory token uses path, length and mtime. A copied file
    # can preserve all three. Hash once per render attempt, never per part.
    source_hash = None
    if not args.dry_run:
        source_hash = digest(src)
        source_unchanged(src, st)
    if state and state.get("key") == key:
        if source_hash and state.get("source_sha256") and state["source_sha256"] != source_hash:
            raise Stop("The source changed since the interrupted job. The destination was left untouched. "
                       "Restore the original file or choose a new output name.")
        plan = state["plan"]
        time_before = float(state.get("time_spent") or 0.0)
        say("  Picking up where the last run stopped.")
    elif args.dry_run:
        plan = new_plan(str(src), info, args, window)
        state = {"key": key, "plan": plan, "done": []}
    else:
        if state is not None or (work / "prep.done").exists():
            raise Stop("This export's saved progress can't be read, so it can't be resumed. Choose another output "
                       f"name to start again. The old parts are in {work}")
        plan = new_plan(str(src), info, args, window)
        state = {"key": key, "plan": plan, "done": []}
    if source_hash and not state.get("source_sha256"):
        # Also upgrade checkpoints written before source hashes were saved.
        source_unchanged(src, st)
        state["source_sha256"] = source_hash
        save_state()

    a = plan["analysis"]
    W, H = plan["out_size"]
    base = Fraction(plan["base_fps"])
    out_fps = Fraction(plan["out_fps"])
    ratio = Fraction(plan["ratio"])

    say("  Plan:")
    if hevc10:
        step("10-bit HEVC, SDR, 4:2:0. Encoding may take longer than the estimate.")
        if a.get("bits", 8) <= 8:
            step("The source is 8-bit. A 10-bit file cannot restore missing levels.")
    for n in plan["notes"]:
        step(n)
    length = stream_length(vs0)
    omitted = left_out(info, plan, window, args, None if length is None else picture_start + length)
    for n in omitted:
        step("⚠ " + n)
    others = more_tracks(info, plan, args)
    if others[0] or others[1]:
        step("kept as they are: " + " and ".join(f"{len(x)} {name}{'s' * (len(x) > 1)}" for x, name in
                                                    ((others[0], "other sound track"), (others[1], "subtitle track")) if x))
    cl = plan.get("cleanup") or {}
    bpp = a.get("bpp")
    squeeze = f", {bpp:.3f} bits per pixel" if bpp else ""
    if plan.get("combine") and not own_network(plan, args):
        step("each frame is combined with its neighbours first")
    if plan.get("unblur"):
        step(f"soft picture (blurred by about {plan['unblur']:.1f} pixels) → the blur is undone first")
    if own_network(plan, args) and not plan["ai_model"]:
        step(f"Faster: its own network cleans the picture (noise {max(a['noise'], a.get('grain', 0.0)):.1f}{squeeze}), from five frames at a time")
    elif own_network(plan, args):
        step(f"Faster: one network cleans (noise {max(a['noise'], a.get('grain', 0.0)):.1f}{squeeze}) and enlarges in one go, from five frames at a time")
    elif cl.get("strength"):
        step(f"AI clean-up of compression and noise: {cl['level']} (noise {max(a['noise'], a.get('grain', 0.0)):.1f}{squeeze})")
    elif cl.get("left"):
        step(f"light noise ({a['noise']:.1f}{squeeze}) → left to Faster's upscaler, which smooths it by itself")
    else:
        step(f"noise level {a['noise']:.1f}{squeeze} → clean-up: {plan['denoise']}")
    if plan.get("tone_phases"):
        ph = plan["tone_phases"]
        step(f"lighting changes {len(ph) - 1} time(s) → each part gets its own brightness setting:")
        for x in ph:
            p0, p1 = max(x["t0"], 0.0), min(x["t1"], float(window.get("full_dur") or window["dur"]))
            t = x["tone"]
            say(f"      {fmt_time(p0)}–{fmt_time(p1)}: "
                + (f"lifted (middle grey {t['mid_before']:.2f} → {t['mid_after']:.2f})" if t else "left as it is"))
    elif plan.get("tone"):
        t = plan["tone"]
        step(f"dark video → brightness lifted (middle grey {t['mid_before']:.2f} → {t['mid_after']:.2f}),"
             " one steady setting for the whole clip")
    if plan.get("zones"):
        step(f"areas in shade (about {plan.get('dark_share', 0) * 100:.0f}% of the picture) → lifted area by area; "
             "well-lit areas, and dark things in them, left as they are" + (f" (--shadows {args.shadows})" if args.shadows != "auto" else ""))
    if plan["color"]:
        step("fixing " + ", ".join(plan["color"]))
    if plan["ai_model"]:
        kind = "video AI upscale, uses neighbouring frames" if plan["ai_model"] == "realbasicvsr" else "Rebuild" if plan["ai_model"] == "relayvsr" else "AI upscale"
        step(f"{kind} {plan['src_size'][0]}×{plan['src_size'][1]} → {W}×{H} ({'its own network' if own_network(plan, args) else LIGHT_WEIGHTS.stem if light_upscale(plan, args) else plan['ai_model']})"
             + ("; new detail over the video's own colours" if plan["ai_model"] == "relayvsr" else
                "" if own_network(plan, args) else
                "; AI draws freely (--ai-free)" if args.ai_free else "; partly kept to the video's own shapes and detail" if plan.get("ai_share") else
                "; kept to the video's own shapes and detail"))
        if plan.get("mix"):
            step(("small, grainy video" if plan["worn"] else "small night video") + f" → {plan['mix']:.0%} of the picture comes from Rebuild, which brings back eyes, hair and texture (--model real leaves it out)")
    elif (W, H) != tuple(plan["src_size"]):
        step(f"plain resize, no AI {plan['src_size'][0]}×{plan['src_size'][1]} → {W}×{H} (Lanczos)")
    else:
        step(f"no upscale needed ({W}×{H})")
    step("face repair: " + ("on (half of each face, the other half is Rebuild's)" if plan["faces"] and plan["ai_model"] == "relayvsr" else "on (" + ((f"fidelity {args.face_fidelity}, smaller faces too in" if five_frames(plan) else f"fidelity {min(args.face_fidelity, 0.5)}, stronger for") + " grainy video)" if plan.get("worn") and args.face_fidelity <= 0.8
                                      else f"fidelity {args.face_fidelity})") if plan["faces"]
                            else "off (add --faces to turn it on)"))
    if plan.get("slow"):
        step(f"slow motion: {SPEEDS[plan['slow']]} speed, " + ("with AI in-between frames" if plan["interp"] else
             "all real pictures, no in-between frames needed"))
    step(f"motion: {fmt_rate(base / plan.get('slow', 1))} → {fmt_rate(out_fps)} fps (AI in-between frames)" if plan["interp"]
         else f"frame rate: {fmt_rate(out_fps)} fps")
    if plan["audio"] is None:
        step("sound: none")
    elif not plan["audio"]["clean"]:
        step("sound: copied" if plan["audio"]["copy"] else "sound: AAC, no cleaning")
    else:
        au = plan["audio"]
        bits = ["loudness levelled"]
        if au["hum"]:
            bits.insert(0, f"{au['hum']} Hz hum removed")
        if au["nr"]:
            bits.insert(0, "hiss reduced")
        step("sound: " + ", ".join(bits))
    show_estimates(plan, window, base, out_fps, args, out.parent)
    left = resume_frame_estimate(state)
    if left is not None:
        say(f"  Frame processing if saved parts pass verification · about {fmt_time(left)} left in this step")
    if args.dry_run:
        hints = setting_suggestions(plan, args)
        if getattr(args, "combine", False) and not plan.get("combine"):
            hints = [f"Combine frames has no effect here: {combine_problem(plan)}."] + hints[:2]
        brisk_motion = plan["interp"] and quick_motion(args, base) and math.prod(plan["out_size"]) >= MOTION_PIXELS
        if (getattr(args, "faster", False) and not quick_clean(plan, args) and not plan["faces"] and not brisk_motion
                and not light_upscale(plan, args)
                and faster_problem(plan, args, True, both=quick_upscale(plan, args)) is not None):
            hints = ["Faster has no effect here: it needs noise removal, Repair faces, in-between frames"
                     + (" or AI upscaling of video up to 1920×1088." if matrix_units() else ".")] + hints[:2]
        for hint in hints:
            say("  Suggestion · " + hint)
        say("\n  (--dry-run: nothing was processed)")
        if not args.keep_temp and not work_existed:
            shutil.rmtree(work, ignore_errors=True)
            LOG = None
        return

    check_tools(plan)

    # 1. Clean-up pass → lossless intermediate
    prep = work / "prep.mkv"
    video_map = f"0:{a['video_index']}"
    marker = work / "prep.done"
    # Older jobs only wrote "ok". Recreate their intermediate once, keeping
    # verified exports. Never use a partial replacement after another stop.
    preparation_done = (marker.is_file() and prep.is_file()
                        and bool(state.get("prep_sha256"))
                        and state["prep_sha256"] == digest(prep))
    if not preparation_done and (marker.exists() or state.get("prep_sha256")):
        say("  Rebuilding the missing or unverified cleaned video from the source.")
        marker.unlink(missing_ok=True)
    if not preparation_done:
        say("\n  Step 1 of 4: cleaning up the picture…")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", *seek_to(window["start"]), "-i", src]
        if window["limited"]:
            cmd += ["-t", f"{window['dur']:.3f}"]
        if plan.get("stab_detect"):
            det = ["ffmpeg", "-hide_banner", "-nostats", "-y", *seek_to(window["start"]), "-i", src.resolve()]
            if window["limited"]:
                det += ["-t", f"{window['dur']:.3f}"]
            run(det + ["-map", video_map, "-vf", plan["stab_detect"], "-f", "null", "-"],
                "Measuring camera shake", cwd=work)
        cmd += ["-abort_on", "empty_output", "-map", video_map, "-vf", plan["pre_filters"], "-c:v", "ffv1", "-level", "3", "-g", "1",
                *slices(*plan["src_size"]), "-an", "-sn", "-dn", prep.resolve()]
        cmd[cmd.index(src)] = src.resolve()
        # The lossless copy measured about 0.3 bytes per pixel per frame; 0.5 leaves room
        # for very noisy video, which packs less well
        est = a["size"][0] * a["size"][1] * 0.5 * float(base) * window["dur"]
        prep.unlink(missing_ok=True)      # an unfinished copy is no use, and its space is needed again
        disk_check(out.parent, est, "Free up space, or work on part of the video (--preview --start SECONDS "
                                    "--preview-seconds LENGTH).")
        try:
            run(cmd, "Cleaning up the picture", cwd=work)
        except BaseException:
            prep.unlink(missing_ok=True)  # don't leave a full disk full
            raise
    source_unchanged(src, st)
    n_frames = frame_count(prep)
    if n_frames < 1:
        raise Stop("The cleaned-up video has no frames.")
    if not preparation_done:
        if "n_frames" in state and n_frames != state["n_frames"]:
            raise Stop("The rebuilt video length changed. Use --out with a new filename to start fresh.")
        if not args.evidence and not args.no_color and even_light(prep, plan["src_size"], base, a["range"], n_frames):
            say("      The light flickers from frame to frame (a lamp, or bands from one). It is evened out.")
        state["prep_sha256"] = digest(prep)
        save_state()
        marker.write_text("ok")
    missing = missing_picture(vs0, picture_start, window, n_frames, base)
    if missing:
        say(f"      ⚠ The picture stops {fmt_time(missing)} early. The source may be incomplete or damaged.")
    omitted = left_out(info, plan, window, args,
                       None if missing else window["start"] + window.get("v_lead", 0.0) + n_frames / float(base))

    if "repeats" not in state:
        twice = []
        state["repeats"] = repeated_frames(src, window, plan, n_frames)
        source_unchanged(src, st)
        filmed = unsteadied(src, window, plan, prep) if state["repeats"] and args.stabilize and not args.evidence else prep
        doubled = stored_doubled(filmed, state["repeats"], plan["out_size"], base) if state["repeats"] and not args.evidence else None
        if doubled:
            state["repeats"] = doubled
            real = doubled.count("0")
            say((f"      This video has only {real} real pictures in its {n_frames} frames; the rest are copies." if real < 0.6 * n_frames else
                 f"      {n_frames - real} of {n_frames} frames are copies: parts of this video were filmed at a slower rate.")
                + (" In-between frames take their place." if args.fps != "keep" and (plan["interp"] or plan.get("fill_gaps")) else ""))
        elif (state["repeats"] and getattr(args, "faster", False) and plan["ai_model"] not in VIDEO_MODELS
                and (plan["ai_model"] or plan["faces"] or (plan.get("cleanup") or {}).get("strength"))):
            exact, state["repeats"] = state["repeats"], near_repeats(filmed, state["repeats"], plan["out_size"])
            twice = [i + 1 for i, (a, b) in enumerate(zip(exact, state["repeats"])) if a != b]
        # The recorder saved the old picture again where it lost one
        frozen = (frozen_frames(filmed, exact if twice else state["repeats"], plan["out_size"])
                  if state["repeats"] and (plan["interp"] or plan.get("fill_gaps")) else set())
        if filmed != prep:
            filmed.unlink(missing_ok=True)
        if frozen:
            state["combine_repeats"] = state["repeats"]      # so the good pictures come out exactly as without this
            state["repeats"] = "".join("1" if i in frozen else r for i, r in enumerate(state["repeats"]))
            twice = [i for i in twice if i - 1 not in frozen]
            say(f"      {len(frozen)} of {n_frames} frames are frozen: the old picture was saved again where one was lost.")
        if state["repeats"]:
            r = state["repeats"].count("1")
            if twice:
                say(f"      {len(twice)} of {n_frames} frames show the picture before again, as film in a 30 fps file does. Faster works on each picture once.")
            if r and (plan["interp"] or plan.get("fill_gaps")):
                pictures = small_pictures(prep)
                state["held"] = held_gaps(np_mod(), pictures, state["repeats"]) if len(pictures) == n_frames else []
                if doubled and args.fps == "keep":          # asked for the pictures as they are
                    real = [i for i, r_ in enumerate(doubled) if r_ == "0"]
                    state["held"] = [b for a, b in itertools.pairwise(real) if b - a > 1]
                # Film pictures that the file shows twice are shown twice again: nothing is missing there
                state["held"] = sorted({*state["held"], *twice})
            r -= len(twice)
            if r and not doubled:
                say(f"      {r} of {n_frames} frames repeat the picture before (the camera skipped them, or nothing moved)"
                    + ("; in-between frames will fill the gaps where things move" if plan["interp"] or plan.get("fill_gaps")
                       else "; each gap repeats the last real picture"))
        save_state()
    repeats = state.get("repeats")
    # In-between frames run when the frame rate goes up, and also just to fill the gaps
    # where the camera skipped frames (at the same frame rate)
    gaps = bool(repeats) and any(b - a > 1 and b not in (state.get("held") or ()) for a, b in
                                 itertools.pairwise([i for i, r in enumerate(repeats) if i == 0 or r == "0"]))
    motion = bool(plan["interp"] or (plan.get("fill_gaps") and gaps))
    state["filled_gaps"] = bool(motion and gaps)
    frames_from = prep
    if "own" not in state:
        state["own"] = "chunks" not in state and not state["done"] and own_network(plan, args)
    if state["own"] or "own_light" in state:        # also after it stopped working: no other look halfway
        plan["combine"] = False         # it looks at the frames around each one itself
    if state["own"]:
        if "own_light" not in state:
            state["light_cuts"] = scene_cuts(prep, base, n_frames)
            state["own_light"] = shot_lights(prep, plan["src_size"], n_frames, base, state["light_cuts"], a["range"], a.get("area"))
            save_state()
    if (plan.get("combine") and not hasattr(args, "combine") and not state["done"] and not state.get("combined_sha256")
            and combined_space(plan, base, window["dur"]) > free_or_endless(out.parent)):
        # Nobody asked for it, so a full disk doesn't stop the export
        say("      Not enough free disk space to combine frames, so this grainy video is exported without it.")
        plan["combine"] = False
        save_state()
    if plan.get("tone_phases") and "chunks" not in state and "light_cuts" not in state:
        state["light_cuts"] = scene_cuts(prep, base, n_frames)
    light_at_cuts(plan, state.get("light_cuts") or [], base, window["start"])
    shares = phase_shares(plan, range(n_frames), base, window["start"]) or []
    leave = {i for i, s in enumerate(shares) if s < plan["cleanup"]["strength"]}
    if plan.get("combine"):
        frames_from = work / "combined.mkv"
        if not (state.get("combined_sha256") and frames_from.is_file() and state["combined_sha256"] == digest(frames_from)):
            say("      Combining each frame with its neighbours…")
            frames_from.unlink(missing_ok=True)
            disk_check(out.parent, combined_space(plan, base, window["dur"]),
                       "Free up space, or leave out Combine frames.")
            try:
                area = None if args.stabilize else plan["analysis"].get("area")      # steadying moves the bars
                if "steady" not in state:            # a job begun before 1.9 keeps its look
                    # Not on dark video that is combined by itself: the filter smears dark things that move past each other
                    dim = plan.get("combine_grain") and not hasattr(args, "combine") and (plan.get("tone") or plan.get("tone_phases"))
                    state["steady"] = not state["done"] and not dim and can_steady(plan["src_size"])
                if "dark_grain" not in state:        # as does one from before 1.43
                    state["dark_grain"] = bool(not state["done"] and not plan.get("clean_night") and plan["cleanup"]["strength"]
                                               and (plan.get("tone") or plan.get("tone_phases")))
                try:
                    combine_frames(prep, frames_from, plan["src_size"], base, a["range"], n_frames, state.get("combine_repeats") or repeats, state["steady"], plan.get("combine_grain", 0.0), area=area, calm=bool(plan.get("clean_night")), dark=state["dark_grain"], leave=leave)
                except SteadyStopped:
                    say("      The extra step against flicker stopped working, combining without it.")
                    state["steady"] = False
                    combine_frames(prep, frames_from, plan["src_size"], base, a["range"], n_frames, state.get("combine_repeats") or repeats, grain=plan.get("combine_grain", 0.0), area=area, calm=bool(plan.get("clean_night")), dark=state["dark_grain"], leave=leave)
            except BaseException:
                frames_from.unlink(missing_ok=True)
                raise
            state["combined_sha256"] = digest(frames_from)
            save_state()
    if "chunks" not in state:
        rebuilding = plan["ai_model"] == "relayvsr" or bool(plan.get("mix"))
        needed = motion or plan["faces"] or rebuilding or state["own"]
        cuts = state["light_cuts"] if "light_cuts" in state else scene_cuts(prep, base, n_frames) if needed else []
        if rebuilding or state["own"]:
            state["cuts"] = cuts
        # Its parts join without a seam. A short video in four of them is saved while the next one is made
        seconds = min(args.chunk_seconds, max(2, n_frames / float(base) / 4)) if state["own"] else args.chunk_seconds
        state["chunks"] = chunk_list(n_frames, base, ratio, cuts if needed else [], seconds, repeats)
        state["n_frames"] = n_frames
        save_state()
    chunks = state["chunks"]
    if state.get("vsr_fallback"):      # keep one upscaler look across a resumed job
        FALLBACK["vsr"] = True
    if state.get("esr_fallback"):
        FALLBACK["esr"] = True
    if state.get("esr_torch_fallback"):
        FALLBACK["esr_torch"] = True

    # An interrupted part is regenerated from prep. Reclaim its scratch files
    # before checking free space, keeping verified chunks and state intact.
    tmp = work / "tmp"
    scratch = work / "encoding"
    for leftover in (tmp, scratch):
        if leftover.is_dir() and not leftover.is_symlink():
            remove_tree(leftover)
    # Rough temporary space for one chunk. Finished parts already take up their share of the
    # disk, so a resumed job only needs room for the parts that are left.
    per = max(c["end"] - c["start"] for c in chunks) + 1
    _, frames, export = estimate_space(plan, window["dur"], base, out_fps, per, args.evidence)
    unfinished = pending_frames(chunks, state["done"]) / n_frames
    export *= unfinished
    if unfinished:
        disk_check(out.parent, frames + export, "Free up space and retry. The finished parts are kept." if state["done"] else
                   "Free up space, or use --chunk-seconds 4 to use less temporary space." if args.chunk_seconds > 4 else
                   "Free up space and retry.")
    # Only worthwhile while a network is busy on the GPU. Two parts' frames then share the
    # disk, so keep the one-at-a-time route when space is tight.
    overlap = (len(chunks) > 1 and not args.evidence and
               bool(plan["ai_model"] or (plan.get("cleanup") or {}).get("strength")) and
               (free_space(out.parent) or 0) >= 2 * frames + export)

    # Only the picture between black bars goes through the AI (1.17)
    if "window" not in state:
        found = None if state["done"] else bars_to_skip(plan, args)
        state["window"] = found if found and bars_are_black(prep, plan["src_size"], found[0], a["range"]) else None
        save_state()
    whole = plan
    if state["window"]:
        plan = between_bars(plan, state["window"])
        W, H = plan["out_size"]
        say("      Black bars: only the picture between them ({}×{}) is worked on.".format(*plan["src_size"]))

    # 2. Per-chunk AI work
    say(f"\n  Step 2 of 4: processing {len(chunks)} part(s) of about {max(c['end'] - c['start'] for c in chunks) / float(base):.0f} s each…")
    remaining = pending_frames(chunks, state["done"])
    processing_time = 0.0
    processed = 0
    face_stats = {"frames": 0, "frames_with_faces": 0, "faces": 0, "skipped_small": 0, "reacquired": 0}
    timer = StepTimer(state)
    # Bound retained GPU memory for large inputs and other model pipelines.
    # Allow 720p with 2x ESR on higher-memory Macs. The 4x model's working
    # buffers scale with output area and keep the original smaller limit.
    pixels = math.prod(plan["src_size"])
    limit = 720 * 576
    if limit < pixels <= 1280 * 720 and sys.platform == "darwin" and plan["ai_scale"] <= 2:
        try:
            if int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) >= 16 * 1024**3:
                limit = 1280 * 720
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    both_networks = images      # Faster checks the memory for larger video itself
    if pixels > limit or plan["ai_model"] in VIDEO_MODELS:
        images = None
    # Keep one clean-up look across a resumed job, also one started before 4K was supported
    if "half_clean" not in state:
        state["half_clean"] = half_clean(plan, args) and not state["done"]
    half = state["half_clean"]
    # Face repair from the video before AI clean-up (1.8.2). An unfinished job keeps the way it started.
    if "face_source" not in state:
        state["face_source"] = not state["done"] and faces_from_source(plan)
    if "faster_sizes" not in state:
        # Faster's Neural Engine upscaling for more sizes and 4x. Saved once, like face_half below.
        state["faster_sizes"] = not state["done"]
    if "face_half" not in state:
        # Faster mode's half-precision face model. Saved once, so a resumed job keeps the way it started.
        state["face_half"] = bool(getattr(args, "faster", False) and not state["done"])
    # DicFace instead of CodeFormer, when it is there (1.37). An unfinished job keeps the one it started with.
    if "five" not in state:
        state["five"] = bool(plan["faces"] and not state["done"] and five_frames(plan))
    if state["five"]:
        need_file(DICFACE, "This video was started with it. Run install.sh --dicface, or start again with another --out name.")
    # The face parser on the Neural Engine, the face finder at half precision (1.12)
    if "face_neural" not in state:
        state["face_neural"] = state["face_half"] and not state["done"]
    if "quick_clean" not in state:
        state["quick_clean"] = quick_clean(plan, args) and not state["done"]
    brisk = state["quick_clean"]
    if "one_pass" not in state:
        state["one_pass"] = brisk and not state["done"]
    if "windows" not in state:
        state["windows"] = state["one_pass"] and not state["done"]
    if "deep" not in state:
        state["deep"] = state["windows"] and not state["done"]
    # The upscaler on the matrix units: closer to full precision, so a job keeps to one way here as well
    if "units" not in state:
        state["units"] = quick_upscale(plan, args) and not state["done"]
    FALLBACK["units"] = state["units"]
    # The lighter upscaler draws small details a little differently: one look for the whole video (1.13)
    if "light" not in state:
        state["light"] = light_upscale(plan, args) and not state["done"]
    FALLBACK["light"] = state["light"]
    # Both chips together for 1080p and without noise removal (1.11)
    if "both_chips" not in state:
        state["both_chips"] = bool(getattr(args, "faster", False) and state["units"] and not state["done"])
    # Apple's in-between frames. Saved once too: RIFE's look a little different.
    if "apple_motion" not in state:
        state["apple_motion"] = quick_motion(args, base) and not state["done"]
    FALLBACK["apple_motion"] = state["apple_motion"]
    # RIFE 4.25 made these frames in 1.18 and 1.19, and a job begun then goes on with it. It loses small things that move
    # over a plain background, where 4.6 doesn't, so now it is only used on trial.
    if "rife_new" not in state:
        state["rife_new"] = os.environ.get("ENHANCE_RIFE_NEW") == "1" and not state["done"] and all((RIFE_NEW / f"flownet.{k}").is_file() for k in ("param", "bin"))
    FALLBACK["rife_new"] = both_networks if state["rife_new"] else None
    # Lost frames along the path that the pictures around the gap show (1.49)
    if "bend" not in state:
        state["bend"] = bool(motion and not state["done"] and not state["rife_new"] and sys.platform == "darwin")
    FALLBACK["bend"] = both_networks if state["bend"] else None
    if state["apple_motion"] and motion and (ratio != 1 or plan.get("fill_gaps")) and W * H >= MOTION_PIXELS:
        # The first time at each size macOS needs about 20 seconds. Let that pass during the clean-up.
        subprocess.Popen([str(MOTION_BIN), "prepare", str(W), str(H)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if state["own"]:
        say(f"      Faster mode: one network cleans{' and enlarges' if plan['ai_model'] else ''}, from five frames at a time.")
    elif half:
        say("      Faster mode: cleaning at half size, then putting fine detail back.")
    elif brisk:
        say("      Faster mode: quicker noise removal.")
    free = 1.0 if args.ai_free else ai_freedom(plan)
    # 4K leaves no memory for both networks at once
    quick = (getattr(args, "faster", False) and not state["own"] and plan["ai_model"] != "relayvsr" and not (half and pixels >= HALF_CLEAN_PIXELS)
             and not state.get("faster_failed"))
    if quick:
        shared = both_networks if state["both_chips"] else images
        reason = faster_problem(plan, args, shared is not None, state["faster_sizes"], state["both_chips"], state["light"])
        state["faster_used"] = quick = reason is None
        if reason:
            log(f"Faster upscaling on the Neural Engine isn't used: {reason}")
            if not brisk and not state["light"] and not (state["apple_motion"] and motion) and not plan["faces"]:
                say(f"      Faster mode isn't used for this video: {reason}. The result is the standard one.")

    def mix_rebuild(tmp, start, count, pos):
        """Rebuild's picture of this part, a share of it mixed into the frames in tmp/sized. False if it can't be made."""
        import rebuild
        first, last, stretches = rebuild.schedule(start, start + count, state["cuts"], n_frames)
        shares, only = phase_shares(plan, range(start, start + count), base, window["start"]), {}
        if shares:          # clean shots go without, and nothing is made for them
            own = {i for i, s in enumerate(shares) if s < plan["cleanup"]["strength"]}
            stretches = [s for s in stretches if not own.issuperset(range(s[3] - start, s[4] - start))]
            if not stretches:
                return True
            first, last = min(min([k0, *w]) for w, k0, *_ in stretches), max(s[2] for s in stretches)
            only = {"slots": [i - start for *_, lo, hi in stretches for i in range(lo, hi)], "own": own}
        light = dict(plan, cleanup={"strength": 0.6, "level": "light"}, texture=None, night_texture=None, rough=True, feed=mix_feed(plan))
        slots = range(first, last + 1)
        extract(frames_from, first, len(slots), base, a["matrix"], a["range"], tmp / "mix_in", window=state["window"] and state["window"][0],
                deep=a.get("bits", 8) > 8 or frames_from != prep)
        tones = phase_tones(plan, slots, base, window["start"]) if plan.get("tone_phases") else None
        try:
            restore(tmp / "mix_in", tmp / "mix_clean", light, tones, both_networks, half=True, quick=brisk,
                    one_pass=state["one_pass"], windows=state["windows"], deep=state["deep"])
        except Stop as exc:         # the export doesn't depend on it
            log(f"The clean-up for Rebuild's half failed: {exc}")
            for d in ("mix_in", "mix_clean"):
                shutil.rmtree(tmp / d, ignore_errors=True)
            return False
        shutil.rmtree(tmp / "mix_in", ignore_errors=True)
        made = upscale_rebuild(tmp / "mix_clean", tmp / "mix_up", light, first, stretches, both_networks, needed=False)
        shutil.rmtree(tmp / "mix_clean", ignore_errors=True)
        if made:
            mix_frames(tmp / "sized", tmp / "mix_up", plan["mix"], pos, **only)
        shutil.rmtree(tmp / "mix_up", ignore_errors=True)
        return made

    for ci, ch in enumerate(chunks):
        source_unchanged(src, st)
        cfile = work / f"chunk_{ci:05d}.{ending}"
        hashes = state.setdefault("hashes", {})
        tracking = work / f"faces_state_{ci:05d}.npz"
        if ci in state["done"]:
            encoder.collect()
            # Legacy jobs have no tracking checksum. Their saved tracks
            # still need to exist to carry motion across a resume boundary.
            expected = state.get("tracking_hashes", {}).get(str(ci))
            tracks_ok = not plan["faces"] or (tracking.is_file() and
                         (expected is None or expected == digest(tracking)))
            if tracks_ok and cfile.is_file() and hashes.get(str(ci)) == digest(cfile):
                say(f"    Reused verified part {ci + 1}/{len(chunks)} ({100 * ch['end'] / n_frames:.0f}% of frames)")
                continue
            say(f"    Rebuilding missing or damaged part {ci + 1}")
            remaining += ch["end"] - ch["start"]
            state["done"].remove(ci)
            save_state()
        tc = time.monotonic()
        say(f"    part {ci + 1}/{len(chunks)}")
        tmp.mkdir()
        n = ch["end"] - ch["start"]
        if args.evidence:
            m = n
            tk = time.monotonic()
            encode_evidence(prep, ch["start"], n, base, (W, H), a["matrix"], args.crf, cfile, hevc10)
        else:
            count = n + (1 if (motion and ch["overlap"]) else 0)
            head = tail = 0
            if plan["ai_model"] == "realbasicvsr":       # give the video upscaler history across part edges
                head = min(VSR_CONTEXT, ch["start"])
                tail = max(0, min(VSR_CONTEXT, n_frames - (ch["start"] + count)))
            elif plan["ai_model"] == "relayvsr":
                import rebuild
                first, last, stretches = rebuild.schedule(ch["start"], ch["start"] + count, state["cuts"], n_frames)
                head, tail = ch["start"] - first, last + 1 - (ch["start"] + count)
            elif state["own"]:
                import own
                shots, upto = [0, *state["cuts"], n_frames], ch["start"] + count
                head = min(own.AROUND, ch["start"] - max(c for c in shots if c <= ch["start"]))
                tail = min(own.AROUND, min(c for c in shots if c >= upto) - upto)
            need_restore = bool((plan.get("cleanup") or {}).get("strength") or plan.get("tone") or plan.get("zones"))
            # Face repair starts from the frames before AI clean-up, with the same brightness changes
            from_source = bool(plan["faces"] and state["face_source"] and plan["ai_model"]
                               and plan["ai_model"] not in VIDEO_MODELS and (plan.get("cleanup") or {}).get("strength"))
            extract(frames_from, ch["start"] - head, count + head + tail, base, a["matrix"], a["range"], tmp / "in", window=state["window"] and state["window"][0],
                    deep=not state["own"] and need_restore and (a.get("bits", 8) > 8 or frames_from != prep),   # only restore.py reads 16-bit frames
                    simple=state["own"])
            cur = tmp / "in"
            # Frames the camera only repeated: left out of the AI work (they'd cost time and
            # come out the same), and rebuilt at the end
            pos, own = None, []
            if repeats and plan["ai_model"] not in VIDEO_MODELS:
                pos = [i for i in range(count) if i == 0 or repeats[ch["start"] + i] == "0"]
                if len(pos) == count:
                    pos = None
                elif not state["own"]:
                    compact_frames(cur, pos)
            if state["own"]:
                tk = time.monotonic()
                slots = [ch["start"] + q for q in (pos if pos is not None else range(count))]
                ok = own_part(tmp, plan, state, ch, count, pos, head, tail, phase_tones(plan, slots, base, window["start"]), plan["faces"] and plan["ai_model"], both_networks)
                head = tail = 0
                timer.add("upscale", tk)
                encoder.collect(wait=False)
                if ok:
                    state["own_used"] = True
                else:
                    say("      Faster mode had a problem. Using the standard way for the rest of this video…")
                    state["own"], quick = False, False
                    state["faster_failed"] = True
                    save_state()
            real_n = n if pos is None else sum(1 for q in pos if q < n)
            if state["own"]:
                shutil.rmtree(tmp / "in", ignore_errors=True)
                cur = tmp / "clean"
                if not plan["ai_model"]:        # no enlarging: its picture made small again, already at the final size
                    (tmp / "up").rename(cur)
            elif need_restore or quick:
                tones = shares = None
                if plan.get("tone_phases"):
                    slots = ([ch["start"] + q for q in pos] if pos is not None
                             else [ch["start"] - head + i for i in range(count + head + tail)])
                    tones = phase_tones(plan, slots, base, window["start"])
                    shares = phase_shares(plan, slots, base, window["start"])
                    own = own_frames(plan, shares, cur)
                tk = time.monotonic()
                plain = tmp / "plain" if from_source else None
                if quick and not restore(cur, tmp / "clean", plan, tones, shared, up=tmp / "up", half=half, quick=brisk,
                                         one_pass=state["one_pass"], windows=state["windows"], deep=state["deep"],
                                         plain=plain, shares=shares):
                    say("      Faster mode had a problem. Using the standard way for the rest of this video…")
                    quick = False
                    state["faster_failed"] = True
                    state["faster_used"] = ci > 0       # parts before this one
                    save_state()
                    if shared is not images:
                        shared.close()      # its networks take memory the standard way needs
                if not quick and need_restore:
                    restore(cur, tmp / "clean", plan, tones, images, half=half, quick=brisk,
                            one_pass=state["one_pass"], windows=state["windows"], deep=state["deep"], plain=plain, shares=shares)
                timer.add("upscale" if quick and not plan["cleanup"]["strength"] else "clean", tk)
                encoder.collect(wait=False)
                if need_restore or quick:
                    shutil.rmtree(cur, ignore_errors=True)
                    cur = tmp / "clean"
            tk = time.monotonic()
            fitted = False
            if plan["ai_model"] == "realbasicvsr":
                upscale_video(cur, tmp / "up", head, tail)
                trim_frames(cur, head, tail)
                if FALLBACK["vsr"] and not state.get("vsr_fallback"):
                    state["vsr_fallback"] = True
            elif plan["ai_model"] == "relayvsr":
                upscale_rebuild(cur, tmp / "up", plan, first, stretches, both_networks, args.ai_mix)
                trim_frames(cur, head, tail)            # face repair looks at them too
                fitted = True       # comes out at the final size
            elif quick or state["own"]:
                fitted = True       # already done during the clean-up
            elif plan["ai_model"]:
                # Fit the network output on the CPU while the GPU starts the
                # next frame. Other backends still use the file-based path.
                fit = (W, H, args.ai_mix, free) if images and W * H <= 1920 * 1080 and not own else None
                fitted = upscale(cur, tmp / "up", plan["ai_model"], plan["ai_scale"], images=images, fit=fit)
            if plan["ai_model"]:
                timer.add("upscale", tk)
            # Settle the previous part before its face tracks are used or more frames are made
            tk = time.monotonic()
            encoder.collect()
            timer.add("encode", tk)
            anchor = None
            if plan["ai_model"]:
                shutil.rmtree(tmp / "up_src", ignore_errors=True)
                tk = time.monotonic()
                if fitted:
                    (tmp / "up").rename(tmp / "sized")
                else:
                    keep_faithful(cur, tmp / "up", tmp / "sized", W, H, args, free, own)
                    shutil.rmtree(tmp / "up", ignore_errors=True)
                timer.add("upscale", tk)
                if plan["faces"]:
                    # Stream the reference resize only when a face qualifies.
                    anchor = cur
                    if from_source and count_files(tmp / "plain") == count_files(cur):
                        shutil.rmtree(cur, ignore_errors=True)
                        anchor = tmp / "plain"
                else:
                    shutil.rmtree(cur, ignore_errors=True)
                cur = tmp / "sized"
                if plan.get("mix") and not state.get("mix_failed"):
                    tk = time.monotonic()
                    if mix_rebuild(tmp, ch["start"], count, pos):
                        state["mixed"] = True
                    else:
                        state["mix_failed"] = True
                        save_state()
                        say("      Rebuild couldn't run (it needs up to 16 GB of memory). Going on without its part of the detail…")
                    timer.add("upscale", tk)
            elif (W, H) != tuple(plan["src_size"]) and not state["own"]:
                resize(cur, tmp / "sized", W, H)
                shutil.rmtree(cur, ignore_errors=True)
                cur = tmp / "sized"
            if plan["faces"]:
                tk = time.monotonic()
                face_cuts = ([0] if ch["starts_at_cut"] else []) + ch["cuts"]
                fs = faces(cur, args, work, W / plan["src_size"][0], ci, anchor=anchor, count=real_n,
                           src_short=min(whole["src_size"]), worker=worker if len(chunks) > 1 else None,
                           anchor_size=(W, H) if anchor else None, from_anchor=anchor == tmp / "plain", worn_plain=bool(plan.get("worn_plain")), lifted=much_lifted(plan), rebuilt=plan["ai_model"] == "relayvsr", half=state["face_half"], neural=state["face_neural"], worn=plan.get("worn", False), five=state["five"], timeline={"slots": pos, "end": n, "cuts": face_cuts,
                           "eye_spacing": plan.get("eye_spacing", False)})
                if anchor is not None:
                    shutil.rmtree(anchor, ignore_errors=True)
                state.setdefault("face_stats_by_part", {})[str(ci)] = fs
                timer.add("faces", tk)
            # (Rebuild would draw a repeated picture a little differently each time)
            if plan["ai_model"] in VIDEO_MODELS and repeats and (motion or plan["ai_model"] == "relayvsr"):
                pos = [i for i in range(count) if i == 0 or repeats[ch["start"] + i] == "0"]
                if len(pos) == count:
                    pos = None
                else:
                    compact_frames(cur, pos)
            filters = plan["post_filters"]
            if state.get("mix_failed") and plan.get("sharpen_alone"):       # left out for Rebuild's crisp half
                head, last, tail = filters.rpartition("noise=c0s=" if "noise=c0s=" in filters else "format=yuv4")
                filters = head + plan["sharpen_alone"] + "," + last + tail
            if motion and (ratio != 1 or pos is not None):
                tk = time.monotonic()
                defer = can_defer_motion_crop(ch, pos, W, H)
                m = interpolate(cur, tmp / "interp", ch, ratio, base, tmp, pos=pos, defer_crop=defer,
                                held={h - ch["start"] for h in state.get("held") or ()})
                if defer:
                    filters = f"crop={W}:{H}:0:0,format=rgb24," + filters
                timer.add("motion", tk)
                if state["rife_new"] and FALLBACK["rife_new"] is None:
                    state["rife_new"] = False
                    save_state()
                if state["bend"] and FALLBACK["bend"] is None:
                    state["bend"] = False
                    save_state()
                shutil.rmtree(cur, ignore_errors=True)
                cur = tmp / "interp"
            else:
                m = n
                if pos is not None:
                    full = expand_frames(cur, pos, n)
                    shutil.rmtree(cur, ignore_errors=True)
                    cur = full
            tk = time.monotonic()
            inputs = ["-framerate", str(out_fps), "-start_number", "1", "-i", frame_path(cur)]
            if not overlap:
                encode(inputs, m, out_fps, filters, args.crf, cfile)

        def record(ci=ci, m=m, cfile=cfile, tracking=tracking):
            state.setdefault("frames_out", {})[str(ci)] = m
            if frame_count(cfile) != m:
                raise Stop(f"Part {ci + 1} has the wrong frame count.")
            if plan["faces"]:
                state.setdefault("tracking_hashes", {})[str(ci)] = digest(tracking)
            state.setdefault("hashes", {})[str(ci)] = digest(cfile)
            state["done"].append(ci)
            save_state()

        if overlap:
            cur.rename(scratch)
            inputs[-1] = frame_path(scratch)
            encoder.start(encode_command(inputs, m, out_fps, filters, args.crf, cfile), scratch, record)
        timer.add("encode", tk)
        remove_tree(tmp)
        if not overlap:
            record()
        took = time.monotonic() - tc
        processed += n
        remaining -= n
        processing_time += took
        left = processing_time * remaining / processed
        say(f"      {ch['end']}/{n_frames} frames ({100 * ch['end'] / n_frames:.0f}%) in step 2 · part took {fmt_time(took)}" + (f" · about {fmt_time(left)} left in this step" if left > 1 else ""))
    tk = time.monotonic()
    encoder.collect()
    timer.add("encode", tk)
    both_networks.close()
    worker.close()
    for fs in (state.get("face_stats_by_part") or {}).values():
        for k in face_stats:
            face_stats[k] += fs.get(k, 0)
    state["face_stats"] = face_stats if face_stats["frames"] else state.get("face_stats")
    save_state()

    plan = whole
    W, H = plan["out_size"]

    # 3. Sound
    source_unchanged(src, st)
    audio = None
    loud = None
    if plan["audio"]:
        say("\n  Step 3 of 4: preparing the sound…")
        audio, loud = process_audio(str(src), plan, window, work)
    else:
        say("\n  Step 3 of 4: no sound to clean")

    # 4. Join everything
    source_unchanged(src, st)
    say("\n  Step 4 of 4: putting it together…")
    joined = work / "parts.txt"
    with open(joined, "w") as f:
        for ci in range(len(chunks)):
            frames = state["frames_out"][str(ci)]
            # Next to this list, so the folder's own name doesn't matter (it can hold a line break)
            f.write(f"file 'chunk_{ci:05d}.{ending}'\n"
                    f"duration {float(Fraction(frames) / out_fps):.6f}\n")
    tmp_out = work / f"joined.{ending}"
    tmp_out.unlink(missing_ok=True)
    parts = sum((work / f"chunk_{ci:05d}.{ending}").stat().st_size for ci in range(len(chunks)))
    disk_check(out.parent, parts * 1.02, "Free up space and retry. The finished parts are kept.")
    total_frames = sum(int(state["frames_out"][str(ci)]) for ci in range(len(chunks)))
    vid_len = float(Fraction(total_frames) / out_fps)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-f", "concat", "-safe", "0", "-i", joined]
    separate_audio = audio is not None and audio != src
    if separate_audio:
        cmd += ["-i", audio]
    cmd += ["-i", src]
    # Chapters move along with a preview's start and with slow motion
    marks = chapter_file(info, window["start"], vid_len, plan.get("slow", 1), work / "chapters.txt")
    if marks:
        cmd += ["-f", "ffmetadata", "-i", marks]
    inputs_end = len(cmd)
    cmd += ["-map_chapters", str(3 if separate_audio else 2) if marks else "-1", "-map", "0:v:0"]
    if audio:
        stream = "1:a:0" if separate_audio else f"1:{plan['audio']['index']}"
        cmd += ["-map", stream, "-c:a", "copy"]
    if audio:
        end = vid_len
        if not separate_audio:
            original = next(s for s in info["streams"] if s["index"] == plan["audio"]["index"])
            original_duration = finite(original.get("duration"))
            if original_duration and original_duration > 0:
                end = min(end, original_duration)
        cmd += ["-bsf:a", sound_end(end)]
    # Some FFmpeg builds lose the encoder's primaries and transfer tags.
    # Set the video VUI on the final stream, including resumed older parts.
    sd = args.evidence and a["matrix"] == "bt601"
    colour = "smpte170m" if sd else "bt709"
    code = 6 if sd else 1
    if hevc10:
        cmd += ["-tag:v", "hvc1"]
    if ending == "mov":
        tag = next(((s.get("tags") or {}).get("timecode") for s in info["streams"] if (s.get("tags") or {}).get("timecode")), None)
        if tag and not plan.get("slow") and not window["start"] and out_fps == Fraction(a["src_fps"]):
            cmd += ["-timecode", tag]       # lets an editing program line it up with the original
        cmd += ["-bsf:v", "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709"]
    else:
        codec = "hevc" if hevc10 else "h264"
        cmd += ["-bsf:v", f"{codec}_metadata=colour_primaries={code}:transfer_characteristics={code}:"
                f"matrix_coefficients={code}:video_full_range_flag=0"]
    cmd += ["-map_metadata", "2" if separate_audio else "1", "-c:v", "copy",
            # Parts made before 1.23.0 can still carry the source's names, which the final check refuses
            "-colorspace", colour, "-color_primaries", colour, "-color_trc", colour, "-t", f"{vid_len:.6f}", "-movflags", "+faststart",
            "-video_track_timescale", str(timescale(out_fps)),
            "-metadata", "comment=Enhanced with enhance.sh (SCUNet, RealBasicVSR, Real-ESRGAN, RIFE, CodeFormer, ffmpeg)", tmp_out]
    kept, failed = prepare_tracks(src, info, plan, window, args, work, vid_len)
    if kept:
        more, options = track_options(kept, 2 + separate_audio + bool(marks), 1 if audio else 0, vid_len)
        try:
            run(cmd[:inputs_end] + more + cmd[inputs_end:-1] + options + [tmp_out], "Putting the video and sound together")
            made = [s.get("codec_type") for s in ffprobe(tmp_out)["streams"]]
            if any(made.count(k) != sum(k == x for x, *_ in kept) + (k == "audio" and bool(audio)) for k in failed):
                raise Stop("missing tracks")
        except Stop:
            for kind, *_ in kept:
                failed[kind] += 1
            kept = []
    if not kept:
        run(cmd, "Putting the video and sound together")
    omitted += lost_tracks(failed["audio"], failed["subtitle"])
    expected = math.ceil(n_frames * ratio)
    if total_frames != expected:
        raise Stop("Joined video is incomplete. The destination was left untouched.")
    say("  Checking the full export before saving…")
    try:
        verified = verify_export(tmp_out, prep, dict(plan, check_start=window["start"], output_colour=colour, hevc10=hevc10,
                                                      source=(src, window, a.get("head_vf")),
                                                      missing=missing, left_out=omitted), expected)
    except Stop as exc:
        raise Stop(f"{exc}\nThe destination was left untouched. Check the input and try a short preview.") from exc
    source_unchanged(src, st)
    publish(tmp_out, out, args.overwrite)
    Output.saved = True

    summary = write_summary(src, out, info, plan, state, loud, window, time_before + time.monotonic() - t0, args.overwrite, verified)
    if not args.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
        LOG = None
    say(summary)
    say(f"\n✅ Saved: {out}")


def verify_export(path, prep, plan, count):
    """Decode the staged MP4 before publishing. Keep content warnings advisory."""
    info = ffprobe(path)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not video or [video["width"], video["height"]] != plan["out_size"]:
        raise Stop("Export check failed. Missing picture or incorrect dimensions.")
    if plan.get("hevc10") and (video.get("codec_name") != "hevc" or
            video.get("codec_tag_string") != "hvc1" or video.get("pix_fmt") != "yuv420p10le"):
        raise Stop("Export check failed. Expected 10-bit HEVC with the hvc1 tag.")
    if plan.get("prores") and (video.get("codec_name") != "prores" or video.get("pix_fmt") != "yuv422p10le"):
        raise Stop("Export check failed. Expected ProRes 422 HQ.")
    colour = plan.get("output_colour")
    # ProRes has no field for the range: it is always the TV one
    if colour and (video.get("color_range", "tv" if plan.get("prores") else None) != "tv" or any(
            video.get(k) != colour for k in ("color_space", "color_transfer", "color_primaries"))):
        raise Stop("Export check failed. The video colour tags do not match the output settings.")
    if bool(audio) != bool(plan["audio"]):
        raise Stop("Export check failed. Audio tracks do not match the plan.")
    rate = float(Fraction(plan["out_fps"]))
    duration = finite(video.get("duration"))
    if duration is None or abs(duration - count / rate) > max(.01, .5 / rate):
        raise Stop("Export check failed. Video duration does not match its frame count.")

    filters = ["scale=160:90:flags=area"]
    if have_filter("blackdetect"):
        filters.append("blackdetect=d=0:pic_th=0.98:pix_th=0.10")
    freezes = have_filter("freezedetect")
    if freezes:
        filters.append("freezedetect=n=-55dB:d=2")
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-xerror", "-stats_period", "30",
           "-progress", "pipe:1", "-i", path, "-map", "0:v:0", "-vf", ",".join(filters),
           "-fps_mode", "passthrough"]
    sound = ["-map", "0:a:0", "-af", "volumedetect"] if audio else []
    warnings = []
    try:
        progress, details = run(cmd + sound + ["-f", "null", "-"], "Decoding the finished video", capture=True)
    except Stop:
        if not audio or not plan["audio"].get("copy"):
            raise
        # Copied sound brings along any damage it already had. The picture must still be perfect.
        progress, details = run(cmd + ["-f", "null", "-"], "Decoding the finished picture", capture=True)
        _, heard = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, *sound, "-f", "null", "-"],
                       "Decoding the copied sound", capture=True)
        details += heard
        warnings.append("The copied sound has damaged moments. Check the original, which probably has them too.")
    frames = re.findall(r"^frame=\s*(\d+)", progress, re.M)
    if not frames or int(frames[-1]) != count:
        raise Stop(f"Export check failed. Expected {count} decoded frames, got {frames[-1] if frames else 0}.")
    checks = [f"Decoded all {count} video frames. Duration {duration:.3f} s. Dimensions match."]
    if plan.get("missing"):
        warnings.append(f"The source picture stops {fmt_time(plan['missing'])} early, so this export is shorter too. "
                        "The source may be incomplete or damaged. Keep it, and look for a complete copy.")
    warnings += [f"{item} Keep the original." for item in plan.get("left_out", [])]
    if audio:
        samples = sum(int(x) for x in re.findall(r"n_samples:\s*(\d+)", details))
        if not samples:
            raise Stop("Export check failed. The audio track contains no decodable samples.")
        peak = re.search(r"max_volume:\s*(-?[\d.]+)", details)
        if peak and float(peak.group(1)) <= -85:
            warnings.append("Audio is nearly silent. Check the original recording.")
        start, end = finite(audio.get("start_time")), finite(audio.get("duration"))
        if start is None or end is None:
            warnings.append("Audio timing could not be measured.")
        else:
            # A packet gap can hide behind correct track boundaries.
            # volumedetect counts samples across all channels.
            hz, channels = finite(audio.get("sample_rate")), finite(audio.get("channels"))
            if hz and channels:
                decoded = samples / (hz * channels)
                tolerance = 0.002 if plan["audio"].get("clean") else 0.035
                if abs(decoded - end) > tolerance:
                    warnings.append(f"Decoded sound differs from its track duration by {abs(decoded - end):.3f} s. "
                                    "Check for audio gaps, overlaps or padding.")
            offset = start - float(video.get("start_time", 0))
            tail = offset + end - duration
            checks.append(f"Decoded audio. Start and end relative to picture {offset:+.3f} s, {tail:+.3f} s.")
            if max(abs(offset), abs(tail)) > max(.1, 1 / rate):
                warnings.append("Audio and video boundaries differ. Review playback against the original.")
    else:
        checks.append("No audio requested or present in the source.")
    still = re.findall(r"freeze_start:\s*([\d.]+)", details)
    if still:
        warnings.append(f"Picture still for at least 2 s in {len(still)} section(s), first at {still[0]} s. "
                        "This may be intentional.")
    elif freezes:
        checks.append("No still sections of 2 s or more detected.")
    else:
        warnings.append("Still-frame check unavailable in this FFmpeg build.")

    # Frames that came out black although the video has a picture there. The three samples below can miss them.
    slower = float(plan.get("slow") or 1)
    black = [(float(x), float(y)) for x, y in re.findall(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)", details)]
    lost = []
    for begin, end in black[:12]:
        middle = (begin + max(end, begin + 1 / rate)) / 2
        near = [min(max(0.0, (middle + d / rate) / slower), max(0.0, duration / slower - 1.5 / rate)) for d in (-1, 0, 1)]
        real = grab_frames(prep, near, f"scale=160:90:flags=area:in_color_matrix={plan['analysis']['matrix']},format=rgb24", "rgb24", 160, 90, {"in": []})
        if len(real) == 3 and min(float((r.max(axis=2) > 45).mean()) for r in real) > 0.1:
            lost.append(begin)
    if lost:
        warnings.append(f"The result is black at {', '.join(f'{x:.2f}' for x in lost[:4])} s, where the original has a picture. "
                        "Don't replace the original. Try again with Noise removal off.")

    # Compare matched times against the prepared picture, after HDR conversion.
    # RGB channel means are inexpensive and flag large shifts, not local detail.
    np = np_mod()
    # Only compare output slots that land on a source frame. Seeking on a
    # nominal boundary can pick different frames on the millisecond MKV
    # and the finer MP4 clock. Start half an output frame before it.
    ratio = Fraction(plan.get("ratio", 1))
    step = ratio.numerator
    last = (count - 1) // step
    slots = sorted({round(last * f) * step for f in (.15, .5, .85)})
    times = [max(0.0, (slot - 0.5) / rate) for slot in slots]
    def samples(file, matrix):
        vf = f"scale=160:90:flags=area:in_color_matrix={matrix},format=rgb24"
        return grab_frames(file, times, vf, "rgb24", 160, 90,
                           {"in": [], "serial_samples": max(math.prod(plan["out_size"]),
                                                             math.prod(plan.get("src_size", plan["out_size"]))) > side_by_side()})
    after_times = times
    if plan.get("slow"):         # the same pictures come earlier in the prepared video
        base = float(Fraction(plan["base_fps"]))
        times = [max(0.0, (float(slot / ratio) - 0.5) / base) for slot in slots]
    before = samples(prep, plan["analysis"]["matrix"])
    if len(before) == len(times) and plan.get("source"):
        src, window, vf = plan["source"]
        at = [window["start"] + window.get("v_lead", 0.0) + t / plan.get("slow", 1) for t in times]
        first = grab_frames(src, at, f"{vf + ',' if vf else ''}scale=160:90:flags=area:in_color_matrix={plan['analysis']['matrix']},format=rgb24",
                            "rgb24", 160, 90, window, plan["analysis"]["video_index"])
        if len(first) == len(before):
            moved = (np.mean(before, axis=(1, 2)) - np.mean(first, axis=(1, 2))) @ [.2126, .7152, .0722]
            k = int(np.argmax(np.abs(moved)))
            if abs(moved[k]) > 35:
                warnings.append(f"The picture is much {'brighter' if moved[k] > 0 else 'darker'} than the original "
                                f"({moved[k]:+.0f}/255) before the AI steps. Compare it with the original.")
    times = after_times
    after = samples(path, "bt709" if video.get("color_space") == "bt709" else "bt601")
    if len(before) == len(after) == len(times):
        delta = np.mean(after, axis=(1, 2)) - np.mean(before, axis=(1, 2))
        shifts = delta @ [.2126, .7152, .0722]
        imbalance = np.ptp(delta, axis=1)
        light = np.max(np.abs(shifts))
        colour = np.max(imbalance)
        checks.append(f"{len(times)} prepared/output sample(s). Largest mean brightness shift "
                      f"{light:.1f}/255, channel imbalance change {colour:.1f}/255.")
        if light > 35:
            i = int(np.argmax(np.abs(shifts)))
            tone = phase_tones(plan, [slots[i] / plan.get("slow", 1)], rate, plan.get("check_start", 0))[0]
            hint = ("Shadow lifting was active here. Check faces and highlights."
                    if tone and shifts[i] > 0 else "Review the lighting settings.")
            warnings.append(f"Large brightness change at {slots[i] / rate:.2f} s in the result "
                            f"({shifts[i]:+.1f}/255). {hint}")
        if colour > 25:
            i = int(np.argmax(imbalance))
            warnings.append(f"Large colour change at {slots[i] / rate:.2f} s in the result. "
                            "Review the colour settings.")
    else:
        warnings.append("Could not compare all picture samples.")
    return info, checks, warnings


def write_summary(src, out, info, plan, state, loud, window, took, overwrite, verified):
    o, checks, warnings = verified
    ov = next(s for s in o["streams"] if s.get("codec_type") == "video")
    oa = next((s for s in o["streams"] if s.get("codec_type") == "audio"), None)
    a = plan["analysis"]
    vs = next(s for s in info["streams"] if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic"))
    ia = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)

    def mb(size):
        return f"{size / 1e6:.1f} MB" if size >= 100e3 else f"{size / 1e3:.0f} KB"

    rows = [
        ("Picture size", f"{vs.get('width')}×{vs.get('height')}", f"{ov.get('width')}×{ov.get('height')}"),
        ("Frames per second", fmt_rate(frac(vs.get("avg_frame_rate"), "0")), fmt_rate(Fraction(plan["out_fps"]))),   # the container's average can be a little off
        ("Interlaced", "yes" if a["interlaced"] else "no", "no"),
        ("Video codec", vs.get("codec_name", "?"), "ProRes 422 HQ" if plan.get("prores") else
         f"{ov.get('codec_name')} (CRF {state['key']['opts']['crf']})"),
        ("Length", fmt_time(window["dur"]), fmt_time(float(o["format"].get("duration") or 0))),
        ("File size", mb(state["key"]["size"]) if not window["limited"] else "(part)", mb(out.stat().st_size)),
    ]
    if state["key"]["opts"].get("hevc10"):
        rows.insert(4, ("Pixel format", vs.get("pix_fmt", "?"), ov.get("pix_fmt", "?")))
    if ia or oa:
        def lufs(v):
            f = finite(v)
            return f"{f:.1f} LUFS" if f is not None else ("too quiet" if v is not None else "?")
        before_l = lufs((loud or {}).get("before", {}).get("input_i") if loud and loud.get("before") else None)
        after_l = lufs((loud or {}).get("after", {}).get("output_i") if loud and loud.get("after") else None)
        if before_l != "?" or after_l != "?":
            rows.append(("Sound loudness", before_l, after_l))
        rows.append(("Sound format", f"{ia.get('codec_name')} {ia.get('sample_rate', '?')} Hz" if ia else "none",
                     f"{oa.get('codec_name')} {oa.get('sample_rate', '?')} Hz" if oa else "none"))
    fstats = state.get("face_stats") or {}
    lines = ["", "  Before / after", "  " + "-" * 58]
    lines.append(f"  {'':22}{'Before':>17}{'After':>19}")
    for k, b, c in rows:
        lines.append(f"  {k:22}{b:>17}{c:>19}")
    lines.append("  " + "-" * 58)
    done = []
    if a.get("rate_limited"):
        done.append("frame rate limited to 240 fps, some source frames omitted")
    if plan.get("bwdif"):
        done.append("deinterlaced")
    if a.get("film"):
        done.append("film pictures taken back out of interlaced video")
    if a.get("pulled"):
        done.append("copies left out that made the movement uneven")
    if plan.get("stab_detect") or "deshake=" in plan["pre_filters"]:
        done.append("stabilized")
    if not plan["ai_model"] and plan["src_size"] != plan["out_size"]:
        done.append("Lanczos resize")
    if a["hdr"]:
        done.append("HDR converted to SDR (BT.709)")
    cl = plan.get("cleanup") or {}
    if plan.get("unblur"):
        done.append("blur undone")
    if plan.get("combine"):
        done.append("frames combined with their neighbours")
    if state.get("own_used"):
        done.append(("cleaned and enlarged in one go" if plan["ai_model"] else "cleaned") + " by Faster's own network" + (" (partly: it stopped working on the way)" if state.get("faster_failed") else ""))
    if state.get("own_used") and not state.get("faster_failed"):
        cl = {}
    elif cl.get("left"):
        done.append("light noise left to the upscaler, which smooths it by itself (Faster)")
    if cl.get("strength"):
        done.append(f"AI compression and noise clean-up ({cl['level']}{', at half size' if state.get('half_clean') else ', Faster' if state.get('quick_clean') else ''})")
    if plan["ai_model"] == "realbasicvsr" and not FALLBACK["vsr"]:
        done.append("video AI upscale (RealBasicVSR)")
    elif plan["ai_model"] == "relayvsr":
        done.append("picture rebuilt by AI (RelayVSR), with invented detail")
    elif plan["ai_model"] and not (state.get("own_used") and not state.get("faster_failed")):
        m = LIGHT_WEIGHTS.stem if state.get("light") else plan["ai_model"]
        done.append("AI upscale (backup upscaler)" if FALLBACK["esr"] else
                    f"AI upscale ({m}, on the processor)" if FALLBACK["esr_cpu"] else
                    f"AI upscale ({ncnn_model(plan['ai_model']) if (m == 'realbasicvsr' or FALLBACK['esr_torch']) else m})")
    if plan["ai_model"] and plan["ai_model"] != "relayvsr" and not (state.get("own_used") and not state.get("faster_failed")):
        done[-1] += (", drawn freely" if state["key"]["opts"].get("ai_free")
                     else ", partly kept to the video's own shapes and detail" if plan.get("ai_share")
                     else ", kept to the video's own shapes and detail")
        if state.get("faster_used"):
            done[-1] += (", partly with the Neural Engine" if state.get("faster_failed")
                         else ", with the Neural Engine")
        if state.get("mixed"):
            done.append(f"{plan['mix']:.0%} of the picture from Rebuild (RelayVSR), whose finest detail is partly invented"
                        + ("; it stopped working on the way, so later parts are without" if state.get("mix_failed") else ""))
    if plan["faces"]:
        done.append(f"faces repaired in {fstats.get('frames_with_faces', 0)} of {fstats.get('frames', 0)} frames"
                    + (f" ({fstats['skipped_small']} too small to repair safely, left as they were)"
                       if fstats.get("skipped_small") else ""))
        if fstats.get("reacquired"):
            done.append(f"face tracks reconnected after brief gaps {fstats['reacquired']} time(s)")
    if plan["audio"] and not plan["audio"]["clean"] and not plan["audio"]["copy"]:
        done.append("audio converted to AAC for timing or compatibility")
    if plan.get("slow"):
        done.append(f"slowed to {SPEEDS[plan['slow']]} speed")
    if plan.get("prores"):
        done.append("saved as ProRes for editing")
    if plan["interp"]:
        done.append("AI in-between frames")
    elif state.get("filled_gaps"):
        done.append("frames the camera skipped filled with AI in-between frames")
    if plan["denoise"] != "off":
        done.append(f"{plan['denoise']} noise clean-up")
    if plan.get("shadow_grain"):
        done.append("extra shadow grain cleanup")
    if plan.get("zones"):
        done.append("gentle local shadow lift" if plan["zones"].get("local") else "dark areas lifted")
    if plan.get("tone"):
        done.append("brightness lift in the dark parts" if plan.get("tone_phases") else
                    "night brightness lift" if plan["tone"]["mid_before"] < NIGHT else "brightness lift")
    done += plan["color"]
    if plan["audio"] and plan["audio"]["clean"]:
        if plan["audio"]["hum"]:
            done.append(f"{plan['audio']['hum']} Hz hum removed")
        if plan["audio"]["nr"]:
            done.append("hiss reduced")
        after = (loud or {}).get("after") or {}
        now = finite(after.get("output_i"))
        quiet = float((loud or {}).get("target", -16)) < -16.5
        if now is None or now < -50:
            done.append("sound left almost as it was (it is nearly silent here: only background noise, "
                        "which isn't turned up)")
        elif quiet:
            done.append(f"loudness evened out (now {now:.0f} LUFS; very quiet recording, so lifted only part "
                        "of the way to keep the background noise down)")
        else:
            done.append(f"loudness evened out (now {now:.0f} LUFS)")
    lines.append("  Done: " + ("; ".join(done) if done else
                               "plain resize only (no AI, nothing added)" if not plan.get("ai_model")
                               else "re-encoded only"))
    if not plan["faces"]:
        lines.append("  Face repair: off (add --faces to turn it on)")
    lines.append(f"  Export checks · {len(warnings)} item(s) to review" if warnings else "  Export checks passed")
    lines.extend(f"    ✓ {item}" for item in checks)
    lines.extend(f"    ⚠ {item}" for item in warnings)
    split = time_breakdown(state.get("step_times"), took)
    lines.append(f"  Time taken: {fmt_time(took)}" + (f" ({split})" if split else ""))
    text = "\n".join(lines)
    try:
        report = LOG.parent / "summary.txt"
        report.write_text(f"{src.name} → {out.name}\n{text}\n")
        publish(report, out.with_suffix(".summary.txt"), overwrite)
        say(f"  Report saved to {out.with_suffix('.summary.txt')}")
    except OSError as exc:
        say(f"Could not save summary: {exc}")
    return text


def check_tools(plan):
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise Stop(f"{tool} is not installed. Run install.sh first.")
    import importlib.util
    torch_ok = importlib.util.find_spec("torch") is not None
    if (plan.get("cleanup") or {}).get("strength") or plan.get("tone") or plan.get("zones"):
        need_file(RESTORE_SCRIPT)
        if (plan.get("cleanup") or {}).get("strength"):
            need_file(SCUNET_WEIGHTS, "Run install.sh again, or use --cleanup off.")
        if not torch_ok or importlib.util.find_spec("einops") is None:
            raise Stop("A Python package for the AI clean-up is missing. Run install.sh again.")
    if plan["ai_model"] == "realbasicvsr":
        need_file(VSR_SCRIPT)
        need_file(VSR_WEIGHTS, "Run install.sh again, or use --model real.")
    if plan["ai_model"] == "relayvsr":
        need_file(HERE / "rebuild.py")
        if not torch_ok:
            raise Stop("PyTorch (needed for Rebuild) is missing. Run install.sh again.")
    elif plan["ai_model"] and FALLBACK["esr"]:
        need_file(BACKUP_WEIGHTS)
    elif plan["ai_model"]:
        need_file(ESR_BIN)
        need_file(ESR_MODELS / f"{ncnn_model(plan['ai_model'])}.param")
    if plan["interp"] or plan.get("fill_gaps"):
        need_file(RIFE_BIN)
        need_file(RIFE_MODEL / "flownet.param")
    if plan["faces"]:
        need_file(FACE_SCRIPT)
        need_file(CODEFORMER / "weights" / "CodeFormer" / "codeformer.pth",
                  "Run install.sh again, or run without --faces.")
        if not torch_ok:
            raise Stop("PyTorch (needed for face repair) is missing. Run install.sh again, or run without --faces.")


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="enhance-video",
        description="Make old videos look and sound better. Drag a video file onto the Terminal window after "
                    "typing the command, then press Return.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  enhance-video --preview ~/Movies/old.mp4      try 10 seconds first\n"
               "  enhance-video ~/Movies/old.mp4                the whole video\n"
               "  enhance-video --fps 60 --faces old.mov        smoother motion, with face repair\n")
    p.add_argument("videos", nargs="*", help="video file(s) to enhance")
    p.add_argument("--preview", action="store_true", help="only do a short test piece (10 s) first")
    p.add_argument("--preview-seconds", type=float, default=10, help="length of the preview (default 10)")
    p.add_argument("--start", type=float, help="where the preview starts, in seconds")
    p.add_argument("--res", choices=["720", "1080", "1440", "2160"], default="1080",
                   help="target size (default 1080 = Full HD)")
    p.add_argument("--scale", type=float, choices=[2, 3, 4], help="make it exactly 2, 3 or 4 times bigger instead")
    p.add_argument("--fps", choices=["auto", "keep", "24", "25", "30", "50", "60"], default="auto",
                   help="frame rate: auto (default), keep, or a number. Higher than the source adds AI in-between frames")
    p.add_argument("--prores", action="store_true", default=argparse.SUPPRESS,
                   help="save as ProRes 422 HQ in a .mov, for editing programs. Loses almost nothing when it is "
                        "edited and saved again. Files are often 10 to 30 times larger")
    p.add_argument("--slow", type=int, choices=[2, 4], default=argparse.SUPPRESS,
                   help="slow motion: 2 plays at half speed, 4 at a quarter. Uses the video's own pictures where "
                        "there are enough, as in 60 fps phone video, and AI in-between frames for the rest. The "
                        "sound is slowed too")
    p.add_argument("--model", choices=["auto", "video", "real", "fast", "anime", "rebuild", "lanczos"], default="auto",
                   help="upscaler: auto (default, same as real), real (photo upscaler on the graphics chip), "
                        "video (RealBasicVSR, uses neighbouring frames; much slower, try it on a preview first), "
                        "fast (fastest, smoother 'painted' look), anime (cartoons), rebuild (for small, blurry or "
                        "damaged video: a large AI draws new detail, which can change faces and small text; needs "
                        "24 GB of memory and a 10 GB download), or lanczos "
                        "(no AI: plain resizing that invents nothing)")
    p.add_argument("--hevc10", action="store_true", default=argparse.SUPPRESS,
                   help="10-bit HEVC in MP4 for --evidence only. HDR inputs are tone mapped to SDR.")
    p.add_argument("--faster", action="store_true", default=argparse.SUPPRESS,
                   help="on in the app. About half the time or less for the same quality, with tiny picture differences: about a quarter of the noise removal time, more on "
                        "4K, about a third of the upscaling time or more for video up to 1080p (on an M5 or later, "
                        "or with noise removal on), more than half of the face repair time and more than half of the "
                        "time for in-between frames")
    p.add_argument("--combine", action="store_true", default=argparse.SUPPRESS,
                   help="before noise removal, average each frame with its neighbours where they show the same "
                        "thing. Recovers real detail in noisy video. Takes a little longer")
    p.add_argument("--no-combine", dest="combine", action="store_false", default=argparse.SUPPRESS,
                   help="never do that, also not by itself in video with strong grain")
    p.add_argument("--work-folder", action="store_true", default=argparse.SUPPRESS,
                   help="only print where an unfinished export with these settings keeps its parts")
    p.add_argument("--evidence", action="store_true",
                   help="a faithful copy with no AI at all: plain resizing, no clean-up, no face repair, "
                        "no new frames, no colour or brightness changes, no sharpening, no sound cleaning")
    p.add_argument("--cleanup", choices=["auto", "off", "light", "full"], default="auto",
                   help="AI removal of compression speckles, blocks and noise before upscaling (default auto)")
    p.add_argument("--ai-mix", type=float, default=1.0,
                   help="1.0 = all AI detail (default). Lower, like 0.75, keeps more of the original look")
    p.add_argument("--shadows", choices=["auto", "gentle", "strong", "off"], default="auto",
                   help="dark areas (a backlit room, a corner the light doesn't reach): auto (default) lifts "
                        "them in clearly shaded video, area by area, leaving bright areas as they are; gentle lifts "
                        "shade in well-lit video a little (dark hair and clothes too); strong lifts more; off leaves them")
    p.add_argument("--ai-4x", action="store_true",
                   help="always use the 4x AI upscaler. By default the 2x one is used when the video grows "
                        f"by up to {ESR_X2_MAX}x: about 4x faster and as faithful in testing, but on very noisy "
                        "night video it can leave a faint grain in plain areas like sky or walls")
    p.add_argument("--ai-free", action="store_true",
                   help="let the AI upscaler draw freely (older behaviour). By default its picture is kept "
                        "to the video's own shapes and detail strength, because left free it can add "
                        "streaks and texture and change how faces look")
    p.add_argument("--faces", action="store_true",
                   help="turn on AI face repair (off by default). It sharpens faces, but the AI can add "
                        "detail the camera never recorded")
    p.add_argument("--no-faces", action="store_true", help="no face repair (already the default)")
    p.add_argument("--face-fidelity", type=float, default=0.8,
                   help="0 to 1. Higher keeps faces closer to the original (default 0.8). Lower = stronger repair")
    p.add_argument("--denoise", choices=["auto", "off", "light", "medium", "strong"], default="auto",
                   help="noise clean-up (default auto)")
    p.add_argument("--no-color", action="store_true",
                   help="don't change brightness, contrast or colour (also turns off the night brightness lift)")
    p.add_argument("--softer-colors", action="store_true", default=argparse.SUPPRESS,
                   help="all colours a third weaker: for night video whose faces come out too orange")
    p.add_argument("--stabilize", action="store_true",
                   help="steady a shaky hand-held camera (not needed for fixed cameras)")
    p.add_argument("--sharpen", type=float, default=0.3, help="0 to 1, default 0.3")
    p.add_argument("--grain", type=float, default=0, help="add light film grain, 0 to 10 (default 0)")
    p.add_argument("--keep-audio", action="store_true", help="don't clean the sound")
    p.add_argument("--no-audio", action="store_true", help="leave the sound out")
    p.add_argument("--crf", type=int, default=17, help="video quality, lower is better and bigger (default 17)")
    p.add_argument("--overwrite", action="store_true", help="replace existing results and reports")
    p.add_argument("--out", help="output file name (only with one video)")
    p.add_argument("--chunk-seconds", type=float, default=10, help="size of each work piece (default 10)")
    p.add_argument("--keep-temp", action="store_true", help="keep temporary files (for troubleshooting)")
    p.add_argument("--dry-run", action="store_true", help="only measure the video and show the plan")
    args = p.parse_args(argv)
    if not args.videos:
        try:
            raw = input("Drag a video onto this window, then press Return: ").strip()
            args.videos = [raw] if Path(raw).expanduser().is_file() else shlex.split(raw)
        except (EOFError, ValueError):
            p.error("Could not read the path. Drag the video directly after enhance-video in Terminal.")
        except KeyboardInterrupt:
            p.exit(130, "\nCancelled.\n")
        if not args.videos:
            p.error("No video supplied. Try enhance-video --preview ~/Movies/clip.mp4")
    if args.out and len(args.videos) > 1:
        p.error("--out works with one video at a time")
    if not 0 <= args.face_fidelity <= 1:
        p.error("--face-fidelity must be between 0 and 1")
    if not 0 <= args.ai_mix <= 1:
        p.error("--ai-mix must be between 0 and 1")
    if not 0 <= args.sharpen <= 1:
        p.error("--sharpen must be between 0 and 1")
    if not 0 <= args.grain <= 10:
        p.error("--grain must be between 0 and 10")
    if args.start is not None and (not math.isfinite(args.start) or args.start < 0 or not args.preview):
        p.error("Use --start with --preview and a nonnegative time in seconds")
    if getattr(args, "faster", False) and args.evidence:
        p.error("--faster uses AI and can't be combined with --evidence")
    if getattr(args, "slow", 1) > 1 and args.evidence:
        p.error("--slow changes the video and can't be used with --evidence")
    if getattr(args, "combine", False) and args.evidence:
        p.error("--combine changes the picture and can't be used with --evidence")
    if getattr(args, "softer_colors", False) and (args.evidence or args.no_color):
        p.error("--softer-colors changes the colours and can't be used with " + ("--evidence" if args.evidence else "--no-color"))
    if getattr(args, "prores", False):
        if args.evidence:
            p.error("--prores can't be used with --evidence")
        if args.out and Path(args.out).suffix.lower() != ".mov":
            p.error("--prores needs an output name that ends in .mov")
    if getattr(args, "hevc10", False):
        if not args.evidence:
            p.error("--hevc10 requires --evidence to avoid the 8-bit AI stages")
        if args.out and Path(args.out).suffix.lower() != ".mp4":
            p.error("--hevc10 requires an MP4 output name")
    if not 0 <= args.crf <= 51:
        p.error("--crf must be between 0 and 51")
    if not math.isfinite(args.chunk_seconds) or args.chunk_seconds < 1:
        p.error("--chunk-seconds must be at least 1")
    if not math.isfinite(args.preview_seconds) or args.preview_seconds <= 0:
        p.error("--preview-seconds must be more than 0")
    if args.scale:
        args.scale = int(args.scale)
    if args.evidence:
        args.model, args.fps, args.cleanup, args.denoise = "lanczos", "keep", "off", "off"
        args.no_color, args.sharpen, args.grain, args.ai_mix, args.ai_free = True, 0.0, 0.0, 1.0, False
        args.faces, args.stabilize = False, False
        if not args.no_audio:
            args.keep_audio = True
    return args


def use_full_ffmpeg():
    """Homebrew's ffmpeg-full (installed on purpose, for HDR video) is the same ffmpeg with
    more filters; it isn't linked into the PATH, so put it first when it's there."""
    for d in ("/opt/homebrew/opt/ffmpeg-full/bin", "/usr/local/opt/ffmpeg-full/bin"):
        if os.path.exists(os.path.join(d, "ffmpeg")) and os.path.exists(os.path.join(d, "ffprobe")):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return


def drive_of(folder):
    """Which drive a folder is on, or None if it can't be reached."""
    try:
        return os.stat(folder).st_dev
    except OSError:
        return None


def drive_lost(exc, folder, before=None):
    """Whether a failure came from an external or network drive that went away. An empty folder of the
    same name can stay behind, but that one is on another drive."""
    gone = (errno.ETIMEDOUT, errno.ENXIO, errno.ENODEV, errno.ESTALE, errno.ENOTCONN, errno.EHOSTDOWN, errno.EHOSTUNREACH)
    return isinstance(exc, OSError) and exc.errno in gone or not os.path.isdir(folder) or before not in (None, drive_of(folder))


def main(argv=None):
    use_full_ffmpeg()
    argv = list(sys.argv[1:] if argv is None else argv)
    # A video whose name starts with "-" would be read as an option: point at it as ./name
    argv = ["./" + v if v.startswith("-") and os.path.isfile(v) else v for v in argv]
    args = parse_args(argv)
    failed = 0
    try:
        jobs = jobs_for(args)
    except (Stop, OSError, ValueError) as e:
        say(f"❌ {e}")
        return 1
    args.sources = [src for src, _ in jobs]
    if getattr(args, "work_folder", False):
        try:
            for src, out in jobs:
                work = unfinished_work(src, out, args)
                if work:
                    say(str(work))
        except BlockingIOError:
            return 3
        return 0
    for index, (src, out) in enumerate(jobs, 1):
        # A fallback belongs to the affected job. A big clip can exhaust
        # memory even when the next file will work fine on the GPU.
        FALLBACK.clear()
        FALLBACK.update(INITIAL_BACKENDS)
        if len(jobs) > 1:
            say(f"\nVideo {index}/{len(jobs)} · {src.name}")
        drive = drive_of(out.parent)
        try:
            enhance_one(src, out, args)
        except KeyboardInterrupt:
            say("\n⏸ Stopped. Retry the unfinished file with the same settings to reuse verified parts.")
            return 130
        except Exception as exc:
            failed += 1
            if not isinstance(exc, Stop):
                import traceback
                log(traceback.format_exc())
            if isinstance(exc, PermissionError):
                hint = "Check file access and choose a writable folder with --out."
            elif isinstance(exc, FileExistsError):
                hint = "Choose another output name or use --overwrite for an existing result."
            elif isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                hint = "Free space on the output drive and retry."
            elif isinstance(exc, FileNotFoundError) and exc.filename in ("ffmpeg", "ffprobe"):
                hint = "Run brew install ffmpeg, then reopen Terminal."
            else:
                hint = ""
            if drive_lost(exc, out.parent, drive):
                exc = "The drive for the finished video stopped responding or was disconnected."
                hint = "Reconnect it, then retry with the same settings to reuse verified parts."
            say(f"\n❌ {src.name} · {exc}")
            if hint:
                say(f"   {hint}")
            if LOG and os.path.isfile(LOG):
                say(f"   Details in {LOG}")
                say("   After resolving the problem, retry this file with the same settings to reuse verified parts.")
                say("   To start fresh and preserve this work, use --out with a new filename.")
    if len(jobs) > 1:
        say(f"\nBatch complete · {len(jobs) - failed} succeeded, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--image-worker"]:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        sys.exit(image_worker_main())
    # Elsewhere a closed pipe is an error to handle: a helper may have died
    sys.stdout = Output(sys.stdout)
    sys.exit(main())
