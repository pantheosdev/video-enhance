#!/usr/bin/env python3
"""Enhance old videos: clean up, AI upscale, face repair, smoother motion, better sound.

Normally started through enhance.sh (or the `enhance-video` command that
install.sh sets up). Run with --help to see all options.
"""
import argparse
import json
import math
import shlex
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

VERSION = "2.4"
HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get("ENHANCE_TOOLS", HERE / "tools"))
ESR_BIN = TOOLS / "realesrgan" / "realesrgan-ncnn-vulkan"
ESR_MODELS = TOOLS / "realesrgan" / "models"
RIFE_BIN = TOOLS / "rife" / "rife-ncnn-vulkan"
RIFE_MODEL = TOOLS / "rife" / "rife-v4.6"
CODEFORMER = TOOLS / "CodeFormer"
FACE_SCRIPT = HERE / "face_repair.py"
BACKUP_SCRIPT = HERE / "upscale_torch.py"
BACKUP_WEIGHTS = TOOLS / "backup" / "RealESRGAN_x2plus.pth"
RESTORE_SCRIPT = HERE / "restore.py"
VSR_SCRIPT = HERE / "upscale_vsr.py"
ESR_TORCH_SCRIPT = HERE / "upscale_esr.py"
ESR_TORCH_WEIGHTS = TOOLS / "upscale" / "RealESRGAN_x4plus.pth"
# Up to this much enlargement the 2x network is used: about 4x faster, and on test clips
# it kept faces at least as well (a 4x result shrunk this much gains nothing over it)
ESR_X2_MAX = 2.25
# Areas in shade: lifting starts when at least DARK_ZONE_MIN of the picture would be
# lifted by more than DARK_ZONE_GAIN. The settings go to restore.py (see zone_gain there).
# Whether dark areas are shade or dark things in a lit room (black clothes, dark hair) is
# decided once for the video from how bright the things near them are (shade_score):
# up to SHADE_NEAR[0] it is shade and gets the full lift, from SHADE_NEAR[1] it is a lit
# room and gets none, and in between part of it.
DARK_ZONE_MIN, DARK_ZONE_GAIN = 0.05, 1.1
SHADE_NEAR = (0.50, 0.60)
ZONES = {"auto": {"target": 0.42, "amount": 0.7, "max": 3.0},
         "strong": {"target": 0.5, "amount": 0.9, "max": 4.0}}
# The whole-picture (night) lift is for video that is dark all over. When the brightest
# tenth of the picture is at least this bright, the scene is lit and its dark parts are
# dark things (clothes, hair, a sofa) or shade; between the two values the lift fades out.
LIT_P90 = (0.45, 0.58)
ESR_STALL_SECONDS = 180   # no new frame for this long: the graphics chip is stuck, use the ncnn program
SCUNET_WEIGHTS = TOOLS / "restore" / "scunet_color_real_psnr.pth"
VSR_WEIGHTS = TOOLS / "restore" / "RealBasicVSR_x4.pth"
VSR_MAX_SIDE = 1000      # the video upscaler is for small sources; bigger ones use the photo upscaler
GPU_ERRORS = ("vkcreateinstance", "invalid gpu", "vkcreatedevice", "no vulkan", "vk_error")
FALLBACK = {"esr": os.environ.get("ENHANCE_FORCE_BACKUP") == "1", "rife": os.environ.get("ENHANCE_RIFE_CPU") == "1", "vsr": False,
            "restore_cpu": False, "esr_torch": os.environ.get("ENHANCE_NO_TORCH_UPSCALE") == "1",
            "esr_cpu": False}

COPY_AUDIO = ("aac", "mp3", "alac", "ac3", "eac3")    # sound formats an MP4 can hold as they are

STANDARD_RATES = [Fraction(x) for x in ("12", "15", "24000/1001", "24", "25", "30000/1001", "30",
                                         "48", "50", "60000/1001", "60")]


# ----------------------------------------------------------------- helpers

class Stop(Exception):
    """A problem we can explain to the user in plain words."""


def say(msg=""):
    print(msg, flush=True)


def step(msg):
    say(f"  • {msg}")


LOG = None


def log(text):
    if LOG:
        with open(LOG, "a", errors="replace") as f:
            f.write(text if text.endswith("\n") else text + "\n")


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
        tail = "\n".join((out + err).strip().splitlines()[-12:])
        raise Stop(f"{what} failed.\n--- last lines from the tool ---\n{tail}")
    return (out, err) if capture else out


def need_file(path, fix="Run install.sh again."):
    if not Path(path).exists():
        raise Stop(f"Missing {path}. {fix}")


def ffprobe(path):
    out, _ = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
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


def count_files(d, pattern="*.png"):
    return len(list(Path(d).glob(pattern)))


# --------------------------------------------------------------- analysis

def np_mod():
    try:
        import numpy as np
        return np
    except ImportError:
        raise Stop("Python package numpy is missing. Run install.sh again.")


def grab_frames(src, times, vf, pix, w, h, window):
    """Grab single frames at the given times as numpy arrays."""
    np = np_mod()
    frames = []
    chans = {"gray": 1, "yuv444p": 3, "rgb24": 3}[pix]
    for t in times:
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}"] + window["in"] + ["-i", src, "-frames:v", "1"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = w * h * chans
        if len(p.stdout) >= size:
            a = np.frombuffer(p.stdout[:size], np.uint8)
            if chans == 1:
                frames.append(a.reshape(h, w))
            else:
                frames.append(a.reshape(h, w, 3) if pix == "rgb24" else a.reshape(3, h, w))
    return frames


def noise_sigma(gray):
    """Immerkaer's fast noise estimate (in 8-bit levels)."""
    np = np_mod()
    g = gray.astype(np.float32)
    k = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
         - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    hh, ww = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(k).sum() / (6.0 * (ww - 2) * (hh - 2)))


def parse_idet(text):
    m = re.findall(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)", text)
    if not m:
        return 0, 0, 0
    return tuple(int(x) for x in m[-1])


def frame_rate_from_times(src, start, dur):
    """The rate that keeps every real frame of a variable-rate video. Cameras that
    switch between rates (30 fps in daylight, 12 at night) would lose real frames at
    the average rate, so when there is a clearly faster rate in the mix, use that."""
    np = np_mod()
    out, _ = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals",
                  f"{start:.3f}%+{min(dur, 60):.3f}", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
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
    if fast < mean / 1.25:          # a clearly faster rate in the mix (not just timing jitter)
        return Fraction(1 / fast).limit_denominator(1001)
    return Fraction(1 / mean).limit_denominator(1001)


SAR_FIX = ("scale=w='if(gte(sar,1),trunc(iw*sar/2)*2,iw)':h='if(gte(sar,1),ih,trunc(ih/sar/2)*2)'"
           "{flags},setsar=1")    # make the short side bigger, so no source pixels are thrown away

HDR_VF = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
          "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format={fmt}")


def odd_pixels(vs):
    """True when the pixels are clearly not square (1% or more)."""
    sar = frac((vs.get("sample_aspect_ratio") or "1:1").replace(":", "/"), "1")
    return sar != 0 and abs(float(sar) - 1.0) > 0.01


def analyse_video(src, info, vs, window, args):
    """Measure the source so the clean-up can be matched to it."""
    np = np_mod()
    a = {}
    dur = window["dur"]
    start = window["start"]

    # Interlacing
    mid = start + dur * 0.3
    out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{mid:.3f}", "-i", src, "-t", f"{min(dur, 20):.3f}",
                    "-map", "0:v:0", "-vf", "idet", "-f", "null", "-"], "Checking for interlacing", capture=True)
    tff, bff, prog = parse_idet(out + err)
    fo = (vs.get("field_order") or "").lower()
    combed = tff + bff
    dom, other = max(tff, bff), min(tff, bff)
    steady_parity = dom >= 3 * max(other, 1)      # real interlacing keeps one field order
    if fo in ("tt", "bb", "tb", "bt"):            # the file says it's interlaced
        interlaced = combed > prog
    elif fo == "progressive":                     # the file says it isn't: needs strong proof
        interlaced = steady_parity and dom >= max(30, 6 * prog)
    else:
        interlaced = steady_parity and dom >= max(10, 3 * prog)
    a["interlaced"] = interlaced
    a["parity"] = "tff" if tff >= bff else "bff"
    a["idet"] = [tff, bff, prog]

    # Frame rate and variable frame rate
    r = frac(vs.get("r_frame_rate"), "30")
    avg = frac(vs.get("avg_frame_rate"), str(r))
    if avg <= 0:
        avg = r
    out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-i", src,
                    "-t", f"{min(dur, 60):.3f}", "-map", "0:v:0", "-vf", "vfrdet", "-f", "null", "-"],
                   "Checking the frame rate", capture=True)
    m = re.findall(r"VFR:([\d.]+)", out + err)
    vfr_ratio = float(m[-1]) if m else 0.0
    a["vfr"] = vfr_ratio > 0.05 or (r > 0 and abs(float(r) - float(avg)) / float(r) > 0.02)
    rate = r
    if a["vfr"]:
        rate = frame_rate_from_times(src, start, dur) or avg
    if rate > 60:
        rate = Fraction(60)
    a["src_fps"] = str(snap_rate(rate))

    # Colour matrix of the source
    cs = (vs.get("color_space") or "").lower()
    h = int(vs.get("height", 0))
    if "709" in cs:
        a["matrix"] = "bt709"
    elif cs in ("smpte170m", "bt470bg", "bt601"):
        a["matrix"] = "bt601"
    else:
        a["matrix"] = "bt709" if h >= 720 else "bt601"
    a["range"] = "pc" if (vs.get("color_range") == "pc" or vs.get("pix_fmt", "").startswith("yuvj")) else "tv"
    trc = (vs.get("color_transfer") or "").lower()
    a["hdr"] = trc in ("smpte2084", "arib-std-b67")
    a["bits"] = 10 if re.search(r"p(9|10|12|14|16)", vs.get("pix_fmt") or "") else 8
    fmt = "yuv420p10le" if a["bits"] > 8 else "yuv420p"
    # Everything after this first filter is normal-range (TV) video, so every later
    # step reads the levels the same way. Full-range cameras (yuvj, "pc") are converted
    # once, here; HDR is turned into normal colours before anything is measured.
    a["range_src"] = a["range"]
    head = ""
    a["hdr_ok"] = False
    if a["hdr"] and have_filter("zscale"):
        head = HDR_VF.format(fmt=fmt)
        a["hdr_ok"] = True
        a["matrix"] = "bt709"
    elif a["range"] == "pc":
        head = f"scale=in_range=pc:out_range=tv,format={fmt}"
    a["head_vf"] = head
    a["range"] = "tv"

    # Sample frames (after deinterlacing, so field combing doesn't count as noise)
    deint = f"bwdif=mode=send_frame:parity={a['parity']}:deint=all," if interlaced else ""
    sar_fix = SAR_FIX.format(flags="") + "," if odd_pixels(vs) else ""
    probe_vf = ((head + "," if head else "") + deint + sar_fix).rstrip(",")
    # Work out the frame size after that chain
    out, err = run(["ffmpeg", "-hide_banner", "-ss", f"{start + dur * 0.5:.3f}", "-i", src, "-frames:v", "1"]
                   + (["-vf", probe_vf] if probe_vf else []) + ["-f", "rawvideo", "-pix_fmt", "gray", "-"],
                   "Reading a test frame", capture=True)
    m = re.findall(r"Video: rawvideo.*?, (\d+)x(\d+)", err)
    if m:
        fw, fh = int(m[-1][0]), int(m[-1][1])
    else:
        fw, fh = int(vs["width"]), int(vs["height"])
    times = [start + dur * (i + 0.5) / 10 for i in range(10)]
    grays = grab_frames(src, times, probe_vf, "gray", fw, fh, window)
    if grays:
        sig = sorted(noise_sigma(g) for g in grays)
        a["noise"] = sig[len(sig) // 2]
    else:
        a["noise"] = 0.0

    # Brightness, contrast and colour cast, on small copies
    small = f"{probe_vf + ',' if probe_vf else ''}scale=320:-2"
    sh = even(320 * fh / fw)
    yuvs = grab_frames(src, times, small, "yuv444p", 320, sh, window)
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
        out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start + dur * 0.4:.3f}", "-i", src,
                        "-t", f"{min(dur, 8):.3f}", "-map", "0:v:0", "-vf",
                        deint + "blockdetect=period_min=8:period_max=8", "-f", "null", "-"],
                       "Checking for compression blocks", capture=True, check=False)
        m = re.findall(r"block mean:\s*([\d.]+)", out + err)
        if m:
            a["block"] = float(m[-1])
    # Brightness on the same RGB picture the AI steps will see
    rgb_vf = (f"{probe_vf + ',' if probe_vf else ''}scale=320:{sh}:in_color_matrix={a['matrix']}"
              f":in_range={a['range']}:flags=area,format=rgb24")
    rgbs = grab_frames(src, times, rgb_vf, "rgb24", 320, sh, window)
    if rgbs:
        lum = np.stack(rgbs).astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) / 255.0
        a["l_lo"], a["l_mid"], a["l_p90"], a["l_hi"] = (float(v) for v in np.percentile(lum, [0.5, 50, 90, 99.8]))
        a["zone_share"], a["shade_near"] = zone_share(np, lum)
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
    """(share, near): the share of the picture (0..1) that the shade lift would brighten
    by more than DARK_ZONE_GAIN, and how bright the things near the dark areas are
    (restore.shade_score; None if there are none), measured the way restore.py works.
    lum: frames x H x W, 0..1."""
    try:
        import cv2
        sys.path.insert(0, str(HERE))
        from restore import zone_gain, small_lum, shade_score
    except ImportError:
        return 0.0, None
    shares, near = [], []
    for l in lum:
        small = small_lum(np, cv2, np.ascontiguousarray(l, np.float32))
        shares.append(float((zone_gain(np, cv2, small, ZONES["auto"]) > DARK_ZONE_GAIN).mean()))
        v = shade_score(np, cv2, small)
        if v is not None:
            near.append(v)
    return round(float(np.mean(shares)), 4), (round(float(np.median(near)), 3) if near else None)


def shade_weight(a):
    """How much of the shade lift to use (0..1), one value for the whole video."""
    near = a.get("shade_near")
    if near is None:
        return 0.0
    t = min(max((SHADE_NEAR[1] - near) / (SHADE_NEAR[1] - SHADE_NEAR[0]), 0.0), 1.0)
    return round(t * t * (3 - 2 * t), 3)


def dark_zone_share(a, tone=None):
    return a.get("zone_share") or 0.0


def tone_plan(a, cleaned=False):
    """One fixed brightness curve for the whole clip, or None if the clip isn't dark.
    Aims for a natural night look: people and surroundings readable, blacks still
    black, lights not blown out, colours not pushed, noise not blown up.
    When the AI clean-up runs first, most of the noise is gone before the lift,
    so a very dark clip may be lifted further."""
    cap = 7.0 if cleaned else 4.5
    lo, mid, hi = a["l_lo"], a["l_mid"], a["l_hi"]
    p90 = a.get("l_p90", 0.0)
    if mid >= 0.35 or p90 >= LIT_P90[1]:
        return None                          # not dark, or a lit scene with dark things in it
    black = min(max(lo * 0.6, 0.0), 0.08)    # soft: the darkest detail isn't cut to pure black
    white = min(max(hi, black + 0.30), 1.0)
    span = white - black
    m = (mid - black) / span
    # Night should still look like night: aim lower the darker it was. Between 0.25 and
    # 0.35 the lift fades out, so a slightly darker clip never ends up brighter.
    target = 0.32 if mid < 0.18 else 0.34
    if mid > 0.25:
        target = target + (mid - target) * min((mid - 0.25) / 0.10, 1.0)
    target = max(target, mid)
    if p90 > LIT_P90[0]:                     # partly lit: lift less
        target = mid + (target - mid) * (LIT_P90[1] - p90) / (LIT_P90[1] - LIT_P90[0])
    top = 0.92 if white < 0.97 else 1.0     # the brightest part of the scene lands here, not at pure white
    top = min(top, cap * span)              # a plain stretch mustn't multiply noise more than about 4.5x
    # A dim indoor clip may go a little brighter than a night clip by stretching alone
    allow = target if mid < 0.18 else max(target, 0.42)
    if m * top >= target:                    # stretching alone is enough: no extra curve
        k = 0.0
        if m * top > allow:                  # too bright: lower the top instead of over-brightening
            top = max(allow / max(m, 1e-3), 0.6)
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
    if mid >= 0.22 and mid_after - mid < 0.04:
        return None                          # only a little dim: not worth changing the look
    if mid_after - mid < 0.02:
        return None                          # partly lit (see LIT_P90): the lift faded out
    gain = mid_after / max(mid, 1e-3)        # how much the middle tones were lifted overall
    sat = 1.0          # colour is lifted less than brightness in restore.py itself
    return {"black": round(black, 4), "white": round(white, 4), "k": round(k, 3), "top": round(top, 3),
            "sat": round(sat, 3), "chroma_blur": 1.5 if gain > 2 else 0.0,
            "mid_before": round(mid, 3), "mid_after": round(mid_after, 3)}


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


def cleanup_plan(a, args, w, h):
    """How much AI clean-up (compression speckles, blocks, noise) the source needs."""
    if args.cleanup == "off":
        return None, "off"
    if args.cleanup in ("light", "full"):
        return (0.6 if args.cleanup == "light" else 1.0), args.cleanup
    bpp = a.get("bpp")
    ebpp = bpp * CODEC_CREDIT.get(a.get("codec"), 1.0) if bpp is not None else None   # H.264-equivalent
    small = max(w, h) <= 1000
    dark = a["l_mid"] < 0.30
    starved = ebpp is not None and ebpp < 0.06       # cheap security cameras live here
    low = ebpp is not None and ebpp < (0.30 if small else 0.15)
    blk = block_score(a)
    damage = blk >= 1.6 or a["noise"] >= 1.2       # damage you can measure in the picture
    # A low bit rate alone isn't damage: a still, clean scene needs very few bits
    if ((starved and (damage or small or dark)) or blk >= 2.2 or a["noise"] >= 3.5
            or (dark and ebpp is not None and ebpp < 0.12) or (small and ebpp is not None and ebpp < 0.10)):
        return 1.0, "full"
    if not (damage or dark or small):
        return None, "off"          # big, bright and clean: AI clean-up would only wipe texture
    if low or a["noise"] >= 1.6 or dark:
        return 0.6, "light"
    return None, "off"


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
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{take:.3f}",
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
    that last. Returns None when the lighting stays the same."""
    np = np_mod()
    fps = min(float(base), 15.0)
    w, h = 96, 54
    vf = [f for f in (a.get("head_vf"), f"bwdif=mode=send_frame:parity={a['parity']}:deint=all" if bwdif_mode else None,
                      SAR_FIX.format(flags="") if odd_pixels(vs) else None) if f]
    vf += [f"fps={fps:.4f}", f"scale={w}:{h}:in_color_matrix={a['matrix']}:in_range={a['range']}:flags=area",
           "format=rgb24"]
    cmd = ["ffmpeg", "-v", "error"] + whole["in"] + ["-i", str(src), "-map", "0:v:0", "-vf", ",".join(vf),
                                                     "-f", "rawvideo", "-"]
    log("\n$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    wts = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lvl = []
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        lum = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.float32) @ wts / 255.0
        lvl.append(float(np.percentile(lum, 80)))
    proc.wait()
    n = len(lvl)
    hold, short = int(round(fps * 1.5)), fps * 4.0
    if n < short * 2:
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
    if not cuts:
        return None
    parts = [[s, e] for s, e in zip([0] + cuts, cuts + [n])]
    # Parts too short to be a real lighting change (a flash, the camera settling) join
    # the neighbour that looks most like them
    while len(parts) > 1:
        lens = [e - s for s, e in parts]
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
        times = [t0 + (t1 - t0) * (k + 0.5) / 8 for k in range(8)]
        fw, fh = a["size"]
        sh = even(320 * fh / fw)
        probe = ",".join(vf[:-3])
        rgb_vf = (f"{probe + ',' if probe else ''}scale=320:{sh}:in_color_matrix={a['matrix']}"
                  f":in_range={a['range']}:flags=area,format=rgb24")
        rgbs = grab_frames(src, times, rgb_vf, "rgb24", 320, sh, whole)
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


def build_plan(src, info, args, window):
    vstreams = [s for s in info["streams"] if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")]
    if not vstreams:
        raise Stop("This file has no video picture in it.")
    vs = vstreams[0]
    astreams = [s for s in info["streams"] if s.get("codec_type") == "audio"]

    say("Measuring the video…")
    # Measure the whole video even for a preview, so the preview looks like the full run will
    whole = {"start": 0.0, "dur": float(window.get("full_dur") or window["dur"]), "limited": False,
             "in": window["in"]}
    a = analyse_video(src, info, vs, whole, args)
    plan = {"analysis": a, "notes": []}
    notes = plan["notes"]

    # --- frame rate decisions
    src_fps = Fraction(a["src_fps"])
    want = args.fps
    bwdif_mode = None
    if a["interlaced"]:
        # Each field becomes a frame: true, smooth motion straight from the source.
        bwdif_mode = "send_frame" if want == "30" or want == "25" or want == "keep" else "send_field"
        base = src_fps * 2 if bwdif_mode == "send_field" else src_fps
        notes.append(f"interlaced video → deinterlaced to {fmt_rate(base)} fps")
    else:
        base = src_fps
    ntsc = base.denominator == 1001
    if want == "keep":
        target = base
    elif want == "auto":
        target = (Fraction(30000, 1001) if ntsc else Fraction(30)) if base < Fraction(235, 10) else base
    else:
        t = Fraction(int(want))
        if ntsc and t in (24, 30, 60):
            t = t * 1000 / 1001
        target = t if t > base else base
        if t < base:
            notes.append(f"source is already {fmt_rate(base)} fps; not lowering it")
    interp = target > base * Fraction(101, 100)
    ratio = Fraction(target) / Fraction(base) if interp else Fraction(1)
    if interp and ratio.denominator > 50:
        ratio = ratio.limit_denominator(50)
        target = base * ratio
    plan.update(bwdif=bwdif_mode, base_fps=str(base), out_fps=str(target), interp=interp, ratio=str(ratio),
                # Frames the camera skipped get in-between frames even when the frame rate
                # stays the same (an evidence copy repeats the last real picture instead)
                fill_gaps=not args.evidence)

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
    elif model == "video" and not VSR_WEIGHTS.exists():
        notes.append("the video upscaler isn't installed, so the photo upscaler is used")
        model = "real"
    elif model == "video" and max(w, h) > VSR_MAX_SIDE:
        notes.append("big source, so the photo upscaler is used instead of the video one")
        model = "real"
    if s > 1.05 and model != "lanczos":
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
        if s > 4.01:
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
    elif a.get("range_src") == "pc":
        notes.append("full-range camera video → levels read correctly")
    if a.get("head_vf"):
        pre.append(a["head_vf"])
    strength, clean_level = cleanup_plan(a, args, w, h)
    plan["cleanup"] = {"strength": strength, "level": clean_level}
    tone = None if args.no_color else tone_plan(a, cleaned=bool(strength) and strength >= 1.0)
    plan["tone_phases"] = None
    if not args.no_color:
        phases = light_phases(src, a, vs, base, bwdif_mode, whole)
        if phases:
            for ph in phases:
                ph["tone"] = tone_plan(dict(a, **{k: ph[k] for k in ("l_lo", "l_mid", "l_p90", "l_hi") if k in ph}),
                                       cleaned=bool(strength) and strength >= 1.0)
            lit = [ph for ph in phases if ph["tone"]]
            if lit and len(lit) < len(phases) or len({json.dumps(ph["tone"]) for ph in lit}) > 1:
                plan["tone_phases"] = phases
                # for the choices below that only ask "is anything lifted": the darkest part
                tone = min(lit, key=lambda ph: ph["l_mid"])["tone"]
            elif not lit:
                tone = None
    plan["tone"] = tone
    plan["zones"] = None
    plan["dark_share"] = dark_zone_share(a, tone)
    # Video that is dark all over gets the whole-picture lift above, which is made for it;
    # this is for light that is uneven (a backlit room, a corner the light doesn't reach).
    # On top of the night lift it changed how faces looked in testing, so only on request.
    # Only when the dark areas are shade, not dark things in a lit room (shade_weight).
    weight = 1.0 if args.shadows == "strong" else shade_weight(a)
    if args.shadows != "off" and not args.no_color and (
            args.shadows == "strong" or (not tone and plan["dark_share"] >= DARK_ZONE_MIN and weight >= 0.1)):
        plan["zones"] = dict(ZONES[args.shadows], weight=weight)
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
    if bwdif_mode:
        pre.append(f"bwdif=mode={bwdif_mode}:parity={a['parity']}:deint=all")
    if odd_pixels(vs):
        pre.append(SAR_FIX.format(flags=":flags=lanczos"))
        notes.append("non-square pixels → fixed aspect ratio")
    # A preview is cut out of the middle: count frame slots from the cut point, so a camera
    # that only sends a picture every few slots doesn't make the preview start late
    fps_vf = f"fps={base}" + (":start_time=0" if window["limited"] else "")
    pre.append(fps_vf)
    pre.append("setpts=N/FRAME_RATE/TB")
    # What decides which picture lands in each frame slot, to find frames the camera dropped
    # (cheap cameras skip frames in low light and repeat the last one instead). Not for
    # interlaced video, whose frames are rebuilt from fields and never repeat exactly.
    plan["slot_filters"] = None if bwdif_mode else ",".join(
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
            pre.append(f"deshake=rx=32:ry=32:edge=mirror,crop={even(w0 * 0.94)}:{even(h0 * 0.94)},"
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
        faded = y_lo > lo_t + 6
        gain = min((hi_t - lo_t) / span, 1.25) if faded else 1.0
        exprs = {}
        if not tone and faded and (gain > 1.04 or y_lo > lo_t + 10):
            gain = max(gain, 1.0)
            new_lo = lo_t + max(0.0, (hi_t - lo_t) - gain * span) / 2
            exprs["y"] = f"clip((val-{y_lo:.2f})*{gain:.4f}+{new_lo:.2f},{lo_t},{hi_t})"
            color_desc.append("levels")
        du, dv = a["u_off"], a["v_off"]
        # At night the colour of the light (street lamps) is part of the scene, so leave it
        if not tone and a["chroma"] > 3 and math.hypot(du, dv) > 5 and a.get("calm_mag", 99) < 14:
            # Only part of the way, so real colours (sunsets, lamplight) aren't wiped out
            cu, cv = max(min(-du * 0.5, 8), -8), max(min(-dv * 0.5, 8), -8)
            exprs["u"] = f"clip(val{cu:+.2f},16,240)"
            exprs["v"] = f"clip(val{cv:+.2f},16,240)"
            color_desc.append("colour cast")
        if exprs:
            colfx.append("lutyuv=" + ":".join(f"{k}='{v}'" for k, v in exprs.items()))
        if not tone and 3 < a["chroma"] < 9 and a.get("chroma_hi", 0) < 20:
            # gentle: only clearly washed-out colour gets a small boost. A scene of white
            # walls with one bright shirt is low on colour on average but isn't faded, so the
            # most colourful things must be weak too
            colfx.append(f"eq=saturation={1.12 if a['chroma'] < 6 else 1.06}")
            color_desc.append("faded colours")
    plan["color"] = color_desc
    if not strength or plan.get("zones"):
        # (with dark areas to lift, the colour fixes come first, so they can't darken the
        # lifted areas again)
        pre += colfx
        colfx = []
    pre.append("format=yuv420p10le" if a.get("bits", 8) > 8 else "format=yuv420p")
    plan["pre_filters"] = ",".join(pre)

    # --- finishing filters (after AI, on the final-size frames)
    post = ["scale=out_color_matrix=bt709:out_range=tv:flags=lanczos", "format=yuv444p"] + colfx
    if have_filter("deband") and not args.evidence:
        post.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    if args.sharpen > 0:
        post.append(f"cas={args.sharpen:.2f}" if have_filter("cas") else f"unsharp=5:5:{args.sharpen * 1.5:.2f}")
    if args.grain > 0:
        post.append(f"noise=c0s={args.grain:.0f}:c0f=t")
    post.append("format=yuv420p")
    plan["post_filters"] = ",".join(post)
    if args.evidence:
        notes.append("evidence copy: no AI, no clean-up, no colour, brightness or sound changes")
        if a["hdr"] or a["interlaced"]:
            notes.append("evidence copy: the steps above for HDR or interlaced video are still needed for a "
                         "normal MP4, so keep the original file as the real evidence")

    # --- audio
    plan["audio"] = None
    if astreams and not args.no_audio:
        ast = astreams[0]
        if args.keep_audio:
            plan["audio"] = {"index": ast["index"], "clean": False, "codec": ast.get("codec_name")}
            if (ast.get("codec_name") or "").lower() not in COPY_AUDIO:
                notes.append(f"sound ({ast.get('codec_name')}) can't go into an MP4 as it is, so it is converted "
                             "to AAC: same sound, not the same file data")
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
    plan["faces"] = bool(args.faces) and not args.no_faces
    return plan


# ----------------------------------------------------------------- processing

def repeated_frames(src, window, plan, n_frames):
    """A '1' for every frame slot that only repeats the picture before it, a '0' for a
    real new picture; None if it can't be worked out exactly."""
    if not plan.get("slot_filters"):
        return None
    np = np_mod()
    w, h = 128, 72
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{window['start']:.3f}", "-i", str(src)]
    if window["limited"]:
        cmd += ["-t", f"{window['dur']:.3f}"]
    cmd += ["-map", "0:v:0", "-vf", plan["slot_filters"] + f",scale={w}:{h}:flags=area,format=gray",
            "-f", "rawvideo", "-"]
    log("\n$ " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    flags, prev = [], None
    size = w * h
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        cur = np.frombuffer(buf, np.uint8)
        flags.append("1" if prev is not None and np.array_equal(cur, prev) else "0")
        prev = cur
    p.wait()
    if len(flags) != n_frames:
        log(f"repeated frames: counted {len(flags)} slots but the video has {n_frames}; not used")
        return None
    return "".join(flags)


def compact_frames(d, keep):
    """Keep only the frames at the given 0-based places and number them 1, 2, 3…"""
    files = sorted(d.glob("*.png"))
    keep_set = set(keep)
    for i, f in enumerate(files):
        if i not in keep_set:
            f.unlink()
    for j, i in enumerate(keep, 1):
        files[i].rename(d / f"{j:08d}.png")


def expand_frames(d, pos, total):
    """The opposite of compact_frames: fill every slot again, repeating the last picture."""
    files = sorted(d.glob("*.png"))
    full = d.with_name(d.name + "_full")
    shutil.rmtree(full, ignore_errors=True)
    full.mkdir()
    j = 0
    for slot in range(total):
        while j + 1 < len(pos) and pos[j + 1] <= slot:
            j += 1
        link_or_copy(files[j], full / f"{slot + 1:08d}.png")
    return full


def scene_cuts(prep, fps, n_frames):
    out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", prep, "-vf",
                    "scale=256:-2,select='gt(scene,0.32)',metadata=print", "-f", "null", "-"],
                   "Finding scene changes", capture=True)
    cuts = set()
    for t in re.findall(r"pts_time:([\d.]+)", out + err):
        i = int(round(float(t) * float(fps)))
        if 0 < i < n_frames:
            cuts.add(i)
    return sorted(cuts)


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
        chunks.append({"start": a, "end": b, "cuts": inner, "overlap": overlap})
        a = b
    return chunks


def extract(prep, start, count, fps, matrix, rng, outdir, deep=False):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y"]
    if start > 0:
        cmd += ["-ss", f"{(start - 0.5) / float(fps):.6f}"]
    # passthrough: after a seek ffmpeg would otherwise pad time 0 with an extra copy of the
    # first picture, so every part after the first started with a repeated frame
    cmd += ["-i", prep, "-frames:v", str(count), "-fps_mode", "passthrough", "-vf",
            f"scale=in_color_matrix={matrix}:in_range={rng}:flags=lanczos+accurate_rnd+full_chroma_int,format={'rgb48be' if deep else 'rgb24'}",
            "-compression_level", "1", "-start_number", "1", str(outdir / "%08d.png")]
    run(cmd, "Taking frames out of the video")
    got = count_files(outdir)
    if got != count:
        raise Stop(f"Expected {count} frames but got {got} while taking frames out of the video.")


def gpu_problem(out):
    low = out.lower()
    return any(e in low for e in GPU_ERRORS)


def upscale_torch_esr(indir, outdir, n, weights, scale, device="mps"):
    """Real-ESRGAN x4plus (or x2plus) through PyTorch, on the graphics chip (device "mps") or
    the processor ("cpu"): x4plus is the same network and weights as the ncnn program, about
    twice as fast on a Mac. True if it did every frame; False if anything went wrong."""
    cmd = [sys.executable, str(ESR_TORCH_SCRIPT), str(indir), str(outdir), "--weights", str(weights),
           "--scale", str(scale), "--device", device] + (["--require-gpu"] if device == "mps" else [])
    log("\n$ " + " ".join(cmd))
    with open(LOG, "a") as lf:
        p = subprocess.Popen(cmd, stdout=None, stderr=lf, stdin=subprocess.DEVNULL)
        last, seen = time.time(), -1
        while p.poll() is None:
            time.sleep(2)
            got = count_files(outdir)
            if got != seen:
                last, seen = time.time(), got
            elif time.time() - last > ESR_STALL_SECONDS:
                # The graphics chip stopped answering (seen once while testing on a Mac)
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


def upscale(indir, outdir, model, scale):
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir)
    torch_weights = {"realesrgan-x4plus": ESR_TORCH_WEIGHTS, "realesrgan-x2plus": BACKUP_WEIGHTS}.get(model)
    if (torch_weights and not FALLBACK["esr_torch"] and not FALLBACK["esr"]
            and torch_weights.exists() and ESR_TORCH_SCRIPT.exists()):
        if upscale_torch_esr(indir, outdir, n, torch_weights, scale):
            return
    if (model == "realesrgan-x2plus" and not FALLBACK["esr"] and not FALLBACK.get("esr_cpu_failed")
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


def torch_step(script_args, what, out_dir, n, devices=("auto", "cpu")):
    """Run one of the PyTorch helpers, first on the graphics chip, then on the processor."""
    for device in devices:
        cmd = [sys.executable] + [str(c) for c in script_args] + ["--device", device]
        log("\n$ " + " ".join(cmd))
        with open(LOG, "a") as lf:
            p = subprocess.run(cmd, stderr=lf, stdin=subprocess.DEVNULL)
        if p.returncode == 0 and count_files(out_dir) == n:
            return device
        if device == "auto" and len(devices) > 1:
            say(f"      {what}: the graphics chip had a problem, trying again on the processor (slower)…")
    return None


def restore(indir, outdir, plan, tones=None):
    """AI clean-up (SCUNet) and the night brightness curve, before upscaling.
    tones: one brightness setting per frame, when the lighting changes in the video."""
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir)
    c = plan["cleanup"]
    args = [RESTORE_SCRIPT, indir, outdir]
    if c["strength"]:
        args += ["--weights", SCUNET_WEIGHTS, "--strength", f"{c['strength']:.2f}"]
    if tones is not None and len({json.dumps(t) for t in tones}) > 1:
        tl = outdir.parent / "tones.json"
        tl.write_text(json.dumps(tones))
        args += ["--tone-list", tl]
    elif tones is not None:
        if tones and tones[0]:
            args += ["--tone", json.dumps(tones[0])]
    elif plan["tone"]:
        args += ["--tone", json.dumps(plan["tone"])]
    if plan.get("zones"):
        args += ["--zones", json.dumps(plan["zones"])]
    dev = torch_step(args, "clean-up", outdir, n, ("cpu",) if FALLBACK["restore_cpu"] else ("auto", "cpu"))
    if dev is None:
        raise Stop(f"The AI clean-up failed. Details are in {LOG}.\n"
                   "You can run again with --cleanup off to skip it.")
    if dev == "cpu":
        FALLBACK["restore_cpu"] = True


VSR_CONTEXT = 4     # frames taken from the neighbouring parts, so each part starts with history


def trim_frames(d, head, tail):
    """Drop helper frames from both ends of a numbered frame folder and renumber from 1."""
    if not head and not tail:
        return
    files = sorted(d.glob("*.png"))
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


def keep_faithful(src_dir, ai_dir, out_dir, W, H, args):
    """AI frames to the final size, kept faithful to the video: shapes from the video
    itself, AI detail no stronger than the video's own (see faithful.py)."""
    sys.path.insert(0, str(HERE))
    try:
        import faithful
    except ImportError as e:
        raise Stop(f"A Python package is missing ({e.name}). Run install.sh again.")
    try:
        faithful.frames(str(src_dir), str(ai_dir), str(out_dir), W, H, mix=args.ai_mix, free=args.ai_free)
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
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-start_number", "1", "-i", indir / "%08d.png"]
    if mix_src is not None and mix < 0.999:
        cmd += ["-start_number", "1", "-i", mix_src / "%08d.png", "-filter_complex",
                f"[0:v]scale={W}:{H}:flags=lanczos,format=gbrp[a];"
                f"[1:v]scale={W}:{H}:flags=lanczos,format=gbrp[b];"
                f"[a][b]blend=all_expr='A*{mix:.3f}+B*{1 - mix:.3f}',format=rgb24"]
    else:
        cmd += ["-vf", f"scale={W}:{H}:flags=lanczos,format=rgb24"]
    cmd += ["-compression_level", "1", "-start_number", "1", outdir / "%08d.png"]
    run(cmd, "Resizing frames")


def faces(framedir, args, workdir, src_scale, part=0, anchor=None, count=0, src_short=640):
    stats = workdir / "faces.json"
    track_state = workdir / "faces_state.npz"      # follows faces from one chunk to the next
    base = [sys.executable, FACE_SCRIPT, framedir, "--codeformer-dir", CODEFORMER,
            "--fidelity", f"{args.face_fidelity}", "--stats", stats, "--src-scale", f"{src_scale:.4f}",
            "--state", track_state, "--count", str(count), "--detect-short", str(max(640, int(src_short)))]
    if anchor is not None:
        base += ["--anchor", anchor]
    log("\n$ " + " ".join(map(str, base)))
    # Face repair writes over the frames, so keep a copy: a retry must start from the
    # untouched frames, or faces would be repaired twice
    keep = Path(str(framedir) + "_before_faces")
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(framedir, keep)
    # The face tracks as they were when this part started, so a resumed run that redoes
    # this part starts from the same tracks, not from ones that already include it
    snap = workdir / f"faces_state_in_{part:05d}.npz"
    if not snap.exists():          # first try at this part: remember the tracks (none = empty file)
        if part > 0 and track_state.exists():
            shutil.copyfile(track_state, snap)
        else:
            snap.write_bytes(b"")
    if snap.stat().st_size:
        shutil.copyfile(snap, track_state)
    else:
        track_state.unlink(missing_ok=True)
    saved_state = track_state.read_bytes() if track_state.exists() else None
    for device in ("auto", "cpu"):
        if device == "cpu":
            shutil.rmtree(framedir, ignore_errors=True)
            shutil.copytree(keep, framedir)
            if saved_state is not None:
                track_state.write_bytes(saved_state)
            else:
                track_state.unlink(missing_ok=True)
        with open(LOG, "a") as lf:
            p = subprocess.run([str(c) for c in base + ["--device", device]], stderr=lf, stdin=subprocess.DEVNULL)
        if p.returncode == 0:
            shutil.rmtree(keep, ignore_errors=True)
            for old in workdir.glob("faces_state_in_*.npz"):
                if old != snap:
                    old.unlink(missing_ok=True)
            try:
                return json.loads(stats.read_text())
            except (OSError, ValueError):
                return {}
        if device == "auto":
            say("      faces: the graphics chip had a problem, trying again on the processor (slower)…")
    raise Stop(f"Face repair failed. Details are in {LOG}.\nYou can run again without --faces to skip it.")


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


RIFE_STEP = 64  # RIFE makes striped garbage when the width isn't a multiple of 32


def frames_filter(src, dst, vf, what):
    dst.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-start_number", "1", "-i", src / "%08d.png",
         "-vf", vf + ",format=rgb24", "-compression_level", "1", "-start_number", "1", dst / "%08d.png"], what)


def link_or_copy(a, b):
    try:
        os.link(a, b)        # RIFE only reads regular files (not symlinks), so use hard links
    except OSError:
        shutil.copyfile(a, b)


def rife_run(indir, numframe, workdir):
    """Runs RIFE on a folder of frames numbered from 1 and returns its output frames
    (numframe of them, evenly spaced from the first frame towards the last)."""
    segout = workdir / "seg_out"
    for d in (segout, workdir / "seg_pad", workdir / "seg_cut"):
        shutil.rmtree(d, ignore_errors=True)
    segout.mkdir()
    # Give RIFE a frame whose sides are multiples of 64 (edges stretched to fill),
    # then cut its frames back to the real size
    first = sorted(indir.glob("*.png"))[0]
    W, H = png_size(first)
    PW, PH = -(-W // RIFE_STEP) * RIFE_STEP, -(-H // RIFE_STEP) * RIFE_STEP
    padded = (PW, PH) != (W, H)
    rife_in = indir
    if padded:
        rife_in = workdir / "seg_pad"
        fill = f"pad={PW}:{PH}:0:0"
        if PW > W or PH > H:
            fill += f",fillborders=right={PW - W}:bottom={PH - H}:mode=smear"
        frames_filter(indir, rife_in, fill, "Preparing frames for in-between frames")
    cmd = [RIFE_BIN, "-i", rife_in, "-o", segout, "-m", RIFE_MODEL, "-n", numframe, "-f", "%08d.png"]
    out = run(cmd + (["-g", "-1"] if FALLBACK["rife"] else []), "Making in-between frames (RIFE)", check=False)
    got = sorted(segout.glob("*.png"))
    if len(got) < numframe and not FALLBACK["rife"] and gpu_problem(out):
        FALLBACK["rife"] = True
        say("      motion: the graphics chip isn't available to it, using the processor instead (slower)…")
        shutil.rmtree(segout, ignore_errors=True)
        segout.mkdir()
        out = run(cmd + ["-g", "-1"], "Making in-between frames (RIFE, processor)", check=False)
        got = sorted(segout.glob("*.png"))
    if len(got) < numframe:
        raise Stop("Making in-between frames stopped early.\n--- last lines ---\n"
                   + "\n".join(out.strip().splitlines()[-8:]))
    if padded:
        cut = workdir / "seg_cut"
        frames_filter(segout, cut, f"crop={W}:{H}:0:0", "Trimming in-between frames")
        got = sorted(cut.glob("*.png"))
    return got


def steps_per_gap(ratio, gap):
    """How finely the time between two real frames `gap` slots apart is divided."""
    r = Fraction(ratio)
    return gap * (r.numerator if r.numerator <= 12 else 2 * math.ceil(r))


def interpolate(framedir, outdir, chunk, ratio, base_fps, workdir, pos=None):
    """Make extra in-between frames with RIFE, never across a scene change.
    pos: the place (frame slot in this part) of each picture in framedir. Slots with no
    picture are frames the camera dropped: they are made from the real frames on either
    side, at the right moment, so motion stays even instead of stopping and jumping."""
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(framedir.glob("*.png"))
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
                shutil.copyfile(seg_files[0], outdir / f"{k:08d}.png")
            continue
        segin = workdir / "seg_in"
        shutil.rmtree(segin, ignore_errors=True)
        segin.mkdir()
        if seg_pos == list(range(top - s)):
            # Every frame is there: one even run through the whole stretch
            for i, f in enumerate(seg_files, 1):
                link_or_copy(f, segin / f"{i:08d}.png")
            Mr = max(M, int(round(len(seg_files) * ratio)))
            got = rife_run(segin, Mr, workdir)
            for i in range(M):
                k += 1
                if i < len(got):
                    os.replace(got[i], outdir / f"{k:08d}.png")
                else:  # rounding left us one short: repeat the last frame
                    shutil.copyfile(outdir / f"{k - 1:08d}.png", outdir / f"{k:08d}.png")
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
                gap = seg_pos[ib] - seg_pos[ia]
                if gap / float(base_fps) > 1.0:
                    # The camera froze for over a second: too much happens in between to
                    # make up honestly, so the last real picture is held instead
                    plan_out.append(("file", seg_files[ia]))
                    continue
                K = steps_per_gap(ratio, gap)
                m = int(round((p - seg_pos[ia]) / gap * K))
                if m <= 0:
                    plan_out.append(("file", seg_files[ia]))
                elif m >= K:
                    plan_out.append(("file", seg_files[ib]))
                else:
                    plan_out.append(("mid", ia, ib, m, K))
            made = {}
            for K in sorted({x[4] for x in plan_out if x[0] == "mid"}):
                pairs = sorted({(x[1], x[2]) for x in plan_out if x[0] == "mid" and x[4] == K})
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
                got = rife_run(segin, len(order) * K, workdir)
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


def encode(framedir, count, fps, post, crf, out):
    run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-framerate", str(fps), "-start_number", "1",
         "-i", framedir / "%08d.png", "-frames:v", str(count), "-vf", post,
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-profile:v", "high",
         "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-color_range", "tv", "-video_track_timescale", str(timescale(fps)), "-an", out], "Encoding video")


def process_audio(src, plan, window, workdir):
    aplan = plan["audio"]
    out = workdir / "audio.m4a"
    lead = float(window.get("v_lead") or 0.0)
    base = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{window['start']:.3f}", "-i", src]
    if window["limited"]:
        base += ["-t", f"{window['dur'] + lead:.3f}"]
    base += ["-map", f"0:{aplan['index']}", "-vn"]
    # Line the sound up with the first picture: fill a late start with silence, drop sound
    # from before the picture starts, and pad the end so it is never shorter than the picture
    # (the final join cuts it to the picture's exact length).
    sync = f"aresample=async=1:first_pts=0,atrim=start={lead:.4f},asetpts=PTS-STARTPTS"
    if not aplan["clean"]:
        codec = (aplan.get("codec") or "").lower()
        if lead < 0.001 and codec in COPY_AUDIO:
            # --keep-audio: the sound goes in untouched, not even re-encoded
            out = workdir / "audio.mka"
            run(base + ["-c:a", "copy", out], "Copying the sound")
            return out, None
        run(base + ["-af", sync + ",apad=pad_dur=3", "-c:a", "aac", "-b:a", "192k", out], "Converting the sound")
        return out, None
    chain = sync + "," + aplan["chain"]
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
    o, e = run(base + ["-af", chain + ",apad=pad_dur=3", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", out],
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
        run(base + ["-af", chain + f",volume={gain:.2f}dB,alimiter=limit=0.89:level=disabled,apad=pad_dur=3",
                    "-ar", "48000", "-c:a", "aac", "-b:a", "192k", out], "Evening out the loudness", capture=True)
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
        self.t[key] = self.t.get(key, 0.0) + time.time() - since
        return time.time()


def time_breakdown(times, total):
    """'clean-up 2m 10s, upscale 1m 05s, …' for the summary; the rest counts as other."""
    times = dict(times or {})
    known = sum(v for k, v in times.items() if k != "other")
    times["other"] = max(total - known, 0.0)
    parts = [f"{label} {fmt_time(times[k])}" for k, label in StepTimer.NAMES if times.get(k, 0) >= 1]
    return ", ".join(parts)


# Seconds per million pixels per frame on an Apple M-series Mac, measured while testing
EST_CLEANUP, EST_X2, EST_X4, EST_RIFE, EST_ENCODE = 1.5, 1.6, 6.0, 0.06, 0.012


def estimate_seconds(plan, window, W, H, base, out_fps):
    """A rough time for the whole job, from the measured speeds above."""
    n_in = float(window["dur"]) * float(base)
    n_out = float(window["dur"]) * float(out_fps)
    mp_in = plan["src_size"][0] * plan["src_size"][1] / 1e6
    mp_out = W * H / 1e6
    t = 0.0
    if (plan.get("cleanup") or {}).get("strength"):
        t += EST_CLEANUP * mp_in * n_in
    if plan["ai_model"]:
        t += (EST_X2 if plan["ai_model"] == "realesrgan-x2plus" else EST_X4) * mp_in * n_in
    if plan["interp"]:
        t += EST_RIFE * mp_out * n_out
    elif plan.get("fill_gaps"):
        t += EST_RIFE * mp_out * n_out * 0.3     # only where the camera skipped frames, if it did
    return t + EST_ENCODE * mp_out * n_out + 10


def fmt_estimate(sec):
    if sec < 3600:
        return f"{max(1, round(sec / 60))} min"
    h = sec / 3600
    return f"{h:.1f} hours".replace(".0 hours", " hours") if h < 10 else f"{round(h)} hours"


def disk_check(path, need_bytes, hint="Free up space, or use --chunk-seconds 4 to use less temporary space."):
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        raise Stop(f"Not enough free disk space. This needs about {need_bytes / 1e9:.1f} GB free "
                   f"next to the output file, and there are {free / 1e9:.1f} GB.\n{hint}")


def enhance_one(src, args):
    global LOG
    t0 = time.time()
    src = Path(os.path.abspath(Path(src).expanduser()))    # never starts with "-", so tools can't mistake it for an option
    if not src.is_file():
        raise Stop(f"Can't find the file: {src}")
    info = ffprobe(src)
    fmt_dur = float(info.get("format", {}).get("duration") or 0)
    vs0 = next((s for s in info["streams"] if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")), None)
    if vs0 is None:
        raise Stop("This file has no video picture in it.")
    if fmt_dur <= 0:
        fmt_dur = float(vs0.get("duration") or 0)
    if fmt_dur <= 0:
        raise Stop("Could not tell how long this video is.")

    # Which part of the video to work on
    if args.preview:
        start = args.start if args.start is not None else max(0.0, fmt_dur / 3 - args.preview_seconds / 2)
        start = min(start, max(0.0, fmt_dur - 1))
        dur = min(args.preview_seconds, fmt_dur - start)
        window = {"start": start, "dur": dur, "limited": True}
    else:
        window = {"start": 0.0, "dur": fmt_dur, "limited": False}
    window["in"] = []
    window["full_dur"] = fmt_dur
    # How far the first picture comes after the point the sound is cut from (some cameras
    # start the sound before the picture), so the sound can be lined up with the picture
    try:
        f_start = float(info.get("format", {}).get("start_time") or 0)
        v_start = float(vs0.get("start_time") or f_start)
    except ValueError:
        f_start = v_start = 0.0
    window["v_lead"] = max(0.0, v_start - f_start - window["start"])

    suffix = "_preview" if args.preview else "_enhanced"
    out = Path(args.out).expanduser() if args.out else src.with_name(src.stem + suffix + ".mp4")
    if out.resolve() == src.resolve():
        raise Stop("The output file would replace the original. Choose another name with --out.")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = (out.parent / f".{out.stem}.work").resolve()
    work_existed = work.exists()        # an interrupted job: a dry run must leave it alone
    work.mkdir(exist_ok=True)
    LOG = work / "log.txt"
    log(f"==== enhance {VERSION} {time.ctime()} ====\n{src}\nargs: {vars(args)}")

    say(f"\n▶ {src.name}")
    say(f"  {int(vs0.get('width', 0))}×{int(vs0.get('height', 0))}, "
        f"{fmt_rate(frac(vs0.get('avg_frame_rate'), '0'))} fps, {fmt_time(fmt_dur)}"
        + (f"  (preview: {window['dur']:.0f} s from {fmt_time(window['start'])})" if args.preview else ""))

    # Reuse earlier work if the same job was interrupted
    st = src.stat()
    key = {"v": VERSION, "src": str(src.resolve()), "size": st.st_size, "mtime": int(st.st_mtime),
           "start": window["start"], "dur": window["dur"],
           "opts": {k: getattr(args, k) for k in ("res", "scale", "fps", "model", "cleanup", "stabilize", "no_faces", "faces",
                                                   "evidence",
                                                   "keep_audio", "no_audio",
                                                   "face_fidelity",
                                                   "ai_mix", "ai_free", "ai_4x", "shadows", "grain", "denoise", "no_color", "sharpen",
                                                   "chunk_seconds", "crf")}}
    state_file = work / "state.json"
    time_before = 0.0

    def save_state():
        state["time_spent"] = time_before + time.time() - t0
        state["esr_fallback"] = state.get("esr_fallback") or FALLBACK["esr"]
        part = state_file.with_name("state.json.part")
        part.write_text(json.dumps(state, indent=1))
        os.replace(part, state_file)          # never a half-written file if the Mac stops mid-write
    state = None
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except ValueError:
            state = None
    if state and state.get("key") == key:
        plan = state["plan"]
        time_before = float(state.get("time_spent") or 0.0)
        say("  Picking up where the last run stopped.")
    elif args.dry_run:
        plan = build_plan(str(src), info, args, window)
        state = {"key": key, "plan": plan, "done": []}
    else:
        for p in work.iterdir():
            if p.name != "log.txt":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        plan = build_plan(str(src), info, args, window)
        state = {"key": key, "plan": plan, "done": []}
        save_state()

    a = plan["analysis"]
    W, H = plan["out_size"]
    base = Fraction(plan["base_fps"])
    out_fps = Fraction(plan["out_fps"])
    ratio = Fraction(plan["ratio"])

    say("  Plan:")
    for n in plan["notes"]:
        step(n)
    cl = plan.get("cleanup") or {}
    bpp = a.get("bpp")
    squeeze = f", {bpp:.3f} bits per pixel" if bpp else ""
    if cl.get("strength"):
        step(f"AI clean-up of compression and noise: {cl['level']} (noise {a['noise']:.1f}{squeeze})")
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
             "well-lit areas, and dark things in them, left as they are" + (" (--shadows strong)" if args.shadows == "strong" else ""))
    if plan["color"]:
        step("fixing " + ", ".join(plan["color"]))
    if plan["ai_model"]:
        kind = "video AI upscale, uses neighbouring frames" if plan["ai_model"] == "realbasicvsr" else "AI upscale"
        step(f"{kind} {plan['src_size'][0]}×{plan['src_size'][1]} → {W}×{H} ({plan['ai_model']})"
             + ("; AI draws freely (--ai-free)" if args.ai_free else "; kept to the video's own shapes and detail"))
    elif (W, H) != tuple(plan["src_size"]):
        step(f"plain resize, no AI {plan['src_size'][0]}×{plan['src_size'][1]} → {W}×{H} (Lanczos)")
    else:
        step(f"no upscale needed ({W}×{H})")
    step("face repair: " + (f"on (fidelity {args.face_fidelity})" if plan["faces"]
                            else "off (add --faces to turn it on)"))
    step(f"motion: {fmt_rate(base)} → {fmt_rate(out_fps)} fps (AI in-between frames)" if plan["interp"]
         else f"frame rate: {fmt_rate(out_fps)} fps")
    if plan["audio"] is None:
        step("sound: none")
    elif not plan["audio"]["clean"]:
        step("sound: kept as it is")
    else:
        au = plan["audio"]
        bits = ["loudness levelled"]
        if au["hum"]:
            bits.insert(0, f"{au['hum']} Hz hum removed")
        if au["nr"]:
            bits.insert(0, "hiss reduced")
        step("sound: " + ", ".join(bits))
    est = estimate_seconds(plan, window, W, H, base, out_fps)
    if est >= 60:
        say(f"  Estimated time: about {fmt_estimate(est)}" + (" (longer with face repair)" if plan["faces"] else "")
            + " on a recent Mac; older Macs take longer.")
        if est > 2 * 3600:
            say("  That's a long job: keep the Mac plugged in and awake. To see the result first, try\n"
                "  --preview (10 seconds), and to go faster, --model fast (no AI upscale) or --res 720.")
    if args.dry_run:
        say("\n  (--dry-run: nothing was processed)")
        if not args.keep_temp and not work_existed:
            shutil.rmtree(work, ignore_errors=True)
            LOG = None
        return

    check_tools(plan)

    # 1. Clean-up pass → lossless intermediate
    prep = work / "prep.mkv"
    if not (work / "prep.done").exists():
        say("\n  Step 1 of 4: cleaning up the picture…")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{window['start']:.3f}", "-i", src]
        if window["limited"]:
            cmd += ["-t", f"{window['dur']:.3f}"]
        if plan.get("stab_detect"):
            det = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{window['start']:.3f}", "-i", src.resolve()]
            if window["limited"]:
                det += ["-t", f"{window['dur']:.3f}"]
            run(det + ["-map", "0:v:0", "-vf", plan["stab_detect"], "-f", "null", "-"],
                "Measuring camera shake", cwd=work)
        cmd += ["-map", "0:v:0", "-vf", plan["pre_filters"], "-c:v", "ffv1", "-level", "3", "-g", "1",
                "-slices", "4", "-an", "-sn", "-dn", prep.resolve()]
        cmd[cmd.index(src)] = src.resolve()
        # The lossless copy measured about 0.3 bytes per pixel per frame; 0.5 leaves room
        # for very noisy video, which packs less well
        est = a["size"][0] * a["size"][1] * 0.5 * float(base) * window["dur"]
        disk_check(out.parent, est, "Free up space, or work on part of the video (--preview --start SECONDS "
                                    "--preview-seconds LENGTH).")
        run(cmd, "Cleaning up the picture", cwd=work)
        (work / "prep.done").write_text("ok")
    n_frames = frame_count(prep)
    if n_frames < 1:
        raise Stop("The cleaned-up video has no frames.")

    if "repeats" not in state:
        state["repeats"] = repeated_frames(src, window, plan, n_frames)
        if state["repeats"]:
            r = state["repeats"].count("1")
            if r:
                say(f"      {r} of {n_frames} frames repeat the picture before (the camera skipped them, or nothing moved)"
                    + ("; in-between frames will fill those gaps" if plan["interp"] or plan.get("fill_gaps")
                       else "; each gap repeats the last real picture"))
        save_state()
    repeats = state.get("repeats")
    # In-between frames run when the frame rate goes up, and also just to fill the gaps
    # where the camera skipped frames (at the same frame rate)
    motion = bool(plan["interp"] or (plan.get("fill_gaps") and repeats and "1" in repeats))
    state["filled_gaps"] = bool(motion and repeats and "1" in repeats)
    if "chunks" not in state:
        cuts = scene_cuts(prep, base, n_frames)
        state["chunks"] = chunk_list(n_frames, base, ratio, cuts, args.chunk_seconds, repeats)
        state["n_frames"] = n_frames
        save_state()
    chunks = state["chunks"]
    if state.get("vsr_fallback"):      # keep one upscaler look across a resumed job
        FALLBACK["vsr"] = True
    if state.get("esr_fallback"):
        FALLBACK["esr"] = True

    # Rough temporary space for one chunk
    per = max(c["end"] - c["start"] for c in chunks) + 1
    sw, sh = plan["src_size"]
    sc = plan["ai_scale"]
    need = per * 3 * 0.6 * (sw * sh + sw * sh * sc * sc + W * H * (1 + float(ratio)))
    need += W * H * 0.15 * float(out_fps) * window["dur"]  # finished video
    disk_check(out.parent, need)

    # 2. Per-chunk AI work
    say(f"\n  Step 2 of 4: AI work on {len(chunks)} part(s) of about {args.chunk_seconds} s each…")
    t_ai = time.time()
    done_before = len(state["done"])
    face_stats = {"frames": 0, "frames_with_faces": 0, "faces": 0, "skipped_small": 0}
    timer = StepTimer(state)
    for ci, ch in enumerate(chunks):
        cfile = work / f"chunk_{ci:05d}.mp4"
        if ci in state["done"] and cfile.exists():
            continue
        tc = time.time()
        say(f"    part {ci + 1}/{len(chunks)}")
        tmp = work / "tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        n = ch["end"] - ch["start"]
        count = n + (1 if (motion and ch["overlap"]) else 0)
        head = tail = 0
        if plan["ai_model"] == "realbasicvsr":       # give the video upscaler history across part edges
            head = min(VSR_CONTEXT, ch["start"])
            tail = max(0, min(VSR_CONTEXT, n_frames - (ch["start"] + count)))
        need_restore = bool((plan.get("cleanup") or {}).get("strength") or plan.get("tone") or plan.get("zones"))
        extract(prep, ch["start"] - head, count + head + tail, base, a["matrix"], a["range"], tmp / "in",
                deep=need_restore and a.get("bits", 8) > 8)   # only restore.py reads 16-bit frames
        cur = tmp / "in"
        # Frames the camera only repeated: left out of the AI work (they'd cost time and
        # come out the same), and rebuilt at the end
        pos = None
        if repeats and plan["ai_model"] != "realbasicvsr":
            pos = [i for i in range(count) if i == 0 or repeats[ch["start"] + i] == "0"]
            if len(pos) == count:
                pos = None
            else:
                compact_frames(cur, pos)
        real_n = n if pos is None else sum(1 for q in pos if q < n)
        if need_restore:
            tones = None
            if plan.get("tone_phases"):
                slots = ([ch["start"] + q for q in pos] if pos is not None
                         else [ch["start"] - head + i for i in range(count + head + tail)])
                tones = phase_tones(plan, slots, base, window["start"])
            tk = time.time()
            restore(cur, tmp / "clean", plan, tones)
            timer.add("clean", tk)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "clean"
        tk = time.time()
        if plan["ai_model"] == "realbasicvsr":
            upscale_video(cur, tmp / "up", head, tail)
            trim_frames(cur, head, tail)
            if FALLBACK["vsr"] and not state.get("vsr_fallback"):
                state["vsr_fallback"] = True
        elif plan["ai_model"]:
            upscale(cur, tmp / "up", plan["ai_model"], plan["ai_scale"])
        if plan["ai_model"]:
            timer.add("upscale", tk)
        anchor = None
        if plan["ai_model"] and plan["faces"]:
            # The original frames, only enlarged (no AI): face shapes are kept from these
            anchor = tmp / "anchor"
            resize(cur, anchor, W, H)
        if plan["ai_model"]:
            shutil.rmtree(tmp / "up_src", ignore_errors=True)
            tk = time.time()
            keep_faithful(cur, tmp / "up", tmp / "sized", W, H, args)
            timer.add("upscale", tk)
            shutil.rmtree(tmp / "up", ignore_errors=True)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "sized"
        elif (W, H) != tuple(plan["src_size"]):
            resize(cur, tmp / "sized", W, H)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "sized"
        if plan["faces"]:
            tk = time.time()
            fs = faces(cur, args, work, W / plan["src_size"][0], ci, anchor=anchor, count=real_n,
                       src_short=min(plan["src_size"]))
            if anchor is not None:
                shutil.rmtree(anchor, ignore_errors=True)
            state.setdefault("face_stats_by_part", {})[str(ci)] = fs
            timer.add("faces", tk)
        if plan["ai_model"] == "realbasicvsr" and repeats and motion:
            pos = [i for i in range(count) if i == 0 or repeats[ch["start"] + i] == "0"]
            if len(pos) == count:
                pos = None
            else:
                compact_frames(cur, pos)
        if motion:
            tk = time.time()
            m = interpolate(cur, tmp / "interp", ch, ratio, base, tmp, pos=pos)
            timer.add("motion", tk)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "interp"
        else:
            m = n
            if pos is not None:
                full = expand_frames(cur, pos, n)
                shutil.rmtree(cur, ignore_errors=True)
                cur = full
        tk = time.time()
        encode(cur, m, out_fps, plan["post_filters"], args.crf, cfile)
        timer.add("encode", tk)
        shutil.rmtree(tmp, ignore_errors=True)
        state.setdefault("frames_out", {})[str(ci)] = m
        state["done"].append(ci)
        save_state()
        took = time.time() - tc
        finished = len(state["done"]) - done_before
        avg = (time.time() - t_ai) / max(finished, 1)
        left = (len(chunks) - len(state["done"])) * avg
        say(f"      done in {fmt_time(took)}" + (f" · about {fmt_time(left)} left" if left > 1 else ""))
    for fs in (state.get("face_stats_by_part") or {}).values():
        for k in face_stats:
            face_stats[k] += fs.get(k, 0)
    state["face_stats"] = face_stats if face_stats["frames"] else state.get("face_stats")
    save_state()

    # 3. Sound
    audio = None
    loud = None
    if plan["audio"]:
        say("\n  Step 3 of 4: cleaning up the sound…")
        audio, loud = process_audio(str(src), plan, window, work)
    else:
        say("\n  Step 3 of 4: no sound to clean")

    # 4. Join everything
    say("\n  Step 4 of 4: putting it together…")
    joined = work / "parts.txt"
    with open(joined, "w") as f:
        for ci in range(len(chunks)):
            frames = state["frames_out"][str(ci)]
            name = (work / f"chunk_{ci:05d}.mp4").as_posix().replace("'", "'\\''")
            f.write(f"file '{name}'\n"
                    f"duration {float(Fraction(frames) / out_fps):.6f}\n")
    tmp_out = out.with_name(out.stem + ".partial.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-f", "concat", "-safe", "0", "-i", joined]
    if audio:
        cmd += ["-i", audio]
    cmd += ["-i", src, "-map", "0:v:0"]
    if audio:
        cmd += ["-map", "1:a:0", "-c:a", "copy"]
    total_frames = sum(int(state["frames_out"][str(ci)]) for ci in range(len(chunks)))
    vid_len = float(Fraction(total_frames) / out_fps)
    cmd += ["-map_metadata", "2" if audio else "1", "-c:v", "copy", "-t", f"{vid_len:.6f}", "-movflags", "+faststart",
            "-video_track_timescale", str(timescale(out_fps)),
            "-metadata", "comment=Enhanced with enhance.sh (SCUNet, RealBasicVSR, Real-ESRGAN, RIFE, CodeFormer, ffmpeg)", tmp_out]
    run(cmd, "Putting the video and sound together")
    os.replace(tmp_out, out)

    summary = write_summary(src, out, info, plan, state, loud, window, time_before + time.time() - t0)
    if not args.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
        LOG = None
    say(summary)
    say(f"\n✅ Saved: {out}")


def write_summary(src, out, info, plan, state, loud, window, took):
    o = ffprobe(out)
    ov = next(s for s in o["streams"] if s.get("codec_type") == "video")
    oa = next((s for s in o["streams"] if s.get("codec_type") == "audio"), None)
    a = plan["analysis"]
    vs = next(s for s in info["streams"] if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic"))
    ia = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)

    def mb(p):
        size = Path(p).stat().st_size
        return f"{size / 1e6:.1f} MB" if size >= 100e3 else f"{size / 1e3:.0f} KB"

    rows = [
        ("Picture size", f"{vs.get('width')}×{vs.get('height')}", f"{ov.get('width')}×{ov.get('height')}"),
        ("Frames per second", fmt_rate(frac(vs.get("avg_frame_rate"), "0")), fmt_rate(Fraction(plan["out_fps"]))),   # the container's average can be a little off
        ("Interlaced", "yes" if a["interlaced"] else "no", "no"),
        ("Video codec", vs.get("codec_name", "?"), f"{ov.get('codec_name')} (CRF {state['key']['opts']['crf']})"),
        ("Length", fmt_time(window["dur"]), fmt_time(float(o["format"].get("duration") or 0))),
        ("File size", mb(src) if not window["limited"] else "(part)", mb(out)),
    ]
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
    cl = plan.get("cleanup") or {}
    if cl.get("strength"):
        done.append(f"AI compression and noise clean-up ({cl['level']})")
    if plan["ai_model"] == "realbasicvsr" and not FALLBACK["vsr"]:
        done.append("video AI upscale (RealBasicVSR)")
    elif plan["ai_model"]:
        m = plan["ai_model"]
        done.append("AI upscale (backup upscaler)" if FALLBACK["esr"] else
                    f"AI upscale ({m}, on the processor)" if FALLBACK["esr_cpu"] else
                    f"AI upscale ({ncnn_model(m) if (m == 'realbasicvsr' or FALLBACK['esr_torch']) else m})")
    if plan["ai_model"]:
        done[-1] += (", drawn freely" if state["key"]["opts"].get("ai_free")
                     else ", kept to the video's own shapes and detail")
    if plan["faces"]:
        done.append(f"faces repaired in {fstats.get('frames_with_faces', 0)} of {fstats.get('frames', 0)} frames"
                    + (f" ({fstats['skipped_small']} too small to repair safely, left as they were)"
                       if fstats.get("skipped_small") else ""))
    if plan["interp"]:
        done.append("AI in-between frames")
    elif state.get("filled_gaps"):
        done.append("frames the camera skipped filled with AI in-between frames")
    if plan["denoise"] != "off":
        done.append(f"{plan['denoise']} noise clean-up")
    if plan.get("zones"):
        done.append("dark areas lifted")
    if plan.get("tone"):
        done.append("brightness lift in the dark parts" if plan.get("tone_phases") else
                    "night brightness lift" if plan["tone"]["mid_before"] < 0.18 else "brightness lift")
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
    split = time_breakdown(state.get("step_times"), took)
    lines.append(f"  Time taken: {fmt_time(took)}" + (f" ({split})" if split else ""))
    text = "\n".join(lines)
    try:
        out.with_suffix(".summary.txt").write_text(f"{src.name} → {out.name}\n{text}\n")
    except OSError:
        pass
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
    if plan["ai_model"] and FALLBACK["esr"]:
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
    p.add_argument("videos", nargs="+", help="video file(s) to enhance")
    p.add_argument("--preview", action="store_true", help="only do a short test piece (10 s) first")
    p.add_argument("--preview-seconds", type=float, default=10, help="length of the preview (default 10)")
    p.add_argument("--start", type=float, help="where the preview starts, in seconds")
    p.add_argument("--res", choices=["720", "1080", "1440", "2160"], default="1080",
                   help="target size (default 1080 = Full HD)")
    p.add_argument("--scale", type=float, choices=[2, 3, 4], help="make it exactly 2, 3 or 4 times bigger instead")
    p.add_argument("--fps", choices=["auto", "keep", "24", "25", "30", "50", "60"], default="auto",
                   help="frame rate: auto (default), keep, or a number. Higher than the source adds AI in-between frames")
    p.add_argument("--model", choices=["auto", "video", "real", "fast", "anime", "lanczos"], default="auto",
                   help="upscaler: auto (default, same as real), real (photo upscaler on the graphics chip), "
                        "video (RealBasicVSR, uses neighbouring frames; much slower, try it on a preview first), "
                        "fast (fastest, smoother 'painted' look), anime (cartoons), or lanczos "
                        "(no AI: plain resizing that invents nothing)")
    p.add_argument("--evidence", action="store_true",
                   help="a faithful copy with no AI at all: plain resizing, no clean-up, no face repair, "
                        "no new frames, no colour or brightness changes, no sharpening, sound untouched")
    p.add_argument("--cleanup", choices=["auto", "off", "light", "full"], default="auto",
                   help="AI removal of compression speckles, blocks and noise before upscaling (default auto)")
    p.add_argument("--ai-mix", type=float, default=1.0,
                   help="1.0 = all AI detail (default). Lower, like 0.75, keeps more of the original look")
    p.add_argument("--shadows", choices=["auto", "strong", "off"], default="auto",
                   help="dark areas (a backlit room, a corner the light doesn't reach): auto (default) lifts "
                        "them when there are any, area by area, leaving bright areas as they are; strong "
                        "lifts them more; off leaves them")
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
    p.add_argument("--stabilize", action="store_true",
                   help="steady a shaky hand-held camera (not needed for fixed cameras)")
    p.add_argument("--sharpen", type=float, default=0.3, help="0 to 1, default 0.3")
    p.add_argument("--grain", type=float, default=0, help="add light film grain, 0 to 10 (default 0)")
    p.add_argument("--keep-audio", action="store_true", help="don't clean the sound")
    p.add_argument("--no-audio", action="store_true", help="leave the sound out")
    p.add_argument("--crf", type=int, default=17, help="video quality, lower is better and bigger (default 17)")
    p.add_argument("--out", help="output file name (only with one video)")
    p.add_argument("--chunk-seconds", type=float, default=10, help="size of each work piece (default 10)")
    p.add_argument("--keep-temp", action="store_true", help="keep temporary files (for troubleshooting)")
    p.add_argument("--dry-run", action="store_true", help="only measure the video and show the plan")
    args = p.parse_args(argv)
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
    if args.chunk_seconds < 1:
        p.error("--chunk-seconds must be at least 1")
    if args.preview_seconds <= 0:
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


def main(argv=None):
    use_full_ffmpeg()
    argv = list(sys.argv[1:] if argv is None else argv)
    # A video whose name starts with "-" would be read as an option: point at it as ./name
    argv = ["./" + v if v.startswith("-") and os.path.isfile(v) else v for v in argv]
    args = parse_args(argv)
    failed = 0
    for v in args.videos:
        try:
            # Dragging a file into Terminal can add quotes or a space; strip them only if
            # the name as given doesn't exist (some real names start with a quote or space)
            enhance_one(v if os.path.exists(os.path.expanduser(v)) else v.strip().strip("'\""), args)
        except Stop as e:
            failed += 1
            say(f"\n❌ {e}")
            if LOG and Path(LOG).exists():
                say(f"   Full details: {LOG}")
                work = Path(LOG).parent
                size = sum(f.stat().st_size for f in work.rglob("*") if f.is_file())
                if size > 200e6:
                    say(f"   The unfinished work ({size / 1e9:.1f} GB) is in the hidden folder {work}\n"
                        "   Running the same command again carries on from it; to free the space instead:\n"
                        f"   rm -rf {shlex.quote(str(work))}")
        except KeyboardInterrupt:
            say("\n\n⏸  Stopped. Run the same command again to carry on from where it stopped.")
            return 130
        except Exception as e:  # anything unexpected: say so plainly and keep the details
            failed += 1
            import traceback
            log(traceback.format_exc())
            say(f"\n❌ Something unexpected went wrong: {e}")
            if LOG and Path(LOG).exists():
                say(f"   Full details: {LOG}")
    return 1 if failed else 0


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(main())
