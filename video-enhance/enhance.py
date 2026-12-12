#!/usr/bin/env python3
"""Enhance old videos: clean up, AI upscale, face repair, smoother motion, better sound.

Normally started through enhance.sh (or the `enhance-video` command that
install.sh sets up). Run with --help to see all options.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

VERSION = "1.0"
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
GPU_ERRORS = ("vkcreateinstance", "invalid gpu", "vkcreatedevice", "no vulkan", "vk_error")
FALLBACK = {"esr": os.environ.get("ENHANCE_FORCE_BACKUP") == "1", "rife": False}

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


def run(cmd, what, capture=False, check=True):
    """Run a tool. Output goes to the log; on failure show the last lines."""
    cmd = [str(c) for c in cmd]
    log("\n$ " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if not capture else subprocess.PIPE,
                       stdin=subprocess.DEVNULL)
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
    for s in STANDARD_RATES:
        if abs(float(r) - float(s)) / float(s) < 0.02:
            return s
    return Fraction(r).limit_denominator(1001)


def fmt_rate(r):
    return f"{float(r):.3f}".rstrip("0").rstrip(".")


def fmt_time(sec):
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
    chans = {"gray": 1, "yuv444p": 3}[pix]
    for t in times:
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}"] + window["in"] + ["-i", src, "-frames:v", "1"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = w * h * chans
        if len(p.stdout) >= size:
            a = np.frombuffer(p.stdout[:size], np.uint8)
            frames.append(a.reshape(h, w) if chans == 1 else a.reshape(3, h, w))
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
    interlaced = combed >= max(10, 3 * prog) or (fo in ("tt", "bb", "tb", "bt") and combed > prog)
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
    a["src_fps"] = str(snap_rate(avg if a["vfr"] else r))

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

    # Sample frames (after deinterlacing, so field combing doesn't count as noise)
    deint = f"bwdif=mode=send_frame:parity={a['parity']}:deint=all," if interlaced else ""
    sar_fix = "scale=w='trunc(iw*sar/2)*2':h=ih,setsar=1," if frac(vs.get("sample_aspect_ratio", "1:1").replace(":", "/"), "1") not in (0, 1) else ""
    probe_vf = (deint + sar_fix).rstrip(",")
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
        else:
            a["u_off"] = a["v_off"] = 0.0
        a["chroma"] = float(np.sqrt((U - 128) ** 2 + (V - 128) ** 2).mean())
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
    a["size"] = (fw, fh)
    return a


def analyse_audio(src, astream, window):
    """Look for mains hum and measure background noise."""
    np = np_mod()
    res = {"hum": None, "hum_harmonics": [], "noise_floor": None, "snr": None}
    dur = window["dur"]
    take = min(dur, 120)
    start = window["start"] + max(0, (dur - take) / 2)
    sr = 8000
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{take:.3f}",
                        "-map", f"0:{astream['index']}", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    x = np.frombuffer(p.stdout, np.float32)
    if x.size < sr * 2:
        return res
    # Hum: average 1-second spectra (1 Hz resolution)
    n = sr
    segs = x[: (x.size // n) * n].reshape(-1, n)
    spec = np.abs(np.fft.rfft(segs * np.hanning(n), axis=1)).mean(axis=0) + 1e-12
    db = 20 * np.log10(spec)

    def prominence(f):
        f = int(round(f))
        if f + 10 >= db.size:
            return 0.0
        around = np.concatenate([db[f - 10:f - 2], db[f + 3:f + 11]])
        return float(db[f - 1:f + 2].max() - np.median(around))

    best = None
    for base in (50, 60):
        harm = [prominence(base * k) for k in range(1, 5)]
        score = max(harm[0], harm[1])
        if best is None or score > best[0]:
            best = (score, base, harm)
    if best and best[0] > 10:
        res["hum"] = best[1]
        res["hum_harmonics"] = [best[1] * (k + 1) for k, pr in enumerate(best[2]) if pr > 6] or [best[1]]
    # Background noise: quiet vs loud parts, in 50 ms windows
    w = sr // 20
    blocks = x[: (x.size // w) * w].reshape(-1, w)
    rms = 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) + 1e-9)
    floor, loud = float(np.percentile(rms, 10)), float(np.percentile(rms, 95))
    res["noise_floor"], res["snr"] = floor, loud - floor
    return res


# ----------------------------------------------------------------- planning

def build_plan(src, info, args, window):
    vstreams = [s for s in info["streams"] if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")]
    if not vstreams:
        raise Stop("This file has no video picture in it.")
    vs = vstreams[0]
    astreams = [s for s in info["streams"] if s.get("codec_type") == "audio"]

    say("Measuring the video…")
    a = analyse_video(src, info, vs, window, args)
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
    plan.update(bwdif=bwdif_mode, base_fps=str(base), out_fps=str(target), interp=interp, ratio=str(ratio))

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
    if s > 1.05:
        if args.model == "real":
            ai = ("realesrgan-x4plus", 4)
        elif args.model == "anime":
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
        if have_filter("zscale"):
            pre.append("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                       "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
            a["matrix"], a["range"] = "bt709", "tv"
            notes.append("HDR video → converted to normal (SDR) colours")
        else:
            notes.append("HDR video, but this ffmpeg can't convert HDR; colours may look flat")
    deblock = None
    if args.denoise != "off":
        # blockdetect: about 1.0-1.3 for clean video, 2-4 for blocky DVD/MPEG-2, far more for heavy JPEG
        if a["block"] >= 4.0:
            deblock = "deblock=filter=strong:block=8"
        elif a["block"] >= 2.2:
            deblock = "deblock=filter=weak:block=8"
    if deblock:
        pre.append(deblock)
        notes.append("compression blocks found → deblocking")
    if bwdif_mode:
        pre.append(f"bwdif=mode={bwdif_mode}:parity={a['parity']}:deint=all")
    sar = frac((vs.get("sample_aspect_ratio") or "1:1").replace(":", "/"), "1")
    if sar not in (0, 1):
        pre.append("scale=w='trunc(iw*sar/2)*2':h=ih:flags=lanczos,setsar=1")
        notes.append("non-square pixels → fixed aspect ratio")
    pre.append(f"fps={base}")
    pre.append("setpts=N/FRAME_RATE/TB")
    if a["vfr"]:
        notes.append(f"variable frame rate → made constant at {fmt_rate(base)} fps")

    level = args.denoise
    if level == "auto":
        n = a["noise"]
        level = "off" if n < 1.6 else "light" if n < 3.5 else "medium" if n < 7 else "strong"
    dn = {"off": None, "light": "hqdn3d=1.5:1.2:3:3", "medium": "hqdn3d=3:2.5:5:4",
          "strong": "hqdn3d=5:4:7:6"}[level]
    if dn:
        pre.append(dn)
    plan["denoise"] = level

    color_desc = []
    if not args.no_color:
        lo_t, hi_t = (16, 235) if a["range"] == "tv" else (0, 255)
        span = max(a["y_hi"] - a["y_lo"], 1)
        gain = min((hi_t - lo_t) / span, 1.25)
        exprs = {}
        if gain > 1.04 or a["y_lo"] > lo_t + 10 or a["y_hi"] < hi_t - 12:
            gain = max(gain, 1.0)
            new_lo = lo_t + max(0.0, (hi_t - lo_t) - gain * span) / 2
            exprs["y"] = f"clip((val-{a['y_lo']:.2f})*{gain:.4f}+{new_lo:.2f},{lo_t},{hi_t})"
            color_desc.append("levels")
        du, dv = a["u_off"], a["v_off"]
        if a["chroma"] > 3 and math.hypot(du, dv) > 5:
            # Only part of the way, so real colours (sunsets, lamplight) aren't wiped out
            cu, cv = max(min(-du * 0.5, 8), -8), max(min(-dv * 0.5, 8), -8)
            exprs["u"] = f"clip(val{cu:+.2f},16,240)"
            exprs["v"] = f"clip(val{cv:+.2f},16,240)"
            color_desc.append("colour cast")
        if exprs:
            pre.append("lutyuv=" + ":".join(f"{k}='{v}'" for k, v in exprs.items()))
        if 3 < a["chroma"] < 12:
            pre.append(f"eq=saturation={1.25 if a['chroma'] < 8 else 1.12}")
            color_desc.append("faded colours")
    plan["color"] = color_desc
    pre.append("format=yuv420p")
    plan["pre_filters"] = ",".join(pre)

    # --- finishing filters (after AI, on the final-size frames)
    post = ["scale=out_color_matrix=bt709:out_range=tv:flags=lanczos", "format=yuv444p"]
    if have_filter("deband"):
        post.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    if args.sharpen > 0:
        post.append(f"cas={args.sharpen:.2f}" if have_filter("cas") else f"unsharp=5:5:{args.sharpen * 1.5:.2f}")
    if args.grain > 0:
        post.append(f"noise=c0s={args.grain:.0f}:c0f=t")
    post.append("format=yuv420p")
    plan["post_filters"] = ",".join(post)

    # --- audio
    plan["audio"] = None
    if astreams and not args.no_audio:
        ast = astreams[0]
        if args.keep_audio:
            plan["audio"] = {"index": ast["index"], "clean": False}
        else:
            say("Measuring the sound…")
            aa = analyse_audio(src, ast, window)
            chain = ["highpass=f=40"]
            for f in aa["hum_harmonics"]:
                chain.append(f"bandreject=f={f}:width_type=q:w=25")
            nr = 0
            if aa["snr"] is not None and aa["noise_floor"] is not None and aa["noise_floor"] > -75:
                snr = aa["snr"]
                nr = 18 if snr < 15 else 12 if snr < 25 else 8 if snr < 35 else 0
            if nr:
                nf = max(-80.0, min(-20.0, aa["noise_floor"]))
                chain.append(f"afftdn=nr={nr}:nf={nf:.0f}:tn=1")
            plan["audio"] = {"index": ast["index"], "clean": True, "chain": ",".join(chain),
                             "hum": aa["hum"], "nr": nr, "analysis": aa}
    plan["faces"] = not args.no_faces
    return plan


# ----------------------------------------------------------------- processing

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


def chunk_list(n, fps, ratio, cuts, seconds):
    q = Fraction(ratio).denominator
    L = max(q, int(float(fps) * seconds) // q * q)
    chunks = []
    cutset = set(cuts)
    a = 0
    while a < n:
        b = min(a + L, n)
        inner = [c - a for c in cuts if a < c < b]
        overlap = b < n and b not in cutset
        chunks.append({"start": a, "end": b, "cuts": inner, "overlap": overlap})
        a = b
    return chunks


def extract(prep, start, count, fps, matrix, rng, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y"]
    if start > 0:
        cmd += ["-ss", f"{(start - 0.5) / float(fps):.6f}"]
    cmd += ["-i", prep, "-frames:v", str(count), "-vf",
            f"scale=in_color_matrix={matrix}:in_range={rng}:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb24",
            "-compression_level", "1", "-start_number", "1", str(outdir / "%08d.png")]
    run(cmd, "Taking frames out of the video")
    got = count_files(outdir)
    if got != count:
        raise Stop(f"Expected {count} frames but got {got} while taking frames out of the video.")


def gpu_problem(out):
    low = out.lower()
    return any(e in low for e in GPU_ERRORS)


def upscale(indir, outdir, model, scale):
    outdir.mkdir(parents=True, exist_ok=True)
    n = count_files(indir)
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


def upscale_backup(indir, outdir, n):
    need_file(BACKUP_WEIGHTS)
    base = [sys.executable, BACKUP_SCRIPT, indir, outdir, "--codeformer-dir", CODEFORMER,
            "--weights", BACKUP_WEIGHTS]
    for device in ("auto", "cpu"):
        log("\n$ " + " ".join(map(str, base + ["--device", device])))
        with open(LOG, "a") as lf:
            p = subprocess.run([str(c) for c in base + ["--device", device]], stderr=lf, stdout=lf,
                               stdin=subprocess.DEVNULL)
        if p.returncode == 0 and count_files(outdir) == n:
            return
    raise Stop(f"The backup upscaler failed. Details are in {LOG}.")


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


def faces(framedir, args, workdir):
    stats = workdir / "faces.json"
    base = [sys.executable, FACE_SCRIPT, framedir, "--codeformer-dir", CODEFORMER,
            "--fidelity", f"{args.face_fidelity}", "--stats", stats]
    log("\n$ " + " ".join(map(str, base)))
    for device in ("auto", "cpu"):
        with open(LOG, "a") as lf:
            p = subprocess.run([str(c) for c in base + ["--device", device]], stderr=lf, stdin=subprocess.DEVNULL)
        if p.returncode == 0:
            try:
                return json.loads(stats.read_text())
            except (OSError, ValueError):
                return {}
        if device == "auto":
            say("      faces: the graphics chip had a problem, trying again on the processor (slower)…")
    raise Stop(f"Face repair failed. Details are in {LOG}.\nYou can run again with --no-faces to skip it.")


def interpolate(framedir, outdir, chunk, ratio, base_fps, workdir):
    """Make extra in-between frames with RIFE, never across a scene change."""
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(framedir.glob("*.png"))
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
        seg_files = files[s:e + (1 if use_overlap else 0)]
        if len(seg_files) == 1:
            for _ in range(M):
                k += 1
                shutil.copyfile(seg_files[0], outdir / f"{k:08d}.png")
            continue
        segin = workdir / "seg_in"
        segout = workdir / "seg_out"
        for d in (segin, segout):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir()
        for i, f in enumerate(seg_files, 1):
            # RIFE only reads regular files (not symlinks), so use hard links
            try:
                os.link(f, segin / f"{i:08d}.png")
            except OSError:
                shutil.copyfile(f, segin / f"{i:08d}.png")
        Mr = max(M, int(round(len(seg_files) * ratio)))
        cmd = [RIFE_BIN, "-i", segin, "-o", segout, "-m", RIFE_MODEL, "-n", Mr, "-f", "%08d.png"]
        out = run(cmd + (["-g", "-1"] if FALLBACK["rife"] else []), "Making in-between frames (RIFE)", check=False)
        got = sorted(segout.glob("*.png"))
        if len(got) < min(M, Mr) and not FALLBACK["rife"] and gpu_problem(out):
            FALLBACK["rife"] = True
            say("      motion: the graphics chip isn't available to it, using the processor instead (slower)…")
            shutil.rmtree(segout, ignore_errors=True)
            segout.mkdir()
            out = run(cmd + ["-g", "-1"], "Making in-between frames (RIFE, processor)", check=False)
            got = sorted(segout.glob("*.png"))
        if len(got) < min(M, Mr):
            raise Stop("Making in-between frames stopped early.\n--- last lines ---\n"
                       + "\n".join(out.strip().splitlines()[-8:]))
        for i in range(M):
            k += 1
            if i < len(got):
                os.replace(got[i], outdir / f"{k:08d}.png")
            else:  # rounding left us one short: repeat the last frame
                shutil.copyfile(outdir / f"{k - 1:08d}.png", outdir / f"{k:08d}.png")
        shutil.rmtree(segin, ignore_errors=True)
        shutil.rmtree(segout, ignore_errors=True)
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
    base = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{window['start']:.3f}", "-i", src]
    if window["limited"]:
        base += ["-t", f"{window['dur']:.3f}"]
    base += ["-map", f"0:{aplan['index']}", "-vn"]
    if not aplan["clean"]:
        run(base + ["-c:a", "aac", "-b:a", "192k", out], "Converting the sound")
        return out, None
    chain = aplan["chain"]
    o, e = run(base + ["-af", chain + ",loudnorm=I=-16:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
               "Measuring loudness", capture=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", o + e, re.S)
    stats = json.loads(m.group(0)) if m else None
    if stats and stats.get("input_i") not in ("-inf", "inf") and float(stats["input_i"]) > -70:
        ln = (f"loudnorm=I=-16:TP=-1:LRA=11:measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
              f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
              f":offset={stats['target_offset']}:linear=true:print_format=json")
        chain = chain + "," + ln
    o, e = run(base + ["-af", chain, "-ar", "48000", "-c:a", "aac", "-b:a", "192k", out],
               "Cleaning the sound", capture=True)
    m = re.search(r"\{[^{}]*\"output_i\"[^{}]*\}", o + e, re.S)
    after = json.loads(m.group(0)) if m else None
    return out, {"before": stats, "after": after}


# ----------------------------------------------------------------- main job

def disk_check(path, need_bytes):
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        raise Stop(f"Not enough free disk space. This needs about {need_bytes / 1e9:.0f} GB free "
                   f"next to the output file, and there are {free / 1e9:.0f} GB.\n"
                   f"Free up space, or use --chunk-seconds 4 to use less temporary space.")


def enhance_one(src, args):
    global LOG
    t0 = time.time()
    src = Path(src).expanduser()
    if not src.is_file():
        raise Stop(f"Can't find the file: {src}")
    info = ffprobe(src)
    fmt_dur = float(info.get("format", {}).get("duration") or 0)
    vs0 = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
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

    suffix = "_preview" if args.preview else "_enhanced"
    out = Path(args.out).expanduser() if args.out else src.with_name(src.stem + suffix + ".mp4")
    if out.resolve() == src.resolve():
        raise Stop("The output file would replace the original. Choose another name with --out.")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / f".{out.stem}.work"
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
           "opts": {k: getattr(args, k) for k in ("res", "scale", "fps", "model", "no_faces", "face_fidelity",
                                                   "ai_mix", "grain", "denoise", "no_color", "sharpen",
                                                   "chunk_seconds", "crf")}}
    state_file = work / "state.json"
    state = None
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except ValueError:
            state = None
    if state and state.get("key") == key:
        plan = state["plan"]
        say("  Picking up where the last run stopped.")
    else:
        for p in work.iterdir():
            if p.name != "log.txt":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        plan = build_plan(str(src), info, args, window)
        state = {"key": key, "plan": plan, "done": []}
        state_file.write_text(json.dumps(state, indent=1))

    a = plan["analysis"]
    W, H = plan["out_size"]
    base = Fraction(plan["base_fps"])
    out_fps = Fraction(plan["out_fps"])
    ratio = Fraction(plan["ratio"])

    say("  Plan:")
    for n in plan["notes"]:
        step(n)
    step(f"noise level {a['noise']:.1f} → clean-up: {plan['denoise']}")
    if plan["color"]:
        step("fixing " + ", ".join(plan["color"]))
    if plan["ai_model"]:
        step(f"AI upscale {plan['src_size'][0]}×{plan['src_size'][1]} → {W}×{H} ({plan['ai_model']})")
    else:
        step(f"no upscale needed ({W}×{H})")
    step("face repair: " + (f"on (fidelity {args.face_fidelity})" if plan["faces"] else "off"))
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
    if args.dry_run:
        say("\n  (--dry-run: nothing was processed)")
        if not args.keep_temp:
            shutil.rmtree(work, ignore_errors=True)
        return

    check_tools(plan)

    # 1. Clean-up pass → lossless intermediate
    prep = work / "prep.mkv"
    if not (work / "prep.done").exists():
        say("\n  Step 1 of 4: cleaning up the picture…")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{window['start']:.3f}", "-i", src]
        if window["limited"]:
            cmd += ["-t", f"{window['dur']:.3f}"]
        cmd += ["-map", "0:v:0", "-vf", plan["pre_filters"], "-c:v", "ffv1", "-level", "3", "-g", "1",
                "-slices", "4", "-an", "-sn", "-dn", prep]
        est = a["size"][0] * a["size"][1] * 0.9 * float(base) * window["dur"]
        disk_check(out.parent, est)
        run(cmd, "Cleaning up the picture")
        (work / "prep.done").write_text("ok")
    n_frames = frame_count(prep)
    if n_frames < 1:
        raise Stop("The cleaned-up video has no frames.")

    if "chunks" not in state:
        cuts = scene_cuts(prep, base, n_frames)
        state["chunks"] = chunk_list(n_frames, base, ratio, cuts, args.chunk_seconds)
        state["n_frames"] = n_frames
        state_file.write_text(json.dumps(state, indent=1))
    chunks = state["chunks"]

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
    face_stats = {"frames": 0, "frames_with_faces": 0, "faces": 0}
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
        count = n + (1 if (plan["interp"] and ch["overlap"]) else 0)
        extract(prep, ch["start"], count, base, a["matrix"], a["range"], tmp / "in")
        cur = tmp / "in"
        if plan["ai_model"]:
            upscale(cur, tmp / "up", plan["ai_model"], plan["ai_scale"])
            shutil.rmtree(tmp / "up_src", ignore_errors=True)
            resize(tmp / "up", tmp / "sized", W, H, mix_src=cur, mix=args.ai_mix)
            shutil.rmtree(tmp / "up", ignore_errors=True)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "sized"
        elif (W, H) != tuple(plan["src_size"]):
            resize(cur, tmp / "sized", W, H)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "sized"
        if plan["faces"]:
            fs = faces(cur, args, work)
            for k in face_stats:
                face_stats[k] += fs.get(k, 0)
        if plan["interp"]:
            m = interpolate(cur, tmp / "interp", ch, ratio, base, tmp)
            shutil.rmtree(cur, ignore_errors=True)
            cur = tmp / "interp"
        else:
            m = n
        encode(cur, m, out_fps, plan["post_filters"], args.crf, cfile)
        shutil.rmtree(tmp, ignore_errors=True)
        state.setdefault("frames_out", {})[str(ci)] = m
        state["done"].append(ci)
        state_file.write_text(json.dumps(state, indent=1))
        took = time.time() - tc
        finished = len(state["done"]) - done_before
        avg = (time.time() - t_ai) / max(finished, 1)
        left = (len(chunks) - len(state["done"])) * avg
        say(f"      done in {fmt_time(took)}" + (f" · about {fmt_time(left)} left" if left > 1 else ""))
    state["face_stats"] = face_stats if face_stats["frames"] else state.get("face_stats")
    state_file.write_text(json.dumps(state, indent=1))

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
    cmd += ["-map_metadata", "2" if audio else "1", "-c:v", "copy", "-shortest", "-movflags", "+faststart",
            "-video_track_timescale", str(timescale(out_fps)),
            "-metadata", "comment=Enhanced with enhance.sh (Real-ESRGAN, RIFE, CodeFormer, ffmpeg)", tmp_out]
    run(cmd, "Putting the video and sound together")
    os.replace(tmp_out, out)

    summary = write_summary(src, out, info, plan, state, loud, window, time.time() - t0)
    if not args.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    say(summary)
    say(f"\n✅ Saved: {out}")


def write_summary(src, out, info, plan, state, loud, window, took):
    o = ffprobe(out)
    ov = next(s for s in o["streams"] if s.get("codec_type") == "video")
    oa = next((s for s in o["streams"] if s.get("codec_type") == "audio"), None)
    a = plan["analysis"]
    vs = next(s for s in info["streams"] if s.get("codec_type") == "video")
    ia = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)

    def mb(p):
        return f"{Path(p).stat().st_size / 1e6:.1f} MB"

    rows = [
        ("Picture size", f"{vs.get('width')}×{vs.get('height')}", f"{ov.get('width')}×{ov.get('height')}"),
        ("Frames per second", fmt_rate(frac(vs.get("avg_frame_rate"), "0")), fmt_rate(frac(ov.get("avg_frame_rate"), "0"))),
        ("Interlaced", "yes" if a["interlaced"] else "no", "no"),
        ("Video codec", vs.get("codec_name", "?"), f"{ov.get('codec_name')} (CRF {state['key']['opts']['crf']})"),
        ("Length", fmt_time(window["dur"]), fmt_time(float(o["format"].get("duration") or 0))),
        ("File size", mb(src) if not window["limited"] else "(part)", mb(out)),
    ]
    if ia or oa:
        before_l = f"{float(loud['before']['input_i']):.1f} LUFS" if loud and loud.get("before") else "?"
        after_l = f"{float(loud['after']['output_i']):.1f} LUFS" if loud and loud.get("after") else "?"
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
    if plan["ai_model"]:
        done.append("AI upscale (backup upscaler)" if FALLBACK["esr"] else f"AI upscale ({plan['ai_model']})")
    if plan["faces"]:
        done.append(f"faces repaired in {fstats.get('frames_with_faces', 0)} of {fstats.get('frames', 0)} frames")
    if plan["interp"]:
        done.append("AI in-between frames")
    if plan["denoise"] != "off":
        done.append(f"{plan['denoise']} noise clean-up")
    done += plan["color"]
    if plan["audio"] and plan["audio"]["clean"]:
        if plan["audio"]["hum"]:
            done.append(f"{plan['audio']['hum']} Hz hum removed")
        if plan["audio"]["nr"]:
            done.append("hiss reduced")
        done.append("loudness set to -16 LUFS")
    lines.append("  Done: " + "; ".join(done))
    lines.append(f"  Time taken: {fmt_time(took)}")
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
    if plan["ai_model"]:
        need_file(ESR_BIN)
        need_file(ESR_MODELS / f"{plan['ai_model']}.param")
    if plan["interp"]:
        need_file(RIFE_BIN)
        need_file(RIFE_MODEL / "flownet.param")
    if plan["faces"]:
        need_file(FACE_SCRIPT)
        need_file(CODEFORMER / "weights" / "CodeFormer" / "codeformer.pth",
                  "Run install.sh again, or use --no-faces.")
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            raise Stop("PyTorch (needed for face repair) is missing. Run install.sh again, or use --no-faces.")


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="enhance-video",
        description="Make old videos look and sound better. Drag a video file onto the Terminal window after "
                    "typing the command, then press Return.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  enhance-video --preview ~/Movies/old.mp4      try 10 seconds first\n"
               "  enhance-video ~/Movies/old.mp4                the whole video\n"
               "  enhance-video --fps 60 --no-faces old.mov     smoother motion, no face repair\n")
    p.add_argument("videos", nargs="+", help="video file(s) to enhance")
    p.add_argument("--preview", action="store_true", help="only do a short test piece (10 s) first")
    p.add_argument("--preview-seconds", type=float, default=10, help="length of the preview (default 10)")
    p.add_argument("--start", type=float, help="where the preview starts, in seconds")
    p.add_argument("--res", choices=["720", "1080", "1440", "2160"], default="1080",
                   help="target size (default 1080 = Full HD)")
    p.add_argument("--scale", type=float, choices=[2, 3, 4], help="make it exactly 2, 3 or 4 times bigger instead")
    p.add_argument("--fps", choices=["auto", "keep", "24", "25", "30", "50", "60"], default="auto",
                   help="frame rate: auto (default), keep, or a number. Higher than the source adds AI in-between frames")
    p.add_argument("--model", choices=["real", "fast", "anime"], default="real",
                   help="upscaler: real (best for camera footage, default), fast, or anime (cartoons)")
    p.add_argument("--ai-mix", type=float, default=1.0,
                   help="1.0 = all AI detail (default). Lower, like 0.75, keeps more of the original look")
    p.add_argument("--no-faces", action="store_true", help="turn face repair off")
    p.add_argument("--face-fidelity", type=float, default=0.7,
                   help="0 to 1. Higher keeps faces closer to the original (default 0.7). Lower = stronger repair")
    p.add_argument("--denoise", choices=["auto", "off", "light", "medium", "strong"], default="auto",
                   help="noise clean-up (default auto)")
    p.add_argument("--no-color", action="store_true", help="don't change brightness, contrast or colour")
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
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    failed = 0
    for v in args.videos:
        try:
            enhance_one(v.strip().strip("'\""), args)
        except Stop as e:
            failed += 1
            say(f"\n❌ {e}")
            if LOG and Path(LOG).exists():
                say(f"   Full details: {LOG}")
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
