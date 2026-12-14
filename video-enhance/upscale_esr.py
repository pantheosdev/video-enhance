#!/usr/bin/env python3
"""AI upscaling (Real-ESRGAN x4plus) of a folder of video frames, in PyTorch.

Called by enhance.py. The same network and official weights as the
realesrgan-ncnn-vulkan program, but run through PyTorch on the Mac's graphics
chip in half precision, which is about 2.5x faster there. Output is 4x.
If the graphics chip can't be used, enhance.py goes back to the ncnn program.

Usage:
  python upscale_esr.py IN_DIR OUT_DIR --weights RealESRGAN_x4plus.pth [--device auto]
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def fail(msg):
    print(f"\n[upscaler] {msg}", file=sys.stderr)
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


def run_tiled(torch, net, x, tile, pad, scale=4):
    """x: 1x3xHxW. Upscales overlapping tiles and keeps only their middles, so tile
    edges never show and big frames fit in memory."""
    _, c, h, w = x.shape
    if tile <= 0 or max(h, w) <= tile:
        return net(x)
    out = x.new_zeros(1, c, h * scale, w * scale)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            o = net(x[:, :, ya:yb, xa:xb])
            oy, ox = (y0 - ya) * scale, (x0 - xa) * scale
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                o[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--tile", type=int, default=1000,
                    help="frames longer than this (in source pixels) are done in tiles of this size; 0 = never")
    ap.add_argument("--pad", type=int, default=48,
                    help="overlap around each tile, in source pixels; wide enough that tile edges don't show")
    ap.add_argument("--require-gpu", action="store_true",
                    help="stop (exit 3) instead of using the processor, so the caller can use the ncnn program")
    ap.add_argument("--full-precision", action="store_true",
                    help="don't use half precision on the graphics chip (slower; for checking)")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import cv2
        import numpy as np
        import torch
    except ImportError as e:
        fail(f"A Python package is missing ({e.name}). Run install.sh again.")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from esr_arch import load_x4plus

    if not os.path.isfile(args.weights):
        fail(f"Missing model file {args.weights}. Run install.sh again.")
    frames = sorted(glob.glob(os.path.join(args.indir, "*.png")))
    if not frames:
        fail(f"No frames found in {args.indir}")
    os.makedirs(args.outdir, exist_ok=True)
    device = pick_device(torch, args.device)
    if device.type == "cpu" and args.require_gpu:
        print("\n[upscaler] The graphics chip isn't available to PyTorch.", file=sys.stderr)
        sys.exit(3)
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        print("      upscaler: using the processor (slow)", flush=True)
    net = load_x4plus(args.weights).to(device)
    # Half precision on the graphics chip: about 1.7x faster. Measured on the Mac against
    # full precision, frames differ by at most a step or two of 255 in a few pixels. A tile
    # that comes out broken is redone in full precision.
    net_half = None
    if device.type == "mps" and not args.full_precision:
        import copy
        net_half = copy.deepcopy(net).half()

    def save(dst, out):
        ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Could not write frame {dst}")
        with open(dst + ".part", "wb") as f:
            f.write(buf.tobytes())
        os.replace(dst + ".part", dst)

    start = time.time()
    done = 0
    pending = []
    with ThreadPoolExecutor(max_workers=3) as pool:       # PNG writing overlaps the AI work
        for i, path in enumerate(frames, 1):
            dst = os.path.join(args.outdir, os.path.basename(path))
            if os.path.exists(dst):
                continue
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                fail(f"Could not read frame {path}")
            x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float().div_(255)
            x = x.unsqueeze(0).to(device)
            with torch.no_grad():
                y = None
                if net_half is not None:
                    y = run_tiled(torch, net_half, x.half(), args.tile, args.pad).float()
                    if not torch.isfinite(y).all():
                        y = None
                if y is None:
                    y = run_tiled(torch, net, x, args.tile, args.pad)
                out = y.squeeze(0).clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0).cpu().numpy()
            pending.append(pool.submit(save, dst, np.ascontiguousarray(out[:, :, ::-1])))
            done += 1
            while len(pending) > 4:          # keep memory use bounded
                pending.pop(0).result()
            if i % 5 == 0 or i == len(frames):
                took = max(time.time() - start, 1e-6)
                speed = f"{done / took:.1f} frames/s" if done / took >= 0.5 else f"{took / done:.1f} s per frame"
                print(f"\r      upscaler: frame {i}/{len(frames)} ({speed})   ", end="", flush=True)
        for p in pending:
            p.result()
    print(f"\r      upscaler: {len(frames)} frames ({device.type})                 ", flush=True)


if __name__ == "__main__":
    main()
