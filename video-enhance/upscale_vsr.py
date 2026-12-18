#!/usr/bin/env python3
"""Multi-frame AI upscaling (RealBasicVSR) for a folder of video frames.

Called by enhance.py. Unlike a photo upscaler, this looks at the frames before
and after each one, lines them up by their motion and uses all of them to
rebuild detail, so the result is steadier and less made-up. Output is 4x.

Usage:
  python upscale_vsr.py IN_DIR OUT_DIR --weights RealBasicVSR_x4.pth [--device auto]
"""
import argparse
import glob
import os
import sys
import time


def fail(msg):
    print(f"\n[video upscaler] {msg}", file=sys.stderr)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--window", type=int, default=15, help="frames looked at together")
    ap.add_argument("--context", type=int, default=4, help="extra frames on each side for steadiness")
    ap.add_argument("--skip-head", type=int, default=0,
                    help="the first N frames are only there to help (from the part before); no output for them")
    ap.add_argument("--skip-tail", type=int, default=0,
                    help="the last N frames are only there to help (from the part after); no output for them")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import cv2
        import numpy as np
        import torch
    except ImportError as e:
        fail(f"A Python package is missing ({e.name}). Run install.sh again.")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vsr_arch import load_realbasicvsr

    if not os.path.isfile(args.weights):
        fail(f"Missing model file {args.weights}. Run install.sh again.")
    frames = sorted(glob.glob(os.path.join(glob.escape(args.indir), "*.png")))
    if not frames:
        fail(f"No frames found in {args.indir}")
    os.makedirs(args.outdir, exist_ok=True)
    device = pick_device(torch, args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        print("      video upscaler: using the processor (slow)", flush=True)
    net = load_realbasicvsr(args.weights).to(device)

    n = len(frames)
    k0, k1 = max(args.skip_head, 0), n - max(args.skip_tail, 0)     # frames to output: k0 .. k1-1
    if k1 <= k0:
        fail("No frames left to upscale after the helper frames.")

    def name(i):            # outputs are numbered from 1 for the first kept frame
        return os.path.join(args.outdir, f"{i - k0 + 1:08d}.png")

    todo = [i for i in range(k0, k1) if not os.path.exists(name(i))]
    if not todo:
        return
    start = time.time()
    done = 0

    def load(i):
        img = cv2.imread(frames[i], cv2.IMREAD_COLOR)
        if img is None:
            fail(f"Could not read frame {frames[i]}")
        if min(img.shape[:2]) < 64:
            fail("The picture is too small for the video upscaler (under 64 pixels).")
        return torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float().div(255)

    a = todo[0]
    while a < k1:
        b = min(a + args.window, k1)
        lo, hi = max(0, a - args.context), min(n, b + args.context)
        lrs = torch.stack([load(i) for i in range(lo, hi)]).to(device)

        def emit(j, hr):
            nonlocal done
            i = lo + j
            if a <= i < b:
                dst = name(i)
                o = hr.squeeze(0).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                ok, buf = cv2.imencode(".png", np.ascontiguousarray(o[:, :, ::-1]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    fail(f"Could not write frame {dst}")
                with open(dst + ".part", "wb") as f:
                    f.write(buf.tobytes())
                os.replace(dst + ".part", dst)
                done += 1

        with torch.no_grad():
            net.basicvsr.propagate(net.clean(lrs), emit, need=lambda j: a <= lo + j < b)
        del lrs
        if device.type == "mps":
            torch.mps.empty_cache()
        took = max(time.time() - start, 1e-6)
        speed = f"{done / took:.1f} frames/s" if done / took >= 0.5 else f"{took / max(done, 1):.1f} s per frame"
        print(f"\r      video upscaler: frame {b - k0}/{k1 - k0} ({speed})   ", end="", flush=True)
        a = b
    print(f"\r      video upscaler: {k1 - k0} frames ({device.type})                 ", flush=True)


if __name__ == "__main__":
    main()
