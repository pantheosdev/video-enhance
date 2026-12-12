#!/usr/bin/env python3
"""Backup AI upscaler (Real-ESRGAN x2plus in PyTorch).

Used only when the main upscaler can't reach the Mac's graphics chip.
Upscales every PNG in a folder by 2x, using the graphics chip through
PyTorch (MPS) when it works, otherwise the processor.
"""
import argparse
import os
import sys
import types
from pathlib import Path


def load_model(codeformer_dir, weights, device):
    import torch
    repo = str(Path(codeformer_dir).resolve())
    sys.path.insert(0, repo)
    if "basicsr" not in sys.modules:  # skip basicsr's training imports
        pkg = types.ModuleType("basicsr")
        pkg.__path__ = [os.path.join(repo, "basicsr")]
        sys.modules["basicsr"] = pkg
    from basicsr.archs.rrdbnet_arch import RRDBNet
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
    return net.eval().to(device)


def pick_device(name):
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        try:
            torch.zeros(1, device="mps") + 1
            return torch.device("mps")
        except Exception:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def upscale_image(net, img, device, tile, pad=16):
    """img: HxWx3 uint8 BGR. Returns 2H x 2W x 3 uint8 BGR, processed in tiles."""
    import numpy as np
    import torch
    h, w = img.shape[:2]
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    out = torch.zeros(1, 3, h * 2, w * 2)
    step = tile if tile > 0 else max(h, w)
    with torch.no_grad():
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                y1, x1 = min(y0 + step, h), min(x0 + step, w)
                py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                part = net(x[:, :, py0:py1, px0:px1].to(device)).float().cpu()
                oy, ox = (y0 - py0) * 2, (x0 - px0) * 2
                out[:, :, y0 * 2:y1 * 2, x0 * 2:x1 * 2] = part[:, :, oy:oy + (y1 - y0) * 2, ox:ox + (x1 - x0) * 2]
    res = out.squeeze(0).clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0).numpy()
    return np.ascontiguousarray(res[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("--codeformer-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
    ap.add_argument("--tile", type=int, default=256)
    a = ap.parse_args()

    import cv2
    files = sorted(Path(a.indir).glob("*.png"))
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    net = load_model(a.codeformer_dir, a.weights, device)
    print(f"device: {device}", file=sys.stderr)
    for i, f in enumerate(files, 1):
        target = out / f.name
        if target.exists():
            continue
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            print(f"could not read {f}", file=sys.stderr)
            return 1
        res = upscale_image(net, img, device, a.tile)
        ok, buf = cv2.imencode(".png", res, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            print(f"could not write {target}", file=sys.stderr)
            return 1
        tmp = target.with_suffix(".part")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, target)
        if i % 10 == 0 or i == len(files):
            print(f"upscaled {i}/{len(files)}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
