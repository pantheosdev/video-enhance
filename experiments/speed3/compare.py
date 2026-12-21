"""The PyTorch runner against rife-ncnn-vulkan on real frame pairs: which padding matches, and how closely."""
import os, sys, subprocess, time
import numpy as np, cv2, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ncnn_torch import NcnnNet
RIFE = os.path.expanduser("~/video-enhance/tools/rife")
clip, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
os.makedirs(f"{HERE}/pairs", exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", "select=lt(n\\,%d)" % (2 * n), "-fps_mode", "passthrough", f"{HERE}/pairs/%03d.png"], check=True)
net = NcnnNet(f"{RIFE}/rife-v4.6/flownet.param", f"{RIFE}/rife-v4.6/flownet.bin", dev)

def ours(a, b, t, mult, mode):
    h, w = a.shape[:2]
    H, W = (h + mult - 1) // mult * mult, (w + mult - 1) // mult * mult
    def prep(img):
        x = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
        return F.pad(x, (0, W - w, 0, H - h), mode=mode) if mode != "constant" else F.pad(x, (0, W - w, 0, H - h))
    x0, x1 = prep(a), prep(b)
    ts = torch.full((1, 1, H, W), t, device=dev)
    with torch.no_grad():
        y = net({"in0": x0, "in1": x1, "in2": ts})["out0"][:, :, :h, :w]
    y = (y.clamp(0, 1) * 255 + 0.5).floor()[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
    return y.astype(np.uint8)

for i in range(n):
    pa, pb = f"{HERE}/pairs/{2 * i + 1:03d}.png", f"{HERE}/pairs/{2 * i + 2:03d}.png"
    out = f"{HERE}/pairs/ncnn_{i}.png"
    subprocess.run([f"{RIFE}/rife-ncnn-vulkan", "-0", pa, "-1", pb, "-o", out, "-m", f"{RIFE}/rife-v4.6", "-g", "-1"], check=True, capture_output=True)
    ref = cv2.imread(out).astype(int)
    a, b = cv2.imread(pa), cv2.imread(pb)
    for mult in (32, 64):
        for mode in ("constant", "replicate"):
            d = np.abs(ours(a, b, 0.5, mult, mode).astype(int) - ref)
            print(f"pair {i} pad to {mult} {mode:9}: mean {d.mean():.3f}, 99.9% {np.percentile(d, 99.9):.0f}, max {d.max()}", flush=True)
