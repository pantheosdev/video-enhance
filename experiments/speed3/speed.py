"""Time and agreement at 1080p: rife-ncnn-vulkan on the graphics chip (as the engine runs it) against the PyTorch runner."""
import os, sys, subprocess, time, glob, shutil
import numpy as np, cv2, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ncnn_torch import NcnnNet
RIFE = os.path.expanduser("~/video-enhance/tools/rife")
clip = sys.argv[1]; N = 24
src = f"{HERE}/seq"; shutil.rmtree(src, ignore_errors=True); os.makedirs(src)
subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "scale=1920:1080", "-frames:v", str(N), f"{src}/%08d.png"], check=True)
out = f"{HERE}/seq_ncnn"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
t = time.time()
subprocess.run([f"{RIFE}/rife-ncnn-vulkan", "-i", src, "-o", out, "-m", f"{RIFE}/rife-v4.6", "-n", str(2 * N), "-f", "%08d.png"], check=True, capture_output=True)
t_ncnn = time.time() - t
frames = [cv2.imread(p) for p in sorted(glob.glob(f"{src}/*.png"))]
ref = sorted(glob.glob(f"{out}/*.png"))
for dtype in (torch.float32, torch.float16):
    net = NcnnNet(f"{RIFE}/rife-v4.6/flownet.param", f"{RIFE}/rife-v4.6/flownet.bin", "mps", dtype)
    def mid(a, b):
        x0 = torch.from_numpy(a[:, :, ::-1].copy()).to("mps").permute(2, 0, 1)[None].to(dtype) / 255
        x1 = torch.from_numpy(b[:, :, ::-1].copy()).to("mps").permute(2, 0, 1)[None].to(dtype) / 255
        x0, x1 = (F.pad(x, (0, 0, 0, 1088 - 1080)) for x in (x0, x1))
        ts = torch.full((1, 1, 1088, 1920), 0.5, device="mps", dtype=dtype)
        with torch.no_grad():
            y = net({"in0": x0, "in1": x1, "in2": ts})["out0"][:, :, :1080]
        return (y.float().clamp(0, 1) * 255 + 0.5).floor()[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1].astype(np.uint8)
    mid(frames[0], frames[1]); torch.mps.synchronize()
    t = time.time(); outs = [mid(frames[i], frames[i + 1]) for i in range(N - 1)]; t_t = time.time() - t
    diffs = []
    for i, o in enumerate(outs):
        r = cv2.imread(ref[2 * i + 1]).astype(int)        # odd outputs are the in-between frames
        diffs.append(np.abs(o.astype(int) - r))
    d = np.stack(diffs)
    print(f"{str(dtype):14} PyTorch {t_t / (N - 1) * 1000:.0f} ms per in-between frame; vs ncnn GPU: mean {d.mean():.3f}, 99.9% {np.percentile(d, 99.9):.0f}, max {d.max()}", flush=True)
print(f"rife-ncnn-vulkan: {t_ncnn / (2 * N) * 1000:.0f} ms per output frame incl. loading and saving ({t_ncnn:.1f} s for {2 * N})")
same = sum(np.array_equal(cv2.imread(ref[2 * i]), frames[i]) for i in range(N))
print(f"original frames passed through unchanged: {same}/{N}")
