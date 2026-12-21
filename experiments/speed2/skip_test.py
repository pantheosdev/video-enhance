"""Clean only the parts of a frame that changed; reuse the previous cleaned pixels elsewhere. Scored against the truth."""
import os, sys, time, glob, subprocess
import numpy as np, cv2, torch
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import restore
from restore_arch import SCUNet

W4 = os.environ.get("CLIPS", "clips")   # folder of test clips
net = SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
net = net.eval().half().to("mps")
B, PAD = 64, 48

def clean(img):
    x = torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255).unsqueeze(0).to("mps").half()
    with torch.no_grad():
        y = restore.run_tiled(torch, net, x, 768, 32).float().clamp(0, 1)
    return (y[0].cpu().numpy().transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)

def blocks_changed(a, b, limit):
    d = np.abs(cv2.GaussianBlur(a, (0, 0), 2.0).astype(np.float32) - cv2.GaussianBlur(b, (0, 0), 2.0).astype(np.float32)).max(axis=2)
    h, w = d.shape
    hb, wb = (h + B - 1) // B, (w + B - 1) // B
    d = np.pad(d, ((0, hb * B - h), (0, wb * B - w)))
    worst = d.reshape(hb, B, wb, B).max(axis=(1, 3))     # the largest change anywhere in the square
    return worst > limit

def run(clip, limit):
    src = [cv2.imread(p) for p in sorted(glob.glob(f"{W4}/{clip}/src/*.png"))]
    truth = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{W4}/{clip}_truth.mkv", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    h, w = src[0].shape[:2]
    truth = np.frombuffer(truth, np.uint8).reshape(-1, h, w, 3)[:len(src)]
    full = [cv2.imread(p) for p in sorted(glob.glob(f"{W4}/{clip}/clean/*.png"))]
    out, ref, work, t0 = [], None, 0.0, time.time()
    for i, f in enumerate(src):
        if ref is None:
            cur = clean(f); ref_src = f.copy(); work += 1
        else:
            changed = blocks_changed(f, ref_src, limit)
            share = changed.mean()
            if share > 0.6:
                cur = clean(f); ref_src = f.copy(); work += 1
            elif share > 0:
                ys, xs = np.nonzero(changed)
                y0, y1 = max(ys.min() * B - PAD, 0), min((ys.max() + 1) * B + PAD, h)
                x0, x1 = max(xs.min() * B - PAD, 0), min((xs.max() + 1) * B + PAD, w)
                part = clean(f[y0:y1, x0:x1])
                cur = ref.copy()
                m = np.kron(changed, np.ones((B, B), bool))[:h, :w]
                region = np.zeros((h, w), bool); region[y0:y1, x0:x1] = True
                take = m & region
                cur[take] = part[take[y0:y1, x0:x1]]
                ref_src[take] = f[take]
                work += (y1 - y0) * (x1 - x0) / (h * w)
            else:
                cur = ref.copy()
        out.append(cur); ref = cur
    def psnr(v):
        return 10 * np.log10(255 ** 2 / np.mean([np.mean((a.astype(np.float32) - b) ** 2) for a, b in zip(v, truth)]))
    def flicker(v):
        return np.mean([np.mean(np.abs((v[i].astype(np.float32) - v[i - 1]) - (truth[i].astype(np.float32) - truth[i - 1]))) for i in range(1, len(v))])
    worst = max(np.abs(a.astype(np.float32) - b).max(axis=2).mean() for a, b in zip(out, full))
    print(f"{clip:8} limit {limit:4}: AI work {work / len(src) * 100:5.1f}% of frames | PSNR full {psnr(full):.2f} skip {psnr(out):.2f} | "
          f"flicker full {flicker(full):.3f} skip {flicker(out):.3f} | worst frame mean diff to full {worst:.2f}", flush=True)

for clip in sys.argv[2:]:
    for limit in map(float, sys.argv[1].split(",")):
        run(clip, limit)
