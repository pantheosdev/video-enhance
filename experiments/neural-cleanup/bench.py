import sys, os, time
sys.path.insert(0, os.environ.get("ENGINE", os.path.expanduser("~/video-enhance")))
import numpy as np, torch, cv2, coremltools as ct, restore_arch
path, units = sys.argv[1], getattr(ct.ComputeUnit, sys.argv[2])
t = time.time(); m = ct.models.CompiledMLModel(path, compute_units=units); print(f"load {time.time() - t:.1f} s", flush=True)
img = cv2.imread("f720.png")
x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
h, w = x.shape[-2:]
xp = torch.nn.ReplicationPad2d((0, -w % 64, 0, -h % 64))(x).numpy().astype(np.float16)
out = m.predict({"picture": xp})["result"]
ts = []
for _ in range(5):
    t = time.time(); out = m.predict({"picture": xp})["result"]; ts.append(time.time() - t)
print(f"{sys.argv[2]}: {np.median(ts):.3f} s per 720p frame (min {min(ts):.3f})", flush=True)
net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
with torch.no_grad(): ref = net.eval()(x)
y = torch.from_numpy(out.astype(np.float32))[..., :h, :w]
d = (ref - y).abs() * 255
print(f"  vs full-precision original: max {d.max():.3f}, mean {d.mean():.4f} levels; finite {bool(torch.isfinite(y).all())}")
