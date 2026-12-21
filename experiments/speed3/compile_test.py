"""Can the clean-up network (SCUNet, Faster's whole-frame half-precision way) run faster on the graphics chip
without changing the picture? Eager against torch.compile and against channels-last memory, on real frames."""
import os, sys, time, subprocess
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/video-enhance")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "comp"))
import restore, restore_arch
from restore_arch import SCUNet
clip, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", f"scale={W}:{H}", "-frames:v", "6", "-f", "rawvideo",
                      "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
restore_arch.FAST_ATTENTION = True
net = SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
net = net.eval().to("mps").half()
xs = [torch.from_numpy(np.ascontiguousarray(f.transpose(2, 0, 1))).unsqueeze(0).to("mps").half().div(255) for f in frames]

def timed(model, name, fmt=None):
    outs = []
    with torch.no_grad():
        for i, x in enumerate(xs):
            if fmt is not None:
                x = x.contiguous(memory_format=fmt)
            if i == 1:
                torch.mps.synchronize(); t = time.time()
            outs.append(restore.run_tiled(torch, model, x, 1920, 32).float().clamp(0, 1).cpu())
        torch.mps.synchronize()
    per = (time.time() - t) / (len(xs) - 1)
    return name, per, outs

only_eager = len(sys.argv) > 4
results = [timed(net, "eager")]
store = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ref_{W}x{H}.pt")
if only_eager and os.path.exists(store):
    ref = torch.load(store)
else:
    ref = results[0][2]
    torch.save(ref, store)
if only_eager:
    for name, per, outs in results:
        d = max(float((a - b).abs().max()) for a, b in zip(outs, ref)) * 255
        m = np.mean([float((a - b).abs().mean()) for a, b in zip(outs, ref)]) * 255
        print(f"{W}x{H} {name:28} {per:.3f} s/frame   vs plain: mean {m:.3f}, max {d:.2f} levels", flush=True)
    sys.exit()
try:
    cl = SCUNet(in_nc=3, config=[4] * 7, dim=64); cl.load_state_dict(net.state_dict()); cl = cl.eval().to("mps").half().to(memory_format=torch.channels_last)
    results.append(timed(cl, "channels-last", torch.channels_last))
except Exception as e:
    print("channels-last failed:", repr(e)[:300])
for mode in ("default", "max-autotune-no-cudagraphs"):
    try:
        comp = torch.compile(net, mode=mode, dynamic=False)
        t0 = time.time()
        with torch.no_grad():
            restore.run_tiled(torch, comp, xs[0], 1920, 32); torch.mps.synchronize()
        print(f"compile ({mode}) first frame incl. compiling: {time.time() - t0:.1f} s", flush=True)
        results.append(timed(comp, f"compiled {mode}"))
    except Exception as e:
        print(f"compile ({mode}) failed:", repr(e)[:400], flush=True)
for name, per, outs in results:
    d = max(float((a - b).abs().max()) for a, b in zip(outs, ref)) * 255
    m = np.mean([float((a - b).abs().mean()) for a, b in zip(outs, ref)]) * 255
    print(f"{W}x{H} {name:28} {per:.3f} s/frame   vs eager: mean {m:.3f}, max {d:.2f} levels", flush=True)
