"""Run a Neural Engine variant of the upscaler middle and compare it with the graphics chip, on real frames."""
import sys, time, subprocess
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.home() / "video-enhance"))
import faster
from esr_arch import load_x4plus

model, weights, scale, h, w, clip = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
faster.MODEL, faster.SHAPE, faster.HELPER = Path(model), (1, 64, h, w), Path(__file__).resolve().parent / 'neural'
H, W = (h * 2, w * 2) if scale == 2 else (h, w)
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", f"scale={W}:{H},select=not(mod(n\\,20))", "-frames:v", "4",
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
net = load_x4plus(weights, scale=scale).to("mps")
gpu = net.half()
import tempfile
class Engine(faster.NeuralEngine):
    def __init__(self):
        self.np = np
        self.file = tempfile.TemporaryFile()
        self.file.truncate(2 * int(np.prod(faster.SHAPE)))
        self.buf = np.memmap(self.file, mode="r+", dtype=np.float16, shape=faster.SHAPE)
        self.proc = subprocess.Popen([str(faster.HELPER), str(faster.MODEL), str(self.file.fileno()), str(h), str(w)],
                                     pass_fds=(self.file.fileno(),), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
ne = Engine()
t_gpu = t_ne = 0.0
diffs = []
for i, f in enumerate(frames):
    x = torch.from_numpy(f.transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0).to("mps")
    with torch.no_grad():
        torch.mps.synchronize(); t = time.time()
        ref = gpu(x.half()).float().clamp(0, 1); torch.mps.synchronize()
        if i: t_gpu += time.time() - t
        feat = net.conv_first(torch.nn.functional.pixel_unshuffle(x.half(), 2) if scale == 2 else x.half())
        t = time.time()
        middle = ne(feat.float().half().contiguous().cpu().numpy())
        if i: t_ne += time.time() - t
        y = feat.float() + torch.from_numpy(middle).to("mps").float()
        y = net.lrelu(net.conv_up1(torch.nn.functional.interpolate(y.half(), scale_factor=2, mode="nearest")))
        if scale == 4:
            y = net.lrelu(net.conv_up2(torch.nn.functional.interpolate(y, scale_factor=2, mode="nearest")))
        else:
            y = net.lrelu(net.conv_up2(torch.nn.functional.interpolate(y, scale_factor=2, mode="nearest")))
        out = net.conv_last(net.lrelu(net.conv_hr(y))).float().clamp(0, 1)
    d = ((out - ref).abs() * 255).cpu().numpy()
    diffs.append((d.mean(), np.percentile(d, 99.9), d.max()))
ne.proc.kill()
n = len(frames) - 1
print(f"{Path(model).name}: whole upscaler on the graphics chip {t_gpu / n:.2f} s/frame; middle on the Neural Engine {t_ne / n:.2f} s/frame; "
      f"difference mean {np.mean([a for a, _, _ in diffs]):.3f}, 99.9% {np.mean([b for _, b, _ in diffs]):.1f}, max {max(c for _, _, c in diffs):.0f} levels")
