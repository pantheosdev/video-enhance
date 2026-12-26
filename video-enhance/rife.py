"""In-between frames with RIFE in PyTorch on the graphics chip: 4.25 on trial, and lost frames with 4.6 (see bend).

The model comes as two ncnn files (flownet.param, flownet.bin). The ncnn program installed with the engine is
older than this model and can't load it, so the layers are run here. With the 4.6 files this gives the
program's own pictures to within rounding (tests/newer_rife.py).
Model: RIFE by Zhewei Huang and others, https://github.com/hzwer/Practical-RIFE, MIT."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import shutil
import struct

import cv2
import numpy as np
import torch
import torch.nn.functional as F

STEP = 64       # the model halves the picture six times


class Flow:
    def __init__(self, folder, device, dtype):
        self.device, self.dtype, self.grid, self.ops = device, dtype, {}, []
        text = (Path(folder) / "flownet.param").read_text().split("\n")
        raw, at = (Path(folder) / "flownet.bin").read_bytes(), 0
        if text[0].strip() != "7767517":
            raise ValueError("not an ncnn model")

        def take(n, tagged):
            nonlocal at
            if tagged:
                tag = struct.unpack_from("<I", raw, at)[0]
                at += 4
                if tag == 0x01306B47:           # stored at half precision
                    v = np.frombuffer(raw, np.float16, n, at).astype(np.float32)
                    at += (n * 2 + 3) // 4 * 4
                    return v
                if tag:
                    raise ValueError("unknown weights")
            v = np.frombuffer(raw, np.float32, n, at)
            at += n * 4
            return v

        def tensor(v, *shape):
            return torch.from_numpy(v.copy()).view(*shape).to(device, dtype)
        for line in filter(None, text[2:]):
            p = line.split()
            kind, nb, nt = p[0], int(p[2]), int(p[3])
            a = {}
            for item in p[4 + nb + nt:]:
                k, v = item.split("=")
                if int(k) <= -23300:
                    a[-23300 - int(k)] = [float(x) for x in v.split(",")[1:]]
                else:
                    a[int(k)] = float(v)
            w = []
            if kind in ("Convolution", "Deconvolution"):
                out, k = int(a[0]), int(a[1])
                w = [tensor(take(int(a[6]), True), out, -1, k, k), tensor(take(out, False), out)]
                if kind == "Deconvolution":
                    w[0] = w[0].transpose(0, 1).contiguous()
            elif kind == "MemoryData":
                shape = [int(a.get(i, 0)) or 1 for i in (2, 1, 0)]
                w = [tensor(take(int(np.prod(shape)), False), 1, *shape)]
            self.ops.append((kind, p[4:4 + nb], p[4 + nb:4 + nb + nt], a, w))
        if at != len(raw):
            raise ValueError("the model file has the wrong length")
        self.last = {name: i for i, op in enumerate(self.ops) for name in op[1]}

    def warp(self, x, flow):
        n, _, h, w = x.shape
        if (h, w) not in self.grid:
            row = [torch.linspace(-1, 1, s, device=x.device, dtype=torch.float32) for s in (w, h)]
            self.grid[h, w] = row[0].view(1, 1, w).expand(1, h, w), row[1].view(1, h, 1).expand(1, h, w)
        gx, gy = self.grid[h, w]
        self.flows.append(flow)
        flow = flow.float()         # places in the picture need full precision
        at = torch.stack((gx + flow[:, 0] * (2 / (w - 1)), gy + flow[:, 1] * (2 / (h - 1))), 3)
        return F.grid_sample(x.float(), at, mode="bilinear", padding_mode="border", align_corners=True).to(x.dtype)

    @torch.inference_mode()
    def __call__(self, x0, x1, step):
        v = {"in0": x0, "in1": x1, "in2": torch.full_like(x0[:, :1], step)}
        self.flows = []
        for i, (kind, below, above, a, w) in enumerate(self.ops):
            if kind == "Input":
                continue
            x = [v[name] for name in below]
            if kind == "MemoryData":
                out = w
            elif kind == "Split":
                out = x * len(above)
            elif kind in ("Convolution", "Deconvolution"):
                y = (F.conv2d if kind == "Convolution" else F.conv_transpose2d)(x[0], *w, stride=int(a.get(3, 1)), padding=int(a.get(4, 0)))
                if a.get(9, 0) not in (0, 2):
                    raise NotImplementedError("activation")
                out = [F.leaky_relu(y, a[10][0]) if a.get(9, 0) else y]
            elif kind == "ReLU":
                out = [F.leaky_relu(x[0], a.get(0, 0))]
            elif kind == "Sigmoid":
                out = [torch.sigmoid(x[0])]
                self.share = out[0]
            elif kind == "Concat":
                out = [torch.cat(x, 1)]
            elif kind == "PixelShuffle":
                out = [F.pixel_shuffle(x[0], int(a[0]))]
            elif kind == "Interp":
                out = [F.interpolate(x[0], scale_factor=(a[1], a[2]), mode="bilinear", align_corners=False, recompute_scale_factor=False)]
            elif kind == "Crop":
                out = [x[0][:, int(a[9][0]):min(int(a[10][0]), x[0].shape[1])]]
            elif kind == "Slice":
                sizes = [int(s) for s in a[0]]
                if sizes[-1] == -233:
                    sizes[-1] = x[0].shape[1] - sum(sizes[:-1])
                out = torch.split(x[0], sizes, 1)
            elif kind == "Eltwise" and a.get(0) == 1:
                out = [sum(q * k for q, k in zip(x, a.get(1) or [1.0] * len(x)))]
            elif kind == "rife.Warp":
                out = [self.warp(*x)]
            elif kind == "BinaryOp":
                y, z, k = a.get(2, 0.0) if a.get(1) else x[1], x[0], int(a.get(0, 0))
                out = [{0: lambda: z + y, 1: lambda: z - y, 2: lambda: z * y, 3: lambda: z / y, 7: lambda: y - z, 8: lambda: y / z}[k]()]
            else:
                raise NotImplementedError(kind)
            v.update(zip(above, out))
            for name in below:
                if self.last[name] == i:
                    v.pop(name, None)
        return v["out0"]

    def movement(self, x0, x1, step):
        """Only with 4.6: where in x0 and in x1 every point of the picture in between comes from, and the share of x0."""
        self(x0, x1, step)
        second, first = self.flows[-2:]
        return first.float(), second.float(), self.share.float()


def moments(count, wanted):
    """For every output: which input it follows, and how far on to the next. The same clock as the ncnn program."""
    found = []
    for i in range(wanted):
        at = Fraction(i * count, wanted)
        k = int(at)
        found.append((k, at - k) if k < count - 1 else (count - 1, Fraction(0)))
    return found


BEND = 0.6      # how much of the measured change in speed is followed; all of it made more frames worse


def even_out(x, r=8):
    return F.avg_pool2d(F.pad(x, (r,) * 4, mode="replicate"), 2 * r + 1, 1)


@torch.inference_mode()
def bend(net, before, a, b, after, gap, h0, h1, steps):
    """The frames lost between a and b, `gap` places apart, at the moments in steps (0 to 1).
    RIFE lets everything glide evenly from a to b. The real picture before a (h0 places) and the one after b (h1) tell how
    fast things moved on either side: what was speeding up or slowing down is put where it really was."""
    first, second, _ = net.movement(before, a, 0.9)          # not at the very end: there it finds the movement too small
    v0 = (second - first) / h0                              # movement per place, seen from a and from b
    first, second, _ = net.movement(b, after, 0.1)
    v1 = (second - first) / h1
    for t in steps:
        first, second, share = net.movement(a, b, t)
        change = even_out(net.warp(v0, first)) - even_out(net.warp(v1, second))
        off = BEND * change * (t * (1 - t) * gap * gap / (2 * gap + h0 + h1))
        # What stands still across the gap stays put: a title over something that moves got bent along with it
        off = off * ((second - first).square().sum(1, keepdim=True).sqrt() - 0.5).clamp(0, 1)
        yield net.warp(a, first - off).float() * share + net.warp(b, second - off).float() * (1 - share)


def fill(argv, models, device="mps"):
    """argv: list of gaps (JSON), output folder, model folder. See bend. Every gap: its four pictures, sizes and frames to make."""
    gaps, dst, folder = json.loads(Path(argv[0]).read_text()), Path(argv[1]), argv[2]
    if ("rife", folder) not in models:
        models["rife", folder] = Flow(folder, device, torch.float16 if device == "mps" else torch.float32)
    net, kept = models["rife", folder], {}
    for i, g in enumerate(gaps, 1):
        for name in [n for n in kept if n not in g["pictures"]]:
            del kept[name]
        for name in g["pictures"]:
            if name not in kept:
                f = cv2.imread(name, cv2.IMREAD_COLOR)
                if f is None:
                    raise OSError(f"cannot read {name}")
                h, w = f.shape[:2]
                x = torch.from_numpy(f[..., ::-1].copy()).to(device).permute(2, 0, 1)[None].to(net.dtype) / 255
                kept[name] = F.pad(x, (0, -w % STEP, 0, -h % STEP), mode="replicate")
        made = bend(net, *(kept[n] for n in g["pictures"]), g["gap"], *g["sides"], [s for s, _ in g["make"]])
        for (_, name), y in zip(g["make"], made):
            y = y[0, :, :h, :w]
            if not torch.isfinite(y).all():
                raise ArithmeticError("the graphics chip gave a broken picture")
            y = (y.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()[..., ::-1]
            if not cv2.imwrite(str(dst / name), y, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"cannot write {dst / name}")
        print(f"      lost frames: gap {i}/{len(gaps)}", flush=True)


def process(argv, models, device="mps"):
    """argv: folder of frames numbered from 1, output folder, how many frames to spread them over, model folder."""
    src, dst, wanted, folder = Path(argv[0]), Path(argv[1]), int(argv[2]), argv[3]
    dtype = torch.float16 if device == "mps" else torch.float32
    if ("rife", folder) not in models:
        models["rife", folder] = Flow(folder, device, dtype)
    net = models["rife", folder]
    files = sorted(f for f in src.glob("*.png") if not f.name.startswith("."))
    plan = moments(len(files), wanted)

    def read(k):
        f = cv2.imread(str(files[k]), cv2.IMREAD_COLOR)
        if f is None:
            raise OSError(f"cannot read {files[k]}")
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def write(path, f):
        if not cv2.imwrite(str(path), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"cannot write {path}")

    def ready(f):
        h, w = f.shape[:2]
        x = torch.from_numpy(f).to(device).permute(2, 0, 1)[None].to(dtype) / 255
        return F.pad(x, (0, -w % STEP, 0, -h % STEP), mode="replicate")
    need = sorted({q for k, part in plan if part for q in (k, k + 1)})
    kept, coming, writing = {}, {}, []
    with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(6) as writers:
        ahead = iter(need)
        for i, (k, part) in enumerate(plan, 1):
            out = dst / f"{i:08d}.png"
            if not part:                    # a real picture goes through untouched
                try:
                    os.link(files[k], out)
                except OSError:             # some drives have no links
                    shutil.copyfile(files[k], out)
            else:
                while len(coming) < 6 and (q := next(ahead, None)) is not None:
                    coming[q] = readers.submit(read, q)
                for q in [q for q in kept if q < k]:
                    del kept[q]
                for q in (k, k + 1):
                    if q not in kept:
                        f = coming.pop(q).result()
                        kept[q] = ready(f), f.shape[:2]
                h, w = kept[k][1]
                made = net(kept[k][0], kept[k + 1][0], float(part))[0, :, :h, :w].float()
                if not torch.isfinite(made).all():
                    raise ArithmeticError("the graphics chip gave a broken picture")
                writing.append(writers.submit(write, out, (made.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()))
                while len(writing) > 12:
                    writing.pop(0).result()
            if i % 10 == 0 or i == wanted:
                print(f"      motion: frame {i}/{wanted}", flush=True)
        for job in writing:
            job.result()
