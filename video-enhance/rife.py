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


CELLS = 160     # things that jump are looked for on this many cells across the picture
AGREE = 0.45    # how much better the two sides of such a thing must agree than they do now
PASSED = 2.5
NEAR = 0.3
CHANGE = 0.035
JUMP_GAP = 3    # with more than two frames lost in a row it was as often wrong as right


def cells_at(shape, device):
    h, w = shape
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack((xs, ys)).float()[None]


def look_up(x, move):
    """x read where every cell gets to with this movement (in cells)."""
    h, w = x.shape[2:]
    at = cells_at((h, w), x.device) + move
    return F.grid_sample(x, torch.stack((at[:, 0] * 2 / (w - 1) - 1, at[:, 1] * 2 / (h - 1) - 1), -1), align_corners=True, padding_mode="border")


def around(x, r):
    return F.avg_pool2d(x, 2 * r + 1, 1, r)


def length(x):
    return x.square().sum(1, keepdim=True).sqrt()


def patches(x, k):
    """One value per cell, made of the 5x5 cells around it."""
    x = F.avg_pool2d(x.float(), k)
    return F.unfold(F.pad(x, (2,) * 4, mode="replicate"), 5).view(1, -1, *x.shape[2:])


def misfit(a, b, move):
    return (look_up(b, move) - a).square().mean(1, keepdim=True)


def left_over(a, b, move):
    """How badly the patches of a are found back in b: by their own movement, that of their surroundings, or none."""
    h, w = move.shape[2:]
    small = F.avg_pool2d(F.pad(move, (0, -w % 4, 0, -h % 4), mode="replicate"), 4)
    wide = F.unfold(F.pad(small, (5,) * 4, mode="replicate"), 11).view(2, 121, -1).median(1).values.view_as(small)
    wide = F.interpolate(wide, scale_factor=4, mode="bilinear")[..., :h, :w].contiguous()
    return torch.minimum(torch.minimum(misfit(a, b, move), misfit(a, b, wide)), misfit(a, b, torch.zeros_like(move))), wide


def jumpers(a, b, move, wide, lost, lost_there):
    """What is in both pictures but further apart than the model looks. a, b: patches. Returns which cells, and their movement."""
    n, (h, w) = a.shape[1], a.shape[2:]
    nothing = torch.zeros_like(lost), torch.zeros_like(move)
    busy = a.view(1, 3, -1, h, w).var(2).mean(1).sqrt()                 # plain surfaces fit anywhere
    todo = ((lost[0, 0] > 0.002) & (busy[0] > 0.03)).view(-1).nonzero()[:, 0]
    if len(todo) < 4:
        return nothing
    A, B, at = a[0].view(n, -1).T, b[0].view(n, -1).T, cells_at((h, w), a.device).view(2, -1).T
    far = torch.cdist(at[todo], at)
    d = torch.cdist(A[todo], B).square() / n + 0.004 / w * far + (far > 0.3 * w) * 9.0
    fit, to = d.min(1)
    second = (d + (torch.cdist(at[to], at) <= 3) * 9.0).min(1).values
    step = at[to] - at[todo]
    ok = (fit < 0.004) & (lost.view(-1)[todo] > fit * 2 + 0.002) & (second > fit * 1.5 + 0.001)       # a good fit, and the only one
    ok &= lost_there.view(-1)[to] > fit * 2 + 0.002                                                 # new where it lands, too
    for usual in (move, wide):
        ok &= (step - usual.view(2, -1).T[todo]).norm(dim=1) > 2
    i = ok.nonzero()[:, 0]
    if len(i) < 4:
        return nothing
    back = (torch.cdist(B[to[i]], A).square() / n + 0.004 / w * torch.cdist(at[to[i]], at)).argmin(1)
    i = i[(at[back] - at[todo[i]]).abs().amax(1) <= 1.5]                                             # and the same the other way round
    is_one, moved = torch.zeros(h * w, device=a.device), torch.zeros(2, h * w, device=a.device)
    is_one[todo[i]], moved[:, todo[i]] = 1.0, step[i].T
    is_one, moved = is_one.view(1, 1, h, w), moved.view(1, 2, h, w)
    for _ in range(2):              # neighbours that go the same way; a lone cell is chance
        near = around(is_one, 2) * 25
        is_one = is_one * ((length(moved - around(moved * is_one, 2) * 25 / near.clamp(min=1)) < 2) & (near >= 3))
    if is_one.sum() < 4:
        return nothing
    moved = moved * is_one
    for _ in range(3):              # the rest of the same thing: whatever around it fits that movement better than any other
        near = around(is_one, 6)
        guess = around(moved, 6) / near.clamp(min=1e-6)
        bad = misfit(a, b, guess)
        more = ((near > 1e-6) & (bad < 0.02) & (bad * 1.5 < lost) & (bad * 1.5 < look_up(lost_there, guess))).float()
        is_one = torch.maximum(is_one, ((around(more, 1) * 9 >= 4) & (near > 1e-6)).float())
        moved = guess * is_one
    near = around(is_one, 1)
    return (((near * 9 >= 3) & (is_one > 0)) | (near * 9 >= 6)).float(), around(moved, 1) / near.clamp(min=1e-6)


def carry(is_one, moved, t):
    """Cells put where they are after the share t of their movement."""
    h, w = is_one.shape[2:]
    x, y = (cells_at((h, w), is_one.device) + t * moved)[0]
    count, total = torch.zeros(h * w, device=x.device), torch.zeros(2, h * w, device=x.device)
    for X in (x.floor(), x.floor() + 1):
        for Y in (y.floor(), y.floor() + 1):
            share = (1 - (x - X).abs()) * (1 - (y - Y).abs()) * is_one[0, 0] * ((X >= 0) & (X < w) & (Y >= 0) & (Y < h))
            i = (Y.clamp(0, h - 1) * w + X.clamp(0, w - 1)).long().view(-1)
            count.index_add_(0, i, share.reshape(-1))
            for c in (0, 1):
                total[c].index_add_(0, i, (share * moved[0, c]).reshape(-1))
    return count.view(1, 1, h, w), total.view(1, 2, h, w)


class Jumps:
    """Things that jump further between a and b than their own width: a hand, a ball. The model doesn't take them for the
    same thing and lets them dissolve. Their patches are found back in the other picture; everything else stays as it is."""

    def __init__(self, net, a, b, speed):
        self.net, self.a, self.b = net, a, b
        self.k = k = max(round(a.shape[3] / CELLS / 2) * 2, 2)
        first, second, _ = net.movement(a, b, 0.02)
        there = F.avg_pool2d(second - first, k) / k
        first, second, _ = net.movement(a, b, 0.98)
        back = F.avg_pool2d(first - second, k) / k
        A, B = patches(a, k), patches(b, k)
        lost_a, wide_a = left_over(A, B, there)
        lost_b, wide_b = left_over(B, A, back)
        double = [F.interpolate(x, scale_factor=2, mode=m) for g in (jumpers(A, B, there, wide_a, lost_a, lost_b), jumpers(B, A, back, wide_b, lost_b, lost_a))
                  for x, m in zip(g, ("nearest", "bilinear"))]
        self.gone, self.come = double[0], double[2]
        self.found = None
        if double[0].sum() + double[2].sum() == 0:
            return
        c1, m1 = carry(double[0], double[1] * 2, 0.5)       # all in half cells, halfway between a and b
        c2, m2 = carry(double[2], double[3] * 2, 0.5)
        shown, moved = self.solid(c1 + c2, m1 - m2)
        # Which of them to believe: large ones, whose two sides agree at least twice as well as they do now, at about the
        # speed things had before and after
        full = self.full(moved) * (k // 2)
        apart = lambda x, y: (x - y).abs().mean(1, keepdim=True).float()
        first, second, _ = net.movement(a, b, 0.5)
        x, y = net.warp(a, first), net.warp(b, second)
        now, usual, own = apart(x, y), (x + y) / 2, (second - first).float()
        first, second, _ = self.settle(-0.5 * full, 0.5 * full)
        x, y = net.warp(a, first), net.warp(b, second)
        new, change = apart(x, y), apart((x + y) / 2, usual)
        rest = self.full(wide_a) * k / 2            # what is around there, in both pictures
        still = apart(net.warp(a, -rest), net.warp(b, rest))
        # and whether it really left the place it was in, and is new in the one it came to
        left, landed = apart(a, net.warp(b, 2 * rest)), apart(net.warp(a, -2 * rest), b)
        went = torch.minimum(net.warp(left, -0.5 * full), net.warp(landed, 0.5 * full))
        speed = F.avg_pool2d(speed, k // 2)[..., :shown.shape[2], :shown.shape[3]] / (k // 2)
        count, label = cv2.connectedComponents(shown[0, 0].cpu().numpy().astype(np.uint8))
        keep = torch.zeros_like(shown)
        for i in range(1, count):
            one = torch.from_numpy((label == i).astype(np.float32)).to(a.device)[None, None]
            if one.mean() < 0.0054:
                continue
            soft = even_out(self.full(one), k // 2)
            mean = [(m * one).sum((2, 3)) / one.sum() for m in (moved, speed)]
            n, u, c, r, g = ((x * soft).sum() / soft.sum() for x in (new, now, change, still, went))
            # Or it is gone altogether: both sides show the same surroundings, as before and after, where it must have come by
            missing = c > PASSED * max(n, u, r)
            # What the model has followed itself, for the greater part, is best left to it
            followed = (length(own - full) < NEAR * length(full)).float()
            if (followed * soft).sum() > 0.5 * soft.sum():
                continue
            if c > CHANGE and g > PASSED * n and (n < AGREE * u or missing) and (mean[0] - mean[1]).norm() < mean[0].norm():
                keep += one
        if keep.sum():
            self.found = keep, moved * keep

    def full(self, x):
        """Cells made as large as the picture again. The size is rarely a whole number of them: what is over repeats the edge."""
        (h, w), (y, z) = self.a.shape[2:], x.shape[2:]
        times = min(h // y, w // z)
        return F.pad(F.interpolate(x, scale_factor=times, mode="bilinear"), (0, w - z * times, 0, h - y * times), mode="replicate")

    @staticmethod
    def solid(count, total):
        on = (count > 0.3).float()
        return (around(on, 1) > 0.45).float(), around(total / count.clamp(min=1e-3) * on, 2) / around(on, 2).clamp(min=1e-3)

    def settle(self, first, second):
        """The last bit, found by the model itself once both sides are laid over each other."""
        k, net = self.k, self.net
        f, s, share = net.movement(net.warp(self.a, first), net.warp(self.b, second), 0.5)
        little = (1 - (even_out(length(f) + length(s)) - 1.5 * k) / k).clamp(0, 1)
        f, s = f * little, s * little
        return f + net.warp(first, f), s + net.warp(second, s), share

    def put(self, t, first, second, share, off):
        """The picture at t. first, second, share: the usual way."""
        net, a, b, k = self.net, self.a, self.b, self.k
        shown, moved = self.solid(*carry(*self.found, t - 0.5)) if t != 0.5 else self.found
        if t == 0.5:
            moved = around(moved, 2) / around(shown, 2).clamp(min=1e-3)
        full, where = self.full(moved) * (k // 2), even_out(self.full(shown), k // 2)
        f, s, part = self.settle(-t * full - off, (1 - t) * full - off)
        thing = net.warp(a, f).float() * part + net.warp(b, s).float() * (1 - part)
        # Around it: a side that shows it where it no longer is, or isn't yet, gives way to the other
        gone, come = (even_out(self.full(x), k // 2) for x in (self.gone, self.come))
        p = share * (1 - net.warp(gone, first).clamp(0, 1) + 1e-3)
        q = (1 - share) * (1 - net.warp(come, second).clamp(0, 1) + 1e-3)
        near = (around(F.avg_pool2d(where, 8), 6) * 20).clamp(0, 1)
        share = share + (p / (p + q) - share) * self.full(near)
        rest = net.warp(a, first).float() * share + net.warp(b, second).float() * (1 - share)
        return thing * where + rest * (1 - where)


@torch.inference_mode()
def bend(net, before, a, b, after, gap, h0, h1, steps):
    """The frames lost between a and b, `gap` places apart, at the moments in steps (0 to 1).
    RIFE lets everything glide evenly from a to b. The real picture before a (h0 places) and the one after b (h1) tell how
    fast things moved on either side: what was speeding up or slowing down is put where it really was."""
    first, second, _ = net.movement(before, a, 0.9)          # not at the very end: there it finds the movement too small
    v0 = (second - first) / h0                              # movement per place, seen from a and from b
    first, second, _ = net.movement(b, after, 0.1)
    v1 = (second - first) / h1
    jumps = Jumps(net, a, b, (v0 + v1).float() / 2 * gap) if gap <= JUMP_GAP else None
    for t in steps:
        first, second, share = net.movement(a, b, t)
        change = even_out(net.warp(v0, first)) - even_out(net.warp(v1, second))
        off = BEND * change * (t * (1 - t) * gap * gap / (2 * gap + h0 + h1))
        # What stands still across the gap stays put: a title over something that moves got bent along with it
        off = off * ((second - first).square().sum(1, keepdim=True).sqrt() - 0.5).clamp(0, 1)
        if jumps and jumps.found:
            yield jumps.put(t, first - off, second - off, share, off)
        else:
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
