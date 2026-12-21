"""Runs an ncnn model (.param + .bin) with PyTorch, for the layer types RIFE v4.6 uses."""
import struct
import numpy as np
import torch
import torch.nn.functional as F


def parse_params(tokens):
    out = {}
    for tok in tokens:
        k, v = tok.split("=", 1)
        k = int(k)
        if k <= -23300:                      # array: -23300 - id = count,values
            vals = v.split(",")[1:]
            out[-(k + 23300)] = [float(x) for x in vals]
        else:
            out[k] = float(v) if ("." in v or "e" in v) else int(v)
    return out


class NcnnNet:
    def __init__(self, param, binfile, device="cpu", dtype=torch.float32):
        lines = open(param).read().split("\n")
        assert lines[0].strip() == "7767517"
        self.layers = []
        blob = open(binfile, "rb").read()
        pos = 0

        def weights(count):
            nonlocal pos
            tag = struct.unpack_from("<I", blob, pos)[0]
            pos += 4
            if tag == 0x01306B47:            # float16
                data = np.frombuffer(blob, np.float16, count, pos).astype(np.float32)
                pos += count * 2
                pos = (pos + 3) // 4 * 4
            elif tag == 0:
                data = np.frombuffer(blob, np.float32, count, pos)
                pos += count * 4
            else:
                raise ValueError(f"weight tag {tag:#x}")
            return data

        def raw(count):
            nonlocal pos
            data = np.frombuffer(blob, np.float32, count, pos)
            pos += count * 4
            return data

        for line in lines[2:]:
            if not line.strip():
                continue
            f = line.split()
            kind, name, nin, nout = f[0], f[1], int(f[2]), int(f[3])
            ins, outs = f[4:4 + nin], f[4 + nin:4 + nin + nout]
            p = parse_params(f[4 + nin + nout:])
            layer = dict(kind=kind, name=name, ins=ins, outs=outs, p=p)
            if kind in ("Convolution", "Deconvolution"):
                n, k, size = p[0], p[1], p[6]
                cin = size // (n * k * k)
                w = weights(size).reshape(n, cin, k, k)
                b = raw(n) if p.get(5, 0) else None
                if kind == "Deconvolution":
                    w = np.ascontiguousarray(np.flip(w, (2, 3)).transpose(1, 0, 2, 3))   # to PyTorch's (in, out, k, k)
                layer["w"] = torch.from_numpy(w.copy()).to(device, dtype)
                layer["b"] = None if b is None else torch.from_numpy(b.copy()).to(device, dtype)
            self.layers.append(layer)
        assert pos == len(blob), (pos, len(blob))

    def __call__(self, inputs):
        v = dict(inputs)
        for L in self.layers:
            kind, p, ins = L["kind"], L["p"], [v.get(i) for i in L["ins"]]
            if kind == "Input":
                continue
            if kind == "Split":
                for o in L["outs"]:
                    v[o] = ins[0]
                continue
            x = ins[0]
            if kind == "Concat":
                y = torch.cat(ins, 1)
            elif kind == "Interp":
                assert p.get(0) == 2 and not p.get(6, 0)
                y = F.interpolate(x, scale_factor=(p[1], p[2]), mode="bilinear", align_corners=False)
            elif kind == "Convolution":
                y = F.conv2d(x, L["w"], L["b"], stride=p.get(3, 1), padding=p.get(4, 0), dilation=p.get(2, 1))
                if p.get(9, 0) == 2:
                    y = F.leaky_relu(y, p[10][0])
                elif p.get(9, 0) == 1:
                    y = F.relu(y)
            elif kind == "Deconvolution":
                y = F.conv_transpose2d(x, L["w"], L["b"], stride=p.get(3, 1), padding=p.get(4, 0))
            elif kind == "PixelShuffle":
                y = F.pixel_shuffle(x, p[0])
            elif kind == "ReLU":
                y = F.leaky_relu(x, p.get(0, 0.0)) if p.get(0, 0.0) else F.relu(x)
            elif kind == "Sigmoid":
                y = torch.sigmoid(x)
            elif kind == "Crop":
                (s,), (e,), (a,) = p[9], p[10], p[11]
                assert int(a) == 0
                y = x[:, int(s):int(e)]
            elif kind == "BinaryOp":
                op = p.get(0, 0)
                b = p.get(2, 0.0) if p.get(1, 0) else ins[1]
                y = {0: lambda: x + b, 1: lambda: x - b, 2: lambda: x * b, 3: lambda: x / b,
                     7: lambda: b - x, 8: lambda: b / x}[op]()
            elif kind == "Eltwise":
                assert p.get(0) == 1
                c = p.get(1, [1.0] * len(ins))
                y = sum(ci * t for ci, t in zip(c, ins))
            elif kind == "rife.Warp":
                y = warp(ins[0], ins[1])
            else:
                raise NotImplementedError(kind)
            v[L["outs"][0]] = y
        return v


def warp(img, flow):
    """Backward warp with edge clamping, like RIFE's own warp."""
    _, _, h, w = img.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=img.device, dtype=img.dtype),
                            torch.arange(w, device=img.device, dtype=img.dtype), indexing="ij")
    x = (gx + flow[:, 0]) / (w - 1) * 2 - 1
    y = (gy + flow[:, 1]) / (h - 1) * 2 - 1
    grid = torch.stack([x, y], -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
