"""Faster mode: face repair on the Neural Engine, beside the graphics chip.

ParseNet, which finds the skin in a repaired face, always runs there, and CodeFormer for every second face.
The models are written on this Mac from the weights the face repair already uses: a compiled Core ML model is
plain program text and a file of numbers, so no converter is needed. The installed helper passes 1x64xHxW
numbers in and out, so pictures travel in that shape.

The Neural Engine only knows half precision, and three habits of it needed care: its sigmoid and SiLU were
18 times less exact than the tanh used here, squares overflow unless scaled first, and the pad step is slow.
"""
import json
import os
import shutil
import struct

import faster

PARSER = faster.TOOLS / "faster" / "faces-1.mlmodelc"     # another number whenever the program below changes
REPAIR = faster.TOOLS / "faster" / "repair-1.mlmodelc"   # 220 MB
PARSER_WEIGHTS = faster.TOOLS / "CodeFormer" / "weights" / "facelib" / "parsing_parsenet.pth"
PARSER_DIGEST = "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2"
REPAIR_WEIGHTS = faster.TOOLS / "CodeFormer" / "weights" / "CodeFormer" / "codeformer.pth"
REPAIR_DIGEST = "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
SIDE = 512
SHAPE = (1, 64, 128, 128)       # as many numbers as 4 pictures of 512x512


def _message(field, body):
    return bytes([field]) + faster._varint(len(body)) + body


def _array(name, shape):
    """How a compiled model describes one input or output of half-precision numbers."""
    sizes = _message(0x0A, b"".join(faster._varint(d) for d in shape))
    return _message(0x0A, name.encode()) + _message(0x1A, _message(0x2A, sizes + b"\x10\x90\x80\x04"))


class Program:
    """Collects the steps of a Core ML program. Every step returns the name of its result."""

    def __init__(self, shape):
        self.lines, self.blob, self.blobs = [], bytearray(64), 0
        self.shapes = {"picture": tuple(shape)}

    def const(self, kind, value):
        name = f"v{len(self.lines)}"
        self.lines.append(f'{kind} {name} = const()[name = string("{name}"), val = {value}];')
        return name

    def ints(self, *values):
        kind = f"tensor<int32, [{len(values)}]>"
        return self.const(kind, f"{kind}([{', '.join(map(str, values))}])")

    def one(self, kind, value):
        return self.const(kind, f"{kind}({value})")

    def half(self, value):
        import numpy as np
        return self.one("fp16", float(np.float16(value)).hex())

    def weight(self, values):
        import numpy as np
        values = np.ascontiguousarray(values).astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError("a weight does not fit in half precision")
        self.blob += bytes(-len(self.blob) % 64)
        at = len(self.blob)
        self.blob += struct.pack("<IIQQ", 0xDEADBEEF, 1, values.nbytes, at + 64) + bytes(40) + values.tobytes()
        self.blobs += 1
        kind = f"tensor<fp16, [{', '.join(map(str, values.shape))}]>"
        return self.const(kind, f'{kind}(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({at})))')

    def step(self, op, size, kind="fp16", name=None, **inputs):
        name = name or f"v{len(self.lines)}"
        self.shapes[name] = tuple(size)
        given = ", ".join(f"{k} = {v}" for k, v in sorted(inputs.items()))
        self.lines.append(f'tensor<{kind}, [{", ".join(map(str, size))}]> {name} = {op}({given})[name = string("{name}_op")];')
        return name

    def pair(self, op, x, y):
        """A step with two inputs; the smaller one is repeated. A number may stand for y."""
        if not isinstance(y, str):
            y = self.half(y)
        a, b = self.shapes[x], self.shapes.get(y, (1,) * 4)
        return self.step(op, [max(i, j) for i, j in zip(a, b)], x=x, y=y)

    def add(self, x, y):
        return self.pair("add", x, y)

    def times(self, x, y):
        return self.pair("mul", x, y)

    def alone(self, op, x, **more):
        return self.step(op, self.shapes[x], x=x, **more)

    def reshape(self, x, *size, name=None):
        return self.step("reshape", size, name=name, x=x, shape=self.ints(*size))

    def cut(self, x, first, last, name=None):
        return self.step("slice_by_index", [b - a for a, b in zip(first, last)], name=name, x=x,
                         begin=self.ints(*first), end=self.ints(*last))

    def reduce(self, op, x, *axes):
        size = [1 if i in axes else d for i, d in enumerate(self.shapes[x])]
        return self.step(op, size, x=x, axes=self.ints(*axes), keep_dims=self.one("bool", "true"))

    def product(self, x, y, flip_x, flip_y):
        a, b = self.shapes[x], self.shapes[y]
        return self.step("matmul", (*a[:2], a[3] if flip_x else a[2], b[2] if flip_y else b[3]), x=x, y=y,
                         transpose_x=self.one("bool", str(flip_x).lower()), transpose_y=self.one("bool", str(flip_y).lower()))

    def leaky(self, x):
        return self.step("leaky_relu", self.shapes[x], x=x, alpha=self.half(0.2))

    def double(self, x):
        n, c, h, w = self.shapes[x]
        return self.step("upsample_nearest_neighbor", (n, c, 2 * h, 2 * w), x=x,
                         scale_factor_height=self.one("fp32", "0x1p+1"), scale_factor_width=self.one("fp32", "0x1p+1"))

    def line(self, x, axis, at):
        shape = list(self.shapes[x])
        first, last = [0] * 4, list(shape)
        first[axis], last[axis], shape[axis] = at, at + 1, 1
        return self.step("slice_by_index", shape, x=x, begin=self.ints(*first), end=self.ints(*last))

    def join(self, parts, axis):
        shape = list(self.shapes[parts[0]])
        shape[axis] = sum(self.shapes[p][axis] for p in parts)
        return self.step("concat", shape, values=f"({', '.join(parts)})", axis=self.one("int32", axis),
                         interleave=self.one("bool", "false"))

    def mirror(self, x):
        """One mirrored pixel on every side. The pad step does the same, but made the whole network 2.5x slower."""
        for axis in (2, 3):
            size = self.shapes[x][axis]
            x = self.join([self.line(x, axis, 1), x, self.line(x, axis, size - 2)], axis)
        return x

    def conv(self, x, weight, bias=None, stride=1, border=(0, 0, 0, 0)):
        """A convolution. border: zeros above, below, left and right."""
        n, _, h, w = self.shapes[x]
        k, given = weight.shape[2], {} if bias is None else {"bias": self.weight(bias)}
        size = (n, len(weight), (h + border[0] + border[1] - k) // stride + 1, (w + border[2] + border[3] - k) // stride + 1)
        return self.step("conv", size, x=x, weight=self.weight(weight), dilations=self.ints(1, 1),
                         groups=self.one("int32", 1), pad=self.ints(*border),
                         pad_type=self.one("string", '"custom"'), strides=self.ints(stride, stride), **given)

    def save(self, folder, result):
        """Write the compiled model. The descriptions around the program come from the upscaler's model."""
        (folder / "weights").mkdir(parents=True)
        self.blob[:8] = struct.pack("<II", self.blobs, 2)
        (folder / "weights" / "weight.bin").write_bytes(self.blob)
        head = (faster.MODEL / "model.mil").read_text().split("func main")[0]
        given, body = ", ".join(map(str, self.shapes["picture"])), "\n".join(" " * 12 + line for line in self.lines)
        (folder / "model.mil").write_text(
            f"{head}func main<ios18>(tensor<fp16, [{given}]> picture) {{\n{body}\n        }} -> ({result});\n}}")
        meta = (faster.MODEL / "coremldata.bin").read_bytes()
        before = _message(0x0A, _array("picture", faster.SHAPE)) + _message(0x52, _array("result", faster.SHAPE))
        after = _message(0x0A, _array("picture", self.shapes["picture"])) + _message(0x52, _array(result, self.shapes[result]))
        if meta.count(before) != 1 or len(before) != len(after):
            raise RuntimeError("the model's description has another form")
        (folder / "coremldata.bin").write_bytes(meta.replace(before, after))


def parser(state):
    """ParseNet from its weights. Two pictures come back: the best score of any face class, and of any other."""
    import numpy as np
    from face_repair import PARSE_COLOURS
    p = Program(SHAPE)

    def layer(x, name, stride=1, double=False, active=False):
        weight, bias = state[f"{name}.conv2d.weight"].double().numpy(), 0
        if f"{name}.conv2d.bias" in state:
            bias = state[f"{name}.conv2d.bias"].double().numpy()
        if f"{name}.norm.norm.weight" in state:         # the normalisation becomes part of the convolution
            gain, shift, mean, spread = (state[f"{name}.norm.norm.{k}"].double().numpy()
                                         for k in ("weight", "bias", "running_mean", "running_var"))
            gain = gain / np.sqrt(spread + 1e-5)
            weight, bias = weight * gain[:, None, None, None], (bias - mean) * gain + shift
        x = p.conv(p.mirror(p.double(x) if double else x), weight, bias, stride)
        return p.leaky(x) if active else x

    def block(x, name, change=None):
        down, up = 2 if change == "down" else 1, change == "up"
        start = layer(x, f"{name}.shortcut_func", down, up) if change else x
        return p.add(start, layer(layer(x, f"{name}.conv1", 1, up, True), f"{name}.conv2", down))

    x = p.cut(p.reshape("picture", 1, 4, SIDE, SIDE), (0, 0, 0, 0), (1, 3, SIDE, SIDE))
    x = layer(x, "encoder.0")
    for i in range(1, 5):
        x = block(x, f"encoder.{i}", "down")
    start = x
    for i in range(10):
        x = block(x, f"body.{i}")
    x = p.add(start, x)
    for i in range(4):
        x = block(x, f"decoder.{i}", "up")
    x = layer(x, "out_mask_conv")

    def best(face):
        runs = [i for i in range(20) if i == 0 or i == 19 or bool(PARSE_COLOURS[i]) != bool(PARSE_COLOURS[i - 1])]
        parts = [p.cut(x, (0, a, 0, 0), (1, b, SIDE, SIDE))
                 for a, b in zip(runs, runs[1:]) if bool(PARSE_COLOURS[a]) == face]
        return p.reduce("reduce_max", p.join(parts, 1), 1)
    face, other = best(True), best(False)
    p.reshape(p.join([face, other, face, other], 1), *SHAPE, name="result")
    return p


def _numbers(values):
    return None if values is None else values.detach().float().cpu().numpy()


class _Repair(Program):
    """CodeFormer's building blocks."""

    def layer(self, x, m, stride=1, border=None, gain=1.0):
        weight, bias = _numbers(m.weight) * gain, _numbers(m.bias)
        return self.conv(x, weight, None if bias is None else bias * gain, stride, border or [weight.shape[2] // 2] * 4)

    def linear(self, x, weight, bias=None):
        return self.conv(x, _numbers(weight)[:, :, None, None], _numbers(bias))

    def channels(self, values):
        values = _numbers(values).reshape(1, -1, 1, 1)
        name = self.weight(values)
        self.shapes[name] = values.shape
        return name

    def swish(self, x):
        half = self.times(x, 0.5)
        return self.add(half, self.times(half, self.alone("tanh", half)))

    def group_norm(self, x, m):
        import numpy as np
        size = self.shapes[x][1] // 32
        within = np.kron(np.eye(32, dtype=np.float32), np.full((size, size), 1 / size, np.float32))[:, :, None, None]

        def mean(y):        # of each group, repeated for its channels
            y = self.reduce("reduce_mean", y, 2, 3)
            return self.conv(y, within) if size > 1 else y
        x = self.pair("sub", x, mean(x))
        # Each group is brought near 1 first: squares of the real values would not fit
        x = self.times(x, self.alone("inverse", mean(self.alone("abs", x)), epsilon=self.half(1e-3)))
        scale = self.alone("rsqrt", mean(self.times(x, x)), epsilon=self.half(1e-4))
        return self.add(self.times(x, self.times(scale, self.channels(m.weight))), self.channels(m.bias))

    def layer_norm(self, x, m):
        x = self.pair("sub", x, self.reduce("reduce_mean", x, 1))
        scale = self.alone("rsqrt", self.reduce("reduce_mean", self.times(x, x), 1), epsilon=self.half(1e-5))
        return self.add(self.times(self.times(x, scale), self.channels(m.weight)), self.channels(m.bias))

    def residual(self, x, m, gain=1.0):
        y = self.layer(self.swish(self.group_norm(x, m.norm1)), m.conv1)
        y = self.layer(self.swish(self.group_norm(y, m.norm2)), m.conv2, gain=gain)
        return self.add(y, self.layer(x, m.conv_out, gain=gain) if m.in_channels != m.out_channels else x)

    def attention(self, q, k, v, scale):
        weights = self.alone("softmax", self.times(self.product(q, k, True, False), scale), axis=self.one("int32", 3))
        return self.product(v, weights, False, True)

    def block(self, x, m, gain=1.0):
        kind = type(m).__name__
        if kind == "ResBlock":
            return self.residual(x, m, gain)
        if kind == "Conv2d":
            return self.layer(x, m)
        if kind == "GroupNorm":
            return self.group_norm(x, m)
        if kind == "Downsample":
            return self.layer(x, m.conv, 2, (0, 1, 0, 1))
        if kind == "Upsample":
            return self.layer(self.double(x), m.conv)
        if kind == "AttnBlock":
            _, c, h, w = self.shapes[x]
            y = self.group_norm(x, m.norm)
            q, k, v = (self.reshape(self.layer(y, part), 1, 1, c, h * w) for part in (m.q, m.k, m.v))
            return self.add(x, self.layer(self.reshape(self.attention(q, k, v, c ** -0.5), 1, c, h, w), m.proj_out))
        raise ValueError(f"unknown step {kind}")


def repair(net):
    """CodeFormer with adain, from the loaded network. The fourth picture is the fidelity."""
    p = _Repair(SHAPE)
    x = p.reshape("picture", 1, 4, SIDE, SIDE)
    fidelity = p.cut(x, (0, 3, 0, 0), (1, 4, 1, 1))
    x = p.cut(x, (0, 0, 0, 0), (1, 3, SIDE, SIDE))
    kept, wanted = {}, {net.fuse_encoder_block[size] for size in net.connect_list}
    for i, m in enumerate(net.encoder.blocks):
        x = p.block(x, m)
        if i in wanted:
            kept[p.shapes[x][3]] = x
    found = x
    # Transformer: 256 places in a row, 512 values each
    x = p.linear(p.reshape(x, 1, 256, 1, 256), net.feat_emb.weight, net.feat_emb.bias)
    places = _numbers(net.position_emb).T.reshape(1, 512, 1, 256)
    where = p.weight(places)
    p.shapes[where] = places.shape
    for m in net.ft_layers:
        y = p.layer_norm(x, m.norm1)
        inputs = zip((p.add(y, where), p.add(y, where), y), m.self_attn.in_proj_weight.chunk(3), m.self_attn.in_proj_bias.chunk(3))
        q, k, v = (p.reshape(p.linear(part, weight, bias), 1, 8, 64, 256) for part, weight, bias in inputs)
        y = p.reshape(p.attention(q, k, v, 0.125), 1, 512, 1, 256)
        x = p.add(x, p.linear(y, m.self_attn.out_proj.weight, m.self_attn.out_proj.bias))
        y = p.linear(p.layer_norm(x, m.norm2), m.linear1.weight, m.linear1.bias)
        y = p.linear(p.alone("gelu", y, mode=p.one("string", '"EXACT"')), m.linear2.weight, m.linear2.bias)
        x = p.add(x, y)
    # The best entry of the codebook for each place
    x = p.linear(p.layer_norm(x, net.idx_pred_layer[0]), net.idx_pred_layer[1].weight)
    chosen = p.step("greater_equal", p.shapes[x], "bool", x=x, y=p.reduce("reduce_max", x, 1))
    chosen = p.step("cast", p.shapes[x], x=chosen, dtype=p.one("string", '"fp16"'))
    x = p.reshape(p.linear(chosen, net.quantize.embedding.weight.T), 1, 256, 16, 16)

    def spread(y):
        middle = p.reduce("reduce_mean", y, 2, 3)
        y = p.pair("sub", y, middle)
        return middle, y, p.times(p.reduce("reduce_mean", p.times(y, y), 2, 3), 256 / 255)
    # Colours and light from the face that came in
    middle, _, much = spread(found)
    _, x, own = spread(x)
    x = p.times(x, p.alone("rsqrt", own, epsilon=p.half(1e-5)))
    x = p.add(p.times(x, p.alone("sqrt", p.add(much, 1e-5))), middle)
    joins = {net.fuse_generator_block[size]: size for size in net.connect_list}
    for i, m in enumerate(net.generator.blocks):
        # Values reach 43,000 in these two blocks, and half precision ends at 65,504. The step after them
        # normalises, so a 64th of everything gives the same picture.
        x = p.block(x, m, 1 / 64 if i in (21, 22) else 1.0)
        if i in joins:
            m = net.fuse_convs_dict[joins[i]]
            y = p.residual(p.join([kept[int(joins[i])], x], 1), m.encode_enc)
            scale, shift = (p.layer(p.leaky(p.layer(y, part[0])), part[2]) for part in (m.scale, m.shift))
            x = p.add(x, p.times(p.add(p.times(x, scale), shift), fidelity))
    p.reshape(p.join([x, p.cut(x, (0, 0, 0, 0), (1, 1, SIDE, SIDE))], 1), *SHAPE, name="result")
    return p


def _prepare(model, weights, digest, program):
    """The model on this Mac, written now if it is missing or damaged."""
    if faster.variant_ok(model):
        return model
    if faster._sha(weights) != digest or any(faster._sha(p) != want for p, want in faster.DIGESTS.items()
                                             if faster.MODEL in p.parents):
        raise RuntimeError("the face model's files are missing or damaged")
    if shutil.disk_usage(model.parent).free < 3 * 1024**3:
        raise RuntimeError("the disk is too full for another model")
    made = model.with_name(f"{model.name}.{os.getpid()}.part")
    shutil.rmtree(made, ignore_errors=True)
    try:
        program().save(made, "result")
        (made / "made.json").write_text(json.dumps({f: faster._sha(made / f) for f in faster.VARIANT_FILES}))
        shutil.rmtree(model, ignore_errors=True)
        os.replace(made, model)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return model


class _Network:
    def __init__(self, path):
        self.engine = faster.NeuralEngine(path, SHAPE)

    def run(self, pictures):
        return self.engine(pictures.reshape(SHAPE)).reshape(4, SIDE, SIDE)

    def close(self):
        self.engine.proc.kill()


class Skin(_Network):
    """Which pixels of a 512x512 face belong to the face: 255 or 0, like the colours of ParseNet's classes."""

    def __init__(self):
        import torch
        super().__init__(_prepare(PARSER, PARSER_WEIGHTS, PARSER_DIGEST, lambda: parser(
            torch.load(PARSER_WEIGHTS, map_location="cpu", weights_only=True))))

    def __call__(self, bgr):
        import numpy as np
        pictures = np.zeros((4, SIDE, SIDE), np.float16)
        pictures[:3] = (bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255 - 0.5) / 0.5
        face, other = self.run(pictures)[:2]
        return np.where(face > other, 255.0, 0.0)


class Repair(_Network):
    """CodeFormer for one 3x512x512 face, -1 to 1."""

    def __init__(self, net):
        super().__init__(_prepare(REPAIR, REPAIR_WEIGHTS, REPAIR_DIGEST, lambda: repair(net)))

    def __call__(self, face, fidelity):
        import numpy as np
        pictures = np.empty((4, SIDE, SIDE), np.float16)
        pictures[:3], pictures[3] = face, fidelity
        return self.run(pictures)[:3].astype(np.float32).clip(-1, 1)
