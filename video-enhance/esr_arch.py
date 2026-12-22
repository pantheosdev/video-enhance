"""Real-ESRGAN x4plus network (RRDBNet), for running the official weights only.

Based on RRDBNet from BasicSR (https://github.com/XPixelGroup/BasicSR, Apache License 2.0,
Xintao Wang et al.), as used by Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN,
BSD 3-Clause). Changes: training-only parts removed; layer names kept so the official
RealESRGAN_x4plus.pth loads as it is. Only needs torch.
"""
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F


@lru_cache(maxsize=1)
def _esr_kernels():
    """Use a single memory pass per operation only if Metal matches PyTorch."""
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        kernels = torch.mps.compile_shader("""
            #include <metal_stdlib>
            using namespace metal;
            #pragma clang fp contract(off)
            // PyTorch scales a residual in float and rounds to half before
            // adding the skip connection. LeakyReLU uses a half slope.
            kernel void residual(device half *y, device const half *x,
                                 uint i [[thread_position_in_grid]]) {
                half scaled = half(float(y[i]) * 0.2f);
                y[i] = scaled + x[i];
            }
            kernel void leaky(device const half *x, device half *out,
                              uint i [[thread_position_in_grid]]) {
                out[i] = x[i] > 0 ? x[i] : x[i] * half(0.2f);
            }
        """)
        # Check every finite half value and a nonzero output storage offset.
        x = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.float16)
        x[~torch.isfinite(x)] = 0
        x = x.to("mps")
        storage = x.new_zeros((2, x.numel()))
        kernels.leaky(x, storage[1])
        if storage[0].any() or not torch.equal(storage[1], F.leaky_relu(x, 0.2)):
            return None
        skip = x.roll(937)
        y = x.clone()
        kernels.residual(y, skip)
        if torch.equal(y, x * 0.2 + skip):
            return kernels
    except (RuntimeError, TypeError, AttributeError, SyntaxError):
        # Other PyTorch builds may lack support for runtime Metal shaders.
        pass
    return None


def _pack(kernel, frame):
    # The first four bytes carry an error flag. Transfer it with the
    # interleaved pixels to avoid a separate GPU synchronization.
    count = frame.numel()
    data = frame.new_empty(count + 4, dtype=torch.uint8)
    flag = data[:4].view(torch.int32)
    flag.zero_()
    kernel(frame, data[4:], flag, count // 3)
    host = data.cpu()
    if host[0].item():
        return None
    return host[4:].view(frame.shape[2], frame.shape[3], 3)


@lru_cache(maxsize=1)
def _pixel_kernel():
    """Match the framework's float scaling and nearest-even rounding exactly."""
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        library = torch.mps.compile_shader("""
            #include <metal_stdlib>
            using namespace metal;
            kernel void pack_bgr(device const half *rgb, device uchar *out,
                                 device atomic_uint *bad, constant uint &pixels,
                                 uint i [[thread_position_in_grid]]) {
                half v = rgb[i];
                // Check the raw exponent. Fast math may assume finite inputs.
                if ((as_type<ushort>(v) & 0x7c00) == 0x7c00) {
                    atomic_store_explicit(bad, 1u, memory_order_relaxed);
                    return;
                }
                uint channel = i / pixels;
                uint p = i - channel * pixels;
                out[p*3 + 2-channel] = uchar(rint(clamp(float(v),0.f,1.f)*255.f));
            }
        """)
        # Exercise every finite half, all three planes and a bad last pixel.
        values = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.float16)
        values[~torch.isfinite(values)] = 0
        x = torch.stack((values, values.flip(0), values.roll(193))).view(1, 3, 256, 256).to("mps")
        expected = x.float().clamp_(0, 1).mul_(255).round_().byte()[0].permute(1, 2, 0).cpu().flip(2)
        actual = _pack(library.pack_bgr, x)
        if actual is None or not torch.equal(actual, expected):
            return None
        x[0, -1, -1, -1] = float("nan")
        if _pack(library.pack_bgr, x) is None:
            return library.pack_bgr
    except (AttributeError, RuntimeError, TypeError, SyntaxError):
        pass
    return None


def pack_bgr(frame):
    """Return CPU BGR bytes or defer to the ordinary conversion and retry path."""
    if (frame.device.type == "mps" and frame.dtype == torch.float16 and
            frame.ndim == 4 and frame.shape[:2] == (1, 3) and frame.is_contiguous()
            and 0 < frame.numel() < 2**31 and not torch.is_grad_enabled()):
        kernel = _pixel_kernel()
        if kernel is not None:
            try:
                return _pack(kernel, frame)
            except (RuntimeError, TypeError):
                pass
    return None


def _metal_inference(module, x):
    return (x.device.type == "mps" and x.dtype == torch.float16 and x.shape[0] == 1
            and not module.training and not torch.is_grad_enabled())


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def _buffered(self, x):
        # All four concatenations start with exactly the same channels.
        # For a single picture these prefixes are contiguous NCHW views.
        # Each convolution consumes its prefix before we append to the
        # unused tail. Never store a mutable buffer on a shared model.
        _, c, h, w = x.shape
        g = self.conv1.out_channels
        features = x.new_empty((1, c + 4 * g, h, w))
        features[:, :c].copy_(x)
        kernels = _esr_kernels() if _metal_inference(self, x) and x.is_contiguous() else None
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            source = x if conv is self.conv1 else features[:, :c]
            y = conv(source)
            if kernels is not None and y.dtype == x.dtype and y.is_contiguous():
                kernels.leaky(y, features[:, c:c + g])
            else:
                features[:, c:c + g].copy_(self.lrelu(y))
            c += g
        y = self.conv5(features)
        if kernels is not None and y.dtype == x.dtype and y.is_contiguous():
            kernels.residual(y, x)
            return y
        return y.mul_(0.2).add_(x)

    def forward(self, x):
        # Preserve the ordinary path for training, batches, full-precision
        # retries and backends where prefix writes have not been benchmarked.
        if _metal_inference(self, x):
            return self._buffered(x)
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        if _metal_inference(self, x) and out.dtype == x.dtype and x.is_contiguous() and out.is_contiguous():
            kernels = _esr_kernels()
            if kernels is not None:
                kernels.residual(out, x)
                return out
        return out * 0.2 + x


# Faster mode, on chips from the M5 on: the whole network on the matrix units inside the graphics cores.
# Pictures lie in memory pixel by pixel with a border of zeros, so each 3x3 convolution is nine matrix
# products read straight from there. Sums are kept in full precision, which also makes it more exact than
# the usual way. Tried without gain: other tile sizes, and working through the picture in strips.
UNITS = False
UNIT_TILE = 32      # pixels in a row that one group of threads makes

_UNIT_SOURCE = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma METAL fp math_mode(relaxed)
typedef device half *D;
// What happens to a result: join the features, end a dense block, end a group of three, activation,
// add the start, the finished picture (three planes without a border), or activation with a slope for each value.
enum { GROW, BLOCK, GROUP, ACTIVATE, ADD, PICTURE, SLOPE };
// C values in, O out. A pixel takes `in` IN values and in `out` OUT.
template<int C, int O, int IN, int OUT, int END> kernel void conv(D in, D weight, D bias, D out, D skip,
        constant uint &w, constant uint &h, constant uint &to, uint g [[threadgroup_position_in_grid]]) {
    constexpr int N = TILE;
    const uint across = (w + N - 1) / N, y = g / across, x = min((g % across) * N, w - N), row = w + 2;
    constexpr auto shape = matmul2d_descriptor(N, O, C, false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device half, extents<int, C, N>, tensor_inline> Pixels;
    typedef tensor<device half, extents<int, C, O>, tensor_inline> Weights;
    auto sum = product.template get_destination_cooperative_tensor<Pixels, Weights, float>();
    #define EACH _Pragma("clang loop unroll(full)") for (ushort i = 0; i < sum.get_capacity(); i++) \\
        if (sum.is_valid_element(i))
    EACH { auto p = sum.get_multidimensional_index(i); sum[i] = bias[p[0]]; }
    _Pragma("clang loop unroll(full)") for (int k = 0; k < 9; k++) {
        array<int, 2> steps = {1, IN};
        Pixels pixels(in + ((y + k / 3) * row + x + k % 3) * IN, extents<int, C, N>(), steps);
        Weights weights(weight + k * C * O, extents<int, C, O>());
        product.run(pixels, weights, sum);
    }
    EACH {
        auto p = sum.get_multidimensional_index(i);
        const uint pixel = (y + 1) * row + x + 1 + p[1], at = pixel * OUT + p[0];
        const float v = sum[i];
        if (END == GROW) out[at + to] = half(v > 0 ? v : v * 0.2f);
        else if (END == ACTIVATE) out[at] = half(v > 0 ? v : v * 0.2f);
        else if (END == ADD) out[at] = half(v + skip[at]);
        else if (END == SLOPE) out[at] = half(v > 0 ? v : v * skip[p[0]]);
        else if (END == PICTURE) { if (p[0] < 3) out[(p[0] * h + y) * w + x + p[1]] = half(v); }
        else {
            const half r = half(v * 0.2f + in[at]);
            out[at] = END == BLOCK ? r : half(r * 0.2f + skip[at]);
        }
    }
}
#define CONV(NAME, ...) template [[host_name(NAME)]] kernel void conv<__VA_ARGS__>(D, D, D, D, D, \\
    constant uint &, constant uint &, constant uint &, uint);
CONV("grow0", 64, 32, 192, 192, GROW) CONV("grow1", 96, 32, 192, 192, GROW)
CONV("grow2", 128, 32, 192, 192, GROW) CONV("grow3", 160, 32, 192, 192, GROW)
CONV("block", 192, 64, 192, 192, BLOCK) CONV("group", 192, 64, 192, 192, GROUP)
CONV("add", 64, 64, 192, 64, ADD) CONV("activate", 64, 64, 64, 64, ACTIVATE) CONV("picture", 64, 8, 64, 64, PICTURE)
CONV("slope", 64, 64, 64, 64, SLOPE)
// Every pixel four times. i counts the pixels of the larger picture.
kernel void enlarge(device half4 *in, device half4 *out, constant uint &w, uint2 i [[thread_position_in_grid]]) {
    const uint from = (i.y / 2 + 1) * (w + 2) + i.x / 2 + 1, to = (i.y + 1) * (2 * w + 2) + i.x + 1;
    for (uint k = 0; k < 16; k++) out[to * 16 + k] = in[from * 16 + k];
}
"""


class _Units:
    """RRDBNet after its first convolution. Keeps the weights in the order the kernels read them."""

    def __init__(self, net, library):
        def ready(layer):
            weight, bias = layer.weight.detach(), layer.bias.detach()
            spare = -len(bias) % 8          # the products make 8 values at least, a picture has 3
            weight, bias = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, spare)), F.pad(bias, (0, spare))
            return weight.permute(2, 3, 0, 1).flatten(0, 1).contiguous().half().to("mps"), bias.half().contiguous().to("mps")
        self.library = library
        self.blocks = [[[ready(getattr(dense, f"conv{k}")) for k in range(1, 6)] for dense in (b.rdb1, b.rdb2, b.rdb3)]
                       for b in net.body]
        self.after = [ready(layer) for layer in (net.conv_body, net.conv_up1, net.conv_up2, net.conv_hr, net.conv_last)]

    def conv(self, name, source, layer, target, skip, w, h, to=0):
        across = (w + UNIT_TILE - 1) // UNIT_TILE
        getattr(self.library, name)(source, *layer, target, skip, w, h, to, threads=h * across * 32, group_size=32)

    def __call__(self, start):
        h, w = start.shape[2:]
        a, b, c = (start.new_zeros((h + 2, w + 2, 192)) for _ in range(3))
        first = start.new_zeros((h + 2, w + 2, 64))
        first[1:-1, 1:-1] = start[0].permute(1, 2, 0)
        a[..., :64] = first
        for block in self.blocks:
            for dense, source, target, end in zip(block, (a, b, c), (b, c, b), ("block", "block", "group")):
                for k in range(4):
                    self.conv(f"grow{k}", source, dense[k], source, source, w, h, 64 + 32 * k)
                self.conv(end, source, dense[4], target, a, w, h)
            a, b = b, a
        x = torch.zeros_like(first)
        self.conv("add", a, self.after[0], x, first, w, h)
        del a, b, c, first
        return self.enlarge(x, w, h)

    def finish(self, features):
        """The steps after the blocks, for features that already have the start added."""
        h, w = features.shape[2:]
        x = features.new_zeros((h + 2, w + 2, 64))
        x[1:-1, 1:-1] = features[0].permute(1, 2, 0)
        return self.enlarge(x, w, h)

    def enlarge(self, x, w, h):
        up1, up2, hr, last = self.after[1:]
        for layer in (up1, up2):
            large = x.new_zeros((2 * h + 2, 2 * w + 2, 64))
            self.library.enlarge(x, large, w, threads=(2 * w, 2 * h))
            h, w = 2 * h, 2 * w
            x = torch.zeros_like(large)
            self.conv("activate", large, layer, x, x, w, h)
        self.conv("activate", x, hr, large, large, w, h)
        out = x.new_empty((1, 3, h, w))
        self.conv("picture", large, last, out, out, w, h)
        return out


@lru_cache(maxsize=1)
def _unit_kernels():
    """The kernels, or None if this Mac has no matrix units, can't build them, or gets another picture."""
    from restore_arch import _matrix_units
    if not hasattr(torch.mps, "compile_shader") or not _matrix_units():
        return None
    try:
        library = torch.mps.compile_shader(_UNIT_SOURCE.replace("TILE", str(UNIT_TILE)))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(1)
            net = RRDBNet(num_block=2).eval()
            x = torch.rand(1, 3, 21, 45)
            usual = net(x)
            ours = _Units(net, library)(net.conv_first(x).half().to("mps")).float().cpu()
            size = float(usual.abs().mean())
            return library if float((ours - usual).abs().max()) < 0.01 * size + 0.002 else None
    except (RuntimeError, TypeError, AttributeError, ValueError, SyntaxError):
        return None


class RRDBNet(nn.Module):
    """4x upscaler (scale=4), or 2x (scale=2: the picture is folded into 4 smaller ones
    first, as the x2plus model expects). Input and output: RGB, 0..1."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            x = F.pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        if UNITS and _metal_inference(self, feat) and feat.shape[3] >= UNIT_TILE:
            library = _unit_kernels()
            if library is not None:
                units = self.__dict__.get("_units")
                if units is None:
                    units = self.__dict__["_units"] = _Units(self, library)
                try:
                    return units(feat)
                except RuntimeError:        # no memory for the buffers: the usual way needs less
                    torch.mps.empty_cache()
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class Light(nn.Module):
    """The lighter upscaler of Faster mode: realesr-general-x4v3 from the Real-ESRGAN project (its SRVGGNetCompact).
    33 plain convolutions at the video's own size, then the pixels of the larger picture, added to the video's.
    It was made for 4x. For 2x the last layer makes the average of each 2x2 pixels itself: less work, and in
    tests closer to real footage than shrinking the 4x picture."""

    def __init__(self, scale=4):
        super().__init__()
        self.scale = scale
        self.first, self.bend = nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)
        self.middle = nn.ModuleList(nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)) for _ in range(32))
        self.last = nn.Conv2d(64, 3 * scale * scale, 3, 1, 1)
        self.units = None

    def start(self, x):
        return self.bend(self.first(x))

    def inside(self, features):
        if UNITS and _metal_inference(self, features) and _light_kernels() is not None:
            if self.units is None:
                self.units = _LightUnits(self, _light_kernels())
            return self.units(features)
        for layer in self.middle:
            features = layer(features)
        return features

    def finish(self, x, features):
        return F.pixel_shuffle(self.last(features), self.scale) + F.interpolate(x, scale_factor=self.scale, mode="nearest")

    def forward(self, x):
        return self.finish(x, self.inside(self.start(x)))


class _LightUnits:
    """Light's middle on the matrix units, like _Units."""

    def __init__(self, net, library):
        self.library = library
        self.layers = [(conv.weight.detach().permute(2, 3, 0, 1).flatten(0, 1).contiguous().half().to("mps"),
                        conv.bias.detach().half().contiguous().to("mps"), bend.weight.detach().half().contiguous().to("mps"))
                       for conv, bend in net.middle]

    def __call__(self, features):
        h, w = features.shape[2:]
        x = features.new_zeros((h + 2, w + 2, 64))
        x[1:-1, 1:-1] = features[0].permute(1, 2, 0)
        y = torch.zeros_like(x)
        groups = h * ((w + UNIT_TILE - 1) // UNIT_TILE)
        for weight, bias, slope in self.layers:
            self.library.slope(x, weight, bias, y, slope, w, h, 0, threads=groups * 32, group_size=32)
            x, y = y, x
        return x[1:-1, 1:-1].permute(2, 0, 1)[None].contiguous()


@lru_cache(maxsize=1)
def _light_kernels():
    """The kernels if they make the same numbers as the usual way, or None."""
    library = _unit_kernels()
    if library is None:
        return None
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(2)
            net = Light().eval()
            del net.middle[3:]
            x = torch.randn(1, 64, 21, 45)
            usual = net.inside(x)
            ours = _LightUnits(net, library)(x.half().to("mps")).float().cpu()
            return library if float((ours - usual).abs().max()) < 0.01 * float(usual.abs().mean()) + 0.002 else None
    except (RuntimeError, TypeError, AttributeError, ValueError):
        return None


def load_light(path, scale=4):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    names = {"body.0": "first", "body.1": "bend", "body.66": "last"}
    names.update({f"body.{2 + 2 * i + k}": f"middle.{i}.{k}" for i in range(32) for k in range(2)})
    state = {f"{names[key.rpartition('.')[0]]}.{key.rpartition('.')[2]}": value.float() for key, value in state.items()}
    if scale == 2:
        for key in ("last.weight", "last.bias"):        # 3 colours x 4 rows x 4 columns, averaged in twos
            v = state[key]
            state[key] = v.reshape(3, 2, 2, 2, 2, *v.shape[1:]).mean((2, 4)).flatten(0, 2)
    net = Light(scale)
    net.load_state_dict(state, strict=True)
    return net.eval()


def load_x4plus(path, scale=4, *, mapped=False):
    net = RRDBNet(scale=scale)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=mapped)
    except (OSError, RuntimeError, ValueError):
        if not mapped:
            raise
        # Legacy checkpoints or volumes may not support memory mapping.
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    net.load_state_dict(state, strict=True, assign=mapped)
    return net.eval()
