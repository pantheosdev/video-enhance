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
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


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
