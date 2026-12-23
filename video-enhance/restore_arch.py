"""Network definitions for the cleanup step, copied for inference only.

SCUNet: https://github.com/cszn/SCUNet (Apache License 2.0, Kai Zhang et al.)
SRVGGNetCompact: https://github.com/xinntao/Real-ESRGAN (BSD 3-Clause, Xintao Wang et al.)
Changes: removed training-only imports (thop, timm, basicsr registry); DropPath replaced by Identity.
"""
# -*- coding: utf-8 -*-

import re
import subprocess
from functools import lru_cache

import torch
import torch.nn as nn
import numpy as np
from einops import rearrange 
from einops.layers.torch import Rearrange


def _reuse_temporaries(module, x):
    # Only the single-frame Apple GPU half-precision path was benchmarked.
    # Training, full-precision retries and other backends keep their old path.
    return (x.device.type == "mps" and x.dtype == torch.float16 and x.shape[0] == 1
            and not module.training and not torch.is_grad_enabled())


@lru_cache(maxsize=1)
def _score_kernel():
    """Combine score scaling, positional bias and shifted-window masking."""
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        library = torch.mps.compile_shader("""
            #include <metal_stdlib>
            using namespace metal;
            #pragma clang fp contract(off)
            // Map 8x8 window order to image order, applying the cyclic
            // shift during the copy. Each index moves four FP16 channels.
            kernel void reorder(device const half4 *src, device half4 *dst,
                                constant uint& h, constant uint& w, constant uint& groups,
                                constant uint& shift, constant uint& reverse,
                                uint i [[thread_position_in_grid]]) {
                uint pixel = i / groups;
                uint window = pixel / 64;
                uint row = (window / (w / 8)) * 8 + (pixel / 8 % 8) + shift;
                uint col = (window % (w / 8)) * 8 + pixel % 8 + shift;
                uint j = ((row % h) * w + col % w) * groups + i % groups;
                if (reverse) dst[j] = src[i];
                else dst[i] = src[j];
            }
            kernel void score(device half *scores, device const half *bias,
                              constant uint& windows, constant uint& shiftedWidth,
                              uint i [[thread_position_in_grid]]) {
                // Each head has one 64 x 64 bias table shared by all windows.
                uint window = i / 4096;
                uint head = window / windows;
                uint pair = i % 4096;
                if (shiftedWidth) {
                    uint pos = window % windows;
                    // Row-major 8 x 8 tokens. Bits 5 and 2 select the lower
                    // and right halves. Only boundary windows wrap around.
                    uint different = (pair / 64) ^ (pair % 64);
                    if ((pos >= windows - shiftedWidth && (different & 32)) ||
                        (pos % shiftedWidth == shiftedWidth - 1 && (different & 4))) {
                        scores[i] = -INFINITY;
                        return;
                    }
                }
                // 1/sqrt(32), rounded to half before adding the bias.
                half scaled = half(float(scores[i]) * 0.1767766952966369f);
                scores[i] = scaled + bias[head * 4096 + pair];
            }
        """)
        # Test the rounding on this PyTorch build with two distinct heads.
        x = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.float16)
        x[~torch.isfinite(x)] = 0
        x = x.view(2, 8, 64, 64).to("mps")
        bias = x[:, 0].contiguous()
        y = x.clone()
        library.score(y, bias, 8, 0)
        if not torch.equal(y, x * (32 ** -0.5) + bias[:, None]):
            return None
        # Check both mappings against the framework, including row wrap.
        img = torch.arange(16 * 24 * 8).half().view(1, 16, 24, 8).to("mps")
        expected = _split_windows(img, 8, 4)
        tiles = torch.empty_like(expected)
        restored = torch.empty_like(img)
        library.reorder(img, tiles, 16, 24, 2, 4, 0, threads=img.numel() // 4)
        library.reorder(tiles, restored, 16, 24, 2, 4, 1, threads=img.numel() // 4)
        if torch.equal(tiles, expected) and torch.equal(restored, img):
            return library
    except (RuntimeError, TypeError, AttributeError, SyntaxError):      # SyntaxError: this macOS can't build it
        pass
    return None


# Faster mode: the graphics chip's own attention routine. It rounds differently, by a few
# thousandths of a brightness level inside the network, so it is used only when asked for.
MIRROR = True
FAST_ATTENTION = False


def _fast_attention(module, q, k, v, bias, h_windows, w_windows, shift):
    """Window attention in one call. Shifted windows on the last row and column see pixels
    from the far edge, so those few windows are redone with the usual mask."""
    heads, b, windows = q.shape[:3]
    output = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(heads, b, windows, 64, 64))
    if shift:
        # Kept between frames: copying the list over makes the chip finish everything else first
        key = h_windows, w_windows, shift, q.device
        if module.__dict__.get("_edge", (None,))[0] != key:
            edge = [*range((h_windows - 1) * w_windows, windows),
                    *range(w_windows - 1, (h_windows - 1) * w_windows, w_windows)]
            edge = torch.tensor(edge, device=q.device)
            module.__dict__["_edge"] = key, edge, module.generate_mask(h_windows, w_windows, module.window_size, shift)[:, :, edge]
        edge, mask = module.__dict__["_edge"][1:]
        mask = bias.expand(heads, b, len(edge), 64, 64).masked_fill(mask, float("-inf"))
        output[:, :, edge] = nn.functional.scaled_dot_product_attention(q[:, :, edge], k[:, :, edge], v[:, :, edge],
                                                                        attn_mask=mask)
    return output


def _split_windows(x, size, shift):
    if shift:
        x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
    return rearrange(x, 'b (h p) (w q) c -> b (h w) (p q) c', p=size, q=size)


class WMSA(nn.Module):
    """ Self-attention module in Swin Transformer
    """

    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super(WMSA, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim 
        self.scale = self.head_dim ** -0.5
        self.n_heads = input_dim//head_dim
        self.window_size = window_size
        self.type=type
        self.embedding_layer = nn.Linear(self.input_dim, 3*self.input_dim, bias=True)

        # TODO recover
        # self.relative_position_params = nn.Parameter(torch.zeros(self.n_heads, 2 * window_size - 1, 2 * window_size -1))
        self.relative_position_params = nn.Parameter(torch.zeros((2 * window_size - 1)*(2 * window_size -1), self.n_heads))

        self.linear = nn.Linear(self.input_dim, self.output_dim)

        nn.init.trunc_normal_(self.relative_position_params, std=.02)
        self.relative_position_params = torch.nn.Parameter(self.relative_position_params.view(2*window_size-1, 2*window_size-1, self.n_heads).transpose(1,2).transpose(0,1))

    def generate_mask(self, h, w, p, shift):
        """ generating the mask of SW-MSA
        Args:
            shift: shift parameters in CyclicShift.
        Returns:
            attn_mask: should be (1 1 w p p),
        """
        # supporting sqaure.
        attn_mask = torch.zeros(h, w, p, p, p, p, dtype=torch.bool, device=self.relative_position_params.device)
        if self.type == 'W':
            return attn_mask

        s = p - shift
        attn_mask[-1, :, :s, :, s:, :] = True
        attn_mask[-1, :, s:, :, :s, :] = True
        attn_mask[:, -1, :, :s, :, s:] = True
        attn_mask[:, -1, :, s:, :, :s] = True
        attn_mask = rearrange(attn_mask, 'w1 w2 p1 p2 p3 p4 -> 1 1 (w1 w2) (p1 p2) (p3 p4)')
        return attn_mask

    def forward(self, x):
        """ Forward pass of Window Multi-head Self-attention module.
        Args:
            x: input tensor with shape of [b h w c];
            attn_mask: attention mask, fill -inf where the value is True; 
        Returns:
            output: tensor shape [b h w c]
        """
        _, h, w, channels = x.shape
        size = self.window_size
        shift = size // 2 if self.type != "W" else 0
        h_windows, w_windows = h // size, w // size
        reuse = _reuse_temporaries(self, x)
        library = (_score_kernel() if reuse and x.device.type == "mps" and x.dtype == torch.float16
                   and size == 8 and self.head_dim == 32 else None)
        reorder = (library is not None and x.is_contiguous() and x.storage_offset() % 4 == 0
                   and h % 8 == w % 8 == channels % 4 == 0 and x.numel() < 2**32
                   and self.output_dim == channels)
        if reorder:
            tiles = x.new_empty((1, h_windows * w_windows, 64, channels))
            library.reorder(x, tiles, h, w, channels // 4, shift, 0, threads=x.numel() // 4)
            x = tiles
        else:
            x = _split_windows(x, size, shift)
        qkv = self.embedding_layer(x)
        q, k, v = rearrange(qkv, 'b nw np (threeh c) -> threeh b nw np c', c=self.head_dim).chunk(3, dim=0)
        bias = self.relative_embedding()[:, None, None]
        if FAST_ATTENTION and library is not None:
            output = _fast_attention(self, q, k, v, bias, h_windows, w_windows, shift)
            sim = None
        else:
            sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k)
        fused = (sim is not None and library is not None and sim.is_contiguous() and bias.is_contiguous()
                 and sim.dtype == bias.dtype == torch.float16 and sim.numel() < 2**32)
        if fused:
            library.score(sim, bias, h_windows * w_windows, w_windows if shift else 0)
        elif sim is None:
            pass
        elif reuse:
            # Keep the two rounding steps and only write to the fresh scores.
            sim.mul_(self.scale).add_(bias)
        else:
            sim = sim * self.scale + bias
        # Using Attn Mask to distinguish different subwindows.
        if sim is not None and not fused and self.type != 'W':
            attn_mask = self.generate_mask(h_windows, w_windows, self.window_size, shift=self.window_size//2)
            sim = sim.masked_fill_(attn_mask, float("-inf"))

        if sim is not None:
            probs = nn.functional.softmax(sim, dim=-1)
            output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)
        if reorder and output.dtype == x.dtype and output.is_contiguous() and output.storage_offset() % 4 == 0:
            image = output.new_empty((1, h, w, channels))
            library.reorder(output, image, h, w, channels // 4, shift, 1, threads=output.numel() // 4)
            return image
        output = rearrange(output, 'b (h w) (p q) c -> b (h p) (w q) c', h=h_windows, p=size)
        if shift:
            output = torch.roll(output, shifts=(shift, shift), dims=(1, 2))
        return output

    def relative_embedding(self):
        # Inference weights and window geometry are fixed across all frames.
        if not self.training and not torch.is_grad_enabled():
            if not hasattr(self, "_relative_bias"):
                self.register_buffer("_relative_bias", self._compute_bias(), persistent=False)
            return self._relative_bias
        return self._compute_bias()

    def _compute_bias(self):
        cord = torch.tensor(np.array([[i, j] for i in range(self.window_size) for j in range(self.window_size)]))
        relation = cord[:, None, :] - cord[None, :, :] + self.window_size -1
        # negative is allowed
        return self.relative_position_params[:, relation[:,:,0].long(), relation[:,:,1].long()]


class Block(nn.Module):
    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        """ SwinTransformer Block
        """
        super(Block, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ['W', 'SW']
        self.type = type
        if input_resolution <= window_size:
            self.type = 'W'

        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = nn.Identity()  # inference only
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, x):
        if _reuse_temporaries(self, x):
            x = self.drop_path(self.msa(self.ln1(x))).add_(x)
            return self.drop_path(self.mlp(self.ln2(x))).add_(x)
        x = x + self.drop_path(self.msa(self.ln1(x)))
        x = x + self.drop_path(self.mlp(self.ln2(x)))
        return x


class ConvTransBlock(nn.Module):
    def __init__(self, conv_dim, trans_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        """ SwinTransformer and Conv Block
        """
        super(ConvTransBlock, self).__init__()
        self.conv_dim = conv_dim
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.window_size = window_size
        self.drop_path = drop_path
        self.type = type
        self.input_resolution = input_resolution

        assert self.type in ['W', 'SW']
        if self.input_resolution <= self.window_size:
            self.type = 'W'

        self.trans_block = Block(self.trans_dim, self.trans_dim, self.head_dim, self.window_size, self.drop_path, self.type, self.input_resolution)
        self.conv1_1 = nn.Conv2d(self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)

        self.conv_block = nn.Sequential(
                nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False),
                nn.ReLU(True),
                nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False)
                )

    def forward(self, x):
        deep = DEEP and self.trans_dim in DEEP_SIZES
        if (ONE_PASS and self.conv_dim == self.trans_dim and (deep or self.trans_dim in ONE_PASS_SIZES) and _reuse_temporaries(self, x)
                and x.is_contiguous(memory_format=torch.channels_last) and x.storage_offset() % 4 == 0
                and x.shape[2] % 8 == x.shape[3] % 8 == 0):
            library = _deep_kernels() if deep else _window_kernels() if WINDOWS else None
            if library is not None:
                return (_by_layer if deep else _by_window)(library, self, x)
            library = None if deep else _block_kernels()
            if library is not None:
                return _one_pass(library, self, x)
        features = self.conv1_1(x)
        conv_x, trans_x = torch.split(features, (self.conv_dim, self.trans_dim), dim=1)
        if _reuse_temporaries(self, x):
            # These disjoint views share the projection output. Refill each
            # half after its last read instead of allocating a concatenation.
            conv_x.add_(self.conv_block(conv_x))
            tokens = trans_x.permute(0, 2, 3, 1).contiguous()
            trans_x.copy_(self.trans_block(tokens).permute(0, 3, 1, 2))
            return self.conv1_2(features).add_(x)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = Rearrange('b c h w -> b h w c')(trans_x)
        trans_x = self.trans_block(trans_x)
        trans_x = Rearrange('b h w c -> b c h w')(trans_x)
        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
        x = x + res

        return x


# Faster mode, one pass: a whole ConvTransBlock normally goes through memory about fifteen times.
# Here one Metal kernel does everything before the attention and one everything after it; the
# attention and the 3x3 convolutions stay the framework's own. Inputs are channels-last.
ONE_PASS = False
ONE_PASS_SIZES = (32, 64)       # channels of each half of the block; at 128 it was three times slower

_BLOCK_SOURCE = """
#include <metal_stdlib>
using namespace metal;
// Fast maths may assume there are no NaNs. A broken frame has to stay visible: it is redone in full.
#pragma METAL fp math_mode(relaxed)

// G is a quarter of the channels: numbers move in fours, weights as 4x4 blocks.
template<int G> inline half4 row(constant half4x4 *w, thread const half4 *v, half4 s) {
    for (int k = 0; k < G; k++) s += w[k] * v[k];
    return s;
}
inline half4 gelu(half4 v) {
    float4 x = float4(v), z = abs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
    float4 e = 1.0f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f
               + t * 1.061405429f)))) * exp(-z * z);
    return half4(0.5f * x * (1.0f + copysign(e, x)));
}
template<int G> inline void layernorm(thread const half4 *r, thread half4 *v, constant half4 *ln) {
    float mean = 0, var = 0;
    for (int k = 0; k < G; k++) mean += dot(float4(r[k]), float4(1));
    mean /= 4 * G;
    for (int k = 0; k < G; k++) { float4 d = float4(r[k]) - mean; var += dot(d, d); }
    float q = rsqrt(var / (4 * G) + 1e-5f);
    for (int k = 0; k < G; k++) v[k] = half4((float4(r[k]) - mean) * q * float4(ln[k]) + float4(ln[G + k]));
}
// Where pixel i of the picture sits in the list of (shifted) 8x8 windows.
inline uint place(uint i, uint h, uint w, uint shift) {
    uint r = (i / w + h - shift) % h, c = (i % w + w - shift) % w;
    return ((r / 8) * (w / 8) + c / 8) * 64 + (r % 8) * 8 + c % 8;
}
// 1x1 convolution, split in two, layernorm and the query, key and value of the second half.
template<int G> kernel void before(device const half4 *x, device half4 *a, device half4 *t, device half4 *q,
        constant half4x4 *conv, constant half4 *ln, constant half4x4 *qkv,
        constant uint& h, constant uint& w, constant uint& shift, uint i [[thread_position_in_grid]]) {
    half4 v[2 * G], u[G], n[G];
    for (int k = 0; k < 2 * G; k++) v[k] = x[i * 2 * G + k];
    constant half4 *b = (constant half4 *)(conv + 4 * G * G);
    for (int j = 0; j < G; j++) a[i * G + j] = row<2 * G>(conv + j * 2 * G, v, b[j]);
    for (int j = 0; j < G; j++) t[i * G + j] = u[j] = row<2 * G>(conv + (G + j) * 2 * G, v, b[G + j]);
    layernorm<G>(u, n, ln);
    uint p = place(i, h, w, shift), N = h * w;
    b = (constant half4 *)(qkv + 3 * G * G);
    for (int j = 0; j < 3 * G; j++) q[((j / 8) * N + p) * 8 + j % 8] = row<G>(qkv + j * G, n, b[j]);
}
// Attention's last layer, layernorm, the two-layer network, joining both halves, 1x1 convolution.
template<int G> kernel void after(device const half4 *o, device const half4 *t, device const half4 *a,
        device const half4 *y, device const half4 *x, device half4 *out,
        constant half4x4 *last, constant half4 *ln, constant half4x4 *up, constant half4x4 *down,
        constant half4x4 *conv, constant uint& h, constant uint& w, constant uint& shift,
        uint i [[thread_position_in_grid]]) {
    half4 u[G], r[G], n[2 * G], z[G];
    uint p = place(i, h, w, shift), N = h * w;
    for (int j = 0; j < G; j++) u[j] = o[((j / 8) * N + p) * 8 + j % 8];
    constant half4 *b = (constant half4 *)(last + G * G);
    for (int j = 0; j < G; j++) r[j] = row<G>(last + j * G, u, b[j]) + t[i * G + j];
    layernorm<G>(r, u, ln);
    b = (constant half4 *)(down + 4 * G * G);
    for (int k = 0; k < G; k++) z[k] = b[k];
    b = (constant half4 *)(up + 4 * G * G);
    for (int j = 0; j < 4 * G; j++) {
        half4 g = gelu(row<G>(up + j * G, u, b[j]));
        for (int k = 0; k < G; k++) z[k] += down[j * G + k] * g;
    }
    for (int k = 0; k < G; k++) { n[k] = a[i * G + k] + y[i * G + k]; n[G + k] = z[k] + r[k]; }
    b = (constant half4 *)(conv + 4 * G * G);
    for (int j = 0; j < 2 * G; j++) out[i * 2 * G + j] = row<2 * G>(conv + j * 2 * G, n, b[j]) + x[i * 2 * G + j];
}
#define SIZE(C) \\
template [[host_name("before" #C)]] kernel void before<C / 4>(device const half4 *, device half4 *, device half4 *, \\
    device half4 *, constant half4x4 *, constant half4 *, constant half4x4 *, constant uint&, constant uint&, constant uint&, uint); \\
template [[host_name("after" #C)]] kernel void after<C / 4>(device const half4 *, device const half4 *, device const half4 *, \\
    device const half4 *, device const half4 *, device half4 *, constant half4x4 *, constant half4 *, constant half4x4 *, \\
    constant half4x4 *, constant half4x4 *, constant uint&, constant uint&, constant uint&, uint);
SIZE(32) SIZE(64)
"""


def _pack(layer, by_input=False):
    """A layer's weights as 4x4 blocks, column by column, then its bias."""
    out, inp = layer.weight.shape[:2]
    blocks = layer.weight.detach().reshape(out // 4, 4, inp // 4, 4)
    blocks = blocks.permute((2, 0, 3, 1) if by_input else (0, 2, 3, 1)).contiguous()
    return torch.cat((blocks.flatten(), layer.bias.detach()))


def _one_pass(library, block, x):
    channels = block.trans_dim
    h, w = x.shape[2:]
    body, attention = block.trans_block, block.trans_block.msa
    packed = block.__dict__.get("_packed")
    if packed is None:
        def norm(layer):
            return torch.cat((layer.weight.detach(), layer.bias.detach()))
        packed = block.__dict__["_packed"] = (
            (_pack(block.conv1_1), norm(body.ln1), _pack(attention.embedding_layer)),
            (_pack(attention.linear), norm(body.ln2), _pack(body.mlp[0]), _pack(body.mlp[2], True), _pack(block.conv1_2)))
    shift = 0 if attention.type == "W" else 4
    heads, windows = channels // 32, h * w // 64
    a = torch.empty((1, channels, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    t = x.new_empty((1, h, w, channels))
    q = x.new_empty((3 * heads, 1, windows, 64, 32))
    getattr(library, f"before{channels}")(x, a, t, q, *packed[0], h, w, shift, threads=h * w)
    o = _fast_attention(attention, *q.chunk(3, dim=0), attention.relative_embedding()[:, None, None], h // 8, w // 8, shift)
    y = block.conv_block(a).contiguous(memory_format=torch.channels_last)
    out = torch.empty_like(x, memory_format=torch.channels_last)
    getattr(library, f"after{channels}")(o.contiguous(), t, a, y, x, out, *packed[1], h, w, shift, threads=h * w)
    return out


def _checked_kernels(source, run, sizes=None):
    """The kernels, or None if this Mac or PyTorch can't build them or gives other results than the usual way."""
    if not hasattr(torch.mps, "compile_shader") or _score_kernel() is None:
        return None
    try:
        library = torch.mps.compile_shader(source)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(1)
            for size in sizes or ONE_PASS_SIZES:
                for kind in ("W", "SW"):
                    block = ConvTransBlock(size, size, 32, 8, 0.0, kind, 256).eval()
                    x = torch.randn(1, 2 * size, 24, 40)
                    usual = block(x)
                    ours = run(library, block.half().to("mps", memory_format=torch.channels_last),
                               x.half().to("mps").contiguous(memory_format=torch.channels_last)).float().cpu()
                    if not float((ours - usual).abs().max()) < 0.02:
                        return None
        return library
    except (RuntimeError, TypeError, AttributeError, ValueError, SyntaxError):
        return None


@lru_cache(maxsize=1)
def _block_kernels():
    return _checked_kernels(_BLOCK_SOURCE, _one_pass)


# Faster mode, by windows: chips from the M5 on have matrix units inside the graphics cores. One
# kernel takes an 8x8 window through the first convolution and the whole attention in the chip's
# local memory, a second one does everything after the 3x3 convolutions. Tiles of 16 pixels were
# fastest. At 128 channels and more the framework already uses these units and was quicker.
WINDOWS = False

_WINDOW_SOURCE = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// As above: a broken frame has to stay visible.
#pragma METAL fp math_mode(relaxed)
#define LOCAL_BARRIER simdgroup_barrier(mem_flags::mem_threadgroup)
constant int N = 16;                                    // pixels per tile, one SIMD group

// left (N rows of I) times right, on the matrix units. f(row, column, value) gets every result.
template<int I, int O, bool Turned, typename L, typename R, typename F>
inline void multiply(L left, R right, F f) {
    constexpr auto d = matmul2d_descriptor(N, O, I, false, Turned, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroup> op;
    typedef extents<int, Turned ? I : O, Turned ? O : I> Shape;
    tensor<remove_pointer_t<L>, extents<int, I, N>, tensor_inline> a(left, extents<int, I, N>());
    tensor<remove_pointer_t<R>, Shape, tensor_inline> b(right, Shape());
    auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    op.run(a, b, c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); i++)
        if (c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            f(at[1], at[0], c[i]);
        }
}
// A layer of the network: weights as the framework stores them.
template<int I, int O, typename L, typename F> inline void layer(L left, device half *weight, F f) {
    multiply<I, O, true>(left, weight, f);
}
inline half gelu(half v) {
    float x = v, z = abs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
    float e = 1.0f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f
              + t * 1.061405429f)))) * exp(-z * z);
    return half(0.5f * x * (1.0f + copysign(e, x)));
}
inline void layernorm(threadgroup half4 *r, threadgroup half4 *v, device half4 *ln, int groups) {
    float mean = 0, var = 0;
    for (int k = 0; k < groups; k++) mean += dot(float4(r[k]), float4(1));
    mean /= 4 * groups;
    for (int k = 0; k < groups; k++) { float4 d = float4(r[k]) - mean; var += dot(d, d); }
    float q = rsqrt(var / (4 * groups) + 1e-5f);
    for (int k = 0; k < groups; k++) v[k] = half4((float4(r[k]) - mean) * q * float4(ln[k]) + float4(ln[groups + k]));
}
template<int C> kernel void window(device half *x, device half *a, device half *out,
        device half *conv, device half *convBias, device half *ln, device half *qkv, device half *qkvBias,
        device half *position, device half *last, device half *lastBias,
        constant uint& h, constant uint& w, constant uint& shift,
        uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup half t[64 * C], n[64 * C], q[64 * 32], k[64 * 32], v[64 * 32], m[N * (2 * C > 64 ? 2 * C : 64)];
    const uint wy = g / (w / 8), wx = g % (w / 8);
    const bool lastRow = shift && wy == h / 8 - 1, lastColumn = shift && wx == w / 8 - 1;
    auto pixel = [&](uint p) { return ((wy * 8 + p / 8 + shift) % h) * w + (wx * 8 + p % 8 + shift) % w; };

    for (int s = 0; s < 64; s += N) {                   // 1x1 convolution, split in two
        const uint p = l / 2, part = (l & 1) * (C / 4);
        device half4 *from = (device half4 *)(x + pixel(s + p) * 2 * C) + part;
        threadgroup half4 *to = (threadgroup half4 *)(m + p * 2 * C) + part;
        for (int z = 0; z < C / 4; z++) to[z] = from[z];
        LOCAL_BARRIER;
        layer<2 * C, 2 * C>(&m[0], conv, [&](int p, int c, half z) {
            z += convBias[c];
            if (c < C) a[pixel(s + p) * C + c] = z; else t[(s + p) * C + c - C] = z;
        });
        LOCAL_BARRIER;
    }
    for (uint p = l; p < 64; p += 32)
        layernorm((threadgroup half4 *)(t + p * C), (threadgroup half4 *)(n + p * C), (device half4 *)ln, C / 4);
    LOCAL_BARRIER;
    for (int e = 0; e < C / 32; e++) {                  // attention, one head at a time
        for (int s = 0; s < 64; s += N)
            layer<C, 96>(&n[s * C], qkv + e * 96 * C, [&](int p, int c, half z) {
                z += qkvBias[e * 96 + c];
                if (c < 32) q[(s + p) * 32 + c] = z;
                else if (c < 64) k[(s + p) * 32 + c - 32] = z;
                else v[(s + p) * 32 + c - 64] = z;
            });
        LOCAL_BARRIER;
        device half4 *bias = (device half4 *)(position + e * 4096);
        for (int s = 0; s < 64; s += N) {
            multiply<32, 64, true>(&q[s * 32], &k[0], [&](int p, int c, half z) { m[p * 64 + c] = z; });
            LOCAL_BARRIER;
            // Softmax. Two threads share a row. In a shifted window on the edge, pixels from the far side don't count.
            const uint row = l / 2, part = (l & 1) * 8, i = s + row;
            threadgroup half4 *score = (threadgroup half4 *)(m + row * 64) + part;
            float4 z[8];
            float top = -INFINITY, sum = 0;
            for (uint j = 0; j < 8; j++) {
                z[j] = float4(score[j]) * 0.1767766952966369f + float4(bias[i * 16 + part + j]);
                uint4 different = (i ^ ((part + j) * 4)) ^ uint4(0, 1, 2, 3);
                bool4 far = (lastRow & bool4(different & 32)) | (lastColumn & bool4(different & 4));
                z[j] = select(z[j], float4(-INFINITY), far);
                top = max(top, max(max(z[j].x, z[j].y), max(z[j].z, z[j].w)));
            }
            top = max(top, simd_shuffle_xor(top, 1));
            for (uint j = 0; j < 8; j++) { z[j] = exp(z[j] - top); sum += dot(z[j], float4(1)); }
            sum = 1 / (sum + simd_shuffle_xor(sum, 1));
            for (uint j = 0; j < 8; j++) score[j] = half4(z[j] * sum);
            LOCAL_BARRIER;
            threadgroup half *mixed = q + s * 32;       // these rows of q have been used
            multiply<64, 32, false>(&m[0], &v[0], [&](int p, int c, half z) { mixed[p * 32 + c] = z; });
            LOCAL_BARRIER;
            layer<32, C>(mixed, last + e * 32 * C, [&](int p, int c, half z) {
                t[(s + p) * C + c] += z + (e ? half(0) : lastBias[c]);
            });
            LOCAL_BARRIER;
        }
    }
    for (uint p = l; p < 64; p += 32) {
        device half4 *to = (device half4 *)(out + pixel(p) * C);
        threadgroup half4 *from = (threadgroup half4 *)(t + p * C);
        for (int z = 0; z < C / 4; z++) to[z] = from[z];
    }
}
// Layernorm, the two-layer network, joining both halves, 1x1 convolution.
template<int C> kernel void join(device half *a, device half *y, device half *r, device half *x, device half *out,
        device half *ln, device half *up, device half *upBias, device half *down, device half *downBias,
        device half *conv, device half *convBias,
        uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup half m[N * 4 * C], t[N * C], n[N * C];
    const uint first = g * N, i = first + l;
    threadgroup half4 *own = (threadgroup half4 *)(t + l * C);
    if (l < N) {
        device half4 *from = (device half4 *)(r + i * C);
        for (int k = 0; k < C / 4; k++) own[k] = from[k];
        layernorm(own, (threadgroup half4 *)(n + l * C), (device half4 *)ln, C / 4);
    }
    LOCAL_BARRIER;
    layer<C, 4 * C>(&n[0], up, [&](int p, int c, half z) { m[p * 4 * C + c] = gelu(z + upBias[c]); });
    LOCAL_BARRIER;
    layer<4 * C, C>(&m[0], down, [&](int p, int c, half z) { t[p * C + c] += z + downBias[c]; });
    LOCAL_BARRIER;
    if (l < N) {
        threadgroup half4 *to = (threadgroup half4 *)(m + l * 2 * C);
        device half4 *one = (device half4 *)(a + i * C), *two = (device half4 *)(y + i * C);
        for (int k = 0; k < C / 4; k++) { to[k] = one[k] + two[k]; to[C / 4 + k] = own[k]; }
    }
    LOCAL_BARRIER;
    layer<2 * C, 2 * C>(&m[0], conv, [&](int p, int c, half z) {
        const uint o = (first + p) * 2 * C + c;
        out[o] = z + convBias[c] + x[o];
    });
}
typedef device half *D;
#define SIZE(C) \\
template [[host_name("window" #C)]] kernel void window<C>(D, D, D, D, D, D, D, D, D, D, D, \\
    constant uint&, constant uint&, constant uint&, uint, uint); \\
template [[host_name("join" #C)]] kernel void join<C>(D, D, D, D, D, D, D, D, D, D, D, D, uint, uint);
SIZE(32) SIZE(64)
"""


def _by_window(library, block, x):
    channels = block.trans_dim
    h, w = x.shape[2:]
    body, attention = block.trans_block, block.trans_block.msa
    ready = block.__dict__.get("_window_weights")
    if ready is None:
        heads = channels // 32

        def weight(layer):
            return layer.weight.detach().flatten(1).contiguous()

        def norm(layer):
            return torch.cat((layer.weight.detach(), layer.bias.detach()))

        def by_head(v):         # query, key and value of a head together
            return v.detach().reshape(3, heads, 32, *v.shape[1:]).transpose(0, 1).contiguous()
        qkv, last = attention.embedding_layer, attention.linear
        ready = block.__dict__["_window_weights"] = (
            (weight(block.conv1_1), block.conv1_1.bias.detach(), norm(body.ln1), by_head(qkv.weight), by_head(qkv.bias),
             attention.relative_embedding().contiguous(),
             last.weight.detach().reshape(channels, heads, 32).transpose(0, 1).contiguous(), last.bias.detach()),
            (norm(body.ln2), weight(body.mlp[0]), body.mlp[0].bias.detach(), weight(body.mlp[2]), body.mlp[2].bias.detach(),
             weight(block.conv1_2), block.conv1_2.bias.detach()))

    def picture(c):
        return torch.empty((1, c, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    a, r, out = picture(channels), picture(channels), picture(2 * channels)
    # 32 threads take a window of 64 pixels, or a tile of 16
    getattr(library, f"window{channels}")(x, a, r, *ready[0], h, w, 0 if attention.type == "W" else 4,
                                          threads=h * w // 2, group_size=32)
    y = block.conv_block(a).contiguous(memory_format=torch.channels_last)
    getattr(library, f"join{channels}")(a, y, r, x, out, *ready[1], threads=h * w * 2, group_size=32)
    return out


# The same for the levels at 128 and 256 channels. They don't fit in the chip's local memory, so every
# product reads its values straight from the graphics memory, 32 pixels at a time.
DEEP = False
DEEP_SIZES = (128, 256)

_DEEP_SOURCE = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// As above: a broken frame has to stay visible.
#pragma METAL fp math_mode(relaxed)
#define LOCAL_BARRIER simdgroup_barrier(mem_flags::mem_threadgroup)
typedef device half *D;
constant int N = 32;                                    // pixels per tile, one SIMD group

// left (N rows of I) times right, O columns. S is the type the sums are kept in.
template<int I, int O, bool Turned, typename S, typename L, typename F> inline void multiply(L left, D right, F f) {
    constexpr auto d = matmul2d_descriptor(N, O, I, false, Turned, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroup> op;
    typedef extents<int, Turned ? I : O, Turned ? O : I> Shape;
    tensor<remove_pointer_t<L>, extents<int, I, N>, tensor_inline> a(left, extents<int, I, N>());
    tensor<device half, Shape, tensor_inline> b(right, Shape());
    auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), S>();
    op.run(a, b, c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); i++)
        if (c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            f(uint(at[1]), uint(at[0]), c[i]);
        }
}
inline half gelu(half v) {
    float x = v, z = abs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
    float e = 1.0f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f
              + t * 1.061405429f)))) * exp(-z * z);
    return half(0.5f * x * (1.0f + copysign(e, x)));
}
inline void layernorm(threadgroup half4 *r, threadgroup half4 *v, device half4 *ln, int groups) {
    float mean = 0, var = 0;
    for (int k = 0; k < groups; k++) mean += dot(float4(r[k]), float4(1));
    mean /= 4 * groups;
    for (int k = 0; k < groups; k++) { float4 d = float4(r[k]) - mean; var += dot(d, d); }
    float q = rsqrt(var / (4 * groups) + 1e-5f);
    for (int k = 0; k < groups; k++) v[k] = half4((float4(r[k]) - mean) * q * float4(ln[k]) + float4(ln[groups + k]));
}
// Where pixel i of the picture sits in the list of (shifted) 8x8 windows.
inline uint place(uint i, uint h, uint w, uint shift) {
    uint r = (i / w + h - shift) % h, c = (i % w + w - shift) % w;
    return ((r / 8) * (w / 8) + c / 8) * 64 + (r % 8) * 8 + c % 8;
}
enum { SPLIT, QUERIES, GELU, FINISH };
// One layer of the network, 64 of its results per group: the first half of the 1x1 convolution, the
// query, key and value (sorted by head and window), the wide layer, or the last 1x1 convolution.
template<int I, int END> kernel void layer(D in, D weight, D bias, D out, D before, constant uint &h, constant uint &w,
        constant uint &shift, constant uint &parts, uint g [[threadgroup_position_in_grid]]) {
    const uint first = g / parts * N, from = g % parts * 64, all = parts * 64;
    multiply<I, 64, true, float>(in + first * I, weight + from * I, [&](uint p, uint c, float v) {
        const uint i = first + p;
        c += from;
        v += bias[c];
        if (END == SPLIT) out[i * all + c] = half(v);
        else if (END == QUERIES) out[(c / 32 * h * w + place(i, h, w, shift)) * 32 + c % 32] = half(v);
        else if (END == GELU) out[i * all + c] = gelu(half(v));
        else out[i * all + c] = half(v + before[i * all + c]);
    });
}
// A layer of C values and its layernorm: the second half of the 1x1 convolution (Add: attention's last layer).
template<int I, int C, bool Add> kernel void normed(D in, D weight, D bias, D ln, D t, D n,
        uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup half r[N * C];
    const uint first = g * N, skip = Add ? 0 : C;
    for (int o = 0; o < C; o += 128)
        multiply<I, 128, true, float>(in + first * I, weight + (skip + o) * I, [&](uint p, uint c, float v) {
            const uint i = (first + p) * C + o + c;
            v += bias[skip + o + c];
            if (Add) v += t[i];
            t[i] = r[p * C + o + c] = half(v);
        });
    LOCAL_BARRIER;
    threadgroup half4 *own = (threadgroup half4 *)(r + l * C);
    layernorm(own, own, (device half4 *)ln, C / 4);
    device half4 *to = (device half4 *)(n + (first + l) * C);
    for (int k = 0; k < C / 4; k++) to[k] = own[k];
}
// Both halves side by side: a + y, and the narrow layer added to t.
template<int C> kernel void halves(D in, D weight, D bias, D out, D t, D a, D y,
        uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    const uint first = g * N, i = (first + l) * C;
    for (int o = 0; o < C; o += 128)
        multiply<4 * C, 128, true, float>(in + first * 4 * C, weight + o * 4 * C, [&](uint p, uint c, float v) {
            c += o;
            out[(first + p) * 2 * C + C + c] = half(v + bias[c] + t[(first + p) * C + c]);
        });
    device half4 *to = (device half4 *)(out + 2 * i), *one = (device half4 *)(a + i), *two = (device half4 *)(y + i);
    for (int k = 0; k < C / 4; k++) to[k] = one[k] + two[k];
}
// Attention: one head of one window.
template<int C> kernel void attend(D q, D out, D position, constant uint &h, constant uint &w, constant uint &shift,
        uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    constexpr uint heads = C / 32;
    const uint window = g / heads, e = g % heads, wy = window / (w / 8), wx = window % (w / 8);
    const bool lastRow = shift && wy == h / 8 - 1, lastColumn = shift && wx == w / 8 - 1;
    threadgroup half m[N * 64];
    D k = q + ((heads + e) * h * w + window * 64) * 32, v = q + ((2 * heads + e) * h * w + window * 64) * 32;
    q += (e * h * w + window * 64) * 32;
    device half4 *bias = (device half4 *)(position + e * 4096);
    for (uint s = 0; s < 64; s += N) {
        multiply<32, 64, true, half>(q + s * 32, k, [&](uint p, uint c, half z) { m[p * 64 + c] = z; });
        LOCAL_BARRIER;
        // Softmax, a row per thread. In a shifted window on the edge, pixels from the far side don't count.
        const uint i = s + l;
        threadgroup half4 *score = (threadgroup half4 *)(m + l * 64);
        float4 z[16];
        float top = -INFINITY, sum = 0;
        for (uint j = 0; j < 16; j++) {
            z[j] = float4(score[j]) * 0.1767766952966369f + float4(bias[i * 16 + j]);
            uint4 different = (i ^ (j * 4)) ^ uint4(0, 1, 2, 3);
            bool4 far = (lastRow & bool4(different & 32)) | (lastColumn & bool4(different & 4));
            z[j] = select(z[j], float4(-INFINITY), far);
            top = max(top, max(max(z[j].x, z[j].y), max(z[j].z, z[j].w)));
        }
        for (uint j = 0; j < 16; j++) { z[j] = exp(z[j] - top); sum += dot(z[j], float4(1)); }
        for (uint j = 0; j < 16; j++) score[j] = half4(z[j] / sum);
        LOCAL_BARRIER;
        multiply<64, 32, false, half>(&m[0], v, [&](uint p, uint c, half z) {
            const uint at = s + p;
            out[(((wy * 8 + at / 8 + shift) % h) * w + (wx * 8 + at % 8 + shift) % w) * C + e * 32 + c] = z;
        });
        LOCAL_BARRIER;
    }
}
#define LAYER(NAME, I, END) template [[host_name(NAME)]] kernel void layer<I, END>(D, D, D, D, D, \\
    constant uint &, constant uint &, constant uint &, constant uint &, uint);
#define SIZE(C) \\
LAYER("split" #C, 2 * C, SPLIT) LAYER("queries" #C, C, QUERIES) LAYER("wide" #C, C, GELU) LAYER("finish" #C, 2 * C, FINISH) \\
template [[host_name("second" #C)]] kernel void normed<2 * C, C, false>(D, D, D, D, D, D, uint, uint); \\
template [[host_name("mixed" #C)]] kernel void normed<C, C, true>(D, D, D, D, D, D, uint, uint); \\
template [[host_name("halves" #C)]] kernel void halves<C>(D, D, D, D, D, D, D, uint, uint); \\
template [[host_name("attend" #C)]] kernel void attend<C>(D, D, D, constant uint &, constant uint &, constant uint &, uint, uint);
SIZE(128) SIZE(256)
"""


def _by_layer(library, block, x):
    channels = block.trans_dim
    h, w = x.shape[2:]
    body, attention = block.trans_block, block.trans_block.msa
    ready = block.__dict__.get("_layer_weights")
    if ready is None:
        def layer(part):
            return part.weight.detach().flatten(1).contiguous(), part.bias.detach()

        def norm(part):
            return torch.cat((part.weight.detach(), part.bias.detach()))
        ready = block.__dict__["_layer_weights"] = (
            layer(block.conv1_1), norm(body.ln1), layer(attention.embedding_layer), attention.relative_embedding().contiguous(),
            layer(attention.linear), norm(body.ln2), layer(body.mlp[0]), layer(body.mlp[2]), layer(block.conv1_2))
    first, norm1, qkv, position, last, norm2, wide, narrow, final = ready
    shift, tiles, parts = 0 if attention.type == "W" else 4, h * w // 32, channels // 64

    def picture(c):
        return torch.empty((1, c, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)

    def run(name, *values, groups):
        getattr(library, f"{name}{channels}")(*values, threads=groups * 32, group_size=32)
    a, out = picture(channels), picture(2 * channels)
    t, n, o = (x.new_empty(h * w * channels) for _ in range(3))
    q, m, both = (x.new_empty(h * w * channels * k) for k in (3, 4, 2))
    run("split", x, *first, a, a, h, w, shift, parts, groups=tiles * parts)
    run("second", x, *first, norm1, t, n, groups=tiles)
    run("queries", n, *qkv, q, q, h, w, shift, 3 * parts, groups=tiles * 3 * parts)
    run("attend", q, o, position, h, w, shift, groups=h * w // 64 * (channels // 32))
    run("mixed", o, *last, norm2, t, n, groups=tiles)
    y = block.conv_block(a).contiguous(memory_format=torch.channels_last)
    run("wide", n, *wide, m, m, h, w, shift, 4 * parts, groups=tiles * 4 * parts)
    run("halves", m, *narrow, both, t, a, y, groups=tiles)
    run("finish", both, *final, out, x, h, w, shift, 2 * parts, groups=tiles * 2 * parts)
    return out


def _matrix_units():
    """Apple M5 or later."""
    try:
        name = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    except OSError:
        return False
    chip = re.match(r"Apple M(\d+)", name)
    return bool(chip) and int(chip[1]) >= 5


@lru_cache(maxsize=1)
def _window_kernels():
    return _checked_kernels(_WINDOW_SOURCE, _by_window) if _matrix_units() else None


@lru_cache(maxsize=1)
def _deep_kernels():
    return _checked_kernels(_DEEP_SOURCE, _by_layer, DEEP_SIZES) if _matrix_units() else None


class SCUNet(nn.Module):

    def __init__(self, in_nc=3, config=[2,2,2,2,2,2,2], dim=64, drop_path_rate=0.0, input_resolution=256):
        super(SCUNet, self).__init__()
        self.config = config
        self.dim = dim
        self.head_dim = 32
        self.window_size = 8

        # drop path rate for each layer
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(config))]

        self.m_head = [nn.Conv2d(in_nc, dim, 3, 1, 1, bias=False)]

        begin = 0
        self.m_down1 = [ConvTransBlock(dim//2, dim//2, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution) 
                      for i in range(config[0])] + \
                      [nn.Conv2d(dim, 2*dim, 2, 2, 0, bias=False)]

        begin += config[0]
        self.m_down2 = [ConvTransBlock(dim, dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//2)
                      for i in range(config[1])] + \
                      [nn.Conv2d(2*dim, 4*dim, 2, 2, 0, bias=False)]

        begin += config[1]
        self.m_down3 = [ConvTransBlock(2*dim, 2*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[2])] + \
                      [nn.Conv2d(4*dim, 8*dim, 2, 2, 0, bias=False)]

        begin += config[2]
        self.m_body = [ConvTransBlock(4*dim, 4*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//8)
                    for i in range(config[3])]

        begin += config[3]
        self.m_up3 = [nn.ConvTranspose2d(8*dim, 4*dim, 2, 2, 0, bias=False),] + \
                      [ConvTransBlock(2*dim, 2*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[4])]
                      
        begin += config[4]
        self.m_up2 = [nn.ConvTranspose2d(4*dim, 2*dim, 2, 2, 0, bias=False),] + \
                      [ConvTransBlock(dim, dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//2)
                      for i in range(config[5])]
                      
        begin += config[5]
        self.m_up1 = [nn.ConvTranspose2d(2*dim, dim, 2, 2, 0, bias=False),] + \
                    [ConvTransBlock(dim//2, dim//2, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution) 
                      for i in range(config[6])]

        self.m_tail = [nn.Conv2d(dim, in_nc, 3, 1, 1, bias=False)]

        self.m_head = nn.Sequential(*self.m_head)
        self.m_down1 = nn.Sequential(*self.m_down1)
        self.m_down2 = nn.Sequential(*self.m_down2)
        self.m_down3 = nn.Sequential(*self.m_down3)
        self.m_body = nn.Sequential(*self.m_body)
        self.m_up3 = nn.Sequential(*self.m_up3)
        self.m_up2 = nn.Sequential(*self.m_up2)
        self.m_up1 = nn.Sequential(*self.m_up1)
        self.m_tail = nn.Sequential(*self.m_tail)  
        #self.apply(self._init_weights)

    def forward(self, x0):

        h, w = x0.size()[-2:]
        paddingBottom = int(np.ceil(h/64)*64-h)
        paddingRight = int(np.ceil(w/64)*64-w)
        # Mirrored, not repeated: in noisy video the network took repeated rows for stripes and kept the noise
        mirror = MIRROR and paddingRight < w and paddingBottom < h
        x0 = nn.functional.pad(x0, (0, paddingRight, 0, paddingBottom), mode="reflect" if mirror else "replicate")

        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x+x4)
        x = self.m_up2(x+x3)
        x = self.m_up1(x+x2)
        x = self.m_tail(x+x1)

        x = x[..., :h, :w]
        
        return x


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)





# ---- SRVGGNetCompact (Real-ESRGAN) ----
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    """A compact VGG-style network structure for super-resolution.

    It is a compact network structure, which performs upsampling in the last layer and no convolution is
    conducted on the HR feature space.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_out_ch (int): Channel number of outputs. Default: 3.
        num_feat (int): Channel number of intermediate features. Default: 64.
        num_conv (int): Number of convolution layers in the body network. Default: 16.
        upscale (int): Upsampling factor. Default: 4.
        act_type (str): Activation type, options: 'relu', 'prelu', 'leakyrelu'. Default: prelu.
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu'):
        super(SRVGGNetCompact, self).__init__()
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        self.body = nn.ModuleList()
        # the first conv
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        # the first activation
        if act_type == 'relu':
            activation = nn.ReLU(inplace=True)
        elif act_type == 'prelu':
            activation = nn.PReLU(num_parameters=num_feat)
        elif act_type == 'leakyrelu':
            activation = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.body.append(activation)

        # the body structure
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            # activation
            if act_type == 'relu':
                activation = nn.ReLU(inplace=True)
            elif act_type == 'prelu':
                activation = nn.PReLU(num_parameters=num_feat)
            elif act_type == 'leakyrelu':
                activation = nn.LeakyReLU(negative_slope=0.1, inplace=True)
            self.body.append(activation)

        # the last conv
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        # upsample
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for i in range(0, len(self.body)):
            out = self.body[i](out)

        out = self.upsampler(out)
        # add the nearest upsampled image, so that the network learns the residual
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        out += base
        return out
