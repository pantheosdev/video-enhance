"""Network definitions for the cleanup step, copied for inference only.

SCUNet: https://github.com/cszn/SCUNet (Apache License 2.0, Kai Zhang et al.)
SRVGGNetCompact: https://github.com/xinntao/Real-ESRGAN (BSD 3-Clause, Xintao Wang et al.)
Changes: removed training-only imports (thop, timm, basicsr registry); DropPath replaced by Identity.
"""
# -*- coding: utf-8 -*-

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
    except (RuntimeError, TypeError, AttributeError):
        pass
    return None


# Faster mode: the graphics chip's own attention routine. It rounds differently, by a few
# thousandths of a brightness level inside the network, so it is used only when asked for.
FAST_ATTENTION = False


def _fast_attention(module, q, k, v, bias, h_windows, w_windows, shift):
    """Window attention in one call. Shifted windows on the last row and column see pixels
    from the far edge, so those few windows are redone with the usual mask."""
    heads, b, windows = q.shape[:3]
    output = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(heads, b, windows, 64, 64))
    if shift:
        edge = [*range((h_windows - 1) * w_windows, windows), *range(w_windows - 1, (h_windows - 1) * w_windows, w_windows)]
        edge = torch.tensor(edge, device=q.device)
        mask = module.generate_mask(h_windows, w_windows, module.window_size, shift)[:, :, edge]
        mask = bias.expand(heads, b, len(edge), 64, 64).masked_fill(mask, float("-inf"))
        output[:, :, edge] = nn.functional.scaled_dot_product_attention(q[:, :, edge], k[:, :, edge], v[:, :, edge],
                                                                        attn_mask=mask)
    return output


def _split_windows(x, size, shift):
    if shift:
        x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
    return rearrange(x, 'b (h p) (w q) c -> b (h w) (p q) c', p=size, q=size)


@torch.compiler.disable
def _outside(name, *args, **kwargs):
    """Kept out of torch.compile: the hand-written Metal routines."""
    return getattr(_score_kernel(), name)(*args, **kwargs)


@torch.compiler.disable
def _kernel_ready():
    return True if _score_kernel() is not None else None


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
        library = (_kernel_ready() if reuse and x.device.type == "mps" and x.dtype == torch.float16
                   and size == 8 and self.head_dim == 32 else None)
        reorder = (library is not None and x.is_contiguous() and x.storage_offset() % 4 == 0
                   and h % 8 == w % 8 == channels % 4 == 0 and x.numel() < 2**32
                   and self.output_dim == channels)
        if reorder:
            tiles = x.new_empty((1, h_windows * w_windows, 64, channels))
            _outside("reorder", x, tiles, h, w, channels // 4, shift, 0, threads=x.numel() // 4)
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
            _outside("score", sim, bias, h_windows * w_windows, w_windows if shift else 0)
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
            _outside("reorder", output, image, h, w, channels // 4, shift, 1, threads=output.numel() // 4)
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
        x0 = nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x0)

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
