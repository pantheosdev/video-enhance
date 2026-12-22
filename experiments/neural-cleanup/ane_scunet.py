"""SCUNet written for the Neural Engine: channels first everywhere, 1x1 convolutions for the
linear layers, tensors of rank 5 or less, rolls as slices, and small broadcast masks."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import restore_arch

import os
MODE = os.environ.get("ANE_MODE", "")
BAND = int(os.environ.get("ANE_BAND", "24"))
NEG = -1e4          # instead of -inf: safe in half precision, exp() is still 0


def conv1x1(linear, scale=None):
    c = nn.Conv2d(linear.in_features, linear.out_features, 1)
    w, b = linear.weight.detach().clone(), linear.bias.detach().clone()
    if scale is not None:
        w, b = w * scale[:, None], b * scale
    c.weight.data = w[:, :, None, None]
    c.bias.data = b
    return c


class ChannelNorm(nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.eps = ln.eps
        self.weight = nn.Parameter(ln.weight.detach().clone()[None, :, None, None])
        self.bias = nn.Parameter(ln.bias.detach().clone()[None, :, None, None])

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        d = x - mu
        var = (d * d).mean(1, keepdim=True)
        return d * torch.rsqrt(var + self.eps) * self.weight + self.bias


def roll(x, s):
    if s == 0:
        return x
    x = torch.cat((x[:, :, s:], x[:, :, :s]), 2)
    return torch.cat((x[:, :, :, s:], x[:, :, :, :s]), 3)


class Attention(nn.Module):
    def __init__(self, msa, h, w):
        super().__init__()
        c, self.heads, p = msa.input_dim, msa.n_heads, msa.window_size
        self.c, self.p, self.hw, self.ww = c, p, h // p, w // p
        self.shift = p // 2 if msa.type != "W" else 0
        scale = torch.ones(3 * c)
        scale[:c] = msa.scale                          # fold the score scale into q
        self.qkv = conv1x1(msa.embedding_layer, scale)
        self.out = conv1x1(msa.linear)
        with torch.no_grad():
            bias = msa._compute_bias().float()       # heads, 64, 64
        n = p * p
        rows = torch.zeros(self.hw, 1, self.heads, n, n)
        cols = torch.zeros(1, self.ww, self.heads, n, n)
        if self.shift:
            m = torch.zeros(p, p, p, p)
            s = p - self.shift
            m[:s, :, s:, :] = NEG; m[s:, :, :s, :] = NEG
            rows[-1] = m.reshape(n, n)
            m = torch.zeros(p, p, p, p)
            m[:, :s, :, s:] = NEG; m[:, s:, :, :s] = NEG
            cols[:, -1] = m.reshape(n, n)
        self.register_buffer("rows", (rows + bias).reshape(self.hw, 1, self.heads * n, n))
        self.register_buffer("gather", torch.eye(n).reshape(n, 1, p, p))   # copies window pixels into channels
        self.register_buffer("cols", cols.reshape(1, self.ww, self.heads * n, n))

    def band(self, qkv, r0, r1):
        """Attention for window rows r0..r1 using the two-step rearrangement."""
        c, p, ww, heads = self.c, self.p, self.ww, self.heads
        hw = r1 - r0
        qkv = qkv[:, :, r0 * p:r1 * p].reshape(3 * c * hw, p, ww, p).transpose(1, 2).reshape(3 * c, hw * ww, p * p)
        qkv = qkv.transpose(0, 1).reshape(hw * ww, 3 * heads, 32, p * p)
        q, k, v = qkv[:, :heads], qkv[:, heads:2 * heads], qkv[:, 2 * heads:]
        s = torch.matmul(q.transpose(2, 3), k)
        s = s.reshape(hw, ww, heads * p * p, p * p) + self.rows[r0:r1] + self.cols
        a = torch.softmax(s, -1).reshape(hw * ww, heads, p * p, p * p)
        o = torch.matmul(v, a.transpose(2, 3))
        return o.reshape(hw * ww, c, p * p).transpose(0, 1).reshape(c * hw, ww, p, p).transpose(1, 2).reshape(1, c, hw * p, ww * p)

    def forward(self, x):                              # 1, c, h, w
        c, p, hw, ww, heads = self.c, self.p, self.hw, self.ww, self.heads
        x = roll(x, self.shift)
        if MODE == "band":
            qkv, n = self.qkv(x), BAND
            o = torch.cat([self.band(qkv, r, min(r + n, hw)) for r in range(0, hw, n)], 2) if hw > n else self.band(qkv, 0, hw)
            return roll(self.out(o), -self.shift if self.shift else 0)
        if MODE == "noattn":
            return roll(self.out(self.qkv(x)[:, 2 * c:]), -self.shift if self.shift else 0)
        if MODE == "unshuffle":
            u = F.conv2d(self.qkv(x), self.gather.repeat(3 * c, 1, 1, 1), stride=p, groups=3 * c)    # each window's pixels in channels
            qkv = u.permute(0, 2, 3, 1).reshape(hw * ww, 3 * heads, 32, p * p)
        elif MODE in ("twostep", "twostep_in", "twoA", "twoB", "twoC"):
            qkv = self.qkv(x).reshape(3 * c * hw, p, ww, p).transpose(1, 2).reshape(3 * c, hw * ww, p * p)
            qkv = qkv.transpose(0, 1).reshape(hw * ww, 3 * heads, 32, p * p)
        else:
            qkv = self.qkv(x).reshape(3 * c, hw, p, ww, p)
            qkv = qkv.reshape(hw, ww, 3 * c, p, p) if MODE == "noperm" else qkv.permute(1, 3, 0, 2, 4)   # hw, ww, 3c, p, p
            qkv = qkv.reshape(hw * ww, 3 * heads, 32, p * p)
        q, k, v = qkv[:, :heads], qkv[:, heads:2 * heads], qkv[:, 2 * heads:]
        s = torch.matmul(q.transpose(2, 3), k)                                   # nw, heads, 64, 64
        s = s.reshape(hw, ww, heads * p * p, p * p) + self.rows + self.cols
        a = (s if MODE == "nosoft" else torch.softmax(s, -1)).reshape(hw * ww, heads, p * p, p * p)
        o = torch.matmul(v, a.transpose(2, 3))                                   # nw, heads, 32, 64
        if MODE in ("outA", "twoA"):
            o = o.reshape(hw, ww, c, p * p).permute(2, 0, 1, 3).reshape(c * hw, ww, p, p).transpose(1, 2).reshape(1, c, hw * p, ww * p)
        elif MODE in ("outB", "twoB"):
            o = o.reshape(hw, ww, c, p, p).permute(2, 0, 3, 1, 4)
            o = o.reshape(1, c, hw * p, ww * p)
        elif MODE in ("twostep", "twostep_out"):
            o = o.reshape(hw * ww, c, p * p).transpose(0, 1).reshape(c * hw, ww, p, p).transpose(1, 2).reshape(1, c, hw * p, ww * p)
        elif MODE in ("unshuffle", "twoC"):
            o = F.conv_transpose2d(o.reshape(1, hw, ww, c * p * p).permute(0, 3, 1, 2),
                                   self.gather.repeat(c, 1, 1, 1), stride=p, groups=c)
        else:
          o = (o.reshape(1, c, hw * p, ww * p) if MODE == "noperm"
               else o.reshape(hw, ww, c, p, p).permute(2, 0, 3, 1, 4).reshape(1, c, hw * p, ww * p))
        return roll(self.out(o), -self.shift if self.shift else 0)


class Trans(nn.Module):
    def __init__(self, blk, h, w):
        super().__init__()
        self.ln1, self.ln2 = ChannelNorm(blk.ln1), ChannelNorm(blk.ln2)
        self.msa = Attention(blk.msa, h, w)
        self.fc1, self.fc2 = conv1x1(blk.mlp[0]), conv1x1(blk.mlp[2])

    def forward(self, x):
        x = x + self.msa(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class ConvTrans(nn.Module):
    def __init__(self, b, h, w):
        super().__init__()
        self.cd = b.conv_dim
        self.conv1_1, self.conv1_2, self.conv_block = b.conv1_1, b.conv1_2, b.conv_block
        self.trans = Trans(b.trans_block, h, w)

    def forward(self, x):
        f = self.conv1_1(x)
        a, t = f[:, :self.cd], f[:, self.cd:]
        return x + self.conv1_2(torch.cat((self.conv_block(a) + a, self.trans(t)), 1))


class AneSCUNet(nn.Module):
    """Fixed size; the input must already be padded to a multiple of 64 (as SCUNet pads)."""
    def __init__(self, net, h, w):
        super().__init__()
        assert h % 64 == 0 and w % 64 == 0
        def seq(m, hh, ww):
            return nn.Sequential(*[ConvTrans(l, hh, ww) if isinstance(l, restore_arch.ConvTransBlock) else l for l in m])
        self.m_head, self.m_tail = net.m_head, net.m_tail
        self.m_down1, self.m_down2 = seq(net.m_down1, h, w), seq(net.m_down2, h // 2, w // 2)
        self.m_down3, self.m_body = seq(net.m_down3, h // 4, w // 4), seq(net.m_body, h // 8, w // 8)
        self.m_up3, self.m_up2 = seq(net.m_up3, h // 4, w // 4), seq(net.m_up2, h // 2, w // 2)
        self.m_up1 = seq(net.m_up1, h, w)

    def forward(self, x0):
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        return self.m_tail(x + x1)
