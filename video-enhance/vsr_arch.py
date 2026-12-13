# RealBasicVSR network, written to match the layout of the official weights.
# Based on RealBasicVSR (Chan et al., CVPR 2022) and BasicVSR from MMEditing,
# both released under the Apache License 2.0 by their authors.
# Only needs torch.
import torch
import torch.nn as nn
import torch.nn.functional as F


def flow_warp(x, flow, padding_mode="zeros"):
    _, _, h, w = x.size()
    gy, gx = torch.meshgrid(torch.arange(0, h, device=x.device, dtype=x.dtype),
                            torch.arange(0, w, device=x.device, dtype=x.dtype), indexing="ij")
    grid = torch.stack((gx, gy), 2)
    g = grid + flow
    gx = 2.0 * g[..., 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * g[..., 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((gx, gy), dim=3), mode="bilinear",
                         padding_mode=padding_mode, align_corners=True)


class ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Sequential(*[ResidualBlockNoBN(out_channels) for _ in range(num_blocks)]))

    def forward(self, x):
        return self.main(x)


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels, out_channels, scale, kernel):
        super().__init__()
        self.scale = scale
        self.upsample_conv = nn.Conv2d(in_channels, out_channels * scale * scale, kernel,
                                       padding=(kernel - 1) // 2)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.scale)


class ConvModule(nn.Module):
    def __init__(self, cin, cout, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 7, 1, 3)
        self.relu = relu

    def forward(self, x):
        x = self.conv(x)
        return F.relu(x) if self.relu else x


class SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(
            ConvModule(8, 32), ConvModule(32, 64), ConvModule(64, 32),
            ConvModule(32, 16), ConvModule(16, 2, relu=False))

    def forward(self, x):
        return self.basic_module(x)


class SPyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def compute_flow(self, ref, supp):
        n, _, h, w = ref.size()
        ref = [(ref - self.mean) / self.std]
        supp = [(supp - self.mean) / self.std]
        for _ in range(5):
            ref.append(F.avg_pool2d(ref[-1], 2, 2, count_include_pad=False))
            supp.append(F.avg_pool2d(supp[-1], 2, 2, count_include_pad=False))
        ref, supp = ref[::-1], supp[::-1]
        flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
        for level in range(len(ref)):
            up = flow if level == 0 else F.interpolate(
                flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            flow = up + self.basic_module[level](torch.cat(
                [ref[level], flow_warp(supp[level], up.permute(0, 2, 3, 1), "border"), up], 1))
        return flow

    def forward(self, ref, supp):
        h, w = ref.shape[2:4]
        w_up = w if w % 32 == 0 else 32 * (w // 32 + 1)
        h_up = h if h % 32 == 0 else 32 * (h // 32 + 1)
        ref = F.interpolate(ref, size=(h_up, w_up), mode="bilinear", align_corners=False)
        supp = F.interpolate(supp, size=(h_up, w_up), mode="bilinear", align_corners=False)
        flow = F.interpolate(self.compute_flow(ref, supp), size=(h, w), mode="bilinear",
                             align_corners=False)
        flow[:, 0] *= float(w) / float(w_up)
        flow[:, 1] *= float(h) / float(h_up)
        return flow


class BasicVSRNet(nn.Module):
    def __init__(self, mid_channels=64, num_blocks=20):
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.forward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 1, 1, 0)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, 3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, 3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def propagate(self, lrs, emit, need=None):
        """lrs: (t, 3, h, w) on the device. Calls emit(i, hr) for each frame in order,
        so the large outputs never pile up in memory. Frames where need(i) is False are
        only used to help their neighbours, and skip the costly enlarging layers."""
        t, _, h, w = lrs.size()
        back_flows = [self.spynet(lrs[i:i + 1], lrs[i + 1:i + 2]) for i in range(t - 1)]
        feats = [None] * t
        prop = lrs.new_zeros(1, self.mid_channels, h, w)
        for i in range(t - 1, -1, -1):
            if i < t - 1:
                prop = flow_warp(prop, back_flows[i].permute(0, 2, 3, 1))
            prop = self.backward_resblocks(torch.cat([lrs[i:i + 1], prop], 1))
            feats[i] = prop
        del back_flows
        prop = torch.zeros_like(prop)
        for i in range(t):
            cur = lrs[i:i + 1]
            if i > 0:
                flow = self.spynet(cur, lrs[i - 1:i])
                prop = flow_warp(prop, flow.permute(0, 2, 3, 1))
            prop = self.forward_resblocks(torch.cat([cur, prop], 1))
            out = self.lrelu(self.fusion(torch.cat([feats[i], prop], 1)))
            feats[i] = None
            if need is not None and not need(i):
                continue
            out = self.lrelu(self.upsample1(out))
            out = self.lrelu(self.upsample2(out))
            out = self.lrelu(self.conv_hr(out))
            out = self.conv_last(out)
            out = out + F.interpolate(cur, scale_factor=4, mode="bilinear", align_corners=False)
            emit(i, out)


class RealBasicVSRNet(nn.Module):
    def __init__(self, mid_channels=64, num_propagation_blocks=20, num_cleaning_blocks=20):
        super().__init__()
        self.image_cleaning = nn.Sequential(
            ResidualBlocksWithInputConv(3, mid_channels, num_cleaning_blocks),
            nn.Conv2d(mid_channels, 3, 3, 1, 1))
        self.basicvsr = BasicVSRNet(mid_channels, num_propagation_blocks)

    def clean(self, lrs, batch=4):
        # The released model is set up for a single cleaning pass.
        out = []
        for i in range(0, lrs.size(0), batch):
            x = lrs[i:i + batch]
            out.append(x + self.image_cleaning(x))
        return torch.cat(out, 0)


def load_realbasicvsr(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    pre = "generator_ema." if any(k.startswith("generator_ema.") for k in sd) else "generator."
    sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    net = RealBasicVSRNet()
    net.load_state_dict(sd, strict=True)
    return net.eval()
