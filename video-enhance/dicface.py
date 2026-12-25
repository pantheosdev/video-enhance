"""DicFace: face repair that sees five frames of a face at once (https://github.com/fudan-generative-vision/DicFace,
S-Lab License 1.0, not for commercial use: THIRD-PARTY-NOTICES.md). The network in plain PyTorch, on the encoder and decoder CodeFormer already has.

The original draws its codes at random from a Dirichlet distribution. The expected value is used here, so that the same
video always gives the same faces."""
import torch
import torch.nn as nn
import torch.nn.functional as F

FRAMES = 5


class Layer(nn.Module):
    def __init__(self, d=512, heads=8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads)
        self.linear1, self.linear2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, position):
        y = self.norm1(x)
        q = y + position
        x = x + self.self_attn(q, q, value=y, need_weights=False)[0]
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class Scales(nn.Module):
    """The face at three sizes, joined."""

    def __init__(self):
        super().__init__()
        self.s64_conv, self.s32_conv, self.s16_conv = nn.Conv2d(4096, 256, 1), nn.Conv2d(1024, 256, 1), nn.Conv2d(256, 256, 1)
        self.out = nn.Conv2d(768, 256, 3, padding=1)

    def forward(self, a, b, c):
        return self.out(torch.cat([self.s64_conv(F.pixel_unshuffle(a, 4)), self.s32_conv(F.pixel_unshuffle(b, 2)), self.s16_conv(c)], 1))


def load(weights):
    """Needs CodeFormer's code to be loaded already (face_repair.load_codeformer)."""
    from basicsr.archs.codeformer_arch import Fuse_sft_block
    from basicsr.archs.vqgan_arch import VQAutoEncoder

    class DicFace(VQAutoEncoder):
        def __init__(self):
            super().__init__(512, 64, [1, 2, 2, 4, 4, 8], "nearest", 2, [16], 1024)
            self.position_emb = nn.Parameter(torch.zeros(256, 512))
            self.position_emb_temporal = nn.Parameter(torch.zeros(FRAMES, 512))
            self.feat_emb, self.multiscale = nn.Linear(256, 512), Scales()
            self.ft_layers = nn.ModuleList(Layer() for _ in range(9))               # within a frame
            self.dir_dist_layers = nn.ModuleList(Layer() for _ in range(9))         # between frames
            self.idx_pred_layer = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1024, bias=False))
            self.fuse_convs_dict = nn.ModuleDict({k: Fuse_sft_block(c, c) for k, c in (("32", 256), ("64", 256), ("128", 128), ("256", 128))})

        def forward(self, x, w=0.5):
            """x: FRAMES pictures of one face, -1 to 1. w: 0 the strongest repair, 1 the closest to the video."""
            kept = {}
            for i, block in enumerate(self.encoder.blocks):
                x = block(x)
                if i in (5, 8, 11, 14):
                    kept[str(x.shape[-1])] = x
            f = self.multiscale(kept["64"], kept["32"], x)
            q = self.feat_emb(f.flatten(2).permute(2, 0, 1))            # places, frames, features
            for space, time in zip(self.ft_layers, self.dir_dist_layers):
                q = space(q, self.position_emb[:, None])
                q = time(q.transpose(0, 1), self.position_emb_temporal[:, None]).transpose(0, 1)
            a = F.softplus(self.idx_pred_layer(q).float()) + 1e-2
            x = (a / a.sum(-1, keepdim=True)).to(q.dtype) @ self.quantize.embedding.weight
            x = x.permute(1, 2, 0).reshape(f.shape)
            for i, block in enumerate(self.generator.blocks):
                x = block(x)
                if i in (9, 12, 15, 18) and w > 0:
                    k = str(x.shape[-1])
                    x = self.fuse_convs_dict[k](kept[k], x, w)
            return x

    net = DicFace()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["params_ema"])
    return net.eval()


def repair(net, faces, w, half):
    """faces: up to FRAMES tensors of one face, in order. As many repaired ones come back, as arrays. A shorter run is
    filled up with its last face."""
    x = torch.stack(list(faces) + [faces[-1]] * (FRAMES - len(faces)))
    device = next(net.parameters()).device
    with torch.inference_mode():
        out = net((x.half() if half else x).to(device), w).float()
        if half and not torch.isfinite(out).all():
            net.float()
            try:
                out = net(x.to(device), w).float()
            finally:
                net.half()
    if not torch.isfinite(out).all():
        raise RuntimeError("Face model returned invalid pixels")
    return list(out[:len(faces)].clamp(-1, 1).cpu().numpy())
