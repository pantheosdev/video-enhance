"""Rebuild: a large AI rebuilds the detail of one frame in 15 and a small one carries it through every
frame. For small, blurry or damaged video. It makes the picture 4x larger inside, and invents detail.

The networks are RelayVSR (github.com/kopperx/RelayVSR, code and weights Apache-2.0), written again here
for the Mac's graphics chip. Called by enhance.py, which decides the key frames (see `schedule`).

Each part of a video is worked out by itself, from its own key frames and up to three before them, so a
stopped export gives the same frames when it goes on.
"""
import json, math, mmap, struct
import torch, torch.nn.functional as F

KINDS = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


def weights(path, device, dtype):
    """Read a safetensors file one tensor at a time, so it is never in memory twice."""
    f = open(path, "rb"); size = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(size))
    data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY); meta = head.pop("__metadata__", {}); out = {}
    for name, v in head.items():
        a, b = v["data_offsets"]; n = math.prod(v["shape"])
        t = torch.frombuffer(data, dtype=KINDS[v["dtype"]], count=n, offset=8 + size + a).view(v["shape"])
        out[name] = t.to(device, dtype)
    return out, meta


def rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def rotary(pos, dims, device):
    """cos and sin for (t, y, x) positions; each angle serves one pair of numbers."""
    a = torch.cat([p.float()[:, None] * (1.0 / 10000.0 ** (torch.arange(0, d, 2, device=device).float() / d))
                   for p, d in zip(pos, dims)], 1)
    return a.cos(), a.sin()


def turn(x, rope):
    c, s = (r.to(x.dtype) for r in rope)
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def grid(ts, h, w, device):
    return tuple(g.flatten() for g in torch.meshgrid(torch.tensor(ts, device=device), torch.arange(h, device=device),
                                                    torch.arange(w, device=device), indexing="ij"))


class Windows:
    """Attention in which every token sees only its own neighbourhood in each plane.
    Tiles of queries share one block of keys; a mask trims it to each token's exact window.
    Tiles cut off by the frame's edge in the same way share a mask."""
    def __init__(s, h, w, planes, device, tile=16, batch=2_500_000):
        s.n = h * w; groups = {}
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                hh, ww = min(tile, h - y), min(tile, w - x); rects = []
                for r in planes:
                    rects.append((max(0, y - r), min(h, y + hh - 1 + r), max(0, x - r), min(w, x + ww - 1 + r)))
                key = (hh, ww) + tuple((a - y, b - y, c - x, d - x) for a, b, c, d in rects)
                groups.setdefault(key, []).append((y, x))
        s.groups = []
        for key, where in groups.items():
            hh, ww = key[:2]; qy, qx = torch.meshgrid(torch.arange(hh), torch.arange(ww), indexing="ij")
            q = (qy * w + qx).flatten(); ks, ms = [], []
            for p, (r, (a, b, c, d)) in enumerate(zip(planes, key[2:])):
                ky, kx = (g.flatten() for g in torch.meshgrid(torch.arange(a, b), torch.arange(c, d), indexing="ij"))
                ks.append(p * s.n + ky * w + kx); dy, dx = ky[None] - qy.flatten()[:, None], kx[None] - qx.flatten()[:, None]
                ms.append((dy >= -r) & (dy < r) & (dx >= -r) & (dx < r))
            base = torch.tensor([y * w + x for y, x in where]); k = torch.cat(ks)
            step = max(1, batch // (len(q) * 4 * len(k)))
            for i in range(0, len(base), step):
                b = base[i:i + step, None]
                s.groups.append(((b + q).to(device), (b + k).to(device), torch.cat(ms, 1).to(device)))

    def __call__(s, q, k, v):
        """q: heads x tokens x 64; k, v: groups x planes*tokens x 64. Heads of a group share its keys."""
        g = k.shape[0]; m = q.shape[0] // g; out = torch.empty_like(q)
        for qi, ki, mask in s.groups:
            t, nq = qi.shape
            Q = q[:, qi.flatten()].view(g, m, t, nq, -1).permute(2, 0, 1, 3, 4).reshape(t, g, m * nq, -1)
            K, V = (z[:, ki.flatten()].view(g, t, ki.shape[1], -1).transpose(0, 1) for z in (k, v))
            o = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask.repeat(m, 1))
            out[:, qi.flatten()] = o.view(t, g, m, nq, -1).permute(1, 2, 0, 3, 4).reshape(g * m, t * nq, -1)
        return out


class Small:
    """The network that makes every frame, looking at the frame before and two rebuilt key frames."""
    def __init__(s, path, device, dtype=torch.bfloat16):
        s.w, meta = weights(path, device, dtype); s.c = json.loads(meta["config"]); s.device, s.dtype = device, dtype
        s.blocks = 1 + max(int(k.split(".")[2]) for k in s.w if k.startswith("backbone.blocks")); s.size = None

    def lin(s, name, x):
        return F.linear(x, s.w[name + ".weight"], s.w.get(name + ".bias"))

    def prepare(s, h, w):
        if s.size == (h, w): return
        s.size = (h, w); d = s.device; a = s.c["spatial_attention"]
        c, v = a["start_condition_window_size"][0] // 2, a["video_window_size"][0] // 2
        s.own = Windows(h, w, [a["condition_self_window_size"][0] // 2], d)
        s.look = [Windows(h, w, [c, c] + [v] * n, d) for n in (1, 2)]
        s.here, s.before = (rotary(grid([t], h, w, d), (16, 24, 24), d) for t in (0, -1))

    def heads(s, x, name):
        return s.lin(name, x).view(x.shape[0], -1, 64).transpose(0, 1)

    def kv(s, x, p, pre=""):
        return tuple(rms(s.heads(x, f"{p}.attention.{pre}{n}"), s.w[f"{p}.attention.{n}_norm.weight"], 1e-5) for n in ("key", "value"))

    def rest(s, x, o, p):
        x = x + s.lin(p + ".attention.output", o.transpose(0, 1).reshape(x.shape))
        g, u = s.lin(p + ".feed_forward.gate_up_proj", rms(x, s.w[p + ".feed_forward_norm.weight"], 1e-5)).chunk(2, -1)
        return x + s.lin(p + ".feed_forward.down", F.silu(g) * u)

    def condition(s, latent):
        """latent: 48 x h x w. Keys and values of one key frame for every layer."""
        s.prepare(*latent.shape[-2:]); x = F.conv2d(latent[None].to(s.dtype), s.w["condition_encoder.projection.weight"], s.w["condition_encoder.projection.bias"])
        x = rms(x[0].flatten(1).T, s.w["condition_encoder.norm.weight"], 1e-5) + s.w["condition_type_embedding"][0]; out = []
        for i in range(s.blocks):
            p = f"backbone.blocks.{i}"; y = rms(x, s.w[p + ".attention_norm.weight"], 1e-5)
            k, v = s.kv(y, p, "condition_"); k = turn(k, s.here)          # always at time 0, so turned once
            x = s.rest(x, s.own(turn(s.heads(y, p + ".attention.query"), s.here), k, v), p); out.append((k, v))
        return out

    def pair(s, a, b):
        return [tuple(torch.cat(z, 1) for z in zip(x, y)) for x, y in zip(a, b)]

    def frame(s, lr, cond, past):
        """lr: 1x3xHxW in -1..1. Returns the 4x frame and what the next frame needs."""
        x = lr.to(s.dtype)
        for i, st in ((0, 2), (2, 2), (4, 1)): x = F.silu(F.conv2d(x, s.w[f"lr_encoder.layers.{i}.weight"], s.w[f"lr_encoder.layers.{i}.bias"], st, 1))
        x = F.conv2d(x, s.w["lr_encoder.layers.6.weight"], s.w["lr_encoder.layers.6.bias"]); h, w = x.shape[-2:]
        x = rms(x[0].flatten(1).T, s.w["lr_encoder.norm.weight"], 1e-5) + s.w["video_type_embedding"][0]; now = []
        for i in range(s.blocks):
            p = f"backbone.blocks.{i}"; y = rms(x, s.w[p + ".attention_norm.weight"], 1e-5); k, v = s.kv(y, p); now.append((k, v))
            ks, vs = [cond[i][0]], [cond[i][1]]
            if past: ks.append(turn(past[i][0], s.before)); vs.append(past[i][1])
            ks.append(turn(k, s.here)); vs.append(v)
            x = s.rest(x, s.look[bool(past)](turn(s.heads(y, p + ".attention.query"), s.here), torch.cat(ks, 1), torch.cat(vs, 1)), p)
        x = s.lin("residual_projection", F.silu(s.lin("spatial_head.0", x)))
        return F.interpolate(lr.float(), scale_factor=4, mode="bicubic", align_corners=False) + F.pixel_shuffle(x.T.reshape(1, -1, h, w).float(), 16), now


class Large:
    """The network that rebuilds a key frame, looking back at up to three earlier ones."""
    def __init__(s, path, device, dtype=torch.bfloat16):
        s.w, meta = weights(path, device, dtype); s.c = json.loads(meta["config"]); s.device, s.dtype = device, dtype
        s.blocks, s.h = s.c["num_layers"], s.c["num_attention_heads"]; w = s.w; e = "condition_embedder."
        half = s.c["freq_dim"] // 2; a = 1000.0 * torch.exp(-math.log(10000) * torch.arange(half, device=device).float() / half)
        t = torch.cat((a.cos(), a.sin()))[None].to(dtype)
        s.t = s.lin(e + "time_embedder.linear_2", F.silu(s.lin(e + "time_embedder.linear_1", t)))
        s.tp = s.lin(e + "time_proj", F.silu(s.t)).view(6, -1).float()
        txt = s.lin(e + "text_embedder.linear_2", F.gelu(s.lin(e + "text_embedder.linear_1", w["prompt_embeds"][0]), approximate="tanh"))
        s.text = [(s.split(rms(s.lin(f"blocks.{i}.attn2.to_k", txt), w[f"blocks.{i}.attn2.norm_k.weight"], 1e-6)), s.split(s.lin(f"blocks.{i}.attn2.to_v", txt))) for i in range(s.blocks)]
        s.reset()

    lin = Small.lin
    def split(s, x): return x.view(x.shape[0], s.h, -1).transpose(0, 1)[None]
    def join(s, x): return x[0].transpose(0, 1).flatten(1)

    def reset(s):
        s.past, s.count = [[] for _ in range(s.blocks)], 0

    def mask(s, h, w, planes):
        wh, ww = s.c["spatial_window_size"]
        if wh >= h and ww >= w: return None
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"); y, x = y.flatten(), x.flatten()
        top, left = (y - wh // 2).clamp(0, max(0, h - wh))[:, None], (x - ww // 2).clamp(0, max(0, w - ww))[:, None]
        return ((y >= top) & (y < top + wh) & (x >= left) & (x < left + ww)).repeat(1, planes).to(s.device)

    def key(s, lr, noise):
        """lr: 1x3xHxW in -1..1, sides multiples of 8; noise: 48 x H/4 x W/4. Returns the rebuilt frame's 48-channel code."""
        w = s.w; big = F.interpolate(lr.to(s.dtype), scale_factor=4, mode="bilinear", align_corners=False)
        x = F.conv2d(noise[None].to(s.dtype), w["patch_embedding.weight"][:, :, 0], w["patch_embedding.bias"], 2); h, ww = x.shape[-2:]
        c = lambda n, z: F.silu(rms(z.permute(0, 2, 3, 1).float(), w[f"lq_proj.norm{n}.weight"].flatten().float(), 1e-6).permute(0, 3, 1, 2).to(s.dtype))
        q = c(1, F.conv2d(F.pixel_unshuffle(big, 16), w["lq_proj.conv1.weight"], w["lq_proj.conv1.bias"]))
        q = c(2, F.conv2d(q, w["lq_proj.conv2.weight"], w["lq_proj.conv2.bias"], 2, 1))
        x = x[0].flatten(1).T + s.lin("lq_proj.out_proj", q[0].flatten(1).T)
        first = max(0, s.count - 7); dims = (44, 42, 42); keep = min(s.count, 3)
        ropes = [rotary(grid([s.count - keep + j - first], h, ww, s.device), dims, s.device) for j in range(keep + 1)]; mask = s.mask(h, ww, keep + 1)
        n = lambda z: F.layer_norm(z.float(), z.shape[-1:], eps=1e-6)
        for i in range(s.blocks):
            p = f"blocks.{i}"; m = (w[p + ".scale_shift_table"][0].float() + s.tp)[:, None]
            y = (n(x) * (1 + m[1]) + m[0]).to(s.dtype)
            Q = turn(s.split(rms(s.lin(p + ".attn1.to_q", y), w[p + ".attn1.norm_q.weight"], 1e-6)), ropes[-1])
            s.past[i].append((s.split(rms(s.lin(p + ".attn1.to_k", y), w[p + ".attn1.norm_k.weight"], 1e-6)), s.split(s.lin(p + ".attn1.to_v", y)))); s.past[i] = s.past[i][-4:]
            K = torch.cat([turn(k, r) for (k, _), r in zip(s.past[i], ropes)], 2); V = torch.cat([v for _, v in s.past[i]], 2)
            x = (x.float() + s.lin(p + ".attn1.to_out.0", s.join(F.scaled_dot_product_attention(Q, K, V, attn_mask=mask))).float() * m[2]).to(s.dtype)
            y = F.layer_norm(x.float(), x.shape[-1:], w[p + ".norm2.weight"].float(), w[p + ".norm2.bias"].float(), 1e-6).to(s.dtype)
            x = x + s.lin(p + ".attn2.to_out.0", s.join(F.scaled_dot_product_attention(s.split(rms(s.lin(p + ".attn2.to_q", y), w[p + ".attn2.norm_q.weight"], 1e-6)), *s.text[i])))
            y = (n(x) * (1 + m[4]) + m[3]).to(s.dtype)
            x = (x.float() + s.lin(p + ".ffn.net.2", F.gelu(s.lin(p + ".ffn.net.0.proj", y), approximate="tanh")).float() * m[5]).to(s.dtype)
        a, b = (w["scale_shift_table"][0].float() + s.t.float())[:, None]
        x = s.lin("proj_out", (n(x) * (1 + b) + a).to(s.dtype)).float(); s.count += 1
        return noise - x.view(h, ww, 2, 2, 48).permute(4, 0, 2, 1, 3).reshape(48, h * 2, ww * 2)


def pad(lr):
    # Mirrored: the AI takes a repeated last row for stripes and draws them, a comb of streaks along the edge
    h, w = lr.shape[-2:]; return F.pad(lr, (0, -w % 8, 0, -h % 8), mode="reflect" if min(h, w) > 8 else "replicate")


EVERY, BEFORE = 15, 3       # frames between key frames; earlier key frames the large network looks at
SEED = 42


def schedule(a, b, cuts, n, every=EVERY, before=BEFORE):
    """Work for frames a..b-1 of a video of n frames. Returns (first, last, stretches): the frames that are
    needed, and for each stretch the earlier key frames to look at, its two key frames and the frames it
    makes. Key frames lie at fixed places in each scene, so they don't depend on how the video is divided."""
    out, edges = [], [0, *cuts, n]
    for s, e in zip(edges, edges[1:]):
        if e <= a or s >= b:
            continue
        keys = [*range(s, e - 1, every), e - 1]
        earlier = []
        if len(keys) == 1:
            out.append(([], s, s, s, s + 1))
        for k0, k1 in zip(keys, keys[1:]):
            # A key frame belongs to the stretch it ends, except where a part starts on it
            lo, hi = max(a, k0 if k0 in (s, a) else k0 + 1), min(b, k1 + 1)
            if k1 == a and k1 != e - 1:
                hi = lo
            if lo < hi:
                out.append(([] if earlier else keys[max(0, keys.index(k0) - before):keys.index(k0)], k0, k1, lo, hi))
                earlier = [k0]
    return min(min([k0, *w]) for w, k0, *_ in out), max(k1 for _, _, k1, *_ in out), out


def feed_size(w, h, W, H, most=640 * 480):
    """How large a picture the networks get. 1.5 times a quarter of the result looked as good as more, for
    half the time; never more than the video has, and at most about 640x480 for time and memory."""
    s = min(1.0, 1.5 * W / 4 / w, math.sqrt(most / (w * h)))
    return max(16, round(w * s)), max(16, round(h * s))


def broad(x, r):
    """Blur by r pixels, edges repeated."""
    n = math.ceil(3 * r); k = torch.exp(-torch.arange(-n, n + 1, device=x.device).float() ** 2 / (2 * r * r)); k = (k / k.sum()).view(1, 1, 1, -1)
    c = x.shape[1]; f = lambda y, k, p: F.conv2d(F.pad(y, p, mode="replicate"), k.repeat(c, 1, 1, 1), groups=c)
    return f(f(x, k, (n, n, 0, 0)), k.transpose(2, 3), (0, 0, n, n))


def finish(big, src, W, H, mix=1.0, rough=False):
    """To the final size, with the video's own broad colours and light back under the new detail. mix: how
    much of the AI's picture; the rest is the video, plainly enlarged.
    rough: grainy video, whose colour is blotchy too, so only its broader colours are used."""
    h, w = src.shape[-2:]
    if big.shape[-2:] != (H, W):
        big = F.interpolate(big, size=(H, W), mode="bicubic", antialias=True, align_corners=False)
    small = F.interpolate(big, size=(h, w), mode="bicubic", antialias=True, align_corners=False)     # "area" needs even blocks on this chip
    off = src - small; light = (off * off.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    off = broad(light, 2.0) + broad(off - light, 6.0) if rough else broad(off, 2.0)
    big = big + F.interpolate(off, size=(H, W), mode="bicubic", align_corners=False)
    return big if mix == 1 else torch.lerp(F.interpolate(src, size=(H, W), mode="bicubic", align_corners=False), big, mix)


@torch.inference_mode()
def process(argv, models):
    """argv: input folder, output folder, a JSON job. Runs inside enhance.py's image worker."""
    import glob, os
    from concurrent.futures import ThreadPoolExecutor
    import cv2, numpy as np
    src, dst, job = argv[0], argv[1], json.loads(argv[2]); d = torch.device("mps")
    if "rebuild" not in models:
        print("      rebuild: loading the AI (10 GB)…", flush=True)
        models["rebuild"] = Large(os.path.join(job["weights"], "wan.safetensors"), d), Small(os.path.join(job["weights"], "flash.safetensors"), d)
    large, small = models["rebuild"]; files = sorted(glob.glob(os.path.join(src, "*.png"))); first = job["first"]
    (fw, fh), (W, H) = job["feed"], job["size"]; total = sum(hi - lo for *_, lo, hi in job["stretches"]); done = 0

    def read(i):
        x = cv2.imread(files[i - first], cv2.IMREAD_COLOR)
        if x is None: raise RuntimeError(f"Could not read frame {i}")
        return x[:, :, ::-1].copy()

    def feed(x):
        f = x.to(d).permute(2, 0, 1)[None].float() / 127.5 - 1
        return f, (f if f.shape[-2:] == (fh, fw) else F.interpolate(f, size=(fh, fw), mode="bicubic", antialias=True, align_corners=False).clamp(-1, 1))

    def key(i):
        lr = pad(feed(torch.from_numpy(read(i)))[1]); h, w = lr.shape[-2:]
        noise = torch.randn(48, h // 4, w // 4, generator=torch.Generator().manual_seed(SEED + i)).to(d)
        return small.condition(large.key(lr, noise))

    def write(i, x):
        name = os.path.join(dst, f"{i:08d}.png")
        if not cv2.imwrite(name, x[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]): raise RuntimeError(f"Could not write frame {i}")

    with ThreadPoolExecutor(4) as pool:
        writing, last, at = [], None, None
        for earlier, k0, k1, lo, hi in job["stretches"]:
            if at != k0:                                    # a new scene, or the start of this part
                large.reset()
                for i in earlier: key(i)
                last = key(k0)
            ahead = last if k1 == k0 else key(k1)
            both, past = small.pair(last, ahead), None
            pictures = pool.map(read, range(k0, hi))
            for i, x in zip(range(k0, hi), pictures):
                f, lr = feed(torch.from_numpy(x)); o, past = small.frame(pad(lr), both, past)
                if i < lo: continue
                o = finish(o[..., :fh * 4, :fw * 4], f, W, H, job.get("mix", 1.0), job.get("rough", False)); o = ((o[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                done += 1; writing.append(pool.submit(write, done, o))
                if len(writing) > 8: writing.pop(0).result()
                if done % 5 == 0 or done == total: print(f"      rebuild: frame {done}/{total}", end="\r", flush=True)
            last, at = ahead, k1
        for w in writing: w.result()
