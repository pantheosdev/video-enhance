import torch, time, torch.nn.functional as F
dev = "mps"
# shapes of one 768x768 tile's first stage: 96x96 windows of 8x8, 2 heads of 32
for heads, nw in ((2, 9216), (4, 2304), (8, 576)):
    q, k, v = (torch.randn(heads, 1, nw, 64, 32, device=dev).half() for _ in range(3))
    bias = torch.randn(heads, 1, 1, 64, 64, device=dev).half()
    def ref():
        s = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * (32 ** -0.5) + bias
        return torch.einsum('hbwij,hbwjc->hbwic', s.softmax(-1), v)
    def new():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(heads, 1, nw, 64, 64))
    for f in (ref, new):
        f(); torch.mps.synchronize(); t = time.time()
        for _ in range(20): f()
        torch.mps.synchronize(); print(heads, nw, f.__name__, "%.2f ms" % ((time.time() - t) / 20 * 1000))
    print("  diff", (ref().float() - new().float()).abs().max().item())
