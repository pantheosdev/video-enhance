import sys, time, os, torch, collections
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
from restore_arch import SCUNet
net = SCUNet(in_nc=3, config=[4]*7, dim=64); net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True)); net.eval()
dev = torch.device("mps"); h = net.half().to(dev)
x = torch.rand(1, 3, 768, 768, device=dev).half()
with torch.no_grad():
    for _ in range(2): h(x)
    torch.mps.synchronize(); t=time.time(); h(x); torch.mps.synchronize(); print("whole tile %.3f s" % (time.time()-t))
tot = collections.Counter(); starts = {}
def pre(m, i): torch.mps.synchronize(); starts[id(m)] = time.time()
def post(m, i, o): torch.mps.synchronize(); tot[m._prof] += time.time() - starts[id(m)]
for name, m in h.named_modules():
    if len(list(m.children())) == 0 or type(m).__name__ in ("WMSA",):
        m._prof = type(m).__name__
        if type(m).__name__ == "WMSA" or not any(type(p).__name__=="WMSA" for p in []):
            m.register_forward_pre_hook(pre); m.register_forward_hook(post)
# don't double count leaf modules inside WMSA
for name, m in h.named_modules():
    if type(m).__name__ == "WMSA":
        for c in m.modules():
            if c is not m: c._forward_hooks.clear(); c._forward_pre_hooks.clear()
with torch.no_grad():
    h(x); tot.clear(); h(x)
for k, v in tot.most_common(): print(f"{k:22} {v:.3f}")
print("sum %.3f" % sum(tot.values()))
