import sys, time, os
sys.path.insert(0, os.environ.get("ENGINE", os.path.expanduser("~/video-enhance"))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, numpy as np, cv2, restore_arch
from ane_scunet import AneSCUNet
torch.manual_seed(0)
net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
net.eval()
for h, w in [(128, 192), (256, 384)]:
    x = torch.rand(1, 3, h, w)
    with torch.no_grad():
        ref = net(x); ours = AneSCUNet(net, h, w).eval()(x)
    d = (ref - ours).abs() * 255
    print(f"{h}x{w} fp32 CPU: max {d.max():.5f} mean {d.mean():.6f} levels", flush=True)
# a real 720p frame, padded like SCUNet, on the graphics chip in half precision
img = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else None
if img is not None:
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    h, w = x.shape[-2:]
    xp = torch.nn.ReplicationPad2d((0, -w % 64, 0, -h % 64))(x)
    with torch.no_grad():
        ref = net(x)
        ane = AneSCUNet(net, *xp.shape[-2:]).eval()
        ours = ane(xp)[..., :h, :w]
        d = (ref - ours).abs() * 255
        print(f"real {h}x{w} fp32 CPU: max {d.max():.5f} mean {d.mean():.6f}", flush=True)
        ane = ane.to("mps").half(); xm = xp.to("mps").half()
        for _ in range(2): ane(xm)
        torch.mps.synchronize(); t = time.time()
        for _ in range(3): y = ane(xm)
        torch.mps.synchronize(); print(f"new form on graphics chip fp16: {(time.time() - t) / 3:.3f} s/frame")
        d = (ref - y[..., :h, :w].float().cpu()).abs() * 255
        print(f"  vs fp32 original: max {d.max():.3f} mean {d.mean():.4f}")
