"""Faster's noise removal on the graphics chip, as installed (half, quick attention, channels-last), N whole 720p frames."""
import sys, os, time
sys.path.insert(0, os.environ.get("ENGINE", os.path.expanduser("~/video-enhance")))
import torch, numpy as np, cv2, restore_arch
n, wait = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0
net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
net = net.eval().to("mps").half().to(memory_format=torch.channels_last)
restore_arch.FAST_ATTENTION = True
img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("FRAME", "f720.png")))
x = (torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255).to("mps").half().contiguous(memory_format=torch.channels_last)
with torch.no_grad():
    for _ in range(2): net(x).cpu()
    time.sleep(wait)
    t = time.time()
    for _ in range(n): net(x).float().cpu()
print(f"GPU: {(time.time() - t) / n:.3f} s per frame over {n}", flush=True)
