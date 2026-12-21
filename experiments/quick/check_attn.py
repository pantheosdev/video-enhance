import sys, time, os, torch, numpy as np
sys.path.insert(0, sys.argv[1]); import restore_arch, restore
from restore_arch import SCUNet
net = SCUNet(in_nc=3, config=[4]*7, dim=64); net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True)); net.eval()
import subprocess
raw = subprocess.run(["ffmpeg","-v","error","-ss","3","-i","/private/tmp/claude-501/s/657941261236/scratchpad/w2/speed/v1080.mp4","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
x = torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(1080,1920,3).astype(np.float32).transpose(2,0,1)/255).unsqueeze(0)
with torch.no_grad():
    full = restore.run_tiled(torch, net, x[:, :, :768, :768], 768, 32)    # processor, full precision: the reference
h = net.half().to("mps"); xm = x.to("mps").half(); out = {}
for fast in (False, True):
    restore_arch.FAST_ATTENTION = fast
    with torch.no_grad():
        restore.run_tiled(torch, h, xm, 768, 32); torch.mps.synchronize(); t = time.time()
        for _ in range(3): y = restore.run_tiled(torch, h, xm, 768, 32)
        torch.mps.synchronize(); t = (time.time() - t) / 3
    out[fast] = y.float().clamp(0, 1).cpu()
    e = (out[fast][:, :, :768, :768] - full.clamp(0, 1)).abs() * 255
    print(f"fast={fast}: {t:.2f} s per 1080p frame; error vs full precision mean {e.mean():.4f} max {e.max():.2f}")
d = ((out[True] - out[False]).abs() * 255)
print(f"between them: mean {d.mean():.4f} max {d.max():.2f} levels; in 8-bit: changed {((out[True]*255+.5).floor() != (out[False]*255+.5).floor()).float().mean()*100:.2f}%")
