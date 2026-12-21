import sys, time, os, subprocess, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import restore
from restore_arch import SCUNet
W = os.path.expanduser("~/video-enhance/tools/restore")
w = [f for f in os.listdir(W) if f.endswith(".pth")]; print(w)
net = SCUNet(in_nc=3, config=[4]*7, dim=64); net.load_state_dict(torch.load(os.path.join(W, "scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True)); net.eval()
dev = torch.device("mps"); h = net.half().to(dev)
def frame(path, n):
    raw = subprocess.run(["ffmpeg","-v","error","-i",path,"-vf",f"select=eq(n\\,{n})","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    return raw
for name, size in (("v720", (720,1280)), ("v1080", (1080,1920))):
    raw = frame(f"/private/tmp/claude-501/s/657941261236/scratchpad/w2/speed/{name}.mp4", 100)
    x = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(*size, 3).astype(np.float32).transpose(2,0,1)/255).unsqueeze(0).to(dev).half()
    ref = None
    for tile in (768, 1024, 1152, 1344, 2048):
        with torch.no_grad():
            y = restore.run_tiled(torch, h, x, tile, 32); torch.mps.synchronize()
            t = time.time()
            for _ in range(3): y = restore.run_tiled(torch, h, x, tile, 32)
            torch.mps.synchronize(); t = (time.time()-t)/3
        y = (y.float().clamp(0,1)*255+0.5).floor().cpu().numpy()
        if ref is None: ref = y
        d = np.abs(y-ref)
        print(f"{name} tile {tile}: {t:.2f} s/frame, vs 768: mean {d.mean():.4f} max {d.max():.0f} changed {(d>0).mean()*100:.2f}% mem {torch.mps.driver_allocated_memory()/1e9:.1f} GB", flush=True)
