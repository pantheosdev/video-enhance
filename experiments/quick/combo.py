import sys, time, os, torch, numpy as np, subprocess
sys.path.insert(0, sys.argv[1]); import restore_arch, restore
from restore_arch import SCUNet
net = SCUNet(in_nc=3, config=[4]*7, dim=64); net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True)); net.eval()
h = net.half().to("mps")
for name, (H, W) in (("v720", (720, 1280)), ("v1080", (1080, 1920))):
    raw = subprocess.run(["ffmpeg","-v","error","-ss","3","-i",f"/private/tmp/claude-501/s/657941261236/scratchpad/w2/speed/{name}.mp4","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    x = torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(H,W,3).astype(np.float32).transpose(2,0,1)/255).unsqueeze(0).to("mps").half()
    for fast, tile in ((False, 768), (True, 768), (True, 4096)):
        restore_arch.FAST_ATTENTION = fast
        with torch.no_grad():
            restore.run_tiled(torch, h, x, tile, 32); torch.mps.synchronize(); t = time.time()
            for _ in range(3): restore.run_tiled(torch, h, x, tile, 32)
            torch.mps.synchronize()
        print(f"{name} fast={fast} tile={tile}: {(time.time()-t)/3:.2f} s/frame, memory {torch.mps.driver_allocated_memory()/1e9:.1f} GB", flush=True)
