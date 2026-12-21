import sys, os, torch, numpy as np, subprocess, cv2
sys.path.insert(0, sys.argv[1]); import restore_arch, restore
from restore_arch import SCUNet
net = SCUNet(in_nc=3, config=[4]*7, dim=64); net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True)); net.eval()
h = net.half().to("mps")
def frames(path, vf, n=3):
    p = subprocess.run(["ffmpeg","-v","error","-i",path,"-vf",vf+",format=rgb24","-frames:v",str(n),"-f","rawvideo","-"],capture_output=True).stdout
    w, hh = map(int, subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height","-of","csv=p=0",path],capture_output=True,text=True).stdout.split()[0].split(","))
    return np.frombuffer(p, np.uint8).reshape(-1, hh, w, 3)
def psnr(a, b): return 10*np.log10(255**2/np.mean((a.astype(float)-b.astype(float))**2))
def seam(a, b, step=704):   # error in 16-pixel bands around where the squares meet
    m = np.zeros(a.shape[:2], bool)
    for s in range(step, a.shape[1], step): m[:, s-8:s+8] = True
    for s in range(step, a.shape[0], step): m[s-8:s+8, :] = True
    return psnr(a[m], b[m]) if m.any() else float("nan")
src = "/private/tmp/claude-501/s/657941261236/scratchpad/w2/"
for name, clean in (("1080p", src+"speed/clean1080.mkv"), ("720p aerial", src+"night/aerial_clean.mkv")):
    if not os.path.exists(clean):
        subprocess.run(["ffmpeg","-v","error","-y","-ss","40","-t","1","-i",os.path.expanduser("~/video-enhance/previews/hd/hd.mp4"),"-c:v","ffv1",clean])
    truth = frames(clean, "select=not(mod(n\\,7))")
    noisy_file = clean.replace(".mkv", "_noisy.mp4")
    subprocess.run(["ffmpeg","-v","error","-y","-i",clean,"-vf","noise=alls=10:allf=t","-c:v","libx264","-crf","26",noisy_file])
    noisy = frames(noisy_file, "select=not(mod(n\\,7))")
    res = {}
    for label, fast, tile in (("now", False, 768), ("faster", True, 4096)):
        restore_arch.FAST_ATTENTION = fast
        for t, n in zip(truth, noisy):
            x = torch.from_numpy(n.astype(np.float32).transpose(2,0,1)/255).unsqueeze(0).to("mps").half()
            with torch.no_grad(): y = restore.run_tiled(torch, h, x, tile, 32).float().clamp(0,1)
            y = (y[0].permute(1,2,0).cpu().numpy()*255+.5).astype(np.uint8)
            res.setdefault(label, []).append((psnr(y, t), seam(y, t)))
    print(name, "noisy %.2f dB" % np.mean([psnr(n, t) for n, t in zip(noisy, truth)]),
          "  ".join(f"{k}: whole {np.mean([a for a,_ in v]):.2f} dB, where squares meet {np.mean([b for _,b in v]):.2f} dB" for k, v in res.items()), flush=True)
