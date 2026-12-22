"""A long 320x180 film at 15 fps from local test clips. Row of 16 black/white blocks at the bottom = frame number. A beep starts every 20 s."""
import subprocess, sys, os, glob, numpy as np, cv2
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E=os.path.expanduser("~/video-enhance/previews")
minutes=float(sys.argv[1]); N=int(minutes*60*15); out=sys.argv[2]
clips=[f"{S}/w4/{n}_truth.mkv" for n in ("piano","guitar","guitar2","kids","neon","bright")]+[f"{E}/hd/1.5/stress/sample.mp4",f"{E}/paris/720.mp4"]
bank=[]
for c in clips:
    raw=subprocess.run(["ffmpeg","-v","error","-i",c,"-vf","fps=15,scale=320:180:force_original_aspect_ratio=increase,crop=320:180","-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True,check=True).stdout
    bank.append(np.frombuffer(raw,np.uint8).reshape(-1,180,320,3))
print([len(b) for b in bank])
p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","320x180","-r","15","-i","-",
  "-f","lavfi","-i",f"aevalsrc='0.4*sin(2*PI*1000*t)*lt(mod(t,20),0.2)+0.02*sin(2*PI*220*t)':s=48000:d={N/15}",
  "-c:v","libx264","-crf","27","-preset","fast","-pix_fmt","yuv420p","-c:a","aac","-shortest",out],stdin=subprocess.PIPE)
rng=np.random.default_rng(5); n=0; k=0
while n<N:
    b=bank[k%len(bank)]; gain=[1.0,0.6,0.85,0.35][(k//len(bank))%4]; flip=(k//len(bank))%2; k+=1
    for f in b:
        if n>=N: break
        g=f[:,::-1] if flip else f
        g=np.clip(g.astype(np.float32)*gain+rng.normal(0,5,g.shape),0,255).astype(np.uint8).copy()
        g[164:]=0
        for bit in range(16):
            if n>>bit&1: g[164:,bit*20+2:bit*20+18]=235
        p.stdin.write(g.tobytes()); n+=1
p.stdin.close(); p.wait(); print("frames",n,"exit",p.returncode)
