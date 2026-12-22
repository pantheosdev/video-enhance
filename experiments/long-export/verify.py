"""Every source frame must be in the export at the right moment (its number is stamped in the picture), and every beep on time.
verify.py EXPORT SOURCE_FRAMES RATIO"""
import subprocess, sys, numpy as np
out, N, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
W, H = 320, 180
p = subprocess.Popen(["ffmpeg","-v","error","-i",out,"-an","-vf",f"select='not(mod(n,{K}))',scale={W}:{H}","-fps_mode","passthrough","-f","rawvideo","-pix_fmt","gray","-"], stdout=subprocess.PIPE)
wrong, n = [], 0
while len(b := p.stdout.read(W*H)) == W*H:
    row = np.frombuffer(b, np.uint8).reshape(H, W)[169:177]
    got = sum(1 << bit for bit in range(16) if row[:, bit*20+6:bit*20+14].mean() > 100)
    if got != n: wrong.append((n, got))
    n += 1
print(f"source frames found {n} of {N}; wrong place {len(wrong)} {wrong[:8]}")
a = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",out,"-vn","-ac","1","-ar","8000","-af","highpass=f=700","-f","s16le","-"],capture_output=True).stdout, np.int16).astype(float)
q = np.abs(a).reshape(-1) ; worst = 0; seen = 0
for t in range(0, int(N/15), 20):
    i = t*8000; seg = q[max(0, i-1600):i+3200]
    if seg.size and seg.max() > 1500:
        first = (max(0, i-1600) + int(np.argmax(seg > seg.max()*0.4)))/8000; seen += 1; worst = max(worst, abs(first-t))
d = [float(x) for x in subprocess.run(["ffprobe","-v","error","-show_entries","stream=duration","-of","csv=p=0",out],capture_output=True,text=True).stdout.split()]
print(f"beeps found {seen} of {len(range(0,int(N/15),20))}; worst timing error {worst*1000:.0f} ms; track lengths {d}, expected {N/15:.3f}")
sys.exit(bool(wrong) or n != N or worst > 0.04)
