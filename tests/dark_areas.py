"""Uneven light: people in shade in front of bright walls and a bright window.

  dark_areas.py make CLEAN_DIR OUT.mp4     builds the test clip from the clean frames
  dark_areas.py check FILMED.mp4 ENHANCED.mp4
The check passes when the shaded people come out clearly brighter than filmed, while
the window and the bright wall stay about as they were (no glow, nothing turned white).
Face shapes are checked separately with faithful.py."""
import glob, os, subprocess, sys
import numpy as np, cv2

H, W = 454, 862
WIN = (700, 20, 850, 290)              # x0, y0, x1, y1: clear of both test faces
PEOPLE = (130, 40, 450, 380)           # x0, y0, x1, y1, in the deepest shade
WALL = (620, 330, 850, 440)


def make(clean_dir, out):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 1 / (1 + np.exp(-(560 - xx) / 25)) * 1 / (1 + np.exp(-(yy - 60) / 25))
    tmp = out + ".frames"
    os.makedirs(tmp, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(clean_dir, "*.png"))):
        lin = np.power(cv2.imread(f).astype(np.float32) / 255, 2.2)
        lin = lin * (1 - shade[..., None] * 0.85) * 1.3
        d = np.power(np.clip(lin, 0, 1), 1 / 2.2)
        x0, y0, x1, y1 = WIN
        win = np.ones((y1 - y0, x1 - x0), np.float32)
        win[(np.arange(y1 - y0) % 10) < 2, :] = 0.82
        d[y0:y1, x0:x1] = win[..., None]
        cv2.imwrite(os.path.join(tmp, os.path.basename(f)), (d * 255 + 0.5).astype(np.uint8))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "7.5", "-i", os.path.join(tmp, "%04d.png"),
                    "-vf", "noise=alls=3:allf=t,format=yuv420p", "-c:v", "libx264", "-b:v", "1500k", out], check=True)


def mean_levels(video):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{H},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32).mean(0)
    box = lambda b: float(f[b[1]:b[3], b[0]:b[2]].mean())
    x0, y0, x1, y1 = WIN
    return box(PEOPLE), box((x0 + 5, y0 + 5, x1 - 5, y1 - 5)), box(WALL)


if sys.argv[1] == "make":
    make(sys.argv[2], sys.argv[3])
    sys.exit(0)
p0, w0, b0 = mean_levels(sys.argv[2])
p1, w1, b1 = mean_levels(sys.argv[3])
print(f"people in shade {p0:.1f} -> {p1:.1f} (need +20), window {w0:.1f} -> {w1:.1f}, wall {b0:.1f} -> {b1:.1f} "
      "(need within 10)")
ok = p1 - p0 >= 20 and abs(w1 - w0) <= 10 and abs(b1 - b0) <= 10
print("OK" if ok else "FAIL: dark areas not lifted, or bright areas changed")
sys.exit(0 if ok else 1)
