"""Checks the AI in-between frames: each made-up frame must sit close to the two real
frames around it. Broken in-between frames (stripes, garbage) differ wildly.
Usage: motion.py enhanced.mp4 [ratio=2]"""
import subprocess, sys
import numpy as np

src = sys.argv[1]
ratio = int(sys.argv[2]) if len(sys.argv) > 2 else 2
w, h = 480, 270
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-frames:v", "41", "-vf", f"scale={w}:{h}",
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
f = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
worst = 0.0
for j in range(1, len(f) - 1):
    if j % ratio == 0:
        continue  # a real frame
    a, m, b = f[j - 1], f[j], f[j + 1]
    d = float(np.abs(m - (a + b) / 2).mean())
    worst = max(worst, d)
print(f"{len(f)} frames checked, worst made-up frame differs from its neighbours by {worst:.2f}")
sys.exit(1 if worst > 12 else 0)
