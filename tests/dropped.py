"""Checks a clip whose camera skipped frames: the tool must fill each gap with in-between
frames at the right moment, so motion stays even instead of stopping and jumping.
Fails if the finished video still holds runs of repeated pictures, or if a made-up
frame is garbage (far from the frames around it).
Usage: dropped.py enhanced.mp4"""
import subprocess, sys
import numpy as np

src = sys.argv[1]
w, h = 320, 180
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={w}:{h}:flags=area",
                      "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
f = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
f = f[4:-4]  # leave out the very start and end
step = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
still = int((step < 0.25).sum())
worst = max(float(np.abs(f[j] - (f[j - 1] + f[j + 1]) / 2).mean()) for j in range(1, len(f) - 1))
spread = float(np.percentile(step, 90) / max(np.percentile(step, 10), 1e-3))
print(f"{len(f)} frames: {still} repeated, motion steps 10-90% spread {spread:.1f}x, worst frame {worst:.2f}")
sys.exit(1 if still > 2 or worst > 12 or spread > 3 else 0)
