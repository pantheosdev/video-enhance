"""Check that an evidence copy keeps the picture's brightness and colour levels.

Usage: python levels.py original.mp4 copy.mp4
Decodes a few frames of both at the same small size (ffmpeg honours each file's
colour range), and fails if the average difference is more than 4 levels of 255.
"""
import subprocess, sys
import numpy as np

def frames(path, n=5, w=320, h=180):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", str(n), "-vf",
                          f"scale={w}:{h}:flags=area,format=rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)

a, b = frames(sys.argv[1]), frames(sys.argv[2])
k = min(len(a), len(b))
diff = float(np.abs(a[:k] - b[:k]).mean())
print(f"source 1/50/99 pct {np.percentile(a, [1, 50, 99]).round(1)}, copy {np.percentile(b, [1, 50, 99]).round(1)}, "
      f"mean difference {diff:.2f}")
sys.exit(0 if diff <= 4 else 1)
