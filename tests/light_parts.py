"""Checks a clip that is bright, then dark (lights switched off): the bright part must be
left as it is and only the dark part lifted.
Usage: light_parts.py original.mp4 enhanced.mp4 bright_second dark_second"""
import subprocess, sys
import numpy as np

def frame(path, t, w=320, h=180):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1", "-vf",
                          f"scale={w}:{h}:flags=area,format=rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.float32)

src, out, tb, td = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
b0, b1 = frame(src, tb), frame(out, tb)
d0, d1 = frame(src, td), frame(out, td)
bright_diff = float(np.abs(b0 - b1).mean())
lift = float(d1.mean() - d0.mean())
print(f"bright part changed by {bright_diff:.2f} levels; dark part {d0.mean():.1f} -> {d1.mean():.1f}")
sys.exit(0 if bright_diff <= 5 and lift >= 15 else 1)
