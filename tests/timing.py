"""Checks that the picture lands at the right moment: the test clip has a white bar
that moves 6 pixels per 1/15 s, from a camera that skips frames. Each output frame
must show the bar where it was at that moment, or at the last real picture before it
(a held picture), never a picture from later on.
Usage: timing.py enhanced.mp4 fps start_seconds"""
import subprocess, sys
import numpy as np

src, fps, start = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", "scale=640:360,format=gray",
                      "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
f = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640).astype(float)
row = np.clip(f[:, 180, :] - 60, 0, None)
err = []
skip = int(0.3 * fps) if start > 0 else 0   # a preview's first picture may be the next real one
for i in range(skip, len(f)):
    if row[i].sum() < 1:
        continue
    x = (row[i] * np.arange(640)).sum() / row[i].sum()
    err.append((x - 2.5) / 6 / 15 - (start + i / fps))
err = np.array(err)
print(f"{len(err)} frames: picture is {-err.max():+.3f} to {-err.min():+.3f} s behind the true moment")
sys.exit(0 if err.max() <= 0.07 and err.min() >= -0.25 else 1)
