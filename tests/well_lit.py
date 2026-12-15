"""Well-lit footage with dark things in it (black clothes, dark hair) must keep its look:
the brightness steps are for dark scenes and for people in shade, not for dark objects.

  well_lit.py make PHOTO OUT.mp4           a 2 s still clip of a well-exposed photo
  well_lit.py check FILMED.mp4 ENHANCED.mp4
Passes when the darkest parts (blacks) and the middle tones (faces, walls) each stay
within 5 levels of the original on average."""
import subprocess, sys
import numpy as np

W = 480


def size(video):
    w, h = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                           "stream=width,height", "-of", "csv=p=0", video],
                          capture_output=True, text=True, check=True).stdout.strip().split(",")[:2]
    return int(round(int(h) * W / int(w) / 2) * 2)


def frames(video, h):
    """The clip's average picture, W wide and h tall, as float RGB."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{h}:flags=area,format=rgb24",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, W, 3).astype(np.float32).mean(0)


if sys.argv[1] == "make":
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", sys.argv[2], "-t", "2", "-r", "7.5",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-c:v", "libx264", "-crf", "16",
                    sys.argv[3]], check=True)
    sys.exit(0)
h = size(sys.argv[2])
a, b = frames(sys.argv[2], h), frames(sys.argv[3], h)
lum = a @ np.array([0.2126, 0.7152, 0.0722])
d = (b - a).mean(axis=2)
blk, mid = lum < 30, (lum > 80) & (lum < 190)
db, dm = float(d[blk].mean()), float(d[mid].mean())
print(f"blacks {db:+.1f} levels, middle tones {dm:+.1f} levels (need each within 5)")
ok = abs(db) <= 5 and abs(dm) <= 5
print("OK" if ok else "FAIL: a well-lit picture was brightened or darkened")
sys.exit(0 if ok else 1)
