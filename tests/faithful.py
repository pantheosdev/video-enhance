"""Checks the tool's main rule: recover detail without changing faces or content.

Compares a frame of the finished video with the clean original it was made from (the
test clip is that clean original, damaged like a camera would). Brightness and contrast
are evened out first, so the night lift doesn't count as a change. Fails if, on either
of the two faces in the test picture:
- the face's shapes moved away from the original (eyes, brows, mouth, outline);
- the fine detail differs too much from the original's (drawn-on texture, changed eyes);
- streaks run one way much more than in the original (stripes painted across skin).
Limits were set on this Mac (Apple M6): versions that keep faces scored 1.03-1.38 on
detail and at most 0.92 on streaks; the old free-drawing AI scored 1.53-2.16 and 1.05.
Usage: faithful.py clean.png enhanced.mp4 seconds"""
import subprocess, sys
import numpy as np, cv2

LIM_SHAPE, LIM_DETAIL, LIM_STREAK = 0.95, 1.45, 0.97
clean_path, video, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", video, "-frames:v", "1",
                      "-vf", "format=bgr24", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
out = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
clean = cv2.imread(clean_path)
H, W = out.shape[:2]
ref = cv2.resize(clean, (W, H), interpolation=cv2.INTER_LANCZOS4)
s = W / clean.shape[1]          # one original pixel, in output pixels

def lum(im):
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (y - y.mean()) / (y.std() + 1e-6) * 40 + 128       # brightness and contrast evened out

def fine(x):
    return x - cv2.GaussianBlur(x, (0, 0), s)

def one_way(h, b):              # sideways change against up-down change: high = vertical streaks
    return np.abs(np.diff(h, axis=1))[b].mean() / max(np.abs(np.diff(h, axis=0))[b].mean(), 1e-6)

o, g = lum(out), lum(ref)
fo, fg = fine(o), fine(g)
fails = []
for name, (x, y, w, h) in (("face 1", (330, 140, 120, 110)), ("face 2", (560, 40, 120, 110))):
    b = (slice(int(y * s), int((y + h) * s)), slice(int(x * s), int((x + w) * s)))
    oa, ga = cv2.GaussianBlur(o, (0, 0), 1.5 * s)[b], cv2.GaussianBlur(g, (0, 0), 1.5 * s)[b]
    shape = float(np.corrcoef(oa.ravel(), ga.ravel())[0, 1])
    detail = float(np.abs(fo - fg)[b].mean() / max(np.abs(fg)[b].mean(), 1e-6))
    streak = float(one_way(fo, b) / one_way(fg, b))
    print(f"{name}: shapes {shape:.3f} (need ≥ {LIM_SHAPE}), detail difference {detail:.2f} "
          f"(need ≤ {LIM_DETAIL}), streaks {streak:.2f} (need ≤ {LIM_STREAK})")
    if shape < LIM_SHAPE:
        fails.append(f"{name}: shapes changed")
    if detail > LIM_DETAIL:
        fails.append(f"{name}: detail drawn that isn't in the original")
    if streak > LIM_STREAK:
        fails.append(f"{name}: streaks painted across it")
print("FAIL: " + "; ".join(fails) if fails else "OK: faces kept")
sys.exit(1 if fails else 0)
