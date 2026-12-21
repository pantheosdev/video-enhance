"""Face area of whole exports against the true clip: accuracy and shimmer."""
import subprocess, sys, numpy as np, cv2
def frames(path, w=1920, h=1080):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=lanczos,format=bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
for c in sys.argv[1:]:
    tru, none, old, new = (frames(p) for p in (f"../../w4/{c}_truth.mkv", f"{c}_none.mp4", f"{c}_old.mp4", f"{c}_new.mp4"))
    n = min(map(len, (tru, none, old, new)))
    mask = np.abs(old[:n] - none[:n]).max(axis=3).mean(axis=0) > 3
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0
    for name, v in (("no repair", none), ("repair today", old), ("repair new", new)):
        mse = np.mean([np.mean((v[i][mask] - tru[i][mask]) ** 2) for i in range(n)])
        shim = np.mean([np.mean(np.abs((v[i] - v[i - 1]) - (tru[i] - tru[i - 1]))[mask]) for i in range(1, n)])
        print(f"{c:6} {name:13} face PSNR {10 * np.log10(255 ** 2 / mse):.2f} dB   shimmer {shim:.3f}   (face area {mask.mean() * 100:.1f}%)")
