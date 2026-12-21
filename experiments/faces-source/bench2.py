import os, sys, subprocess, shutil
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/video-enhance/venv/bin/python"); CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")
# name: (input frames, anchor frames at source size, fidelity, env)
V = {"up only": ("up", None, None, {}), "source enlarged": ("lanc", None, None, {}),
     "repair today": ("up", "clean", 0.8, {"FACE_STEADY": "now"}),
     "anchor = source": ("up", "src", 0.8, {"FACE_STEADY": "now"}),
     "repair from source": ("lanc", "src", 0.8, {"FACE_STEADY": "now"}),
     "repair from source, fid 0.5": ("lanc", "src", 0.5, {"FACE_STEADY": "now"}),
     "anchor = source, fid 0.5": ("up", "src", 0.5, {"FACE_STEADY": "now"}),
     "hybrid": ("up", "src", 0.8, {"FACE_STEADY": "now", "FACE_FROM": "anchor", "FACE_CHROMA": "face"}),
     "hybrid, own colour": ("up", "src", 0.8, {"FACE_STEADY": "now", "FACE_FROM": "anchor"}),
     "hybrid, mix 1.0": ("up", "src", 0.8, {"FACE_STEADY": "now", "FACE_FROM": "anchor"}, ["--blend", "1.0"]),
     "hybrid, mix 1.0, full at 20": ("up", "src", 0.8, {"FACE_STEADY": "now", "FACE_FROM": "anchor"}, ["--blend", "1.0", "--full-src-eye-px", "20"]),
     "today, mix 1.0, full at 20": ("up", "clean", 0.8, {"FACE_STEADY": "now"}, ["--blend", "1.0", "--full-src-eye-px", "20"])}
if len(sys.argv) > 1:
    V = {k: v for k, v in V.items() if k in sys.argv[1:]}
def run(clip, name):
    inp, anchor, fid, env, *extra = V[name]
    extra = extra[0] if extra else []
    if fid is None:
        return f"{clip}/{inp}", f"{clip}/{inp}"
    out = f"{clip}/v_{name.replace(' ', '_').replace(',', '').replace('=', '')}"
    if not os.path.isdir(out) or not os.listdir(out):
        shutil.rmtree(out, ignore_errors=True)
        n = len(os.listdir(f"{clip}/up"))
        subprocess.run([PY, f"{HERE}/eng/face_repair.py", f"{clip}/{inp}", "--codeformer-dir", CF, "--fidelity", str(fid), "--src-scale", "3",
                        "--count", str(n), "--detect-short", "640", "--anchor", f"{clip}/{anchor}", "--anchor-size", "1920", "1080",
                        "--output", out, *extra], env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out, f"{clip}/{inp}"
def band(img):   # fine detail: what a 2-pixel blur removes, at source scale x3
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return g - cv2.GaussianBlur(g, (0, 0), 3)
for clip in os.environ.get("CLIPS", "piano guitar guitar2").split():
    names = sorted(os.listdir(f"{clip}/up"))[::3]
    ref = cv2.imread(f"{clip}/up/{names[0]}"); rep = cv2.imread(f"{clip}/out_now/{names[0]}")
    mask = np.zeros(ref.shape[:2], bool)
    for n in sorted(os.listdir(f"{clip}/up")):
        a = cv2.imread(f"{clip}/up/{n}").astype(int); b = cv2.imread(f"{clip}/out_now/{n}") if os.path.exists(f"{clip}/out_now/{n}") else None
        if b is not None: mask |= np.abs(b.astype(int) - a).max(axis=2) > 4
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0
    for name in V:
        out, fallback = run(clip, name)
        mse, small, tex, cor, hue = [], [], [], [], []
        for n in names:
            p = os.path.join(out, n); im = cv2.imread(p if os.path.exists(p) else os.path.join(fallback, n)).astype(np.float32)
            t = cv2.imread(f"{clip}/truth/{n}").astype(np.float32)
            mse.append(np.mean((im[mask] - t[mask]) ** 2))
            a = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA); b = cv2.resize(t, (640, 360), interpolation=cv2.INTER_AREA)
            m = cv2.resize(mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
            small.append(np.mean((a[m] - b[m]) ** 2))
            bi, bt = band(im)[mask], band(t)[mask]
            tex.append(bi.std() / bt.std()); cor.append(np.corrcoef(bi, bt)[0, 1])
            la, lt = cv2.cvtColor(im / 255, cv2.COLOR_BGR2Lab)[mask], cv2.cvtColor(t / 255, cv2.COLOR_BGR2Lab)[mask]
            hue.append(np.sqrt(((la[:, 1:] - lt[:, 1:]) ** 2).sum(1)).mean())
        print(f"{clip:8} {name:28} PSNR {10*np.log10(255**2/np.mean(mse)):.2f} | at source size {10*np.log10(255**2/np.mean(small)):.2f} | "
              f"fine detail {np.mean(tex)*100:.0f}% of true, matching {np.mean(cor):.2f} | colour error {np.mean(hue):.2f}", flush=True)
