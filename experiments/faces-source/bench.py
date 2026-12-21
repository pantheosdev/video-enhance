"""Run face repair variants on prepared clips and score shimmer and accuracy in the face area."""
import os, sys, subprocess, glob, shutil, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/video-enhance/venv/bin/python")
CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")

def run(clip, name, env):
    out = f"{clip}/out_{name}"
    if not os.path.isdir(out) or len(os.listdir(out)) == 0:
        shutil.rmtree(out, ignore_errors=True)
        n = len(os.listdir(f"{clip}/up"))
        subprocess.run([PY, f"{HERE}/eng/face_repair.py", f"{clip}/up", "--codeformer-dir", CF, "--fidelity", "0.8", "--src-scale", "3",
                        "--count", str(n), "--detect-short", "640", "--anchor", f"{clip}/clean", "--anchor-size", "1920", "1080",
                        "--output", out], env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL)
    return out

def load(folder, name, fallback):
    p = os.path.join(folder, name)
    return cv2.imread(p if os.path.exists(p) else os.path.join(fallback, name)).astype(np.float32)

def score(clip, out):
    names = sorted(os.listdir(f"{clip}/up"))
    rep = [load(out, n, f"{clip}/up") for n in names]
    up = [cv2.imread(f"{clip}/up/{n}").astype(np.float32) for n in names]
    tru = [cv2.imread(f"{clip}/truth/{n}").astype(np.float32) for n in names]
    mask = np.zeros(up[0].shape[:2], bool)
    for a, b in zip(rep, up):
        mask |= np.abs(a - b).max(axis=2) > 4
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5))) > 0
    shim, err, small = [], [], []
    for t in range(len(names)):
        err.append(np.mean((rep[t][mask] - tru[t][mask]) ** 2))
        a = cv2.resize(rep[t], (640, 360), interpolation=cv2.INTER_AREA); b = cv2.resize(tru[t], (640, 360), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        small.append(np.mean((a[m] - b[m]) ** 2))
        if t:
            shim.append(np.mean(np.abs((rep[t] - rep[t - 1]) - (tru[t] - tru[t - 1]))[mask]))
    return np.mean(shim), 10 * np.log10(255 ** 2 / np.mean(err)), 10 * np.log10(255 ** 2 / np.mean(small)), mask.mean() * 100

variants = {"off": {"FACE_STEADY": "off"}, "now": {"FACE_STEADY": "now"}}
for w in sys.argv[1:]:
    variants[f"flow{w}"] = {"FACE_STEADY": "flow", "FACE_WMAX": w}
for clip in ("piano", "guitar", "guitar2"):
    base = None
    for name, env in variants.items():
        out = run(clip, name, env)
        s, e, sm, area = score(clip, out)
        print(f"{clip:8} {name:8} shimmer {s:.3f}  face PSNR full {e:.2f}  at source size {sm:.2f}  (face area {area:.1f}%)", flush=True)
