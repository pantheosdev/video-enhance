"""Compare motion candidates with the installed GPU path, one clip at a time.

    night.py WORK [--repeat 3] [MODE ...]

WORK holds held/{source,clean,gpu} with 13 real frames per clip and
sample/{clean,gpu,edge} with frames 1, 7 and 13 of each clip as anchors. A mode is
ENGINE-GRAPH: the engine that upscaled the anchors, and the motion graph. gpu-stock is
the installed path. Results go to WORK/runs, which must not exist yet.

Each clip has two six-step intervals, so ten generated frames with a real withheld
frame to compare with. Joins between clips and the tail after the last anchor are never
scored.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import enhance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guide import graph, pad, read

MODES = [
    "gpu-stock",
    "gpu-compact",
    "edge-stock",
    "edge-pool",
    "edge-poolguide",
    "edge-clean",
    "edge-compact",
    "edge-adaptive",
    "edge-linear",
]
PACKED = ("compact", "adaptive", "linear", "poolguide")
STEPS = [i for i in range(13) if i % 6]


def name(i):
    """Files are numbered from one."""
    return f"{i + 1:08d}.png"


def gain_table(clean, kind):
    """The same per-shot brightness curve as guide.py, from the cleaned anchors only."""
    gray = [cv2.cvtColor(x[::8, ::8], cv2.COLOR_BGR2GRAY) for x in clean]
    p90 = max(float(np.percentile(gray, 90)), 1)
    x = np.arange(256, dtype=np.float32)
    if kind == "adaptive":
        gain = float(np.clip(100 / p90, 1, 3))
        y = x * gain / (1 + (gain - 1) * x / 255)
    else:
        gain = float(np.clip(180 / p90, 1, 6))
        y = np.minimum(x * gain, 255)
    return gain, np.rint(y).astype(np.uint8)


def build(folder, kind):
    """The model folder for one graph. Every variant shares the original weights."""
    model = folder / "rife-v4.6"
    if kind == "stock":
        return enhance.RIFE_MODEL
    if kind == "pool":
        src = Path(enhance.RIFE_MODEL)
        model.mkdir()
        (model / "flownet.bin").symlink_to((src / "flownet.bin").resolve(strict=True))
        param = (src / "flownet.param").read_text()
    else:
        graph(model, "clean" if kind == "clean" else "compact")
        param = (model / "flownet.param").read_text()
    if kind in ("pool", "poolguide"):
        lines, changed = param.splitlines(), 0
        for k, line in enumerate(lines):
            if line.split()[1:2] == ["upsample_9"]:
                lines[k] = "Pooling coarse 1 1 17 18 0=1 1=8 2=8 5=1"
                changed += 1
            if line.split()[1:2] == ["upsample_12"]:
                lines[k] = "Pooling second 1 1 97 98 0=1 1=4 2=4 5=1"
                changed += 1
        if changed != 2:
            raise ValueError("Unexpected RIFE graph")
        param = "\n".join(lines) + "\n"
    (model / "flownet.param").write_text(param)
    return model


def render(work, folder, mode, clips):
    """Make all frames for one mode. Returns the seconds for packing plus RIFE."""
    engine, kind = mode.split("-")
    src, dst = folder / "input", folder / "seg_out"
    src.mkdir(parents=True)
    dst.mkdir()
    model = build(folder, kind)
    start = time.monotonic()
    tables = {}
    if kind in ("adaptive", "linear"):
        for j in range(clips):
            shots = [read(work / "sample/clean" / name(j * 3 + k)) for k in range(3)]
            tables[j] = gain_table(shots, kind)

    def prepare(n):
        x = pad(read(work / "sample" / engine / name(n)))
        if kind in PACKED or kind == "clean":
            img = read(work / "sample/clean" / name(n))
            if tables:
                img = cv2.LUT(img, tables[n // 3][1])
            if kind == "clean":
                full = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
                x = np.vstack((x, pad(full)))
            else:
                low = np.vstack((img[480:, :640], img[480:, 640:]))
                strip = np.hstack((img[:480], low))
                x = np.vstack((x, strip, np.zeros_like(strip[:32])))
        assert cv2.imwrite(str(src / name(n)), x, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare, range(clips * 3)))
    command = [enhance.RIFE_BIN, "-i", src, "-o", dst, "-m", model]
    command += ["-n", str(clips * 18), "-f", "%08d.png", "-j", "2:2:6"]
    with (folder / "rife.log").open("wb") as log:
        subprocess.run(command, stderr=log, check=True)
    seconds = time.monotonic() - start
    # Without Metal access this program quietly uses the processor: 10x slower, and the
    # pixels differ. Such a run says nothing about the app.
    text = (folder / "rife.log").read_text()
    if "Apple" not in text or "failed" in text or "VK_ERROR" in text:
        raise RuntimeError(f"RIFE did not run on the GPU. See {folder / 'rife.log'}")
    if len(list(dst.glob("*.png"))) != clips * 18:
        raise RuntimeError("Missing frames")
    return seconds, {j: round(t[0], 3) for j, t in tables.items()}


def digest(dst):
    h = hashlib.sha256()
    for p in sorted(dst.glob("*.png")):
        h.update(read(p).tobytes())
    return h.hexdigest()


def errors(a, b, mask):
    e = cv2.absdiff(a, b)
    return [
        float(e[mask].mean()) if mask.any() else 0.0,
        float(e.mean()),
        int(e.max()),
        int((e > 32).sum()),
        float(np.square(e.astype("f")).mean()),
    ]


def score(work, dst, mode, clips, base):
    """rows[clip][step] = errors vs the enhanced withheld frame, the withheld source
    frame and the installed path's frame for the same moment, plus the moving share."""
    engine = mode.split("-")[0]
    rows = []
    for j in range(clips):
        clean = [read(work / "sample/clean" / name(j * 3 + k)) for k in range(3)]
        for k in range(3):
            # The anchors themselves must come through untouched, in the right place
            got = read(dst / name(j * 18 + k * 6))[:1080]
            assert np.array_equal(got, read(work / "sample" / engine / name(j * 3 + k)))
            held = read(work / "held/clean" / name(j * 13 + k * 6))
            assert np.array_equal(held, clean[k])
        clip = []
        for i in STEPS:
            a, b = clean[i // 6], clean[i // 6 + 1]
            gray = cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY)
            small = cv2.blur(gray, (9, 9)) > 12
            large = cv2.resize(
                small.astype("uint8"), (1920, 1080), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            y = read(dst / name(j * 18 + i))[:1080]
            y720 = cv2.resize(y, (1280, 720), interpolation=cv2.INTER_AREA)
            ref = read(work / "held/gpu" / name(j * 13 + i))
            src = read(work / "held/source" / name(j * 13 + i))
            now = read(base / name(j * 18 + i))[:1080]
            clip.append(
                errors(y, ref, large)
                + errors(y720, src, small)
                + errors(y, now, large)
                + [float(small.mean())]
            )
        rows.append(clip)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("modes", nargs="*", default=MODES)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    held = len(list((a.work / "held/source").glob("*.png")))
    clips = held // 13
    if not clips or held != clips * 13:
        raise ValueError("Expected 13 frames per clip")
    for engine in ("clean", "gpu", "edge"):
        if len(list((a.work / "sample" / engine).glob("*.png"))) != clips * 3:
            raise ValueError(f"Expected three {engine} anchors per clip")
    modes = ["gpu-stock"] + [m for m in a.modes if m != "gpu-stock"]
    runs = a.work / "runs"
    runs.mkdir()
    out = {"clips": clips, "modes": {}}
    # Rounds go through every mode in turn, so heat or background work hits all alike
    for r in range(a.repeat):
        for m in modes:
            seconds, gains = render(a.work, runs / f"{m}-{r}", m, clips)
            row = out["modes"].setdefault(m, {"seconds": [], "digest": []})
            row["seconds"].append(round(seconds, 3))
            row["digest"].append(digest(runs / f"{m}-{r}/seg_out"))
            row["gains"] = gains
            print(r, m, row["seconds"][-1], row["digest"][-1][:12], flush=True)
    base = runs / "gpu-stock-0/seg_out"
    for m in modes:
        rows = score(a.work, runs / f"{m}-0/seg_out", m, clips, base)
        out["modes"][m]["rows"] = rows
        print("scored", m, flush=True)
    (a.work / "scores.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
