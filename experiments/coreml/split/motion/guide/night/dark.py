"""Single-pass motion experiments. Never mix withheld frames into the inputs."""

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


def clip(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def transform(x, mode):
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if mode == "mono":
        gray = y * 2
    elif mode == "local":
        low = cv2.GaussianBlur(y, (0, 0), 5)
        gray = y + 1.5 * (y - low)
    elif mode == "smooth":
        gray = cv2.GaussianBlur(y, (0, 0), 1.25) * 2
    elif mode == "offset":
        gray = y + 65
    elif mode == "neutral":
        gray = y
    elif mode == "soft":
        return cv2.GaussianBlur(x, (0, 0), 1.25)
    elif mode in ("pool", "compact"):
        return x
    else:
        raise ValueError(mode)
    return cv2.cvtColor(clip(gray), cv2.COLOR_GRAY2BGR)


def frame(folder, engine, i):
    p = Path(folder) / f"{engine}-faces" / f"{i:08d}.png"
    return read(p if p.exists() else Path(folder) / engine / p.name)


def render(mode, engine, start):
    folder = Path(engine + "-" + mode)
    src = folder / "input"
    dst = folder / "seg_out"
    src.mkdir(parents=True)
    dst.mkdir()
    model = enhance.RIFE_MODEL
    if mode != "stock":
        model = folder / "rife-v4.6"
        graph(model, "compact")
        if mode == "pool":
            p = model / "flownet.param"
            lines = p.read_text().splitlines()
            for k, l in enumerate(lines):
                if "upsample_9 " in l:
                    lines[k] = "Pooling coarse 1 1 17 18 0=1 1=8 2=8 5=1"
                if "upsample_12 " in l:
                    lines[k] = "Pooling second 1 1 97 98 0=1 1=4 2=4 5=1"
            p.write_text("\n".join(lines) + "\n")

    def prepare(n):
        idx = start * 3 + n
        a = pad(frame("sample", engine, idx))
        if mode != "stock":
            x = transform(frame("sample", "clean", idx), mode)
            strip = np.hstack([x[:480], np.vstack([x[480:, :640], x[480:, 640:]])])
            a = np.vstack([a, strip, np.zeros_like(strip[:32])])
        if not cv2.imwrite(
            str(src / f"{n:08d}.png"), a, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(src)

    t = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare, range(1, 13)))
    with (folder / "rife.log").open("wb") as log:
        subprocess.run(
            [
                enhance.RIFE_BIN,
                "-i",
                src,
                "-o",
                dst,
                "-m",
                model,
                "-n",
                "72",
                "-f",
                "%08d.png",
                "-j",
                "2:2:6",
            ],
            stderr=log,
            check=True,
        )
    print(folder, "seconds", round(time.monotonic() - t, 3), flush=True)
    assert len(list(dst.glob("*.png"))) == 72
    return dst


def score(dst, engine, start):
    rows = []
    for j in range(4):
        for i in range(13):
            y = read(dst / f"{j * 18 + i + 1:08d}.png")[:1080]
            idx = (start + j) * 3 + i // 6 + 1
            if i % 6 == 0:
                assert np.array_equal(y, frame("sample", engine, idx))
                continue
            if i % 6 == 1:
                a, b = [frame("sample", "clean", k) for k in (idx, idx + 1)]
                mask = (
                    cv2.blur(
                        cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY), (9, 9)
                    )
                    > 12
                )
                large = cv2.resize(
                    mask.astype("uint8"), (1920, 1080), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            name = (start + j) * 13 + i + 1
            ref = frame("held", "gpu", name)
            src = frame("held", "source", name)
            e = cv2.absdiff(y, ref)
            raw = cv2.absdiff(
                cv2.resize(y, (1280, 720), interpolation=cv2.INTER_AREA), src
            )
            rows.append(
                [
                    e.mean(),
                    e.max(),
                    (e > 32).sum(),
                    e[large].sum(),
                    large.sum() * 3,
                    np.square(e.astype("f")).mean(),
                    raw[mask].sum(),
                    mask.sum() * 3,
                    raw.mean(),
                ]
            )
    np.save(dst.parent / "scores.npy", rows)
    report(dst.parent, np.array(rows))


def report(name, r):
    a = r.reshape(4, 10, 9).sum(axis=1)
    s = a.sum(0)
    print(
        name,
        "moving",
        round(s[3] / s[4], 5),
        round(s[6] / s[7], 5),
        "over32",
        int(s[2]),
        "MAE",
        round(s[0] / 40, 5),
        "PSNR",
        round(10 * np.log10(255**2 * 40 / s[5]), 4),
        "raw windows",
        np.round(a[:, 6] / a[:, 7], 4),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    start = {"paris": 6, "night": 0}[sys.argv[1]]
    for arg in sys.argv[2:]:
        engine, mode = arg.split("-")
        score(render(mode, engine, start), engine, start)
