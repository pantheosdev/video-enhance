"""Route cleaned anchors through flow estimation and enhanced pixels through final warps."""

import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import enhance

H = 1088


def graph(dest, mode):
    extra = 512 if mode in ("compact", "adaptive", "linear") else H
    src = Path(enhance.RIFE_MODEL)
    raw = (src / "flownet.param").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c"
    ):
        raise ValueError("Unexpected RIFE graph")
    lines = raw.decode().splitlines()
    out = lines[:2]
    for line in lines[2:]:
        t = line.split()
        if t[0] == "Input":
            k = t[1][-1]
            out.append(line)
            if k != "2":
                out.extend(
                    [
                        f"Split input{k} 1 2 in{k} top{k} bottom{k}",
                        f"Crop pic{k} 1 1 top{k} rgb{k} -23309=1,0 -23310=1,{H} -23311=1,1",
                    ]
                )
            if k == "2":
                out.append(f"Crop time 1 1 in2 aux2 -23309=1,0 -23310=1,{H} -23311=1,1")
            elif mode in ("compact", "adaptive", "linear"):
                out.extend(
                    [
                        f"Crop guide{k} 1 1 bottom{k} strip{k} -23309=1,{H} -23310=1,{H + 480} -23311=1,1",
                        f"Split pieces{k} 1 3 strip{k} base{k} left{k} right{k}",
                        f"Crop main{k} 1 1 base{k} band{k} -23309=1,0 -23310=1,1280 -23311=1,2",
                        f"Crop first{k} 1 1 left{k} a{k} -23309=2,0,1280 -23310=2,240,1920 -23311=2,1,2",
                        f"Crop second{k} 1 1 right{k} b{k} -23309=2,240,1280 -23310=2,480,1920 -23311=2,1,2",
                        f"Concat row{k} 2 1 a{k} b{k} low{k} 0=2",
                        f"Concat unfold{k} 2 1 band{k} low{k} small{k} 0=1",
                        f"Interp enlarge{k} 1 1 small{k} full{k} 0=2 1=1.5 2=1.5",
                        f"Padding fill{k} 1 1 full{k} aux{k} 0=0 1=8 2=0 3=0 4=1",
                    ]
                )
            else:
                out.append(
                    f"Crop guide{k} 1 1 bottom{k} aux{k} -23309=1,{H} -23310=1,{H * 2} -23311=1,1"
                )
            continue
        if t[1] in ("splitncnn_0", "splitncnn_1", "splitncnn_2"):
            t[4] = "aux" + t[4][-1]
            if t[1] != "splitncnn_2":
                t[3] = "4"
                del t[6]
        if t[1] in ("warp_6", "warp_7"):
            t[4] = "rgb1" if t[1] == "warp_6" else "rgb0"
        if t[1] == "add_78":
            t[6] = "rendered"
        out.append(" ".join(t))
    out.append(f"Padding restore 1 1 rendered out0 0=0 1={extra} 2=0 3=0 4=0")
    out[1] = f"{len(out) - 2} {sum(int(l.split()[3]) for l in out[2:])}"
    dest.mkdir()
    (dest / "flownet.bin").symlink_to((src / "flownet.bin").resolve(strict=True))
    (dest / "flownet.param").write_text("\n".join(out) + "\n")


def read(p):
    x = cv2.imread(str(p))
    if x is None:
        raise ValueError(p)
    return x


def pad(x):
    if x.shape != (1080, 1920, 3):
        raise ValueError(x.shape)
    return cv2.copyMakeBorder(x, 0, 8, 0, 0, cv2.BORDER_REPLICATE)


def anchors(kind, engine):
    if kind == "held":
        for n in range(1, 31):
            name = f"{n:08d}.png"
            path = Path("sample", engine + "-faces", name)
            yield (
                path if path.exists() else Path("sample", engine, name),
                Path("sample/clean", name),
            )
    else:
        for i in range(2 if kind == "test" else 24):
            name = f"{i + 1:08d}.png"
            yield (
                Path("stress", engine + "-motion", "input", name),
                Path("stress/clean", name),
            )


def run(kind, engine, mode):
    if (
        kind not in ("test", "held", "stress")
        or engine not in ("gpu", "edge")
        or mode not in ("linear", "adaptive", "compact", "stock", "clean", "identity")
    ):
        raise ValueError("Unknown mode")
    out = Path(f"{kind}-{engine}-{mode}")
    src = out / "input"
    src.mkdir(parents=True)
    dst = out / "seg_out"
    dst.mkdir()
    model = enhance.RIFE_MODEL
    if mode != "stock":
        model = out / "rife-v4.6"
        graph(model, mode)
    start = time.monotonic()

    frames = list(anchors(kind, engine))
    gains = np.ones(len(frames))
    if mode in ("adaptive", "linear"):
        # One exposure per independent shot, estimated only on cleaned anchors.
        length = {"test": 2, "held": 3, "stress": 6}[kind]
        for start_idx in range(0, len(frames), length):
            chunk = frames[start_idx : start_idx + length]
            luma = [
                cv2.cvtColor(read(path)[::8, ::8], cv2.COLOR_BGR2GRAY)
                for _, path in chunk
            ]
            p90 = float(np.percentile(luma, 90))
            gains[start_idx : start_idx + length] = (
                np.clip(100 / max(p90, 1), 1, 3)
                if mode == "adaptive"
                else np.clip(180 / max(p90, 1), 1, 6)
            )
        print("guide gains", gains[::length], flush=True)

    def prepare(args):
        n, (a, b) = args
        x = pad(read(a))
        if mode in ("compact", "adaptive", "linear"):
            img = read(b)
            gain = gains[n - 1]
            if gain > 1:
                # Smooth shoulder, with black and white fixed.
                x8 = np.arange(256, dtype=np.float32)
                lut = np.rint(x8 * gain / (1 + (gain - 1) * x8 / 255)).astype(np.uint8)
                if mode == "linear":
                    lut = np.rint(np.minimum(x8 * gain, 255)).astype(np.uint8)
                img = cv2.LUT(img, lut)
            strip = np.hstack(
                (img[:480], np.vstack((img[480:, :640], img[480:, 640:])))
            )
            x = np.vstack((x, strip, np.zeros_like(strip[:32])))
        elif mode != "stock":
            guide = (
                x
                if mode == "identity"
                else pad(
                    cv2.resize(read(b), (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
                )
            )
            x = np.vstack((x, guide))
        assert cv2.imwrite(
            str(src / f"{n:08d}.png"), x, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )

    n = len(frames)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare, enumerate(frames, 1)))
    prepared = time.monotonic()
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
            str(n * 6),
            "-f",
            "%08d.png",
            "-j",
            "2:2:6",
        ],
        check=True,
    )
    print(
        out,
        "prepare",
        prepared - start,
        "RIFE",
        time.monotonic() - prepared,
        flush=True,
    )
    assert len(list(dst.glob("*.png"))) == 6 * n
    if mode == "identity":
        for i in range(7 if kind == "test" else n * 6):
            name = f"{i + 1:08d}.png"
            a, b = [
                read(p / "seg_out" / name)[:H] for p in (out, Path("control", engine))
            ]
            print(i, cv2.absdiff(a, b).max(), cv2.absdiff(a, b).mean(), flush=True)
            assert np.array_equal(a, b)


if __name__ == "__main__":
    run(*sys.argv[1:])
