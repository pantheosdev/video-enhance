"""Measure both paired backend agreement and accuracy on withheld frames."""

import sys
from pathlib import Path

import cv2
import numpy as np
from guide import anchors, read


def output(out, i):
    return read(Path(out) / "seg_out" / f"{i + 1:08d}.png")[:1080]


def summarize(name, values):
    a = np.array(values)
    print(
        name,
        "MAE",
        a[:, 0].mean(),
        "max",
        a[:, 1].max(),
        "above32",
        int(a[:, 2].sum()),
        flush=True,
    )


def diff(a, b):
    delta = cv2.absdiff(a, b)
    return delta.mean(), delta.max(), (delta > 32).sum()


def stress(mode):
    paired, original, baseline = [], [], []
    for i in range(144):
        if i // 6 % 6 == 5 and i % 6:
            continue
        a, b = [output(f"stress-{backend}-{mode}", i) for backend in ("gpu", "edge")]
        x, y = [output("control/" + backend, i) for backend in ("gpu", "edge")]
        if not i % 6:
            assert np.array_equal(x, a) and np.array_equal(y, b)
            continue
        paired.append(diff(a, b))
        original.append(diff(x, b))
        baseline.append(diff(x, y))
    assert len(paired) == 100
    for name, data in [
        ("stock GPU vs stock split", baseline),
        ("guided GPU vs guided split", paired),
        ("stock GPU vs guided split", original),
    ]:
        summarize(name, data)
        print("window peaks", np.array(data)[:, 1].reshape(4, 25).max(1))


def held(mode, engine="gpu"):
    rows = []
    actual = list(anchors("held", engine))
    for j in range(10):
        for i in range(13):
            y = output("held-" + engine + "-" + mode, 18 * j + i)
            if i % 6 == 0:
                assert np.array_equal(y, read(actual[j * 3 + i // 6][0]))
                continue
            name = f"{j * 13 + i + 1:08d}.png"
            ref = Path("held/gpu-faces") / name
            ref = read(ref if ref.exists() else Path("held/gpu") / name)
            start = j * 3 + i // 6
            a, b = [read(actual[v][1]) for v in (start, start + 1)]
            mask = (
                cv2.blur(cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY), (9, 9))
                > 12
            )
            raw = read(Path("held/source") / name)
            delta = cv2.absdiff(
                cv2.resize(y, (1280, 720), interpolation=cv2.INTER_AREA), raw
            )
            raw_sum = delta[mask].sum()
            raw_count = mask.sum() * 3
            mask = cv2.resize(
                mask.astype("uint8"), (1920, 1080), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            e = cv2.absdiff(y, ref)
            rows.append(
                [
                    e.mean(),
                    e.max(),
                    (e > 32).sum(),
                    e[mask].sum(),
                    mask.sum() * 3,
                    np.square(e.astype("f")).mean(),
                    raw_sum,
                    raw_count,
                    delta.mean(),
                ]
            )
    for light, data in [("normal", rows[:60]), ("dark", rows[60:])]:
        summarize(engine + " " + mode + " " + light, data)
        a = np.array(data)
        print(
            "moving MAE",
            a[:, 3].sum() / a[:, 4].sum(),
            "source moving MAE",
            a[:, 6].sum() / a[:, 7].sum(),
            "source MAE",
            a[:, 8].mean(),
            "PSNR",
            10 * np.log10(255**2 / a[:, 5].mean()),
        )
    np.save("held-" + engine + "-" + mode + "/scores.npy", rows)


if __name__ == "__main__":
    {"stress": stress, "held": held}[sys.argv[1]](*sys.argv[2:])
