import sys
import time
from pathlib import Path

import cv2
import numpy as np

import enhance


def load(p):
    x = cv2.imread(str(p))
    if x is None:
        raise ValueError(p)
    return x


def methods(mode):
    x = Path(mode) / "truth"
    x.mkdir()
    enhance.RIFE_MODEL = (
        Path.home() / "video-enhance/tools/rife/rife-v4.6"
        if mode == "control"
        else (Path(mode) / "rife-v4.6").resolve(strict=True)
    )
    t = time.monotonic()
    files = enhance.rife_run(Path("anchors"), 180, x, defer_crop=True)
    if len(files) != 180 or enhance.FALLBACK["rife"]:
        raise RuntimeError("unexpected fallback")
    print(mode, "720p seconds", time.monotonic() - t, flush=True)
    rows = []
    for j in range(10):
        for n in range(13):
            y = load(files[j * 18 + n])[:720]
            ref = load(f"truth/{j}-{n}.png")
            if n % 6 == 0:
                assert np.array_equal(y, ref)
                continue
            delta = cv2.absdiff(ref, y)
            left = n // 6 * 6
            diff = cv2.absdiff(
                load(f"truth/{j}-{left}.png"), load(f"truth/{j}-{left + 6}.png")
            )
            mask = cv2.blur(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), (9, 9)) > 12
            rows.append(
                [
                    delta.mean(),
                    np.square(delta.astype("f")).mean(),
                    delta[mask].sum(),
                    mask.sum() * 3,
                    (delta > 32).sum(),
                ]
            )
    np.save(Path(mode) / "truth.npy", rows)
    for lighting, r in zip(
        ("normal", "dark"), (np.array(rows[:60]), np.array(rows[60:]))
    ):
        print(
            mode,
            lighting,
            "MAE PSNR movingMAE over32",
            round(r[:, 0].mean(), 4),
            round(10 * np.log10(255**2 / r[:, 1].mean()), 4),
            round(r[:, 2].sum() / r[:, 3].sum(), 4),
            int(r[:, 4].sum()),
            flush=True,
        )


original = enhance.run


def run_controlled(cmd, *args, **kwargs):
    if cmd[0] == enhance.RIFE_BIN:
        if "-j" in cmd:
            cmd = cmd[: cmd.index("-j")]
        if mode in ("mix25", "mix50", "stage2", "stages"):
            cmd = cmd + ["-j", "2:2:6"]
    return original(cmd, *args, **kwargs)


enhance.run = run_controlled
for mode in sys.argv[1:]:
    methods(mode)
