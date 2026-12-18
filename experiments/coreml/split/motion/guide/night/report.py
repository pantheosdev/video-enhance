"""Print per-clip tables from night.py's scores.json. Lower is better throughout.

report.py WORK [CLIP_NAME ...]
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

# Columns in a row: five errors each against the enhanced frame, source and installed path
REF, SRC, NOW = 0, 5, 10


def moving(rows, at):
    """Mean error over all moving pixels of the clip, not a mean of frame means."""
    share = rows[:, 15]
    return float((rows[:, at] * share).sum() / max(share.sum(), 1e-12))


def main(work, *names):
    data = json.loads(Path(work, "scores.json").read_text())
    clips = data["clips"]
    names = list(names) or [f"clip {j + 1}" for j in range(clips)]
    modes = data["modes"]
    rows = {m: np.array(v["rows"], dtype=float) for m, v in modes.items()}
    base = rows["gpu-stock"]
    for j, clip in enumerate(names):
        share = base[j][:, 15].mean()
        print(f"\n### {clip} ({share:.1%} moving)\n")
        print(
            "| Mode | Moving MAE vs enhanced | Moving MAE vs source | Over 32 vs enhanced "
            "| PSNR vs enhanced | Frames better / worse | Over 32 vs installed "
            "| Peak vs installed |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m, r in rows.items():
            r, b = r[j], base[j]
            delta = r[:, REF] - b[:, REF]
            psnr = 10 * np.log10(255**2 / r[:, REF + 4].mean())
            print(
                f"| {m} | {moving(r, REF):.4f} ({moving(r, REF) - moving(b, REF):+.4f}) "
                f"| {moving(r, SRC):.4f} ({moving(r, SRC) - moving(b, SRC):+.4f}) "
                f"| {r[:, REF + 3].sum():,.0f} "
                f"({100 * (r[:, REF + 3].sum() / max(b[:, REF + 3].sum(), 1) - 1):+.2f}%) "
                f"| {psnr:.3f} | {(delta < 0).sum()} / {(delta > 0).sum()} "
                f"| {r[:, NOW + 3].sum():,.0f} | {r[:, NOW + 2].max():.0f} |"
            )
    print("\n### Across clips\n")
    print(
        "| Mode | Clips better / worse vs enhanced | vs source | fewer / more over 32 "
        "| Seconds, median | Seconds, all | Repeats identical | Guide gain |"
    )
    print("|---|---:|---:|---:|---:|---|---|---|")
    for m, r in rows.items():
        cells = []
        for at in (REF, SRC):
            d = [moving(r[j], at) - moving(base[j], at) for j in range(clips)]
            cells.append(f"{sum(x < 0 for x in d)} / {sum(x > 0 for x in d)}")
        d = (r[:, :, REF + 3] - base[:, :, REF + 3]).sum(axis=1)
        cells.append(f"{(d < 0).sum()} / {(d > 0).sum()}")
        v = modes[m]
        gains = sorted(set(v["gains"].values()))
        span = f"{gains[0]:g} to {gains[-1]:g}" if gains else ""
        print(
            f"| {m} | {' | '.join(cells)} | {statistics.median(v['seconds']):.2f} "
            f"| {', '.join(f'{s:.2f}' for s in v['seconds'])} "
            f"| {'yes' if len(set(v['digest'])) == 1 else 'NO'} | {span} |"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
