"""Flag abrupt changes within generated pictures and retry whole independent tracks."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def thumbnail(frame):
    if frame is None or frame.shape not in ((1080, 1920, 3), (1088, 1920, 3)):
        raise ValueError("Expected 1080p BGR frames with optional bottom padding")
    img = cv2.resize(frame[:1080], (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.blur(img.astype(np.float32), (6, 6))


def score(frames):
    if len(frames) != 7:
        raise ValueError("Expected two endpoints and five generated pictures")
    return float(np.abs(np.diff(np.stack(frames), n=2, axis=0)).max())


def select(read, count, cuts, *, retry_pair=False):
    if (
        count < 1
        or list(cuts) != sorted(set(cuts))
        or any(not 0 < c < count for c in cuts)
    ):
        raise ValueError("Invalid independent window boundaries")
    flags = {}
    selected = set()
    for start, end in zip([0, *cuts], [*cuts, count], strict=True):
        prev = read(6 * start)
        for i in range(start, end - 1):
            frames = [prev] + [read(i * 6 + j) for j in range(1, 7)]
            prev = frames[-1]
            value = score(frames)
            if value > 110:
                flags[i] = value
                selected.update((i, i + 1) if retry_pair else range(start, end))
    return flags, selected


def stage(folder, *, retry_pair=False):
    # This fixture contains four independently tracked six-picture windows.
    def read(i):
        path = folder / "edge-motion" / "seg_out" / f"{i + 1:08d}.png"
        return thumbnail(cv2.imread(str(path)))

    flags, selected = select(read, 24, [6, 12, 18], retry_pair=retry_pair)
    print("Flagged transitions", flags, "retry frames", sorted(selected), flush=True)
    for dst in ("selected", "safe"):
        (folder / dst).mkdir()
    for i in range(24):
        name = f"{i + 1:08d}.png"
        src, dst = ("clean", "selected") if i in selected else ("edge", "safe")
        (folder / dst / name).symlink_to((folder / src / name).resolve(strict=True))
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair-only",
        action="store_true",
        help="Negative control without track context",
    )
    stage(Path.cwd(), retry_pair=parser.parse_args().pair_only)
