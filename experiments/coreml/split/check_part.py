import filecmp
import time
from pathlib import Path

import pipeline

import restore

root = Path.home() / "video-enhance"
models = {}
base = Path("../stress").resolve()
for ci, offset in enumerate([0, 11]):
    folder = Path(f"part{ci}")
    folder.mkdir()
    src, clean, up = [folder / d for d in ("src", "clean", "up")]
    src.mkdir()
    clean.mkdir()
    for i in range(12):
        name = f"{i + offset + 1:08d}.png"
        (src / name).symlink_to(base / "source" / name)
    then = time.monotonic()
    pipeline.process(
        "cleanup",
        [
            str(src),
            str(clean),
            "--weights",
            str(root / "tools/restore/scunet_color_real_psnr.pth"),
            "--device",
            "mps",
        ],
        restore,
        models,
    )
    pipeline.process(
        "upscale",
        [
            str(clean),
            str(up),
            "--weights",
            str(root / "tools/backup/RealESRGAN_x2plus.pth"),
            "--scale",
            "2",
            "--device",
            "mps",
            "--require-gpu",
            "--fit",
            "1920",
            "1080",
            "--mix",
            "1.0",
        ],
        None,
        models,
    )
    print("Elapsed", round(time.monotonic() - then, 3), flush=True)
    for f in src.glob("*.png"):
        for dest, ref in ((clean, "clean"), (up, "edge")):
            if not filecmp.cmp(dest / f.name, base / ref / f.name, shallow=False):
                raise RuntimeError(f"Mismatch {f.name} {ref}")
    print("All 12 clean and 12 fitted PNGs exactly match serial processing", flush=True)
