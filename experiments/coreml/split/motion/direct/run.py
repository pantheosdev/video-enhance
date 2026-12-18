import sys
import time
from pathlib import Path

import enhance

base = enhance.RIFE_MODEL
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
    enhance.RIFE_MODEL = (
        base if mode == "control" else (Path(mode) / "rife-v4.6").resolve(strict=True)
    )
    for source in ["edge", "gpu"]:
        src = Path("stress") / (source + "-motion") / "input"
        out = Path(mode) / source
        out.mkdir(parents=True)
        t = time.monotonic()
        frames = enhance.rife_run(src, 144, out, defer_crop=True)
        if len(frames) != 144 or enhance.FALLBACK["rife"]:
            raise RuntimeError("unexpected fallback")
        print(mode, source, time.monotonic() - t, flush=True)
