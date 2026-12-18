import filecmp
import sys
import time
from pathlib import Path

import enhance

real = enhance.run
for mode in sys.argv[1:]:

    def run(cmd, *a, mode=mode, **kw):
        if cmd[0] == enhance.RIFE_BIN:
            cmd = cmd[: cmd.index("-j")] if "-j" in cmd else cmd
            cmd = cmd + ["-j", mode]
        return real(cmd, *a, **kw)

    enhance.run = run
    folder = Path("threads-" + mode.replace(":", "-"))
    folder.mkdir()
    t = time.monotonic()
    frames = enhance.rife_run(
        Path("stress/edge-motion/input"), 144, folder, defer_crop=True
    )
    print(mode, time.monotonic() - t, flush=True)
    if len(frames) != 144 or enhance.FALLBACK["rife"]:
        raise RuntimeError("unexpected fallback")
    print(
        "different files",
        sum(
            not filecmp.cmp(p, Path("control/edge/seg_out") / p.name, shallow=False)
            for p in frames
        ),
        flush=True,
    )
