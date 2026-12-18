"""Compare two face_repair.py versions on copies of the same PNG frames.

Run with the installed venv on an Apple Silicon Mac. Pass the previous script
and a directory of full-resolution PNG frames, then any normal face options.
"""
import argparse
import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--install", type=Path, default=Path.home() / "video-enhance")
    args, options = parser.parse_known_args()
    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        parser.error("No PNG files")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        elapsed = []
        for label, script in (("before", args.baseline), ("after", args.install / "face_repair.py")):
            dest = root / label
            dest.mkdir()
            for frame in frames:
                shutil.copyfile(frame, dest / frame.name)
            start = time.monotonic()
            result = subprocess.run([sys.executable, script, dest, *options, "--device", "mps",
                                     "--codeformer-dir", args.install / "tools/CodeFormer",
                                     "--state", dest / "tracks.npz", "--stats", dest / "stats.json"],
                                    capture_output=True, text=True)
            elapsed.append(time.monotonic() - start)
            if result.returncode or "skipped one face" in result.stderr:
                raise SystemExit(result.stderr)
            stats = json.loads((dest / "stats.json").read_text())
            if stats["device"] != "mps":
                raise SystemExit("MPS unavailable")
            print(label, round(elapsed[-1], 3), "seconds", stats, flush=True)
        for name in [f.name for f in frames] + ["tracks.npz", "stats.json"]:
            if not filecmp.cmp(root / "before" / name, root / "after" / name, shallow=False):
                raise SystemExit(f"Output changed in {name}")
        print(f"Identical frames, tracking state and statistics. Time saved: {1-elapsed[1]/elapsed[0]:.1%}")


if __name__ == "__main__":
    main()
