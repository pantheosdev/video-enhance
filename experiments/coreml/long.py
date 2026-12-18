"""Run the 200-second benchmark with the validated pipeline and compare to stable."""

import filecmp
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import compare
from reproduce import ENGINE

sys.path.insert(0, str(ENGINE / "tests"))
import hd_benchmark


def verify(folder, original):
    log = (folder / "run.log").read_text()
    if (
        "Export checks passed" not in log
        or "Saved:" not in log
        or "processor" in log
        or "switching to" in log
        or log.count("pipelined frames") != 20
        or "Parallel Real-ESRGAN 2x via Core ML CPU_AND_NE" not in log
    ):
        raise ValueError("Invalid full benchmark. Inspect run.log")
    movie = folder / "hd.mp4"
    peak = max(
        int(row.split()[1]) for row in (folder / "memory.csv").read_text().splitlines()
    )
    print(f"Peak sampled RSS {peak / 1024:.1f} MiB")
    print(next(line.strip() for line in log.splitlines() if "Time taken:" in line))
    for stream in ("v:0", "a:0"):
        data = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                stream,
                "-show_entries",
                "frame=pts,duration,nb_samples",
                "-of",
                "json",
                movie,
            ]
        )
        hd_benchmark.check_timeline(json.loads(data)["frames"], stream == "v:0")
    print("Exact 4,800-frame video and 9,600,000-sample audio timeline")
    compare.check(str(original), str(movie))


def main():
    base = Path(sys.argv[1]).resolve(strict=True)
    staged = (base / "pipeline-stage/enhance.py").read_text()
    corrected = 'plan["eye_spacing"] = True' in staged
    original = ENGINE / (
        "previews/hd/1.6/eyes/long/hd.mp4" if corrected else "previews/hd/hd.mp4"
    )
    if hd_benchmark.sha(original) != (
        hd_benchmark.EYES if corrected else hd_benchmark.ORIGINAL
    ):
        raise ValueError("Changed control movie")
    if not filecmp.cmp(base / "ab/NE.mp4", base / "ab/Parallel.mp4", shallow=False):
        raise ValueError("Verify serial and parallel agreement first")
    folder = base / "long"
    if sys.argv[2:] == ["--verify"]:
        return verify(folder, original)
    if (
        len(sys.argv) != 2
        or sys.prefix == sys.base_prefix
        or Path(sys.prefix).resolve() == (ENGINE / "venv").resolve()
    ):
        raise ValueError("Use the lab interpreter with the completed run directory")
    worker = (base / "pipeline-stage/enhance.py").resolve(strict=True)
    entry = base / "bin"
    entry.mkdir()
    wrapper = entry / "enhance-video"
    wrapper.write_text(
        "#!/bin/sh\nexec " + shlex.join([sys.executable, "-u", str(worker)]) + ' "$@"\n'
    )
    wrapper.chmod(0o700)
    os.environ.update(
        PATH=str(entry) + os.pathsep + os.environ["PATH"],
        ENHANCE_LAB_MODEL=str((base / "hd.mlmodelc").resolve(strict=True)),
        PYTORCH_ENABLE_MPS_FALLBACK="1",
    )
    hd_benchmark.render(folder, ENGINE / "previews/hd/test.mp4")
    verify(folder, original)


if __name__ == "__main__":
    main()
