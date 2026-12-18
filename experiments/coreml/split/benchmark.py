"""Run only in a fresh lab directory after staging a split worker."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare
from reproduce import ENGINE

sys.path.insert(0, str(ENGINE / "tests"))
import hd_benchmark


def verify(folder):
    log = (folder / "run.log").read_text()
    if (
        "Export checks passed" not in log
        or "Saved:" not in log
        or "processor" in log
        or "switching to" in log
        or log.count("pipelined frames") != 20
        or "Split Real-ESRGAN 2x via Metal and Core ML CPU_AND_NE" not in log
    ):
        raise RuntimeError("Invalid backend or export. Read run.log")
    peak = max(
        int(row.split()[1]) for row in (folder / "memory.csv").read_text().splitlines()
    )
    print("Peak sampled RSS MiB", round(peak / 1024, 1))
    print("Reused boundaries", log.count("split: reused verified overlap frame"))
    print(
        next(line.strip() for line in log.splitlines() if "Time taken:" in line),
        flush=True,
    )
    original = ENGINE / "previews/hd/1.6/eyes/long/hd.mp4"
    if hd_benchmark.sha(original) != hd_benchmark.EYES:
        raise RuntimeError("Changed control movie")
    movie = folder / "hd.mp4"
    compare.check(str(original), str(movie))
    subprocess.run(
        [
            sys.executable,
            HERE.parent.parent / "review/local_changes.py",
            original,
            movie,
        ],
        check=True,
    )


def main():
    worker = Path("pipeline-stage/enhance.py").resolve(strict=True)
    if (
        sys.prefix == sys.base_prefix
        or Path(sys.prefix).resolve() == (ENGINE / "venv").resolve()
        or "2.5.5-split-" not in worker.read_text()
        or not Path(os.environ["ENHANCE_LAB_MODEL"]).is_dir()
    ):
        raise ValueError(
            "Use the isolated lab interpreter, split worker and compiled body"
        )
    os.environ["ENHANCE_LAB_MODEL"] = str(
        Path(os.environ["ENHANCE_LAB_MODEL"]).resolve(strict=True)
    )
    print(
        next(
            line
            for line in worker.read_text().splitlines()
            if line.startswith("VERSION = ")
        ),
        flush=True,
    )
    folder = Path("long").resolve()
    if sys.argv[1:] == ["--verify"]:
        return verify(folder)
    if len(sys.argv) > 1:
        raise ValueError("Unknown arguments")
    entry = Path("bin").resolve()
    entry.mkdir()
    wrapper = entry / "enhance-video"
    wrapper.write_text(
        "#!/bin/sh\nexec " + shlex.join([sys.executable, "-u", str(worker)]) + ' "$@"\n'
    )
    wrapper.chmod(0o700)
    os.environ.update(
        PATH=str(entry) + os.pathsep + os.environ["PATH"],
        PYTORCH_ENABLE_MPS_FALLBACK="1",
    )
    hd_benchmark.render(folder, ENGINE / "previews/hd/test.mp4")
    verify(folder)


if __name__ == "__main__":
    main()
