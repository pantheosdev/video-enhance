"""Stage the experimental split worker without touching an installed export."""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reproduce import stage


def prepare(precision, overlap=False):
    if precision not in ("metal", "mixed", "edge"):
        raise ValueError("Expected metal, mixed or edge")
    area = stage(parallel=True)
    shutil.copy2(HERE / "split_esr.py", area)
    shutil.copy2(HERE / "background.py", area)
    subprocess.run(
        ["patch", "-F", "0", "-i", str(HERE / "split.patch"), "pipeline.py"],
        cwd=area,
        check=True,
    )
    # Keep all Metal calls on the cleanup thread. PNG fitting and the
    # Neural Engine body can still run independently of the next cleanup.
    restore = area / "restore.py"
    contents = restore.read_text()
    marker = "if pool and img.size <= 3 * 1280 * 720:"
    if contents.count(marker) != 1:
        raise ValueError("Unexpected cleanup scheduling")
    restore.write_text(
        contents.replace(
            marker, "if pool and on_clean is None and img.size <= 3 * 1280 * 720:"
        )
    )
    main = area / "enhance.py"
    version = "2.5.5-parallel-lab"
    s = main.read_text()
    if s.count(version) != 1:
        raise ValueError("Unexpected engine")
    main.write_text(s.replace(version, "2.5.5-split-separate-" + precision + "-lab"))
    worker = area / "pipeline.py"
    s = worker.read_text()
    if s.count('precision="edge"') != 1:
        raise ValueError("Unexpected split mode")
    worker.write_text(
        s.replace('precision="edge"', f"precision={precision!r}, separate=True")
    )
    if overlap:
        if precision != "edge":
            raise ValueError("Only the edge benchmark supports overlapped encoding")
        subprocess.run(
            ["patch", "-F", "0", "-i", str(HERE / "encode.patch"), "enhance.py"],
            cwd=area,
            check=True,
        )
    for f in area.glob("*.py"):
        compile(f.read_text(), str(f), "exec")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--overlap"]):
        raise ValueError("Expected precision and optional --overlap")
    prepare(sys.argv[1], len(sys.argv) == 3)
