import sys, shutil
from pathlib import Path

root = Path.home() / "video-enhance"
sys.path.insert(0, str(root))
import enhance

original = enhance.extract


def section(prep, start, count, *args, **kwargs):
    original(prep, 360, 41, *args, **kwargs)
    shutil.copytree(args[3], "source")
    raise SystemExit(0)


enhance.extract = section
enhance.main(
    [
        "--res",
        "1080",
        "--fps",
        "24",
        "--model",
        "real",
        "--faces",
        "--cleanup",
        "full",
        "--stabilize",
        "--shadows",
        "auto",
        "--out",
        str(Path("unused.mp4").resolve()),
        str(root / "previews/hd/test.mp4"),
    ]
)
