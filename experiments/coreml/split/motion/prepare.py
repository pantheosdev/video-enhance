import json
import sys
from pathlib import Path

import enhance

folder = Path(sys.argv[1])
slots = [206, 296, 365, 479]
Path("source").mkdir()
for k, slot in enumerate(slots):
    temp = Path(f"slot-{slot}")
    enhance.extract(folder / "prep.mkv", slot - 2, 6, 4, "bt709", "tv", temp)
    for i, path in enumerate(sorted(temp.glob("*.png"))):
        path.rename(Path("source") / f"{6 * k + i + 1:08d}.png")
    temp.rmdir()
Path("timeline.json").write_text(
    json.dumps({"end": 24, "cuts": [6, 12, 18], "eye_spacing": True})
)
