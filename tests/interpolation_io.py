"""Exercise RIFE's Mac worker selection without invoking the model."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(
    0, str(root if (root / "enhance.py").exists() else root / "video-enhance")
)
import enhance


class WorkerTests(unittest.TestCase):
    def invoke(self, memory=24, size=(1920, 1080), cpu=False, count=48):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "1.png").touch()
            calls = []

            def fake(cmd, *args, **kwargs):
                calls.append(cmd)
                for i in range(count):
                    (work / "seg_out" / f"{i}.png").touch()
                return ""

            with (
                patch.object(enhance.sys, "platform", "darwin"),
                patch.object(enhance.os, "cpu_count", return_value=12),
                patch.object(
                    enhance.subprocess,
                    "check_output",
                    return_value=str(memory * 1024**3).encode(),
                ),
                patch.object(enhance, "png_size", return_value=size),
                patch.object(
                    enhance,
                    "frames_filter",
                    side_effect=lambda src, dst, *args: dst.mkdir(),
                ),
                patch.object(enhance, "run", side_effect=fake),
                patch.dict(enhance.FALLBACK, rife=cpu),
            ):
                enhance.rife_run(work, count, work, defer_crop=True)
            return calls[0]

    def test_hd(self):
        self.assertEqual(self.invoke()[-2:], ["-j", "2:2:6"])

    def test_preserve_other_jobs(self):
        for args in [
            {"memory": 16},
            {"size": (3840, 2160)},
            {"cpu": True},
            {"count": 12},
        ]:
            self.assertNotIn("-j", self.invoke(**args))


if __name__ == "__main__":
    unittest.main()
