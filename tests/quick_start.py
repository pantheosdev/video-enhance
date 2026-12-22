"""Measuring a large video once: same numbers, kept only while nothing changed."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "enhance.py").exists())
sys.path.insert(0, str(ROOT))
import enhance  # noqa: E402


class Remembered(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.cache = self.root / "a private name.mp4", self.root / "cache"
        self.src.write_bytes(b"video")
        self.made, self.clock = [], 0.0
        for p in (mock.patch.dict(os.environ, {"ENHANCE_CACHE": str(self.cache)}), mock.patch.object(enhance.time, "monotonic", self.tick)):
            p.start()
            self.addCleanup(p.stop)

    def tick(self):
        self.clock += 2.0          # everything seems to take two seconds
        return self.clock

    def ask(self, numbers=0.25, what=("look", 1)):
        return enhance.remembered(self.src, what, lambda: self.made.append(1) or numbers)

    def test_measured_once_until_something_changes(self):
        self.assertEqual([self.ask(), self.ask(9)], [0.25, 0.25])
        self.assertEqual(len(self.made), 1)
        self.assertEqual(self.ask([1, 2.5], ("look", 2)), [1, 2.5])         # another question
        self.src.write_bytes(b"other")
        os.utime(self.src, (1, 1))
        self.assertEqual(self.ask(7), 7)                                    # an edited video of the same length
        kept = list(self.cache.iterdir())
        self.assertEqual(len(kept), 3)
        self.assertFalse([f for f in kept if "private" in f.name or "private" in f.read_text()])

    def test_failures_and_damage(self):
        self.assertIsNone(self.ask(None))
        self.assertEqual(self.ask(0.0), 0.0)            # a failure isn't kept, a zero is
        self.assertEqual(self.ask(5), 0.0)
        for f in self.cache.iterdir():
            f.write_text("{dam")
        self.assertEqual(self.ask(4), 4)
        shutil.rmtree(self.cache)
        self.cache.write_text("in the way")             # nowhere to keep it: works all the same
        self.assertEqual(self.ask(3), 3)

    def test_old_ones_go(self):
        for i in range(230):
            self.ask(i, ("look", i))
        self.assertLessEqual(len(list(self.cache.iterdir())), 201)
        self.assertEqual(self.ask(0, ("look", 229)), 229)

    def test_quick_ones_leave_no_file(self):
        with mock.patch.object(enhance.time, "monotonic", lambda: 1.0):
            self.ask()
        self.assertFalse(self.cache.exists())


class Decoder(unittest.TestCase):
    def test_only_where_it_wins(self):
        with mock.patch.object(enhance.sys, "platform", "darwin"):
            self.assertTrue(enhance.apple_decoder({"codec_name": "hevc", "width": 3840, "height": 2160}))
            self.assertFalse(enhance.apple_decoder({"codec_name": "hevc", "width": 1920, "height": 1080}))
            self.assertFalse(enhance.apple_decoder({"codec_name": "h264", "width": 3840, "height": 2160}))
        with mock.patch.object(enhance.sys, "platform", "linux"):
            self.assertFalse(enhance.apple_decoder({"codec_name": "hevc", "width": 3840, "height": 2160}))

    def test_same_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=2560x1440:r=24:d=1", "-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le",
                            "-x265-params", "log-level=error", "-tag:v", "hvc1", str(src)], check=True)
            vs = next(s for s in enhance.ffprobe(src)["streams"] if s["codec_type"] == "video")
            hashes = [subprocess.run(["ffmpeg", "-v", "error", *way, "-i", str(src), "-vf", "scale=96:54:flags=area,format=rgb24", "-f", "md5", "-"], capture_output=True, check=True).stdout
                      for way in ([], enhance.apple_decoder(vs))]
            self.assertEqual(*hashes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
