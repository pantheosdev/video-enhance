"""20, 24 or 25 pictures a second stored at 30, or 24, 48 or 50 at 60, some shown twice: found, and nothing else is taken for it."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import numpy as np
import enhance


def pan(n, rate, order=None, speed=3, stored=30):
    """A textured picture that moves on with every real picture. order: which real picture each stored one shows."""
    rng = np.random.default_rng(1)
    import cv2
    wide = cv2.GaussianBlur(rng.normal(0, 1, (180, 320 + speed * n + 8)).astype(np.float32), (0, 0), 2)
    wide = np.clip(120 + 45 * wide / wide.std(), 0, 255).astype(np.uint8)
    order = order or [int(i * rate / stored + 1e-6) for i in range(n)]
    return b"".join(wide[:, speed * k:speed * k + 320].tobytes() for k in order)


class Rhythm(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def save(self, raw, quality=23, name="v.mp4", stored=30):
        path = Path(self.dir.name) / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180", "-r", str(stored), "-i", "-",
                        "-c:v", "libx264", "-crf", str(quality), "-pix_fmt", "yuv420p", str(path)], input=raw, check=True)
        return path

    def look(self, path):
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
        return enhance.uneven_rhythm(path, "0:0", 0.0, float(info["format"]["duration"]), info["streams"][0])

    def test_found(self):
        for stored, rate, kind in ((30, 20, (3, 2)), (30, 24, (5, 4)), (30, 25, (6, 5)), (60, 24, (5, 2)), (60, 48, (5, 4)), (60, 50, (6, 5))):
            for quality in (20, 32):
                with self.subTest(stored=stored, rate=rate, quality=quality):
                    self.assertEqual(self.look(self.save(pan(3 * stored, rate, stored=stored), quality, stored=stored)), kind)

    def test_ordinary_video_is_left_alone(self):
        rng = np.random.default_rng(2)
        lost, k = [], 0
        for i in range(120):                                # lost here and there, in no rhythm
            k += rng.random() > 0.2
            lost.append(int(k))
        cases = dict(real_30=list(range(120)), doubled_15=[i // 2 for i in range(120)], lost=lost,
                     only_the_first_half=[int(i * .8) if i < 60 else i - 12 for i in range(120)],
                     drawing_on_twos=[int(i * .8) // 2 for i in range(120)], still=[0] * 120)
        for name, order in cases.items():
            with self.subTest(name):
                self.assertIsNone(self.look(self.save(pan(120, 30, order=order))))
        for rate in (60, 30, 25, 20, 15):                   # at 60: all new, doubled, no steady rhythm, three and four times
            with self.subTest(rate_at_60=rate):
                self.assertIsNone(self.look(self.save(pan(180, rate, stored=60), stored=60)))

    def plan(self, path, *more):
        got = subprocess.run([sys.executable, str(Path(enhance.__file__)), "--dry-run", *more, str(path)], capture_output=True, text=True)
        return got.stdout + got.stderr

    def test_the_plan_uses_the_real_rate(self):
        path = self.save(pan(90, 24))
        self.assertIn("24 real pictures a second", self.plan(path))
        self.assertIn("frame rate: 24 fps", self.plan(path))
        self.assertIn("frame rate: 24 fps", self.plan(self.save(pan(180, 24, stored=60), name="x.mp4", stored=60)))
        self.assertIn("20 → 30 fps", self.plan(self.save(pan(90, 20), name="w.mp4")))
        self.assertNotIn("real pictures a second", self.plan(path, "--fps", "keep"))        # the file's own rate was asked for
        self.assertNotIn("real pictures a second", self.plan(path, "--evidence"))           # every stored picture stays

    def test_the_copies_and_nothing_else_go(self):
        """The same filters as the export's: what is left is each real picture once, at an even pace."""
        for stored, rate, cut in ((30, 20, "3"), (30, 24, "5"), (30, 25, "6"), (60, 24, "5,decimate=cycle=2"), (60, 50, "6")):
            path = self.save(pan(3 * stored, rate, stored=stored), 12, stored=stored)
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                                           f"fps={stored},decimate=cycle={cut},setpts=N/FRAME_RATE/TB,format=gray", "-f", "rawvideo", "-"])
            got = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320).astype(int)
            self.assertEqual(len(got), 3 * rate)
            self.assertGreater(np.abs(np.diff(got, axis=0)).mean((1, 2)).min(), 3)


if __name__ == "__main__":
    unittest.main()
