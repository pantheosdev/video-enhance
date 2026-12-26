"""Slow video in a 30 fps file, each picture stored twice: the copies make way for in-between frames. Cartoons don't."""
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

enhance.use_full_ffmpeg()
W, H = 640, 360
WIDE = cv2.GaussianBlur(np.random.default_rng(1).uniform(0, 255, (H, 1400, 3)).astype(np.float32), (0, 0), 6)
WIDE = np.clip(128 + (WIDE - WIDE.mean()) * 9, 0, 255)


def live(count, every, pan=6, grain=4):
    """A camera that pans: every picture has its own noise and is stored `every` times."""
    rng = np.random.default_rng(2)
    for i in range(count):
        f = np.clip(WIDE[:, pan * i:pan * i + W] + rng.normal(0, grain, (H, W, 3)), 0, 255).astype(np.uint8)
        for _ in range(every):
            yield f


def drawn(count, every):
    for i in range(count):
        f = np.full((H, W, 3), (90, 170, 210), np.uint8)
        cv2.circle(f, (90 + 14 * i, 180), 50, (40, 50, 230), -1)
        for _ in range(every):
            yield f


class Doubled(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def write(self, frames, rate=30, crf=24):
        frames, path = list(frames), self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(rate), "-i", "-",
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
        return path, len(frames)

    def find(self, frames, rate=30, crf=24):
        path, n = self.write(frames, rate, crf)
        return enhance.stored_doubled(path, "0" * n, (W, H), Fraction(rate))

    def test_copies_are_found_also_after_strong_compression(self):
        for every, count in ((2, 16), (3, 12)):
            for crf in (20, 32):
                with self.subTest(every=every, crf=crf):
                    self.assertEqual(self.find(live(count, every), crf=crf), ("0" + "1" * (every - 1)) * count)

    def test_fast_files_of_slow_video(self):
        for every, count in ((3, 16), (4, 14)):
            with self.subTest(every=every):
                self.assertEqual(self.find(live(count, every), rate=60, crf=28), ("0" + "1" * (every - 1)) * count)
        self.assertIsNone(self.find(live(24, 2), rate=60))              # 30 real ones a second are smooth enough

    def test_only_while_the_scene_is_dark(self):
        """A phone slows down for a while: only that stretch is doubled."""
        frames = list(live(46, 1))
        shown = [f for i, f in enumerate(frames) for _ in range(2 if 14 <= i < 30 else 1)]
        found = self.find(shown)
        right = "".join("01" if 14 <= i < 30 else "0" for i in range(46))
        self.assertLessEqual(sum(a != b for a, b in zip(found, right)), 1)
        self.assertIsNone(self.find([f for i, f in enumerate(frames) for _ in range(2 if 14 <= i < 18 else 1)]))      # too short to be sure

    def test_what_is_left_alone(self):
        self.assertIsNone(self.find(live(32, 1)))                       # every picture is new
        self.assertIsNone(self.find(drawn(16, 2)))                      # a cartoon on twos
        self.assertIsNone(self.find(live(16, 2), rate=24))              # too few frames a second to call it doubled
        self.assertIsNone(self.find(live(20, 2), rate=50))              # 25 real ones a second are smooth enough
        self.assertIsNone(self.find(live(16, 2, pan=0, grain=0.5)))     # nothing moves
        film = [f for i, f in enumerate(live(24, 1)) for _ in range(2 if i % 4 == 3 else 1)]
        self.assertIsNone(self.find(film))                              # film stored at 30

    def export(self, *options):
        out = self.root / "out.mp4"
        run = subprocess.run([sys.executable, enhance.__file__, "--overwrite", "--faster", "--cleanup", "off", "--no-color", "--model", "lanczos",
                              "--res", "720", *options, "--out", str(out), str(self.root / "a.mp4")], capture_output=True, text=True, env=os.environ)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        return run.stdout, np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)

    def test_export_moves_evenly(self):
        truth = [cv2.cvtColor(np.clip(WIDE[:, 3 * i:3 * i + W], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) for i in range(31)]
        self.write(live(16, 2), crf=18)
        said, frames = self.export()
        self.assertIn("only 16 real pictures in its 32 frames", said)
        self.assertNotIn("repeat the picture before", said)        # said once
        self.assertEqual(len(frames), 32)
        steps = np.abs(np.diff(frames, axis=0)).mean((1, 2))[:30]
        self.assertGreater(steps.min(), 0.4 * steps.max())
        for i in range(1, 30, 2):       # and the new frames show the moment in between
            self.assertLess(np.abs(frames[i] - truth[i]).mean(), 0.6 * np.abs(frames[i] - truth[i - 1]).mean())
        said, frames = self.export("--fps", "keep")      # as it is
        steps = np.abs(np.diff(frames, axis=0)).mean((1, 2))[:30]
        self.assertLess(steps[::2].max(), 0.3 * steps[1::2].min())
        self.assertNotIn("take their place", said)

    def test_steadied_video_too(self):
        """Steadying shifts each copy a little, so none was seen as one any more."""
        self.write(live(16, 2), crf=18)
        said, frames = self.export("--stabilize")
        self.assertIn("only 16 real pictures in its 32 frames", said)
        self.assertEqual(len(frames), 32)

    def test_evidence_copy_is_left_alone(self):
        self.write(live(16, 2))
        run = subprocess.run([sys.executable, enhance.__file__, "--evidence", "--out", str(self.root / "copy.mp4"), str(self.root / "a.mp4")],
                             capture_output=True, text=True, env=os.environ)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        said = run.stdout
        self.assertNotIn("real pictures", said)


if __name__ == "__main__":
    unittest.main()
