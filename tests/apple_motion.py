"""Faster's in-between frames by Apple's frame rate conversion: right moments, clean cuts, RIFE when it can't."""
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

W, H = 1280, 720
WORKS = enhance.MOTION_BIN.exists() and subprocess.run(
    [str(enhance.MOTION_BIN), "prepare", str(W), str(H)], stderr=subprocess.DEVNULL).returncode == 0


def picture(x, seed=1):
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.uniform(0, 255, (H, W + 400, 3)).astype(np.float32), (0, 0), 4)
    big = np.clip((big - 127) * 5 + 127, 0, 255)
    return cv2.warpAffine(big, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H)).round().astype(np.uint8)


def close(a, b):
    return float(np.abs(a[20:-20, 60:-60].astype(float) - b[20:-20, 60:-60]).mean())


@unittest.skipUnless(WORKS, "needs macOS 15.4 and the motion helper")
class AppleMotion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "in").mkdir()
        saved = dict(enhance.FALLBACK)
        self.addCleanup(lambda: (enhance.FALLBACK.clear(), enhance.FALLBACK.update(saved)))
        enhance.FALLBACK["apple_motion"] = True
        quiet = mock.patch.object(enhance, "say")
        self.said = quiet.start()
        self.addCleanup(quiet.stop)
        log = mock.patch.object(enhance, "log")
        log.start()
        self.addCleanup(log.stop)

    def write(self, pictures):
        for i, p in enumerate(pictures, 1):
            cv2.imwrite(str(self.root / "in" / f"{i:08d}.png"), p)

    def make(self, ratio, n, cuts=(), start=0):
        chunk = {"start": start, "end": start + n, "cuts": list(cuts), "overlap": False}
        count = enhance.interpolate(self.root / "in", self.root / "out", chunk, ratio, 24, self.root)
        files = sorted((self.root / "out").glob("*.png"))
        self.assertEqual(len(files), count)
        return [cv2.imread(str(f)) for f in files]

    def test_every_frame_shows_its_own_moment(self):
        self.write(picture(12 * i) for i in range(6))
        with mock.patch.object(enhance, "RIFE_BIN", self.root / "missing"):     # RIFE isn't used
            for ratio, start in ((Fraction(2), 0), (Fraction(5, 2), 0), (Fraction(5, 2), 3)):
                with self.subTest(ratio=ratio, start=start):
                    made = self.make(ratio, 6, start=start)
                    first = -(-start * ratio // 1)
                    self.assertEqual(len(made), -(-(start + 6) * ratio // 1) - first)
                    for i, got in enumerate(made):
                        at = min(float((first + i) / ratio) - start, 5)
                        self.assertLess(close(got, picture(12 * at)), 1.5, i)
                        self.assertGreater(close(got, picture(12 * at + 3)), 4, i)

    def test_real_frames_are_untouched_and_cuts_stay_clean(self):
        shots = [picture(6 * i) for i in range(4)] + [picture(6 * i, seed=9) for i in range(4)]
        self.write(shots)
        made = self.make(2, 8, cuts=[4])
        for i, shot in enumerate(shots):
            self.assertTrue(np.array_equal(made[2 * i], shot))
        for i, got in enumerate(made):
            mine, other = (1, 9) if i < 8 else (9, 1)
            x = 6 * min((i % 8) / 2, 3)
            self.assertLess(close(got, picture(x, mine)), 1.5, i)

    def test_falls_back_to_rife(self):
        shots = [picture(12 * i) for i in range(3)]
        self.write(shots)
        partly = self.root / "partly"
        partly.write_text('#!/bin/bash\ncp "$1/00000001.png" "$2/00000001.png"\nexit 3\n')
        partly.chmod(0o755)
        for helper in (self.root / "missing.sh", partly):
            with self.subTest(helper=helper.name), mock.patch.object(enhance, "MOTION_BIN", helper):
                if not helper.exists():
                    helper.write_text("#!/bin/bash\nexit 2\n")
                    helper.chmod(0o755)
                enhance.FALLBACK["apple_motion"] = True
                made = self.make(2, 3)
                self.assertEqual(len(made), 6)
                self.assertLess(close(made[1], picture(6)), 3)
                self.assertFalse(enhance.FALLBACK["apple_motion"])
                self.assertIn("standard one", str(self.said.call_args))

    def test_small_or_deeper_pictures_use_rife(self):
        self.write(cv2.resize(picture(12 * i), (640, 360)) for i in range(3))
        with mock.patch.object(enhance, "MOTION_BIN", self.root / "missing"):
            self.assertEqual(len(self.make(2, 3)), 6)
        self.write(picture(12 * i).astype(np.uint16) * 257 for i in range(3))
        out = self.root / "deep"
        out.mkdir()
        run = subprocess.run([str(enhance.MOTION_BIN), str(self.root / "in"), str(out), "6"], capture_output=True)
        self.assertEqual(run.returncode, 2)

    def test_same_pictures_while_the_graphics_chip_is_busy(self):
        # macOS 27.3 now and then gives a wrong frame then. The helper makes each one until two agree.
        self.write(picture(10 * i) for i in range(6))
        one = self.make(3, 6)
        busy = subprocess.Popen([sys.executable, "-c", """if True:
            import torch
            x, c = torch.rand(1, 64, 1080, 1920, device="mps").half(), torch.nn.Conv2d(64, 64, 3, padding=1).to("mps").half()
            print("on", flush=True)
            with torch.no_grad():
                while True:
                    for _ in range(5):
                        c(x)
                    torch.mps.synchronize()"""], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(busy.stdout.readline().strip(), "on")
            for _ in range(10):
                for a, b in zip(one, self.make(3, 6), strict=True):
                    self.assertLessEqual(int(np.abs(a.astype(int) - b).max()), 1)
        finally:
            busy.kill()
            busy.wait()
            busy.stdout.close()


class Estimate(unittest.TestCase):
    def test_slow_video_keeps_rife(self):
        """At 10 to 15 pictures a second Apple's way tore a still title apart and arms shone through clothes."""
        from types import SimpleNamespace
        ask = lambda rate, faster=True: enhance.quick_motion(SimpleNamespace(faster=faster), rate)
        here, missing = Path(__file__), Path(__file__).with_name("missing")
        with mock.patch.object(enhance, "MOTION_BIN", here):            # a Mac that has it
            self.assertEqual([ask(r) for r in (7.5, 10, 15, 20, 23.976, 25, 30)], [False] * 4 + [True] * 3)
            self.assertFalse(ask(30, False))
        with mock.patch.object(enhance, "MOTION_BIN", missing):         # one with an older macOS
            self.assertFalse(ask(30))

    def test_estimate_allows_for_it(self):
        # Measured with exports of 92 frames made 186: 6.7 s at 1080p; 4K, 50 frames: 3.6 s
        plan = {"interp": True}
        self.assertAlmostEqual(enhance.estimate_motion(plan, 1920, 1080, 186, True), 6.7, delta=1)
        self.assertAlmostEqual(enhance.estimate_motion(plan, 3840, 2160, 50, True), 3.6, delta=0.5)
        self.assertGreater(enhance.estimate_motion(plan, 1920, 1080, 186), 14)
        self.assertEqual(enhance.estimate_motion({"interp": False}, 1920, 1080, 186), 0)


@unittest.skipUnless(WORKS, "needs macOS 15.4 and the motion helper")
class Export(unittest.TestCase):
    def likeness(self, a, b):
        self.assertEqual(enhance.frame_count(a), enhance.frame_count(b))
        out = subprocess.run(["ffmpeg", "-i", str(a), "-i", str(b), "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
        return float(out.rsplit("min:", 1)[1].split()[0])

    def test_stop_and_resume_and_an_older_job(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            src = root / "a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=25:d=4", "-c:v", "libx264",
                            "-crf", "18", "-pix_fmt", "yuv420p", str(src)], check=True)

            def export(out, stop=None):
                p = subprocess.Popen([sys.executable, enhance.__file__, "--faster", "--fps", "50", "--res", "720", "--cleanup", "off",
                                      "--model", "lanczos", "--chunk-seconds", "1", "--out", str(root / out), str(src)],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ)
                text = ""
                for line in p.stdout:
                    text += line
                    if stop and stop in line:
                        p.send_signal(2)
                return p.wait(), text
            dry = subprocess.run([sys.executable, enhance.__file__, "--dry-run", "--faster", "--fps", "50", "--res", "720",
                                  "--cleanup", "off", str(src)], capture_output=True, text=True).stdout
            self.assertIn("in-between frames", dry)
            self.assertNotIn("no effect", dry)
            code, text = export("whole.mp4")
            self.assertEqual(code, 0, text)
            code, text = export("b.mp4", stop="part 3/4")
            self.assertEqual(code, 130, text)
            work, = root.glob(".enhance-*.work")
            state = json.loads((work / "state.json").read_text())
            self.assertTrue(state["apple_motion"] and state["done"])
            code, text = export("b.mp4")
            self.assertEqual(code, 0, text)
            # When the chip is very busy, Apple's way now and then changes one frame by an invisible amount (72 dB).
            # Compression spreads that to about 46. Going over to RIFE by mistake would give 32.
            self.assertGreater(self.likeness(root / "b.mp4", root / "whole.mp4"), 43)
            # An unfinished job from 1.8.5 keeps RIFE
            code, text = export("c.mp4", stop="part 3/4")
            work, = root.glob(".enhance-*.work")
            state = json.loads((work / "state.json").read_text())
            del state["apple_motion"]
            (work / "state.json").write_text(json.dumps(state))
            code, text = export("c.mp4")
            self.assertEqual(code, 0, text)
            self.assertNotEqual((root / "c.mp4").read_bytes(), (root / "whole.mp4").read_bytes())
            self.assertEqual(enhance.frame_count(root / "c.mp4"), enhance.frame_count(root / "whole.mp4"))


if __name__ == "__main__":
    unittest.main()
