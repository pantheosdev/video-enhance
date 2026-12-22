"""Combine frames with Apple's noise filter over time (macOS 26): less flicker, the same detail, and without it when it can't."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

W, H, N = 640, 360, 12
Y = W * H


@unittest.skipUnless(enhance.can_steady((W, H)), "needs macOS 26 and the noise filter helper")
class Steady(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        log = mock.patch.object(enhance, "LOG", self.root / "log")
        log.start()
        self.addCleanup(log.stop)

    def clip(self, repeats="", still=False, noise=9, cut=None):
        """A noisy lossless copy like the engine's own, and what it shows without the noise."""
        rng = np.random.default_rng(4)
        gy, gx = np.mgrid[:H, :W].astype(np.float32)
        clean, noisy = [], []
        for i in range(N):
            if repeats and repeats[i] == "1":
                clean.append(clean[-1])
                noisy.append(noisy[-1])
                continue
            x = gx + (0 if still else 5 * i)
            y = 330 + 130 * np.sin(x / 9) * np.sin(gy / 13) + 90 * ((x // 47 + gy // 31) % 2)
            if cut is not None and i >= cut:
                y = 800 - y
            c = np.full((2, H // 2, W // 2), 512.0)
            clean.append(np.concatenate([y.ravel(), c.ravel()]))
            noisy.append(clean[-1] + rng.normal(0, 4 * noise, clean[-1].shape))
        raw = np.clip(np.round(noisy), 0, 1023).astype("<u2")
        src = self.root / "prep.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{W}x{H}", "-r", "24",
                        "-i", "-", "-c:v", "ffv1", str(src)], input=raw.tobytes(), check=True)
        return src, np.array(clean)

    def combine(self, src, steady, repeats=None):
        out = self.root / f"out{int(steady)}.mkv"
        with contextlib.redirect_stdout(io.StringIO()):
            enhance.combine_frames(src, out, (W, H), 24, "tv", N, repeats, steady)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"],
                             capture_output=True, check=True).stdout
        self.assertEqual(sorted(p.suffix for p in self.root.glob("out*")).count(".repeats"), 0)
        return np.frombuffer(raw, "<u2").reshape(N, -1).astype(float)

    def test_less_flicker_same_picture(self):
        for still in (True, False):
            with self.subTest(still=still):
                src, clean = self.clip(still=still)
                error = [(self.combine(src, s) - clean)[:, :Y] for s in (False, True)]
                before, after = ([np.abs(np.diff(e, axis=0)).mean(), np.sqrt((e ** 2).mean())] for e in error)
                self.assertLess(after[0], before[0] * 0.9)          # flicker
                self.assertLess(after[1], before[1])                # distance from the clean picture
                self.assertLess(abs(error[1].mean()), 1)            # brightness stays

    def test_nothing_crosses_a_cut(self):
        src, clean = self.clip(cut=6)
        error = (self.combine(src, True) - clean)[:, :Y]
        other = (clean[5] - clean[6])[:Y]
        for i, sign in ((5, -1), (6, 1)):
            self.assertLess(abs((error[i] * other).sum() / (other ** 2).sum()), 0.02)

    def test_repeats_stay_repeats(self):
        repeats = "010010011000"
        src, _ = self.clip(repeats)
        out = self.combine(src, True, repeats)
        for i in range(1, N):
            self.assertEqual(np.array_equal(out[i], out[i - 1]), repeats[i] == "1", i)

    def test_a_filter_that_stops_is_told_apart_from_a_full_disk(self):
        src, _ = self.clip()
        for script in ("exit 3", "head -c 700000; exit 3", "head -c 700000 > /dev/null; exit 3"):
            fake = self.root / "steady"
            fake.write_text(f"#!/bin/bash\n{script}\n")
            fake.chmod(0o755)
            with self.subTest(script=script), mock.patch.object(enhance, "STEADY_BIN", fake), \
                    self.assertRaises(enhance.SteadyStopped):
                self.combine(src, True)

        # The other way round: the filter works, saving doesn't
        real = subprocess.Popen

        def popen(command, **more):
            return real(["false"] if "ffv1" in command else command, **more)
        with mock.patch.object(enhance.subprocess, "Popen", popen), self.assertRaises(enhance.Stop):
            self.combine(src, True)

    def test_export_falls_back_and_keeps_its_look(self):
        """The whole way: with it, without it on a Mac that can't, and when it stops half way."""
        src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=8:d=1", "-vf",
                        "noise=alls=16:allf=t,format=yuv420p", "-c:v", "libx264", "-crf", "14", str(src)], check=True)
        fake = self.root / "steady"
        fake.write_text('#!/bin/bash\n[ "$1" = check ] && exit 0\nhead -c 100000 > /dev/null\nexit 3\n')
        fake.chmod(0o755)
        made = {}
        for name, helper in (("with", enhance.STEADY_BIN), ("missing", self.root / "none"), ("stops", fake)):
            text, out = io.StringIO(), self.root / f"{name}.mp4"
            with mock.patch.object(enhance, "STEADY_BIN", helper), contextlib.redirect_stdout(text):
                code = enhance.main(["--combine", "--cleanup", "light", "--model", "lanczos", "--res", "720", "--fps", "keep",
                                     "--shadows", "off", "--no-color", "--out", str(out), str(src)])
            self.assertEqual(code, 0, text.getvalue()[-2000:])
            self.assertEqual("combining without it" in text.getvalue(), name == "stops")
            made[name] = out.read_bytes()
        self.assertEqual(made["missing"], made["stops"])
        self.assertNotEqual(made["missing"], made["with"])


if __name__ == "__main__":
    unittest.main()
