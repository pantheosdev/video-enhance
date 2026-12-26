"""Lamps that flicker and the dark bands phones record under them are evened out; everything else stays as it was."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "video-enhance"):
    sys.path.insert(0, str(folder))
import enhance as E

W, H, N = 320, 192, 40


def scene(noise=2.0):
    """A dim scene that is panned, with some noise."""
    rng = np.random.default_rng(4)
    wide = cv2.GaussianBlur(rng.normal(0, 1, (H + 80, W + 200)).astype(np.float32), (0, 0), 6)
    wide = np.clip(70 + wide / wide.std() * 18, 5, 200)
    return lambda i, dx=2, dy=0: wide[40 + dy:40 + dy + H, 40 + int(i * dx):40 + int(i * dx) + W] + rng.normal(0, noise, (H, W))


def lamp(i, amount, bands=1.7, turn=0.33):
    return (1 + amount * np.sin(2 * np.pi * (bands * np.arange(H) / H + turn * i)))[:, None]


def small(frames):
    return np.stack([cv2.resize(np.clip(f, 0, 255).astype(np.float32), (32, 24), interpolation=cv2.INTER_AREA) for f in frames])


class Track(unittest.TestCase):
    def test_lamps_and_bands_are_found(self):
        at = scene()
        for bands in (0, 1.7):
            found = E.light_track(small([at(i) * lamp(i, 0.1, bands) for i in range(N)]))
            self.assertIsNotNone(found, bands)
            self.assertEqual(found[1], 1)
        turned = E.light_track(small([(at(i)[:, :H] * lamp(i, 0.1)).T for i in range(N)]))      # a phone held upright
        self.assertEqual(turned[1], 2)

    def test_nothing_else_is_touched(self):
        at, rng = scene(), np.random.default_rng(1)
        shake = rng.normal(0, 8, (N, 2))
        for name, frames in {"pan": [at(i) for i in range(N)], "still": [at(0) for i in range(N)],
                             "shake": [at(20 + shake[i, 0] / 2, dy=int(np.clip(shake[i, 1], -39, 39))) for i in range(N)],
                             "fade": [at(i) * (1 - i / N) for i in range(N)], "switched off": [at(i) * (0.4 if i > 20 else 1) for i in range(N)],
                             "cuts": [at(i) * (1.5 if i // 10 % 2 else 0.5) for i in range(N)],
                             "film": [at(i - i // 5) for i in range(N)], "strobe": [at(i) * (3 if i % 4 < 2 else 0.3) for i in range(N)]}.items():
            self.assertIsNone(E.light_track(small(frames)), name)

    def test_only_the_part_that_flickers(self):
        at = scene()
        gains, side = E.light_track(small([at(i / 2) * (lamp(i, 0.12) if i >= 80 else 1) for i in range(130)]))
        self.assertEqual(float(np.abs(gains[:55]).max()), 0)
        self.assertGreater(float(np.abs(gains[100:120]).max()), 0.05)


class File(unittest.TestCase):
    def test_the_copy_comes_out_even_and_complete(self):
        at = scene()
        clean = [np.clip(at(i), 0, 255) for i in range(N)]
        with tempfile.TemporaryDirectory() as d:
            prep = Path(d) / "prep.mkv"

            def store(frames):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-vf",
                                "scale=out_range=tv,format=yuv420p", "-c:v", "ffv1", str(prep)], input=b"".join(np.clip(f, 0, 255).astype(np.uint8).tobytes() for f in frames), check=True)

            def light():
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(prep), "-vf", "scale=in_range=tv:out_range=pc,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
                return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
            store([f * lamp(i, 0.12) for i, f in enumerate(clean)])
            before = light()
            self.assertTrue(E.even_light(prep, (W, H), 30, "tv", N))
            after, real = light(), np.stack(clean)
            self.assertEqual(len(after), N)
            self.assertLess(float(np.abs(after - real).mean()), 0.45 * float(np.abs(before - real).mean()))
            self.assertEqual([p.name for p in Path(d).iterdir()], ["prep.mkv"])
            store(clean)
            same = prep.read_bytes()
            self.assertFalse(E.even_light(prep, (W, H), 30, "tv", N))
            self.assertEqual(prep.read_bytes(), same)               # not even written anew


if __name__ == "__main__":
    unittest.main()
