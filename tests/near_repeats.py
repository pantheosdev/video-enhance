"""Faster works once on film pictures that a 30 fps file shows twice, and never thins out real movement."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE = next(p for p in (HERE.parent, HERE.parent / "video-enhance") if (p / "enhance.py").is_file())
sys.path.insert(0, str(ENGINE))
import enhance  # noqa: E402

W, H = 640, 352


def scene(at, speed=6.0, noise=None, clock=None):
    y, x = np.mgrid[:H, :W].astype(np.float32)
    f = 120 + 50 * np.sin((x - speed * at) / 17) + 40 * np.sin(y / 13 + (x - speed * at) / 41)
    if noise is not None:
        f = f + noise.normal(0, 1.5, f.shape)
    if clock is not None:
        f[300:324, 40 + 12 * (clock % 20):52 + 12 * (clock % 20)] = 235
    return f.clip(0, 255).astype(np.uint8)


class NearRepeats(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def video(self, frames, crf=20, rate=30):
        path = self.dir / "in.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(rate), "-i", "-",
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
        return path

    def flags(self, frames, repeats=None, **kw):
        return enhance.near_repeats(self.video(frames, **kw), repeats or "0" * len(frames), (W, H))

    def film(self, n=40, **kw):
        noise = np.random.default_rng(1)
        return [scene(i - (i + 1) // 5, noise=noise, **{k: v(i) for k, v in kw.items()}) for i in range(n)]

    def test_film_at_30(self):
        got = self.flags(self.film())
        want = "".join("1" if i % 5 == 4 and i < 39 else "0" for i in range(40))
        self.assertEqual(got, want)

    def test_moving_text_over_repeated_film_is_kept(self):
        self.assertEqual(self.flags(self.film(clock=lambda i: i)), "0" * 40)

    def test_slow_movement_and_still_video_are_kept(self):
        for speed in (0, 0.05, 0.3, 1.5):
            with self.subTest(speed=speed):
                self.assertEqual(self.flags([scene(i, speed) for i in range(30)]), "0" * 30)

    def test_start_and_stop_are_kept(self):
        """Someone who pauses for a few pictures: each pause has more than one still picture, so nothing is dropped."""
        at, places = 0, []
        for i in range(40):
            at += 0 if i % 10 in (4, 5, 6) else 1
            places.append(at)
        self.assertEqual(self.flags([scene(p) for p in places]), "0" * 40)

    def test_exact_repeats_stay_and_other_lengths_are_refused(self):
        exact = "0" * 10 + "1" + "0" * 29
        self.assertEqual(self.flags(self.film(), exact)[10], "1")
        self.assertEqual(self.flags(self.film(), "0" * 39), "0" * 39)

    def test_export_keeps_length_and_timing(self):
        src = self.video(self.film())
        shown = {}
        for name, extra in (("plain", []), ("faster", ["--faster"])):
            out = self.dir / f"{name}.mp4"
            r = subprocess.run([sys.executable, str(ENGINE / "enhance.py"), "--model", "lanczos", "--cleanup", "light", "--no-color", "--sharpen", "0", "--fps", "keep",
                                "--res", "720", *extra, "--out", str(out), str(src)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-500:])
            size = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(out)],
                                             capture_output=True, check=True).stdout)["streams"][0]
            self.assertEqual(size["avg_frame_rate"], "30/1")
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            shown[name] = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32), r.stdout
        self.assertEqual(len(shown["plain"][0]), len(shown["faster"][0]))
        self.assertIn("7 of 40 frames show the picture before again", shown["faster"][1])
        self.assertNotIn("before again", shown["plain"][1])
        self.assertNotIn("frames repeat", shown["faster"][1])
        fast = shown["faster"][0]
        for i in range(4, 39, 5):
            self.assertLess(np.abs(fast[i] - fast[i - 1]).mean(), 1.0, i)       # shown twice, not a made-up picture
        off = ((shown["plain"][0] - shown["faster"][0]) ** 2).mean((1, 2))
        self.assertGreater(10 * np.log10(65025 / off.max()), 32)       # every picture is still at its own moment


if __name__ == "__main__":
    unittest.main(verbosity=2)
