"""Black bars: only the picture between them goes through the AI, and nothing shifts or gets lost."""
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
import numpy as np

ROOT = next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "enhance.py").exists())
sys.path.insert(0, str(ROOT))
import enhance  # noqa: E402

W, H, BAR = 320, 240, 32


def picture(i, w=W, h=H, bar=BAR, side=0):
    y, x = np.mgrid[:h, :w]
    g = 0.5 + 0.25 * np.sin((x + 3 * i) / 9.0) + 0.25 * np.sin(y / 7.0 + x / 31.0)
    f = np.stack([30 + 190 * g, 25 + 170 * g, 40 + 150 * g], 2).astype(np.uint8)
    if bar:
        f[:bar] = f[-bar:] = 0
    if side:
        f[:, :side] = f[:, -side:] = 0
    return f


def save(path, frames, *codec):
    h, w = frames[0].shape[:2]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv", *(codec or ("-c:v", "libx264", "-crf", "12")), str(path)],
                   input=b"".join(f.tobytes() for f in frames), check=True)


def load(path, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(float)


class Window(unittest.TestCase):
    def test_whole_even_pixels_on_both_sides(self):
        for src, out in (((1280, 720), (1920, 1080)), ((854, 480), (1920, 1080)), ((720, 576), (1350, 1080)), ((640, 360), (2560, 1440)), ((853, 479), (1922, 1080))):
            for area in ((0, src[1] // 7, src[0], src[1] - 2 * (src[1] // 7)), (src[0] // 6, 0, src[0] - 2 * (src[0] // 6), src[1])):
                got = enhance.picture_window(area, src, out)
                if not got:
                    continue
                (x, y, w, h), placed = got
                self.assertTrue(x <= area[0] and y <= area[1] and x + w >= area[0] + area[2] and y + h >= area[1] + area[3])
                for a, b, n, m in zip((x, y, w, h), placed, src * 2, out * 2):
                    self.assertLessEqual(abs(a * Fraction(m, n) - b), Fraction(32, 100))
                    self.assertTrue(b % 2 == 0 or m % 2)
        self.assertEqual(enhance.picture_window((0, 92, 1280, 536), (1280, 720), (1920, 1080)), [[0, 76, 1280, 568], [0, 114, 1920, 852]])
        self.assertIsNotNone(enhance.picture_window((107, 0, 642, 480), (854, 480), (1920, 1080)))        # bars at the sides of a 480p video

    def test_thin_bars_are_not_worth_it(self):
        self.assertIsNone(enhance.picture_window((0, 20, 1280, 680), (1280, 720), (1920, 1080)))


class Black(unittest.TestCase):
    def check(self, frames, window=(0, 16, W, H - 32)):
        with tempfile.TemporaryDirectory() as d:
            save(Path(d) / "a.mkv", frames, "-c:v", "ffv1")
            return enhance.bars_are_black(Path(d) / "a.mkv", (W, H), window, "tv")

    def test_every_frame_counts(self):
        frames = [picture(i) for i in range(40)]
        self.assertTrue(self.check(frames))
        squeezed = [np.where(f == 0, np.random.default_rng(i).integers(0, 4, f.shape, np.uint8), f) for i, f in enumerate(frames)]
        self.assertTrue(self.check(squeezed))           # ripples left by compression
        faint = [f.copy() for f in frames]
        faint[20][228:234, 100:200] = 14                # words one can hardly see still count
        self.assertFalse(self.check(faint))
        titled = [f.copy() for f in frames]
        titled[33][228:234, 100:200] = 200           # one line of subtitles in one frame
        self.assertFalse(self.check(titled))
        grey = [np.maximum(f, 12) for f in frames]     # bars that aren't black would show against new ones
        self.assertFalse(self.check(grey))
        tall = frames[:30] + [picture(i, bar=0) for i in range(10)]
        self.assertFalse(self.check(tall))

    def test_bars_at_the_sides(self):
        frames = [picture(i, bar=0, side=40) for i in range(6)]
        self.assertTrue(self.check(frames, (20, 0, W - 40, H)))
        self.assertFalse(self.check([picture(0, bar=0)] * 3, (20, 0, W - 40, H)))


class Filters(unittest.TestCase):
    def test_grain_covers_the_bars(self):
        plan = {"src_size": [320, 240], "out_size": [960, 720], "post_filters": "scale=1,format=yuv444p,noise=c0s=8:c0f=t,format=yuv420p"}
        got = enhance.between_bars(plan, [[0, 16, 320, 208], [0, 48, 960, 624]])
        self.assertEqual(got["post_filters"], "scale=1,format=yuv444p,pad=960:720:0:48:black,noise=c0s=8:c0f=t,format=yuv420p")
        self.assertEqual((got["src_size"], got["out_size"], plan["out_size"]), ([320, 208], [960, 624], [960, 720]))


class Export(unittest.TestCase):
    """Real AI exports."""
    def export(self, src, out, *options, whole=False, colour=False):
        code = (f"import sys;sys.path.insert(0,{str(ROOT)!r});import enhance\n" + ("enhance.picture_window=lambda *a:None\n" if whole else "") + "sys.exit(enhance.main(sys.argv[1:]))")
        run = subprocess.run([sys.executable, "-c", code, "--res", "720", "--no-audio", *([] if colour else ["--no-color"]), "--out", str(out), *options, str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-500:])
        return run.stdout, load(out, 960, 720)

    def test_same_picture_in_the_same_place(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "in.mp4"
            save(src, [picture(i) for i in range(20)] + [picture(5 * i + 90) for i in range(14)])
            for options in ((), ("--faster",), ("--fps", "60")):
                with self.subTest(options=options):
                    said, new = self.export(src, d / f"new{len(options)}{options[-1:]}.mp4", *options)
                    self.assertIn("only the picture between them (320×204)", said)
                    plain, old = self.export(src, d / f"old{len(options)}{options[-1:]}.mp4", *options, whole=True)
                    self.assertNotIn("only the picture between", plain)
                    self.assertEqual(new.shape, old.shape)
                    inside = slice(BAR * 3 + 6, -BAR * 3 - 6)
                    self.assertGreater(10 * np.log10(255 ** 2 / ((new - old)[:, inside] ** 2).mean()), 38)
                    self.assertLess(new[:, :BAR * 3 - 12].max(), 6)
                    # A single point beside the picture may ripple a little from compression, but the bar stays black
                    self.assertLess(new[:, -BAR * 3 + 12:].max(), 8)
                    self.assertLess(new[:, -BAR * 3 + 12:].mean(), 0.5)

    def test_lifted_dark_video_has_no_edge_in_its_bars(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.mp4"
            save(src, [(picture(i) * 0.12).astype(np.uint8) for i in range(24)])
            for name, options in (("auto", ()), ("strong", ("--shadows", "strong"))):
                said, new = self.export(src, Path(d) / f"{name}.mp4", *options, colour=True)
                self.assertIn("only the picture between", said)
                self.assertIn("lifted", said)
                self.assertGreater(new[:, 200:500].mean(), 35)
                self.assertLess(new[:, :BAR * 3 - 12].max(), 7)
                step = new[:, 40:53].mean() - new[:, 55:72].mean()          # above line 54 the bar is new, below it went through the AI
                self.assertLess(abs(step), 1)

    def test_stop_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "in.mp4", Path(d) / "stopped.mp4"
            save(src, [picture(i) for i in range(60)])
            parts = ("--faster", "--chunk-seconds", "1")
            _, whole = self.export(src, Path(d) / "whole.mp4", *parts)
            p = subprocess.Popen([sys.executable, str(ROOT / "enhance.py"), "--res", "720", "--no-audio", "--no-color", "--out", str(out), *parts, str(src)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            for line in p.stdout:
                if "part 2/" in line:
                    os.killpg(p.pid, signal.SIGINT)
                    break
            p.communicate(timeout=60)
            self.assertFalse(out.exists())
            said, resumed = self.export(src, out, *parts)
            self.assertIn("Reused verified part 1", said)
            self.assertIn("only the picture between", said)
            self.assertEqual(whole.shape, resumed.shape)
            self.assertLess(abs(whole - resumed).max(), 12)

    def test_words_in_a_bar_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            src, frames = Path(d) / "in.mp4", [picture(i) for i in range(24)]
            for f in frames[13:17]:
                f[222:232, 100:220] = 220
            save(src, frames)
            said, new = self.export(src, Path(d) / "out.mp4")
            self.assertNotIn("only the picture between", said)
            self.assertGreater(new[14, 670:692, 320:640].mean(), 180)


if __name__ == "__main__":
    unittest.main(verbosity=2)
