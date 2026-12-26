"""Combine frames: real detail back, nothing carried across cuts, clean video untouched, and safe stops."""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import combine
import enhance

enhance.use_full_ffmpeg()
RNG = np.random.default_rng(3)


def scene(seed, shift=0, w=320, h=180):
    """A soft textured picture with a block that moves by `shift` pixels."""
    rng = np.random.default_rng(seed)
    y = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 3)
    y = 60 + (y - y.mean()) * 3
    y[60:110, 40 + shift:100 + shift] = 150
    return cv2.GaussianBlur(y, (0, 0), 0.8)


def noisy(y, amount=8):
    cw, ch = (y.shape[1] + 1) // 2, (y.shape[0] + 1) // 2
    return [np.clip(y + RNG.normal(0, amount, y.shape), 0, 255).astype(np.float32)] + [np.full((ch, cw), 128, np.float32)] * 2


def error(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


class Frames(unittest.TestCase):
    def test_less_noise_while_things_move(self):
        truth = [scene(1, 4 * i) for i in range(7)]
        frames = [noisy(t) for t in truth]
        for i, planes in enumerate(combine.stream(iter(frames))):
            self.assertLess(error(planes[0], truth[i]), 0.75 * error(frames[i][0], truth[i]))
            # and around the moving block, where ghosts would show
            at = (slice(50, 120), slice(30 + 4 * i, 112 + 4 * i))
            self.assertLess(error(planes[0][at], truth[i][at]), error(frames[i][0][at], truth[i][at]))
        self.assertEqual(i, 6)

    def test_nothing_crosses_a_cut(self):
        truth = [scene(1)] * 4 + [255 - scene(2)] * 4
        alone = list(combine.stream(iter([noisy(t, 0) for t in truth])))
        frames = [noisy(t) for t in truth]
        for i, planes in enumerate(combine.stream(iter(frames))):
            self.assertLess(error(planes[0], truth[i]), error(frames[i][0], truth[i]))
            self.assertLess(abs(float((planes[0] - truth[i]).mean())), 0.5)
        self.assertEqual(len(alone), 8)

    def test_clean_frames_are_untouched(self):
        frames = [noisy(scene(1, i), 0) for i in range(5)]
        for before, after in zip(frames, combine.stream(iter(frames))):
            for a, b in zip(before, after):
                self.assertTrue(np.array_equal(a, b))

    def test_several_at_once_change_nothing(self):
        """Frames are blended side by side since 1.24: the same pictures in the same order as one by one."""
        frames = [noisy(scene(4, 3 * i)) for i in range(9)]; repeats = "001000110"
        for grain in (0.0, 6.0):
            made = []
            for n in (1, 3):
                with mock.patch.object(combine, "together", lambda pixels: n):
                    made.append(list(combine.stream(iter(frames), repeats, grain)))
            self.assertEqual([len(m) for m in made], [9, 9])
            for one, many in zip(*made):
                for p, q in zip(one, many):
                    self.assertTrue(np.array_equal(p, q))

    def test_small_macs_do_fewer_at_once(self):
        def on(gb, cores, w, h):
            with mock.patch.object(combine.os, "sysconf", lambda k: gb * 2 ** 30 // 16384 if k == "SC_PHYS_PAGES" else 16384), \
                 mock.patch.object(combine.os, "cpu_count", lambda: cores):
                return combine.together(w * h)
        self.assertEqual([on(24, 12, 1920, 1080), on(24, 12, 2560, 1440), on(16, 10, 1920, 1080), on(8, 8, 1920, 1080), on(8, 8, 640, 360)],
                         [3, 2, 2, 1, 2])

    def test_grainier_shadows_are_smoothed_where_things_move(self):
        """The grain of the whole picture was too low for its shadows: dark specks on a cheek, light ones in black hair."""
        rng = np.random.default_rng(5)
        truth = np.full((360, 640), 90, np.float32)
        truth[:, :320] = 40
        amount = np.where(truth < 60, 5, 2)
        left = np.full(truth.shape, 0.45, np.float32)
        left[100:200, 60:200] = left[100:200, 400:540] = 1
        five = [(truth + rng.normal(0, 1, truth.shape) * amount).astype(np.float32) for _ in range(5)]
        own, mixed = five[0], np.where(left == 1, five[0], np.mean(five, 0)).astype(np.float32)
        shade, light, calm = np.s_[110:190, 70:190], np.s_[110:190, 410:530], np.s_[220:340, 40:300]
        before, after = combine.even_grain(own, mixed, left), combine.even_grain(own, mixed, left, True)
        self.assertGreater(float((before - truth)[shade].std()), 3)
        self.assertLess(float((after - truth)[shade].std()), 1.05 * float((after - truth)[calm].std()))
        self.assertLess(float((after - truth)[light].std()), 1.2)
        self.assertLess(error(after[calm], mixed[calm]), 0.01)       # what could be blended stays as it was

    def test_dark_video_keeps_its_colour_planes(self):
        """Smoothed, colour grain came out of the clean-up as blue and green stains in black hair."""
        rng = np.random.default_rng(6)
        frames = []
        for i in range(5):
            y = cv2.GaussianBlur(scene(1, w=640, h=360), (0, 0), 1)
            y[:, 320:] += 80                                    # a lit half, or the block would be all there is
            y[100:200, 60 + 90 * i:160 + 90 * i] = 150         # too fast to be followed
            u = np.full((180, 320), 128, np.float32)
            u[50:100, 30 + 45 * i:80 + 45 * i] = 160
            frames.append([p + rng.normal(0, 4, p.shape).astype(np.float32) for p in (y, u, u)])
        with mock.patch.object(combine, "even_grain", wraps=combine.even_grain) as smooth:
            list(combine.stream(iter(frames), grain=4.0, dark=True))
            self.assertEqual({c.args[0].shape for c in smooth.call_args_list}, {(360, 640)})
            list(combine.stream(iter(frames), grain=4.0))
            self.assertEqual({c.args[0].shape for c in smooth.call_args_list}, {(360, 640), (180, 320)})

    def test_a_broken_frame_stops_it(self):
        with mock.patch.object(combine.Combiner, "combine", side_effect=ValueError("broken")), self.assertRaisesRegex(ValueError, "broken"):
            list(combine.stream(iter([noisy(scene(4)) for _ in range(6)])))

    def test_count_order_and_repeats(self):
        for n in (1, 2, 3, 5, 6, 9):
            got = list(combine.stream(iter([noisy(np.full((40, 60), 20.0 + 20 * i, np.float32), 0) for i in range(n)])))
            self.assertEqual([round(float(p[0].mean())) for p in got], [20 + 20 * i for i in range(n)])
        first, second = noisy(scene(1)), noisy(scene(1))
        got = list(combine.stream(iter([first, first, first, second, second]), "01101"))
        self.assertEqual(len(got), 5)
        self.assertTrue(np.array_equal(got[0][0], got[2][0]) and np.array_equal(got[3][0], got[4][0]))
        self.assertFalse(np.array_equal(got[0][0], first[0]))


class Scope(unittest.TestCase):
    def test_when_it_applies(self):
        def plan(w, h, strength=1.0):
            return {"src_size": [w, h], "cleanup": {"strength": strength}}
        self.assertIsNone(enhance.combine_problem(plan(1920, 1080)))
        self.assertIn("2560", enhance.combine_problem(plan(3840, 2160)))
        self.assertIn("noise removal", enhance.combine_problem(plan(640, 360, None)))
        self.assertNotIn("combine", vars(enhance.parse_args(["a.mp4"])))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            enhance.parse_args(["--combine", "--evidence", "a.mp4"])


class Export(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        self.make(self.src)

    def make(self, path, size="322x182", crop="", extra=()):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=8:d=4", "-vf",
                        f"format=gbrp,lutrgb=r=val*0.5:g=val*0.5:b=val*0.5,noise=alls=16:allf=t,{crop or 'format=yuv420p'}", *extra, "-c:v", "libx264", "-crf", "14", str(path)], check=True)

    def command(self, *extra):
        return ["--combine", "--cleanup", "light", "--model", "lanczos", "--res", "720", "--fps", "keep", "--shadows", "off",
                "--no-color", "--chunk-seconds", "1", *map(str, extra)]

    def export(self, *extra, ok=0):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = enhance.main(self.command(*extra))
        self.assertEqual(code, ok, text.getvalue()[-2500:])
        return text.getvalue()

    def test_odd_and_full_range_video(self):
        for name, args in (("odd.mkv", {"crop": "format=yuv444p,crop=321:181"}),
                           ("full.mp4", {"crop": "scale=out_range=pc,format=yuvj420p", "extra": ["-color_range", "pc"]})):
            with self.subTest(name=name):
                src = self.root / name
                self.make(src, **args)
                levels = []
                for on in (True, False):        # brightness has to match an export without it
                    out = self.root / f"{src.stem}_{on}.mp4"
                    args = [a for a in self.command("--out", out, src) if on or a != "--combine"]
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(enhance.main(args), 0)
                    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "format=gbrp", "-f", "rawvideo", "-"],
                                         capture_output=True, check=True).stdout
                    levels.append(np.frombuffer(raw, np.uint8).mean())
                self.assertLess(abs(levels[0] - levels[1]), 1)

    def test_stop_and_resume_give_the_same_file(self):
        self.export("--out", self.root / "whole.mp4", self.src)
        report = (self.root / "whole.summary.txt").read_text()
        self.assertIn("frames combined with their neighbours", report)
        for moment in ("combining:", "part 3/4"):
            with self.subTest(moment=moment):
                out = self.root / "b.mp4"
                p = subprocess.Popen([sys.executable, "-u", enhance.__file__, *self.command("--out", out, self.src)],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
                seen = b""
                while moment.encode() not in seen:
                    data = os.read(p.stdout.fileno(), 4096)
                    self.assertTrue(data, seen[-2000:])
                    seen += data
                os.killpg(p.pid, signal.SIGINT)
                while os.read(p.stdout.fileno(), 4096):
                    pass
                self.assertEqual(p.wait(), 130)
                p.stdout.close()
                text = self.export("--out", out, self.src)
                self.assertEqual("Combining each" in text, moment == "combining:")
                self.assertEqual(out.read_bytes(), (self.root / "whole.mp4").read_bytes())
                self.assertFalse(list(self.root.glob(".enhance-*")))
                out.unlink()
                out.with_suffix(".summary.txt").unlink()

    def test_failure_leaves_no_half_copy(self):
        with mock.patch.object(combine, "stream", side_effect=OSError(28, "No space left on device")):
            self.export(self.src, ok=1)
        work, = self.root.glob(".enhance-*.work")
        self.assertFalse((work / "combined.mkv").exists())
        self.assertNotIn("combined_sha256", json.loads((work / "state.json").read_text()))
        self.export(self.src)

    def test_dry_run_says_when_it_does_nothing(self):
        text = self.export("--cleanup", "off", "--dry-run", self.src)
        self.assertIn("Combine frames has no effect here: it needs noise removal on", text)
        self.assertIn("combined with its neighbours", self.export("--dry-run", self.src))


if __name__ == "__main__":
    unittest.main()
