"""Whole exports with Faster's own network: several parts, cuts, repeated frames, black bars, in-between frames, faces,
stopping and going on, and the standard way when it fails or isn't installed. Generated clips only; needs the weights."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import own

enhance.use_full_ffmpeg()
READY = own.WEIGHTS.is_file() and enhance.digest(own.WEIGHTS) == own.DIGEST and sys.platform == "darwin" and enhance.platform.machine() == "arm64"
SOFT_READY = READY and own.SOFT_WEIGHTS.is_file() and enhance.digest(own.SOFT_WEIGHTS) == own.SOFT_DIGEST
BASE = ["--faster", "--res", "720", "--fps", "keep", "--shadows", "off"]


def scene(seed, w=1000, h=560, edge=0.8):
    rng = np.random.default_rng(seed)
    x = cv2.resize(rng.uniform(30, 225, (h // 40, w // 40, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(40):
        a, b = rng.integers(0, [w, h]), rng.integers(0, [w, h])
        cv2.line(x, tuple(map(int, a)), tuple(map(int, b)), tuple(map(float, rng.uniform(0, 255, 3))), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(x, (0, 0), edge)


def clip(path, frames=30, cuts=(), repeat=(), bars=0, w=640, h=360, fps=15, noise=5, edge=0.8):
    """A picture that moves by 3 pixels a frame, another one after each cut. repeat: frames that show the one before."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "24", "-colorspace", "bt709",
                          "-color_primaries", "bt709", "-color_trc", "bt709", str(path)], stdin=subprocess.PIPE)
    rng, last = np.random.default_rng(9), None
    for i in range(frames):
        if last is None or i not in repeat:
            big = scene(sum(i >= c for c in cuts), w + 3 * frames, h + 40, edge)
            x = big[20:20 + h, 3 * i:3 * i + w] + rng.normal(0, noise, (h, w, 1)).astype(np.float32)
            if bars:
                x[:bars] = x[-bars:] = 0
            last = np.clip(x, 0, 255).round().astype(np.uint8)
        p.stdin.write(last.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


@unittest.skipUnless(READY, "needs the network's weights and an Apple chip")
class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def export(self, *args, ok=True, code=None):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            got = enhance.main([str(a) for a in args])
        self.assertEqual(got, (0 if ok else 1) if code is None else code, text.getvalue()[-3000:])
        return text.getvalue()

    def frames(self, path):
        w, h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                                 "-of", "csv=p=0", path], text=True).strip().split(","))
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        return np.frombuffer(raw, np.uint8).reshape(-1, h, w)

    def near(self, src, out, filled=()):
        """Every frame shows what the video shows at that moment, and nothing from another one. filled: repeats that got a picture of their own."""
        a, b = self.frames(src), self.frames(out)
        self.assertEqual(len(a), len(b))
        soft = lambda v: cv2.GaussianBlur(cv2.resize(v, a[0].shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 2)
        video = [soft(x) for x in a]
        for i, y in enumerate(b):
            off = [float(np.abs(x - soft(y)).mean()) for x in video]
            if i not in filled:
                self.assertLess(off[i], min(off) + 0.3, f"frame {i} looks like {off.index(min(off))}")
                self.assertLess(off[i], 14, f"frame {i}")
            else:
                self.assertFalse(np.array_equal(b[i], b[i - 1]), f"frame {i} was not filled")


class Parts(Base):
    def test_cuts_and_repeated_frames_over_several_parts(self):
        src = clip(self.root / "a.mp4", 40, cuts=(9, 22), repeat=(4, 14, 15, 30, 35))
        jobs, first = [], enhance.own_part

        def look(tmp, plan, state, ch, count, pos, head, tail, *rest):
            jobs.append((ch["start"], count, pos, head, tail, ch["cuts"], state["cuts"]))
            return first(tmp, plan, state, ch, count, pos, head, tail, *rest)
        with mock.patch.object(enhance, "own_part", look):
            text = self.export(*BASE, "--chunk-seconds", "1", src)
        self.assertIn("Faster's own network", text)
        self.assertGreater(len(jobs), 1)
        self.assertEqual(jobs[0][-1], [9, 22])
        self.assertTrue(any(j[2] is not None for j in jobs), "the repeated frames were not left out")
        self.near(src, self.root / "a_enhanced.mp4", filled=(4, 14, 15, 30, 35))

    def test_black_bars(self):
        src = clip(self.root / "a.mp4", 15, bars=56, h=480)
        text = self.export(*BASE, src)
        self.assertIn("Black bars: only the picture between them", text)
        self.assertIn("Faster's own network", text)
        self.near(src, self.root / "a_enhanced.mp4")
        out = self.frames(self.root / "a_enhanced.mp4")
        self.assertLess(out[:, :60].max(), 22)

    def test_twice_the_frame_rate(self):
        src = clip(self.root / "a.mp4", 24, cuts=(10,), repeat=(5,))
        text = self.export("--faster", "--res", "720", "--fps", "30", "--shadows", "off", "--chunk-seconds", "1", src)
        self.assertIn("Faster's own network", text)
        out = self.frames(self.root / "a_enhanced.mp4")
        self.assertEqual(len(out), 48)
        self.assertFalse([i for i in range(1, 47) if i not in (18, 19) and np.array_equal(out[i], out[i - 1])])


class OwnSize(Base):
    def test_kept_at_its_own_size(self):
        src = clip(self.root / "a.mp4", 12, w=960, h=720, noise=3)
        text = self.export(*BASE, src)
        self.assertIn("cleaned by Faster's own network", text)
        self.assertEqual(self.frames(self.root / "a_enhanced.mp4").shape, (12, 720, 960))
        self.near(src, self.root / "a_enhanced.mp4")

    def test_faces_on(self):
        src = clip(self.root / "a.mp4", 12)
        text = self.export(*BASE, "--faces", src)
        self.assertIn("Faster's own network", text)
        self.assertIn("faces repaired in", text)
        self.near(src, self.root / "a_enhanced.mp4")


class NightSky(Base):
    def test_no_squares_in_the_sky_of_hard_squeezed_video(self):
        """A street at night under a nearly black sky, squeezed until the sky is a handful of flat squares."""
        w, h, rng = 1280, 720, np.random.default_rng(2)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        real = 1.2 + 5.5 * np.exp(-((x / w - 0.25) / 0.35) ** 2) * np.clip(y / h / 0.5, 0, 1) ** 1.5
        street = scene(5, w, h)[..., 1] * 0.25
        real[420:] = street[420:]
        for i in range(6):
            real[440:452, 90 + 200 * i:104 + 200 * i] = 235
        src = self.root / "a.mp4"
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", "15", "-i", "-",
                              "-vf", "format=yuv420p", "-c:v", "libx264", "-crf", "27", str(src)], stdin=subprocess.PIPE)
        for _ in range(12):
            p.stdin.write(np.clip(real + rng.normal(0, 0.6, (h, w)), 0, 255).round().astype(np.uint8).tobytes())
        p.stdin.close()
        self.assertEqual(p.wait(), 0)
        text = self.export("--faster", "--res", "720", "--fps", "keep", src)
        self.assertIn("Faster's own network", text)
        self.assertIn("brightness lifted", text)
        out = self.frames(self.root / "a_enhanced.mp4")[6].astype(np.float32)[8:400]
        self.assertGreater(np.quantile(out, 0.9) - np.quantile(out, 0.1), 3, "the glow over the street is gone")
        steps = max(np.quantile(np.abs(np.diff(out, axis=a)), 0.999) for a in (0, 1))
        self.assertLess(steps, 5, "squares stand in the sky")


class SoftVideo(Base):
    @unittest.skipUnless(SOFT_READY, "needs the weights for soft video")
    def test_which_weights_it_uses(self):
        jobs, run = [], enhance.ImageWorker.run

        def look(worker, stage, args, *a):
            if stage == "own":
                jobs.append(json.loads(args[0])["soft"])
            return run(worker, stage, args, *a)
        made = {}
        for name, edge, weights, soft in (("soft", 1.8, own.SOFT_WEIGHTS, True), ("without", 1.8, self.root / "none.pth", False), ("sharp", 0.4, own.SOFT_WEIGHTS, False)):
            src, jobs[:] = clip(self.root / f"{name}.mp4", 15, w=960, h=540, noise=1 if edge > 1 else 5, edge=edge), []
            with mock.patch.object(enhance.ImageWorker, "run", look), mock.patch.object(own, "SOFT_WEIGHTS", weights):
                self.assertIn("Faster's own network", self.export(*BASE, src))
            self.assertEqual(set(jobs), {soft}, name)
            self.near(src, self.root / f"{name}_enhanced.mp4")
            made[name] = self.frames(self.root / f"{name}_enhanced.mp4")
        self.assertTrue((made["soft"] != made["without"]).any())


class StopAndGoOn(Base):
    def test_same_result_after_a_stop(self):
        src = clip(self.root / "a.mp4", 36, cuts=(20,))
        self.export(*BASE, "--chunk-seconds", "1", "--out", self.root / "whole.mp4", src)
        first, calls = enhance.own_part, []

        def stop(*a):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return first(*a)
        args = [*BASE, "--chunk-seconds", "1", "--out", self.root / "b.mp4", src]
        with mock.patch.object(enhance, "own_part", stop), contextlib.redirect_stdout(io.StringIO()):
            try:
                self.assertNotEqual(enhance.main([str(a) for a in args]), 0)
            except (KeyboardInterrupt, SystemExit):
                pass
        self.assertFalse((self.root / "b.mp4").exists())
        text = self.export(*args)
        self.assertIn("Reused verified part 1", text)
        np.testing.assert_array_equal(self.frames(self.root / "whole.mp4"), self.frames(self.root / "b.mp4"))


class Fallback(Base):
    def test_standard_way_from_the_part_where_it_fails(self):
        src = clip(self.root / "a.mp4", 36, cuts=(20,))
        run, seen, combined = enhance.ImageWorker.run, [], []

        def fail(worker, stage, *a):
            if stage == "own":
                seen.append(1)
                if len(seen) == 2:
                    return False
            return run(worker, stage, *a)
        with mock.patch.object(enhance.ImageWorker, "run", fail), \
             mock.patch.object(enhance, "combine_frames", lambda *a, **k: combined.append(1)):
            text = self.export(*BASE, "--chunk-seconds", "1", src)
        self.assertIn("Faster mode had a problem", text)
        self.assertIn("partly: it stopped working on the way", text)
        self.assertEqual((len(seen), combined), (2, []))
        self.near(src, self.root / "a_enhanced.mp4")

    def test_without_the_weights(self):
        src = clip(self.root / "a.mp4", 12)
        with mock.patch.object(own, "WEIGHTS", self.root / "none.pth"):
            text = self.export(*BASE, src)
        self.assertNotIn("own network", text)
        self.near(src, self.root / "a_enhanced.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
