"""Check the optional Faster mode without rendering a movie: when it applies, its order of work and its failures."""
import argparse
import contextlib
import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import enhance
import faster


def job(**changes):
    plan = dict(src_size=[1280, 720], out_size=[1920, 1080], ai_model="realesrgan-x2plus",
                analysis={"bits": 8}, cleanup={"strength": 1.0})
    plan.update(changes)
    return plan


ARGS = argparse.Namespace(ai_mix=1.0, ai_free=False)


def good(path):
    return faster.DIGESTS[path]


class Suitable(unittest.TestCase):
    def test_supported(self):
        for strength in (1.0, 0.6):
            self.assertIsNone(faster.unsuitable(job(cleanup={"strength": strength}), ARGS, True, good))

    def test_everything_else_uses_the_standard_path(self):
        for change in (dict(src_size=[720, 1280]), dict(out_size=[2560, 1440]), dict(ai_model="realesrgan-x4plus"),
                       dict(ai_model=None), dict(analysis={"bits": 10}), dict(cleanup={"strength": 0}), dict(cleanup=None)):
            self.assertIsNotNone(faster.unsuitable(job(**change), ARGS, True, good), change)
        self.assertIsNotNone(faster.unsuitable(job(), ARGS, False, good))
        for args in (argparse.Namespace(ai_mix=0.7, ai_free=False), argparse.Namespace(ai_mix=1.0, ai_free=True)):
            self.assertIsNotNone(faster.unsuitable(job(), args, True, good))

    def test_damaged_or_missing_files(self):
        self.assertIn("damaged", faster.unsuitable(job(), ARGS, True, lambda p: "wrong"))
        with mock.patch.object(faster, "HELPER", Path("/nowhere")):
            self.assertIn("missing", faster.unsuitable(job(), ARGS, True, good))

    def test_installed_files_match(self):
        self.assertIsNone(faster.unsuitable(job(), ARGS, True, enhance.digest))


class Options(unittest.TestCase):
    def test_off_leaves_saved_jobs_unchanged(self):
        self.assertNotIn("faster", vars(enhance.parse_args(["a.mp4"])))
        self.assertTrue(enhance.parse_args(["--faster", "a.mp4"]).faster)

    def test_not_with_evidence(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            enhance.parse_args(["--faster", "--evidence", "a.mp4"])


class Upscaler:
    """Records the order of work and the thread each step ran on."""

    def __init__(self, fail=None):
        self.steps, self.fail = [], fail

    def note(self, name, n):
        self.steps.append((name, n, threading.current_thread() is threading.main_thread()))
        if self.fail == (name, n):
            raise RuntimeError("test")

    def begin(self, bgr):
        self.note("begin", int(bgr[0, 0, 0]))
        return bgr, bgr

    def middle(self, x):
        self.note("middle", int(x[0, 0, 0]))
        return x

    def finish(self, features, middle):
        self.note("finish", int(middle[0, 0, 0]))
        return middle


class Order(unittest.TestCase):
    def run_frames(self, upscaler, count=4):
        saved = []
        with mock.patch.object(faster, "save", lambda a, b, target: saved.append((int(a[0, 0, 0]), int(b[0, 0, 0]), target.name))):
            p = faster.Pipeline(upscaler, Path("up"))
            try:
                for n in range(count):
                    p.submit(f"clean/{n}.png", np.full((2, 2, 3), n, np.uint8))
            finally:
                p.close()
        return saved

    def test_frames_stay_matched_and_metal_stays_on_one_thread(self):
        u = Upscaler()
        self.assertEqual(self.run_frames(u), [(n, n, f"{n}.png") for n in range(4)])
        self.assertTrue(all(main == (name != "middle") for name, _, main in u.steps))

    def test_errors_are_not_hidden(self):
        for fail in (("begin", 2), ("middle", 3), ("finish", 3)):
            with self.assertRaises(RuntimeError):
                self.run_frames(Upscaler(fail))


class Fallback(unittest.TestCase):
    def test_failed_part_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            (root / "in/1.png").touch()

            class Images:
                def run(self, stage, argv, log, outdir, n):
                    assert stage == "faster"
                    (root / "up/1.png").touch()
                    return False
            with mock.patch.object(enhance, "LOG", root / "log.txt"):
                plan = {"cleanup": {"strength": 1.0}, "tone": None}
                self.assertFalse(enhance.restore(root / "in", root / "clean", plan, None, Images(), up=root / "up"))
            self.assertFalse((root / "up").exists() or (root / "clean").exists())


if __name__ == "__main__":
    unittest.main()
