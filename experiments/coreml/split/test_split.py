"""Run using the staged worker on sys.path. No model is loaded here."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pipeline
import torch
from split_esr import SplitESR


class SplitTests(unittest.TestCase):
    def test_recheck_both_sides(self):
        from borderline import ambiguous

        self.assertTrue(ambiguous([12.0145, 36.17], 12))
        self.assertTrue(ambiguous([11.9952], 12))
        self.assertFalse(ambiguous([11.51, 12.2, 36], 12))
        self.assertFalse(ambiguous([], 12))

    def test_geometry(self):
        model = SplitESR.__new__(SplitESR)
        for x in (
            torch.zeros(1, 3, 72, 128),
            torch.zeros(1, 3, 720, 1280, dtype=torch.float16),
        ):
            with self.assertRaises(ValueError):
                model(x)

    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.models = {
            "ane2x": SimpleNamespace(body=lambda x: x, finish=lambda f, v: v)
        }
        self.seen = []

    def part(self, frames, opts=()):
        src, clean, up = [self.root / k for k in ("src", "clean", "up")]
        for folder in (src, clean, up):
            if folder.exists():
                shutil.rmtree(folder)
        src.mkdir()
        clean.mkdir()
        for i, data in enumerate(frames):
            (src / f"{i}.png").write_bytes(data)

        def run(argv, models, on_clean):
            for p in sorted(src.glob("*.png")):
                target = clean / p.name
                if target.exists():
                    continue
                self.seen.append(p.read_bytes())
                target.write_bytes(p.read_bytes() + b"C")
                on_clean(target, target.read_bytes())

        def save(img, ai, dest):
            if img == b"failC":
                raise OSError("Simulated writer failure")
            dest.write_bytes(img + b"U")

        with (
            patch.object(pipeline, "prepare", return_value=(b"feat", b"ai")),
            patch.object(pipeline, "save", side_effect=save),
        ):
            pipeline.process(
                "cleanup",
                [src, clean, "--weights", "unused", *opts],
                SimpleNamespace(main=run),
                self.models,
            )
        pipeline.process(
            "upscale",
            [
                clean,
                up,
                "--weights",
                "RealESRGAN_x2plus.pth",
                "--scale",
                "2",
                "--device",
                "mps",
                "--require-gpu",
                "--fit",
                "1920",
                "1080",
                "--mix",
                "1.0",
            ],
            None,
            self.models,
        )
        self.assertEqual(
            [p.read_bytes() for p in sorted(up.glob("*.png"))],
            [x + b"CU" for x in frames],
        )

    def test_failed_writer(self):
        with self.assertRaisesRegex(OSError, "Simulated writer failure"):
            self.part([b"a", b"fail"])
        self.assertNotIn("ready", self.models)
        self.assertNotIn("overlap", self.models)

    def test_boundary(self):
        self.part([b"a", b"b"])
        self.part([b"b", b"c"])
        self.assertEqual(self.seen, [b"a", b"b", b"c"])

    def test_different_picture(self):
        self.part([b"a"])
        self.part([b"b"])
        self.assertEqual(self.seen, [b"a", b"b"])

    def test_changed_settings(self):
        self.part([b"a"])
        self.part([b"a"], ("--strength", "0.8"))
        self.assertEqual(self.seen, [b"a", b"a"])

    def test_per_frame_tone(self):
        self.part([b"a"], ("--tone-list", "file"))
        self.part([b"a"], ("--tone-list", "file"))
        self.assertEqual(self.seen, [b"a", b"a"])


if __name__ == "__main__":
    unittest.main()
