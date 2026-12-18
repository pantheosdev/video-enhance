"""Local tests of failure handling. These require no Core ML runtime or GPU."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import compare
import diff
import pipeline
from coreml_esr import checked_half


class PrecisionTests(unittest.TestCase):
    def test_accepts_exact_half_storage(self):
        for dtype in (np.float16, np.float32):
            a = np.arange(10, dtype=dtype)[::2]
            out = checked_half(a, (5,))
            self.assertEqual(out.dtype, np.float16)
            self.assertTrue(out.flags.c_contiguous)
            np.testing.assert_array_equal(a, out)

    def test_invalid_data(self):
        for v in (np.inf, -np.inf, np.nan, 0.1):
            with self.subTest(value=v), self.assertRaises(ValueError):
                checked_half(np.array([v], dtype=np.float32), (1,))
        for v in (np.ones(1, dtype=np.uint8), np.ones((1, 1), dtype=np.float16)):
            with self.assertRaises(ValueError):
                checked_half(v, (1,))

    def test_missing_frames(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            diff.diff(Path(folder), Path(folder))

    def test_incomplete_or_changed_timing(self):
        for rows in ([[], []], [[1], []]):
            with (
                patch.object(
                    compare, "probe", return_value=([], list(enumerate(rows)))
                ),
                self.assertRaises(ValueError),
            ):
                compare.check("a", "b")
        t = ([], [("video", [(1, 1, None)]), ("audio", [(1, 1, 1)])])
        with (
            patch.object(compare, "probe", side_effect=[t, ([], [])]),
            self.assertRaises(ValueError),
        ):
            compare.check("a", "b")
        with (
            patch.object(compare, "probe", return_value=t),
            patch.object(compare, "audio", side_effect=["a", "b"]),
            self.assertRaises(ValueError),
        ):
            compare.check("a", "b")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name)
        self.src, self.clean, self.dst = path / "in", path / "clean", path / "up"
        self.src.mkdir()
        self.clean.mkdir()
        self.models = {"ane2x": object()}
        for i in range(3):
            (self.src / f"{i}.png").write_bytes(bytes([i]))
        self.opts = [
            str(self.clean),
            str(self.dst),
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
        ]

    def cleanup(self, work):
        def process(argv, models, on_clean):
            for p in sorted(self.src.glob("*.png")):
                dst = self.clean / p.name
                dst.write_bytes(p.read_bytes())
                on_clean(dst, p.read_bytes())

        with patch.object(pipeline, "enhance_frame", side_effect=work):
            pipeline.process(
                "cleanup",
                [str(self.src), str(self.clean), "--weights", "unused"],
                SimpleNamespace(main=process),
                self.models,
            )

    def test_order_and_drain(self):
        values = []

        def save(model, img, path):
            values.append(img)
            path.write_bytes(img)

        self.cleanup(save)
        self.assertEqual(values, [bytes([i]) for i in range(3)])
        pipeline.process("upscale", self.opts, None, self.models)
        self.assertNotIn("ready", self.models)

    def test_failed_last_frame(self):
        def save(model, img, path):
            if img == bytes([2]):
                raise OSError("frame write failed")

        with self.assertRaisesRegex(OSError, "write failed"):
            self.cleanup(save)
        self.assertNotIn("ready", self.models)

    def test_no_silent_skip(self):
        self.cleanup(lambda *args: None)
        with self.assertRaisesRegex(RuntimeError, "Incomplete output"):
            pipeline.process("upscale", self.opts, None, self.models)

    def test_no_change_of_settings(self):
        self.cleanup(lambda model, img, path: path.write_bytes(img))
        self.opts[-1] = "0.5"
        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
            pipeline.process("upscale", self.opts, None, self.models)


if __name__ == "__main__":
    unittest.main()
