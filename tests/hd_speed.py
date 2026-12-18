"""Checks for HD processing optimizations. No GPU or model downloads required."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
import faithful


class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = {}

    def request(self, stage, pixels, *settings):
        src, dst = self.root / "in", self.root / "out"
        src.mkdir(exist_ok=True)
        dst.mkdir(exist_ok=True)
        for folder in (src, dst):
            for path in folder.glob("*.png"):
                path.unlink()
        for i, frame in enumerate(pixels):
            (src / f"{i+1:08d}.png").write_bytes(frame)
        computed = []

        def process(argv, models):
            for path in sorted(src.glob("*.png")):
                out = dst / path.name
                if not out.exists():
                    computed.append(path.read_bytes())
                    out.write_bytes(b"processed:" + computed[-1])
        enhance.process_image_part(stage, [str(src), str(dst), *settings],
                                   SimpleNamespace(main=process), {}, self.cache)
        self.assertEqual([f.read_bytes() for f in sorted(dst.glob("*.png"))],
                         [b"processed:" + frame for frame in pixels])
        return computed

    def test_only_equal_boundary_is_reused(self):
        self.request("cleanup", [b"frame1", b"frame2"])
        self.assertEqual(self.request("upscale", [b"frame2"]), [b"frame2"])
        self.assertEqual(self.request("cleanup", [b"frame2", b"frame3"]), [b"frame3"])
        self.assertEqual(self.request("cleanup", [b"Frame3"]), [b"Frame3"])

    def test_changed_settings_and_dynamic_tones(self):
        self.request("cleanup", [b"x"], "--strength", "1")
        self.assertEqual(self.request("cleanup", [b"x"], "--strength", "0.6"), [b"x"])
        for _ in range(2):
            self.assertEqual(self.request("cleanup", [b"x"], "--tone-list", "same.json"), [b"x"])

    def test_batch_isolates_backend_failures(self):
        flags = []
        def simulate(*args):
            flags.append(enhance.FALLBACK.copy())
            enhance.FALLBACK.update(esr=True, vsr=True, rife=True, restore_cpu=True, esr_cpu_failed=True)
        with patch.object(enhance, "FALLBACK", {}), patch.object(enhance, "enhance_one", simulate):
            self.assertEqual(enhance.main([str(self.root / "one.mov"), str(self.root / "two.mov")]), 0)
        self.assertEqual(flags, [enhance.INITIAL_BACKENDS, enhance.INITIAL_BACKENDS])

    def test_cpu_fallback_does_not_claim_to_have_applied_fit(self):
        with patch.object(enhance, "FALLBACK", dict(enhance.FALLBACK, esr=False, esr_cpu=False,
                                                    esr_cpu_failed=False, esr_torch=False)), \
             patch.object(enhance, "BACKUP_WEIGHTS", Path(__file__)), \
             patch.object(enhance, "upscale_torch_esr", side_effect=[False, True]) as torch_step:
            fitted = enhance.upscale(self.root, self.root / "up", "realesrgan-x2plus", 2,
                                     fit=(128, 96, 0.8, False))
            self.assertFalse(fitted)
            self.assertEqual(torch_step.call_args.kwargs, {"device": "cpu"})

    def test_direct_fit_matches_png_roundtrip(self):
        src, ai, dst = [self.root / name for name in ("src", "ai", "out")]
        src.mkdir()
        ai.mkdir()
        rng = np.random.default_rng(7)
        small = rng.integers(0, 256, size=(36, 64, 3), dtype=np.uint8)
        large = rng.integers(0, 256, size=(72, 128, 3), dtype=np.uint8)
        name = "00000001.png"
        for path, img in [(src / name, small), (ai / name, large)]:
            self.assertTrue(cv2.imwrite(str(path), img))
        for width, height in [(96, 54), (144, 80)]:
            for mix, free in [(1.0, False), (0.65, False), (0.5, True)]:
                faithful.frames(src, ai, dst, width, height, mix, free)
                actual = faithful.fit_frame(small, large, width, height, mix, free)
                np.testing.assert_array_equal(actual, cv2.imread(str(dst / name)))

    def test_crop_at_encode_matches_separate_crop(self):
        source, cut = self.root / "raw", self.root / "cut"
        source.mkdir()
        rng = np.random.default_rng(9)
        for i in range(1, 5):
            img = rng.integers(0, 256, size=(128, 192, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(source / f"{i:08d}.png"), img))
        enhance.frames_filter(source, cut, "crop=176:96:0:0", "crop reference")
        clips = []
        for folder, prefix in [(cut, ""), (source, "crop=176:96:0:0,format=rgb24,")]:
            target = self.root / (folder.name + ".mp4")
            enhance.encode(["-framerate", "24", "-start_number", "1", "-i", folder / "%08d.png"],
                           4, 24, prefix + "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos,format=yuv444p,format=yuv420p",
                           17, target)
            clips.append(subprocess.check_output(["ffmpeg", "-v", "error", "-i", target, "-f", "hash", "-"]))
        self.assertEqual(*clips)


if __name__ == "__main__":
    unittest.main()
