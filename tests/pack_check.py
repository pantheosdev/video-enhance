"""Regression tests for conversion of network results to 8-bit frames."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import esr_arch
import upscale_esr


class PixelTests(unittest.TestCase):
    def test_cpu_uses_normal_conversion(self):
        with torch.no_grad():
            self.assertIsNone(esr_arch.pack_bgr(torch.zeros(1, 3, 21, 15).half()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_fitted_read_ahead_respects_existing_outputs_and_propagates_errors(self):
        import cv2
        import faithful
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "out"
            output.mkdir()
            for i in range(5):
                frame = np.full((12, 14, 3), i * 16, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(root / f"{i}.png"), frame))
            (output / "2.png").write_bytes(b"preserve")
            (root / "2.png").write_bytes(b"skipped")
            (root / "4.png").write_bytes(b"unreadable")
            calls = []

            def predict(torch, net, x, tile, pad, scale):
                calls.append(round(float(x[0, 0, 0, 0]) * 255))
                return x

            with (patch.object(esr_arch, "load_x4plus", return_value=torch.nn.Identity()),
                  patch.object(upscale_esr, "run_tiled", side_effect=predict),
                  patch.object(faithful, "fit_frame", side_effect=lambda src, out, *args: out)):
                with self.assertRaises(SystemExit):
                    upscale_esr.main([temp, str(output), "--weights", __file__, "--device", "mps",
                                      "--scale", "2", "--fit", "14", "12"])
            self.assertEqual(calls, [0, 16, 48])
            self.assertEqual((output / "2.png").read_bytes(), b"preserve")
            self.assertFalse((output / "4.png").exists())
            for i in (0, 1, 3):
                self.assertTrue((cv2.imread(str(output / f"{i}.png")) == i * 16).all())

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_conversion_matches_and_rejects_invalid_frames(self):
        with torch.no_grad():
            if esr_arch._pixel_kernel() is None:
                self.skipTest("Metal pixel kernel unavailable")
            y = torch.linspace(-1, 2, 3 * 11 * 35).view(1, 3, 11, 35).half().to("mps")
            expected = y.float().clamp_(0, 1).mul_(255).round_().byte()[0].permute(1, 2, 0).cpu().flip(2)
            self.assertTrue(torch.equal(esr_arch.pack_bgr(y), expected))
            for other in (y.float(), y.transpose(2, 3), y.expand(2, -1, -1, -1), y[:, :2]):
                self.assertIsNone(esr_arch.pack_bgr(other))
            for value in (float("nan"), float("inf"), -float("inf")):
                y[0, -1, -1, -1] = value
                self.assertIsNone(esr_arch.pack_bgr(y))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_invalid_padding_retries_full_precision(self):
        import cv2
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = np.arange(17 * 15 * 3, dtype=np.uint8).reshape(17, 15, 3)
            self.assertTrue(cv2.imwrite(str(folder / "frame.png"), original))
            calls = []

            def predict(torch, net, x, tile, pad, scale):
                calls.append(x.dtype)
                out = torch.zeros(1, 3, 36, 32, device=x.device, dtype=x.dtype)
                if x.dtype == torch.float16:
                    out[0, -1, -1, -1] = float("nan")
                else:
                    out[:, 0] = 1
                return out

            with patch.object(esr_arch, "load_x4plus", return_value=torch.nn.Identity()), \
                    patch.object(upscale_esr, "run_tiled", side_effect=predict):
                upscale_esr.main([temp, str(folder / "out"), "--weights", __file__, "--scale", "2", "--device", "mps"])
            self.assertEqual(calls, [torch.float16, torch.float32])
            result = cv2.imread(str(folder / "out" / "frame.png"))
            self.assertEqual(result.shape, (34, 30, 3))
            self.assertTrue((result == [0, 0, 255]).all())


if __name__ == "__main__":
    unittest.main()
