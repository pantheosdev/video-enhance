"""Regression tests for shadow grain cleanup. No model weights or GPU needed."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
from enhance import tone_plan
from restore import apply_tone, calm_shadow_grain, clean_shadow_chroma


class ShadowGrainTests(unittest.TestCase):
    def setUp(self):
        self.dark = dict(l_lo=.004, l_mid=.06, l_p90=.19, l_hi=.34, noise=11)
        self.rng = np.random.default_rng(7)

    def test_plan_targets_noisy_dark_scenes(self):
        self.assertGreater(tone_plan(self.dark, cleaned=True)["shadow_grain"], .8)
        self.assertNotIn("shadow_grain", tone_plan(dict(self.dark, noise=.65), cleaned=True))
        self.assertNotIn("shadow_grain", tone_plan(self.dark, cleaned=True, auto_grain=False))
        lit = dict(self.dark, l_mid=.38, l_p90=.84, l_hi=.96)
        self.assertIsNone(tone_plan(lit, cleaned=True))

    def test_chroma_cleanup_preserves_luma_and_edges(self):
        # Two dim adjacent colours, with a brighter object to check edge isolation.
        rng = self.rng
        ycc = np.empty((120, 160, 3), np.float32)
        ycc[:] = [.12, .53, .48]
        ycc[:, 80:] = [.40, .335, .58]
        ycc[..., 1:] += rng.normal(0, .018, ycc[..., 1:].shape)
        rgb = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        cleaned = clean_shadow_chroma(np, cv2, rgb, 1)
        measured = cv2.cvtColor(cleaned, cv2.COLOR_RGB2YCrCb)
        np.testing.assert_allclose(measured[..., 0], ycc[..., 0], atol=.001)
        shadow = np.s_[:, :72, 1:]
        self.assertLess(measured[shadow].std(axis=(0, 1)).max(), .5 * ycc[shadow].std(axis=(0, 1)).max())
        bright = np.s_[:, 81:, 1:]
        np.testing.assert_allclose(measured[bright], ycc[bright], atol=.001)
        self.assertGreater(measured[:, 77, 1].mean() - measured[:, 81, 1].mean(), .16)

    def test_residual_luma_cleanup_and_curve(self):
        luma = np.full((120, 160), .09, np.float32)
        luma[:, 80:] = .24
        luma += self.rng.normal(0, .014, luma.shape)
        rgb = np.repeat(luma[:, :, None], 3, axis=2)
        result = calm_shadow_grain(np, cv2, rgb, 1)
        self.assertLess(result[:, :70, 0].std(), luma[:, :70].std() * .72)
        edge = result[:, 81, 0].mean() - result[:, 78, 0].mean()
        self.assertGreater(edge, .14)
        self.assertTrue(np.isfinite(result).all())
        # Colour gain in lifted shadows drops without changing exposure.
        t = tone_plan(self.dark, cleaned=True)
        patch = np.array([[[.10, .057, .035]]], dtype=np.float32)
        a = apply_tone(np, patch, dict(t, shadow_grain=0))[0, 0]
        b = apply_tone(np, patch, t)[0, 0]
        weights = np.array([.2126, .7152, .0722])
        self.assertAlmostEqual(float(a @ weights), float(b @ weights), places=5)
        self.assertLess(float(np.ptp(b)), float(np.ptp(a)))

    def test_only_where_noise_is_left(self):
        """The full clean-up takes the grain away, and then the extra care only turned dark places grey."""
        with tempfile.TemporaryDirectory() as box:
            src = Path(box) / "night.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=2", "-vf",
                            "lutrgb=r=val*0.18:g=val*0.18:b=val*0.18,noise=alls=26:allf=t", "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", str(src)], check=True)

            def plan(*options):
                r = subprocess.run([sys.executable, str(Path(enhance.__file__)), "--dry-run", "--out", str(Path(box) / "out.mp4"), *options, str(src)],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
                self.assertIn("brightness lifted", r.stdout)
                return r.stdout
            self.assertNotIn("extra shadow grain cleanup", plan())
            self.assertIn("extra shadow grain cleanup", plan("--cleanup", "light"))


if __name__ == "__main__":
    unittest.main()
