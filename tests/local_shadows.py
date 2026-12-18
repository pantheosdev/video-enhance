"""Run with the enhancer's virtual environment, without the GPU or video downloads."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
import restore


class LocalShadows(unittest.TestCase):
    def lift(self, gray):
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        return restore.lift_dark_zones(np, cv2, rgb, enhance.LOCAL_SHADE)[0][:, :, 0]

    def test_mixed_scene(self):
        scene = np.full((180, 320), .75, np.float32)
        scene[:, 215:] = .13
        scene[60:100, 270:280] = .08
        scene[80:95, 240:250] = 1
        scene[120:130, 265:280] = 0
        scene[60:80, 40:60] = .12
        out = self.lift(scene)
        self.assertGreater(out[90, 295], .18)
        self.assertLessEqual(out[90, 295], .26)
        self.assertGreater(out[90, 295], out[90, 275])
        np.testing.assert_array_equal(out[:, :170], scene[:, :170])
        protected = (scene == 0) | (scene >= .42)
        np.testing.assert_array_equal(out[protected], scene[protected])

    def test_letterbox_and_dark_details(self):
        scene = np.full((180, 320), .62, np.float32)
        scene[:30] = scene[-30:] = 0
        scene[50:140, 120:190] = .02
        np.testing.assert_array_equal(self.lift(scene), scene)

    def test_transient_shadow(self):
        frames = np.full((5, 180, 320), .72, np.float32)
        frames[0, :, 180:] = .13
        self.assertEqual(enhance.zone_share(np, frames)[2], 0)
        frames[1:4, :, 180:] = .13
        self.assertGreater(enhance.zone_share(np, frames)[2], enhance.DARK_ZONE_MIN)


if __name__ == "__main__":
    unittest.main()
