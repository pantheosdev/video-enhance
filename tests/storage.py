"""Local checks for scratch space reclamation. No model weights required."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
import faithful


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.out = self.root / "out"
        self.image = np.random.default_rng(73).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def test_hour_estimates(self):
        for seconds, expected in [(3600, "1 hour"), (3660, "1 hour"),
                                  (5400, "1.5 hours"), (7200, "2 hours")]:
            self.assertEqual(enhance.fmt_estimate(seconds), expected)

    def test_motion_batches(self):
        for i in range(1, 52):
            self.assertTrue(cv2.imwrite(str(self.raw / f"{i:08d}.png"), self.image ^ i))
        result = enhance.trim_motion_frames(sorted(self.raw.glob("*.png")), self.out, 60, 52)
        self.assertEqual(len(result), 51)
        self.assertFalse(list(self.raw.iterdir()))
        for i, path in enumerate(result, 1):
            np.testing.assert_array_equal(cv2.imread(str(path)), self.image[:52, :60] ^ i)

    def test_incomplete_trim_keeps_inputs(self):
        path = self.raw / "00000001.png"
        path.write_bytes(b"test")
        with patch.object(enhance, "frames_filter"), self.assertRaises(enhance.Stop):
            enhance.trim_motion_frames([path], self.out, 60, 52)
        self.assertTrue(path.exists())

    def test_only_disposable_inputs_removed(self):
        src = self.root / "source"
        src.mkdir()
        name = "00000001.png"
        for folder in [src, self.raw]:
            self.assertTrue(cv2.imwrite(str(folder / name), self.image))
        faithful.frames(src, self.raw, self.out, 64, 64, free=True)
        self.assertTrue((self.raw / name).exists())
        with self.assertRaises(ValueError):
            faithful.frames(src, src, self.out, 64, 64, consume_ai=True)
        faithful.frames(src, self.raw, self.out, 64, 64, free=True, consume_ai=True)
        self.assertTrue((src / name).exists())
        self.assertFalse((self.raw / name).exists())
        np.testing.assert_array_equal(cv2.imread(str(self.out / name)), self.image)


if __name__ == "__main__":
    unittest.main()
