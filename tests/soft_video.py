"""Soft video is measured from its own edges and its blur undone; sharp video is left alone. No AI and no graphics chip."""
import os, subprocess, sys, unittest
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, os.environ.get("ENHANCE_ENGINE") or str(next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "enhance.py").exists())))
import enhance


def scene(seed=3):
    rng = np.random.default_rng(seed); x = np.full((720, 1280), 120, np.float32)
    for _ in range(260):
        a, b = (int(v) for v in rng.integers(0, (1280, 720))); size = tuple(int(v) for v in rng.integers(10, 90, 2))
        cv2.ellipse(x, (a, b), size, float(rng.integers(0, 180)), 0, 360, float(rng.integers(20, 235)), -1, cv2.LINE_AA)
    return x


class SoftVideo(unittest.TestCase):
    def test_reads_the_blur_also_under_noise(self):
        x = scene(); rng = np.random.default_rng(1)
        self.assertLess(enhance.edge_blur(np, cv2, x), enhance.SOFT)
        for real in (1.0, 1.3, 1.6):
            for noise in (0, 3):
                y = np.clip(cv2.GaussianBlur(x, (0, 0), real) + rng.normal(0, noise, x.shape), 0, 255).round()
                self.assertAlmostEqual(enhance.edge_blur(np, cv2, y), real, delta=0.25, msg=(real, noise))
        self.assertIsNone(enhance.edge_blur(np, cv2, np.full((720, 1280), 90, np.uint8)))

    def test_texture_without_real_edges_is_not_soft(self):
        rng = np.random.default_rng(8); y, x = np.mgrid[:720, :1280].astype(np.float32)
        layer = lambda s: cv2.GaussianBlur(rng.normal(0, 1, y.shape).astype(np.float32), (0, 0), s) * s
        for name, z in (("grass", 118 + layer(.8) * 30 + layer(2) * 26 + layer(7) * 40), ("waves", 120 + 60 * np.sin(x / 5) * np.sin(y / 7 + x / 40))):
            read = enhance.edge_blur(np, cv2, z)
            self.assertTrue(read is None or read < enhance.SOFT, (name, read))

    def test_the_filter_brings_it_closer_and_keeps_the_light(self):
        x = scene(); y = cv2.GaussianBlur(x, (0, 0), 1.2).round().astype(np.uint8)
        out = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "1280x720", "-i", "-", "-vf", enhance.unblur_filter(1.1) + ",format=gray",
                              "-f", "rawvideo", "-"], input=y.tobytes(), capture_output=True, check=True).stdout
        z = np.frombuffer(out, np.uint8).reshape(720, 1280).astype(np.float32); off = lambda v: float(((v - x) ** 2).mean())
        self.assertLess(off(z), 0.8 * off(y.astype(np.float32)))
        self.assertLess(abs(z.mean() - y.mean()), 0.6)


if __name__ == "__main__":
    unittest.main(verbosity=1)
