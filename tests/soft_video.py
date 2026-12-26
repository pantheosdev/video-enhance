"""Soft video is measured from its own edges and its blur undone; sharp video is left alone. No AI and no graphics chip."""
import contextlib, io, os, subprocess, sys, tempfile, unittest
from unittest import mock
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

    def test_more_edges_than_opencv_takes_at_once(self):
        """HD video of water, leaves or gravel stopped before the export began: "src.cols < SHRT_MAX"."""
        y, x = np.mgrid[:1080, :1920]
        z = (((x // 9 + y // 9) % 2) * 120 + 60).astype(np.uint8)
        self.assertGreater(1080 * 1920 // 81, 25000)
        self.assertLess(enhance.edge_blur(np, cv2, z) or 0, 1)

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

    def test_dark_video_with_grain_is_not_sharpened(self):
        """Compression smears its grain, so it reads as soft. Sharpened, the grain became white specks on everything dark."""
        frame = cv2.GaussianBlur(scene(), (0, 0), 1.3).round().astype(np.uint8)
        got, look, build = [], enhance.analyse_video, enhance.build_plan

        def plan(*a, **k):
            got.append(build(*a, **k))
            return got[-1]
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d) / "soft.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", str(clip)], input=b"".join(np.roll(frame, 2 * i, 1).tobytes() for i in range(20)), check=True)
            for dark in ({}, {"dark_grain": 0.5}, {"dark_grain": 0.5, "l_lo": 0.02, "l_mid": 0.21, "l_hi": 0.45, "l_top": 0.45, "l_p90": 0.36}):
                with mock.patch.object(enhance, "analyse_video", lambda *a, **k: {**look(*a, **k), **dark}), \
                        mock.patch.object(enhance, "build_plan", plan), contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
                    enhance.main(["--dry-run", str(clip)])
        self.assertTrue(got[0]["unblur"])
        self.assertEqual(got[1]["unblur"], got[0]["unblur"])        # daylight with a little grain in its shadows
        self.assertTrue(got[2]["tone"])
        self.assertIsNone(got[2]["unblur"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
