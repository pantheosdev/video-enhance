"""Enlarged video keeps the shapes the video had. The upscaler redrew small lettering: an 8 became a 6. Made small again,
its picture no longer was the video's own frame; that difference is now put right, except on worn video."""
import os, subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import faithful

W, H = 640, 360


def page():
    """Lettering of several sizes on a soft background, twice the size of the video."""
    y, x = np.mgrid[:H, :W].astype(np.float32)
    p = np.stack([95 + 35 * np.sin(x / 90 + k) * np.cos(y / 70) for k in range(3)], 2).astype(np.uint8)
    for i, size in enumerate((0.45, 0.55, 0.7, 0.9)):
        for dx, c in ((1, 15), (0, 235)):
            cv2.putText(p, "Street 27, open 8:45 to 19:30 B6", (20 + dx, 50 + 80 * i + dx), cv2.FONT_HERSHEY_SIMPLEX, size, (c,) * 3, 1, cv2.LINE_AA)
    return p


def off(a, b):
    return float(np.sqrt(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean()))


class PutRight(unittest.TestCase):
    def setUp(self):
        self.real = page()
        self.src = cv2.resize(self.real, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        # An upscaler that moves shapes by a pixel, as it does with letters
        self.ai = np.roll(cv2.resize(self.src, (W, H), interpolation=cv2.INTER_CUBIC), 1, 1)

    def fit(self, free, size=(W, H)):
        return faithful.fit_frame(self.src, cv2.resize(self.ai, size), *size, 1.0, free)

    def test_closer_to_the_real_picture(self):
        kept, right = self.fit(0.0), self.fit(-1.0)
        self.assertLess(off(right, self.real), 0.95 * off(kept, self.real))
        small = [cv2.resize(p, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for p in (kept, right)]
        self.assertLess(off(small[1], self.src), 0.6 * off(small[0], self.src))

    def test_noise_is_not_put_back(self):
        """Dim video with the clean-up off: the AI's picture had less noise than the frame, and keeps it so."""
        rng = np.random.default_rng(3)
        soft = cv2.GaussianBlur(self.src, (0, 0), 3) // 3
        noisy = np.clip(soft + rng.normal(0, 3, soft.shape), 0, 255).astype(np.uint8)
        clean = cv2.resize(soft, (W, H), interpolation=cv2.INTER_CUBIC)
        right = faithful.put_right(noisy, clean)
        self.assertLess(off(right, clean), 1.5)          # 1.0; without the limit 2.6
        black = np.zeros_like(noisy)
        black[60:120] = noisy[60:120]
        self.assertGreater(faithful.calm_noise(black), 0.6 * faithful.calm_noise(noisy))     # black borders don't hide the noise

    def test_hardly_enlarged_is_left_alone(self):
        for size in ((W // 2, H // 2), (400, 224)):
            self.assertTrue(np.array_equal(self.fit(0.0, size), self.fit(-1.0, size)), size)

    def test_who_gets_it(self):
        self.assertEqual(E.ai_freedom({"put_right": True}), -1.0)
        self.assertEqual(E.ai_freedom({"ai_share": 0.5, "put_right": False}), 0.5)      # worn video
        self.assertEqual(E.ai_freedom({}), 0.0)         # an export stopped in an older version goes on as it was


class Export(unittest.TestCase):
    def export(self, *extra):
        with tempfile.TemporaryDirectory() as d:
            small = cv2.resize(page(), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W // 2}x{H // 2}", "-r", "15", "-i", "-",
                            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18", f"{d}/a.mp4"], input=small.tobytes() * 8, check=True)
            p = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--overwrite", "--scale", "2", "--fps", "keep", "--no-color",
                                "--sharpen", "0", "--cleanup", "off", *extra, "--out", f"{d}/b.mp4", f"{d}/a.mp4"], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=os.environ)
            self.assertEqual(p.returncode, 0, p.stdout[-600:] + p.stderr[-600:])
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/b.mp4", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
        out = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)[4]
        return off(cv2.resize(out, (W // 2, H // 2), interpolation=cv2.INTER_AREA), small)

    def test_lettering_stays_the_videos_own(self):
        """Made small again, the export is close to the frame it came from."""
        for extra, limit in (((), 4.0), (("--faster",), 3.0)):          # before: 5.2 and 3.2; now 3.0 and 2.7, most of it from compression
            with self.subTest(extra):
                found = self.export(*extra)
                print("off by", round(found, 2), *extra)
                self.assertLess(found, limit)


if __name__ == "__main__":
    unittest.main()
