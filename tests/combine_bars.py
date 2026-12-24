"""Grainy video with black bars: where nothing changes, a rounding error gave the root of a number just below zero.
That spread over the picture, and Combine frames made whole frames black."""
import sys, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import combine


class Bars(unittest.TestCase):
    def frames(self, top, side, speed, n=8, w=320, h=180):
        """A picture that moves `speed` pixels a frame behind still, perfectly black bars."""
        rng = np.random.default_rng(1)
        scene = cv2.GaussianBlur(rng.normal(0, 1, (h, w + speed * n)), (0, 0), 3)
        scene = scene / scene.std() * 45 + 110
        for i in range(n):
            y = (scene[:, speed * i:speed * i + w] + cv2.GaussianBlur(rng.normal(0, 30, (h, w)), (0, 0), .7)).clip(16, 235)
            y = (y * 4).round() / 4
            if top: y[:top] = y[-top:] = 16
            if side: y[:, :side] = y[:, -side:] = 16
            yield [y.astype(np.float32), *(np.full((h // 2, w // 2), 128, np.float32) for _ in (0, 1))]

    def test_no_frame_is_lost(self):
        for grain in (0.0, 9.0):
            for top, side in ((0, 0), (24, 0), (40, 0), (0, 40), (23, 37)):
                for speed in (0, 5, 22):
                    with self.subTest(grain=grain, top=top, side=side, speed=speed):
                        given = list(self.frames(top, side, speed))
                        made = list(combine.stream(iter(given), grain=grain))
                        self.assertEqual(len(made), len(given))
                        for a, b in zip(given, made):
                            self.assertTrue(all(np.isfinite(p).all() for p in b), "a frame came out black")
                            self.assertLess(abs(float(a[0].mean() - b[0].mean())), 1.5)

    def test_still_title(self):
        """A title or black screen that doesn't change at all, next to grainy film: the export stopped with an error."""
        for grain in (0.0, 9.0):
            moving = list(self.frames(0, 0, 5))
            title = [np.full((180, 320), 16, np.float32), *(np.full((90, 160), 128, np.float32) for _ in (0, 1))]
            title[0][70:110, 80:240] = 235
            film = [title] * 6 + moving + [title] * 3
            made = list(combine.stream(iter(film), grain=grain))
            self.assertEqual(len(made), len(film))
            for i in (0, 1, 2, 3, len(film) - 1):
                np.testing.assert_allclose(made[i][0], title[0], atol=0.01)
            for a, b in zip(film, made):
                self.assertLess(abs(float(a[0].mean() - b[0].mean())), 1.5)


if __name__ == "__main__":
    unittest.main()
