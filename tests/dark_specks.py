"""Specks in dark places after the full clean-up: coarse, squeezed grain that the network took for texture."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import cv2
import numpy as np
import enhance
import restore

rng = np.random.default_rng(3)


def scene(light, h=256, w=384):
    """Coarse shapes only: nothing here is finer than the half-size picture can hold."""
    z = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6)
    return np.repeat((light + 0.02 * z / z.std())[..., None], 3, 2).astype(np.float32)


def half_of(x):
    return cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def specks(x, size=0.05):
    z = cv2.GaussianBlur(rng.normal(0, 1, x.shape[:2]).astype(np.float32), (0, 0), 0.8)
    return x + (size * z / z.std())[..., None].astype(np.float32)


class Specks(unittest.TestCase):
    def test_gone_from_dark_places(self):
        real = scene(0.08)
        full = specks(real)
        got = restore.calm_specks(np, cv2, full, half_of(real))
        self.assertLess(np.abs(got - real).mean(), 0.4 * np.abs(full - real).mean())

    def test_lit_places_stay_exactly_as_they_are(self):
        real = scene(0.7)
        full = specks(real)
        self.assertTrue(np.array_equal(restore.calm_specks(np, cv2, full, half_of(real)), full))

    def test_dim_video_is_judged_by_its_finished_brightness(self):
        real = scene(0.7)
        full = specks(real)
        got = restore.calm_specks(np, cv2, full / 4, half_of(real / 4), 4.0)
        self.assertTrue(np.array_equal(got, full / 4))

    def test_real_fine_detail_in_the_dark_stays(self):
        """Lines and lettering: strong shapes in the half-size picture too, so what is finer belongs to them."""
        real = scene(0.08)
        real[:, ::6] += 0.12
        real[:, 1::6] += 0.12
        got = restore.calm_specks(np, cv2, real, half_of(real))
        self.assertLess(np.abs(got - real).mean(), 0.002)

    def test_nothing_to_do_changes_nothing_you_can_see(self):
        real = scene(0.08)
        self.assertLess(np.abs(restore.calm_specks(np, cv2, real, half_of(real)) - real).max(), 0.5 / 255)


class Rule(unittest.TestCase):
    dim = dict(l_lo=0.01, l_mid=0.08, l_hi=0.4, l_p90=0.2, noise=6.0)

    def test_only_with_the_clean_up_for_dark_grain(self):
        made = {}
        for grain in (1.0, 0.4, 0.0):
            made[grain] = enhance.tone_plan({**self.dim, "dark_grain": grain, "grain": grain / 2}, cleaned=True)
        self.assertIn("specks", made[1.0])
        self.assertIn("specks", made[0.4])          # squeezed video, where compression has smeared the grain
        self.assertNotIn("specks", made[0.0] or {})
        self.assertNotIn("specks", enhance.tone_plan(self.dim) or {})


if __name__ == "__main__":
    unittest.main()
