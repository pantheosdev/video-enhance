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

    def test_grainy_patches_on_skin_go(self):
        """In middling light only where the half-size picture has next to nothing of it (1.48)."""
        real = scene(0.5)
        for size, left in ((0.05, 0.45), (0.08, 0.35)):
            full = specks(real, size)
            got = restore.calm_specks(np, cv2, full, half_of(real))
            self.assertLess(np.abs(got - real).mean(), left * np.abs(full - real).mean())
        cloth = real.copy()
        cloth[:, ::6] += 0.12
        cloth[:, 1::6] += 0.12
        self.assertLess(np.abs(restore.calm_specks(np, cv2, cloth, half_of(cloth)) - cloth).max(), 0.5 / 255)

    def test_lit_places_stay_exactly_as_they_are(self):
        real = scene(0.9)
        full = specks(real)
        self.assertTrue(np.array_equal(restore.calm_specks(np, cv2, full, half_of(real)), full))

    def test_dim_video_is_judged_by_its_finished_brightness(self):
        real = scene(0.9)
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


class Shadows(unittest.TestCase):
    tone = dict(black=0.0088, white=0.3088, k=3.148, top=0.92)

    def test_deep_shadows_do_not_end_in_flat_black(self):
        """The clean-up leaves them about half as bright as they were. Then all below `black` was cut off: trees at dusk
        became black patches."""
        y = np.linspace(0, 0.3, 3001, dtype=np.float32)
        before, now = (restore.tone_lum(np, y, t) for t in (self.tone, {**self.tone, "toe": 1.25}))
        self.assertEqual(float(before[y < 0.0087].max()), 0)
        self.assertEqual(float(now[0]), 0)
        self.assertTrue((np.diff(now) > 0).all())
        self.assertGreater(float(now[np.searchsorted(y, 2 / 255)]) * 255, 4)
        self.assertLess(float(now[np.searchsorted(y, 0.5 / 255)]) * 255, 2)      # black bars
        rest = y > 0.0265
        self.assertLess(float(np.abs(now[rest] - before[rest]).max()), 1e-6)
        self.assertLess(float(np.abs(np.diff(now)).max()), 0.002)                # no step where the two meet

    def test_only_after_the_full_clean_up_of_dark_grain(self):
        dim = dict(l_lo=0.015, l_mid=0.034, l_hi=0.144, l_p90=0.076, l_top=0.28, l_glow=0.63, noise=3.1, grain=1.9, dark_grain=2.6)
        self.assertIn("toe", enhance.tone_plan(dim, cleaned=True))
        self.assertNotIn("toe", enhance.tone_plan(dim))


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
