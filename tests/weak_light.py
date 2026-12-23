"""Dark video. A scene filmed in weak but even light came out flat and grey: its white things were held back like the lamps
of a night scene. And after strong grain the limit on the upscaler's detail held back the right detail too."""
import sys, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import faithful
import restore


def light(**k):
    return {"l_lo": 0.01, "l_mid": 0.09, "l_p90": 0.20, "l_hi": 0.24, "noise": 2.0, "dark_grain": 1.0, **k}


class Curve(unittest.TestCase):
    def white(self, a, **k):
        t = E.tone_plan(a, cleaned=True, **k)
        return float(restore.tone_lum(np, np.float32([a["l_hi"]]), t)[0]), t

    def test_white_is_white_in_weak_even_light(self):
        for mid in (0.07, 0.10, 0.16):
            white, t = self.white(light(l_mid=mid))
            self.assertGreater(white, 0.8, mid)
            self.assertTrue(0.36 <= t["mid_after"] <= 0.56, t)

    def test_night_with_lamps_stays_night(self):
        for hi in (0.45, 0.7, 1.0):
            _, t = self.white(light(l_hi=hi, l_p90=0.2))
            self.assertLessEqual(t["mid_after"], 0.321)

    def test_no_jumps(self):
        """A slightly darker or more even scene never comes out much brighter: parts of one video are judged apart."""
        for key, values in (("l_mid", np.linspace(0.05, 0.19, 57)), ("l_hi", np.linspace(0.21, 0.6, 79))):
            after = [E.tone_plan(light(**{key: float(v)}), cleaned=True)["mid_after"] for v in values]
            self.assertLess(max(abs(b - a) for a, b in zip(after, after[1:])), 0.03, key)

    def test_the_lift_fades_out(self):
        """Hazy video that is only slightly dim went to 0.55 while a slightly brighter one was left alone."""
        after = [E.tone_plan(light(l_mid=float(m), l_p90=0.40, l_hi=0.45), cleaned=True)["mid_after"] for m in np.linspace(0.20, 0.349, 40)]
        self.assertLess(after[-1], 0.47)
        self.assertLess(max(after), E.EVEN_MOST)

    def test_clean_dark_pictures_stay_dark(self):
        """A dark drawing or a night made on purpose has no grain from weak light."""
        self.assertLessEqual(E.tone_plan(light(dark_grain=0.2), cleaned=True)["mid_after"], 0.321)

    def test_without_the_full_clean_up_nothing_changed(self):
        t = E.tone_plan(light(), cleaned=False)
        self.assertLessEqual(t["mid_after"], 0.321)
        self.assertNotIn("colour", t)


class Share(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.src = cv2.GaussianBlur(rng.integers(0, 255, (60, 80, 3), np.uint8), (0, 0), 2)
        self.ai = np.clip(cv2.resize(self.src, (160, 120), interpolation=cv2.INTER_CUBIC) + rng.normal(0, 12, (120, 160, 3)), 0, 255).astype(np.uint8)

    def test_between_kept_and_free(self):
        kept, half, free = (faithful.fit_frame(self.src, self.ai, 160, 120, 1.0, f).astype(int) for f in (False, 0.5, True))
        self.assertLessEqual(int(np.abs(half - (kept + free) / 2).max()), 1)
        self.assertTrue(np.array_equal(free, self.ai))
        self.assertTrue(np.array_equal(kept, faithful.fit_frame(self.src, self.ai, 160, 120, 1.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
