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
            self.assertAlmostEqual(t["mid_after"], mid / 0.24 * 0.96, delta=0.03)

    def test_middle_tones_come_back_with_the_white(self):
        """They got a lift of their own on top and came out up to 40% brighter than in the original (260 dimmed scenes)."""
        after = lambda **k: E.tone_plan(light(**k), cleaned=True)["mid_after"]
        self.assertAlmostEqual(after(l_mid=0.094, l_p90=0.24, l_hi=0.289), 0.094 / 0.289 * 0.96, delta=0.02)      # it was 0.42
        self.assertAlmostEqual(after(l_mid=0.094, l_p90=0.24, l_hi=0.289, l_glow=0.4), 0.094 / 0.289 * 0.92, delta=0.03)      # nothing white in it
        self.assertGreater(after(l_mid=0.17, l_p90=0.38, l_hi=0.54), 0.36)        # a camera that darkens the shadows itself: still lifted
        self.assertGreater(after(l_mid=0.094, l_p90=0.24, l_hi=0.289, l_top=0.9), 0.30)       # lamps in the night: as before
        steps = [after(l_mid=0.12, l_p90=float(h) * .85, l_hi=float(h)) for h in np.linspace(0.30, 0.56, 105)]
        self.assertLess(np.abs(np.diff(steps)).max(), 0.02)

    def test_only_weak_light_goes_all_the_way(self):
        """Dimmed copies of 209 scenes stayed too dark: the middle was held at 0.55, and from 0.35 nothing was done at all."""
        dim = dict(l_lo=0.01, l_mid=0.40, l_p90=0.55, l_hi=0.60, l_top=0.62, l_glow=0.04, noise=1.0, grain=1.5, dark_grain=0.0)
        self.assertAlmostEqual(E.tone_plan(dim, cleaned=True)["mid_after"], 0.40 / 0.60 * 0.96, delta=0.02)
        self.assertGreater(E.tone_plan({**dim, "l_mid": 0.32, "dark_grain": 1.5}, cleaned=True)["mid_after"], 0.48)
        for k in ({"l_top": 0.80}, {"l_glow": 0.30}, {"grain": 0.0}):      # a bright spot, no white, a drawing
            with self.subTest(**k):
                self.assertIsNone(E.tone_plan({**dim, **k}, cleaned=True))
        for key, values in (("l_top", np.linspace(0.60, 0.80, 81)), ("l_mid", np.linspace(0.20, 0.45, 81)), ("grain", np.linspace(0.3, 1.2, 81))):
            after = [(E.tone_plan({**dim, key: float(v)}, cleaned=True) or {"mid_after": {**dim, key: v}["l_mid"]})["mid_after"] for v in values]
            self.assertLess(max(abs(b - a) for a, b in zip(after, after[1:])), 0.05, key)

    def test_parts_of_a_dim_video(self):
        """The lighter parts get the full light too. A lamp switched off within it stays seen, and a day keeps its night."""
        part = dict(l_lo=0.01, l_mid=0.36, l_p90=0.55, l_hi=0.60, l_top=0.62, l_glow=0.04, noise=1.0, grain=1.5, dark_grain=1.5, parts=True)
        self.assertGreater(E.tone_plan(part, cleaned=True)["mid_after"], 0.5)
        off = dict(l_mid=0.18, l_p90=0.33, l_hi=0.38)
        self.assertEqual(E.tone_plan({**part, **off}, cleaned=True), E.tone_plan({**part, **off, "l_glow": 0.9}, cleaned=True))
        self.assertIsNone(E.tone_plan({**part, "l_top": 0.80}, cleaned=True))
        after = [E.tone_plan({**part, "l_mid": 0.3, "l_hi": float(h)}, cleaned=True)["mid_after"] for h in np.linspace(0.40, 0.62, 45)]
        self.assertLess(np.abs(np.diff(after)).max(), 0.04)

    def test_a_dim_sunset_is_no_dim_room(self):
        """Nothing in it is white, so nothing says it was brighter: 0.42 in the original, and it went to 0.55."""
        sunset = {"l_lo": .023, "l_mid": .225, "l_p90": .35, "l_hi": .379, "noise": 2.3, "dark_grain": 2.0}
        lift = lambda glow: E.tone_plan({**sunset, "l_glow": glow}, cleaned=True)["mid_after"]
        self.assertGreater(lift(0.05), 0.5)             # white things in weak light
        self.assertLess(lift(0.33), 0.43)
        lift = lambda glow: E.tone_plan({**sunset, "l_glow": glow, "l_top": 0.8}, cleaned=True)["mid_after"]
        steps = [lift(g) for g in np.linspace(0, 0.4, 81)]
        self.assertLess(np.abs(np.diff(steps)).max(), 0.02)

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
        after = [E.tone_plan(light(l_mid=float(m), l_p90=0.40, l_hi=0.45, l_top=0.80), cleaned=True)["mid_after"] for m in np.linspace(0.20, 0.349, 40)]
        self.assertLess(after[-1], 0.47)
        self.assertLess(max(after), E.EVEN_MOST)

    def test_clean_dark_pictures_stay_dark(self):
        """A dark drawing has no grain from weak light, and a night made on purpose has something bright in it."""
        for cleaned in (True, False):
            for k in ({"dark_grain": 0.0}, {"dark_grain": 0.04}, {"dark_grain": 0.2, "l_hi": 0.45, "l_p90": 0.35}, {"dark_grain": 0.2, "l_hi": 0.8, "l_p90": 0.2}):
                with self.subTest(cleaned=cleaned, **k):
                    self.assertLessEqual(E.tone_plan(light(**k), cleaned=cleaned, washed=True)["mid_after"], 0.321)

    def test_a_small_far_lamp_counts(self):
        self.assertLessEqual(E.tone_plan(light(dark_grain=0.3, l_top=0.6), washed=True)["mid_after"], 0.321)

    def test_little_grain_without_any_clean_up(self):
        self.assertLessEqual(E.tone_plan(light(dark_grain=0.3))["mid_after"], 0.321)

    def test_a_dark_part_of_a_bright_video(self):
        """A lamp switched off must not make the picture brighter than it was with the lamp on."""
        for cleaned, grain in ((False, 0.2), (False, 0.5), (True, 1.0)):
            with self.subTest(cleaned=cleaned, grain=grain):
                t = E.tone_plan(light(dark_grain=grain, l_top=0.74, parts=True), cleaned=cleaned, washed=True)
                self.assertLessEqual(t["mid_after"], 0.321)
                t = E.tone_plan(light(dark_grain=grain, l_top=0.26, parts=True), cleaned=cleaned, washed=True)
                self.assertGreater(t["mid_after"], 0.34)            # dark all through: every part gets the fuller range

    def test_a_camera_that_smooths_its_grain_away(self):
        """Such video of weak, even light measures 0.1 to 0.5 and stayed dim, with grey for white."""
        for cleaned in (True, False):
            for grain in (0.15, 0.3, 0.5, 0.59):
                with self.subTest(cleaned=cleaned, grain=grain):
                    a = light(dark_grain=grain)
                    t = E.tone_plan(a, cleaned=cleaned, washed=True)
                    self.assertGreater(float(restore.tone_lum(np, np.float32([a["l_hi"]]), t)[0]), 0.8)
                    self.assertTrue(0.34 <= t["mid_after"] <= 0.56, t)

    def test_no_jumps_with_little_grain(self):
        for cleaned in (True, False):
            for key, values in (("l_mid", np.linspace(0.05, 0.19, 57)), ("l_hi", np.linspace(0.21, 0.6, 79)), ("dark_grain", np.linspace(0.01, 0.59, 80))):
                after = [E.tone_plan(light(**{"dark_grain": 0.3, key: float(v)}), cleaned=cleaned, washed=True)["mid_after"] for v in values]
                self.assertLess(max(abs(b - a) for a, b in zip(after, after[1:])), 0.03, (key, cleaned))

    def test_without_the_full_clean_up_nothing_changed(self):
        t = E.tone_plan(light(), cleaned=False)
        self.assertLessEqual(t["mid_after"], 0.321)
        self.assertNotIn("colour", t)


class Shade(unittest.TestCase):
    """Dark hair and rocks: what is dark on purpose stays dark, and what was recorded too dark isn't pushed to black."""
    def test_black_is_only_taken_off_haze(self):
        for lo, most in ((0.005, 0.0), (0.02, 0.0), (0.03, 0.006)):
            self.assertLessEqual(E.tone_plan(light(l_lo=lo, l_hi=0.4), cleaned=False, washed=True)["black"], most, lo)
        self.assertGreater(E.tone_plan(light(l_lo=0.06, l_hi=0.4), cleaned=False, washed=True)["black"], 0.03)
        self.assertGreater(E.tone_plan(light(l_hi=0.15), cleaned=False, washed=True)["black"], 0.005)     # a steep lift hides specks in black

    def test_shade_is_lifted_for_people_only(self):
        """A sunset over rocks came out 2.6 to 3.7 dB further from the original with the lift."""
        old = E.look_at_faces
        try:
            for seen, lifted in (([[], []], False), ([[.5], [.62]], False), ([[.5, .5], [.62, .24]], True), (None, True), (ValueError("x"), True)):
                def look(*a, seen=seen):
                    if isinstance(seen, Exception):
                        raise seen
                    return seen
                E.look_at_faces = look
                plan = {"zones": dict(E.ZONES["auto"]), "analysis": {}}
                E.spare_silhouettes(plan, "x", {})
                self.assertEqual(bool(plan["zones"]), lifted, seen)
                self.assertEqual(bool(plan.get("shade_hint")), not lifted, seen)
        finally:
            E.look_at_faces = old


class Colour(unittest.TestCase):
    """Brightened dark video looked grey: skin kept 68 to 80% of its colour."""
    def kept(self, cleaned, skin=(0.80, 0.55, 0.45), **k):
        a = light(**k)
        t = E.tone_plan(a, cleaned=cleaned)
        bright = np.float32([[skin]])
        dark = bright * (a["l_mid"] / 0.6)                              # the same skin in weak light
        out = restore.apply_tone(np, dark.copy(), t)[0, 0]
        share = lambda c: float((c[0] - c[2]) / (c @ np.float32([0.2126, 0.7152, 0.0722])))
        return share(out) / share(bright[0, 0])

    def test_skin_keeps_its_colour(self):
        for cleaned, grain in ((True, 1.0), (True, 0.2), (False, 0.3), (False, 0.59)):
            with self.subTest(cleaned=cleaned, grain=grain):
                self.assertTrue(0.88 < self.kept(cleaned, dark_grain=grain) <= 1.0)

    def test_a_small_lift_after_the_light_clean_up_keeps_colour(self):
        """Dim phone video at 1080p, with a little grain, came out grey."""
        got = []
        for mid in np.linspace(0.06, 0.24, 61):
            t = E.tone_plan(light(l_mid=float(mid), dark_grain=1.0, l_top=0.80), cleaned=False, washed=True)
            got.append((t["mid_after"] / mid, t.get("colour", 0.5)))
        self.assertTrue(all(c == 0.93 for g, c in got if g < 2.001), got)
        self.assertTrue(all(c < 0.52 for g, c in got if g > 2.65), got)
        self.assertTrue(any(g < 2.001 for g, c in got) and any(g > 2.65 for g, c in got), got)
        got.sort(); self.assertLess(max(abs(b[1] - a[1]) for a, b in zip(got, got[1:])), 0.1)

    def test_skin_in_lamplight_isnt_sunburnt(self):
        """Recorded more vivid than skin in daylight ever is: no more colour than 1.22.0 gave it."""
        self.assertLess(self.kept(True, skin=(0.75, 0.38, 0.20)), 0.85)

    def test_more_colourful_stays_more_colourful(self):
        t = E.tone_plan(light(), cleaned=True)
        lum = np.float32([0.2126, 0.7152, 0.0722])
        found = []
        for much in np.linspace(0, 1, 60):
            c = np.float32([1 + 1.6 * much, 1 - 0.4 * much, 1 - 0.75 * much])
            c = 0.09 * c / (c @ lum)
            out = restore.apply_tone(np, c[None, None].astype(np.float32), t)[0, 0]
            found.append(float((out[0] - out[2]) / (out @ lum)))
        self.assertGreater(min(np.diff(found)), 0)

    def test_colour_noise_is_still_held_back(self):
        """Grain without the full clean-up, or grain that wasn't measured."""
        for k in ({"dark_grain": 1.0}, {"dark_grain": 0.0}):
            with self.subTest(k):
                self.assertLess(self.kept(False, **k), 0.75)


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
