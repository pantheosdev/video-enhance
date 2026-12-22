"""Guidance uses the current estimate only and never modifies a job."""
import copy
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class SettingSuggestionTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(analysis=dict(noise=0.35, block=1.1, l_mid=0.46, bpp=0.2, codec="h264"),
                         src_size=(1280, 720), base_fps="30000/1001", interp=False)

    def hints(self, *args):
        settings = enhance.parse_args([*args, "sample.mp4"])
        before = copy.deepcopy((self.plan, settings))
        hints = enhance.setting_suggestions(self.plan, settings)
        self.assertEqual(before, (self.plan, settings))
        self.assertLessEqual(len(hints), 3)
        self.assertTrue(all(len(h) <= 250 for h in hints))
        return " ".join(hints)

    def test_very_dark_and_noisy(self):
        self.plan["analysis"].update(noise=3.4, l_mid=0.05)
        self.assertIn("Combine frames", self.hints())
        self.plan["combine"] = True
        self.assertNotIn("Combine frames", self.hints())
        self.plan["combine"] = False
        self.plan["analysis"].update(noise=1.6, l_mid=0.18)
        self.assertNotIn("Combine frames", self.hints())

    def test_protected(self):
        self.plan.update(shadow_grain=True, interp=True)
        self.assertEqual(self.hints("--evidence", "--faces"), "")
        self.assertNotIn("shadows", self.hints("--no-color"))

    def test_cleanup_tracks_actual_planner(self):
        self.assertIn("selects Off", self.hints())
        self.plan["analysis"].update(noise=2.7)
        self.assertIn("selects Light", self.hints())
        self.plan["analysis"].update(noise=4.0)
        self.assertIn("selects Full", self.hints())
        self.assertIn("Try Full", self.hints("--cleanup", "off"))
        self.assertIn("Keep Full", self.hints("--cleanup", "full"))
        self.assertEqual("", self.hints("--denoise", "off"))

    def test_scene_and_fps(self):
        self.plan.update(tone_phases=[dict(t0=-1e9, l_mid=0.5), dict(t0=35.5, l_mid=0.08)],
                         interp=True)
        text = self.hints()
        self.assertIn("36s", text)
        self.assertIn("29.97 fps", text)
        self.plan["tone_phases"].reverse()
        self.plan["tone_phases"][1]["l_mid"] = 0.01
        self.assertIn("from 0s", self.hints())

    def test_mixed_light(self):
        self.plan.update(zones={"local": True}, dark_share=0.16)
        self.assertIn("16%", self.hints())
        self.assertNotIn("16%", self.hints("--shadows", "strong"))
        self.plan.update(zones=None, shade_hint=True)
        self.assertIn("Gentle", self.hints())
        self.plan.update(shadow_grain=True, ai_model="realbasicvsr", tone={"k": 2.0})
        self.assertIn("Photo detail", self.hints())
        self.assertIn("grain", self.hints())


if __name__ == "__main__":
    unittest.main()
