"""How noisy a video is decides how it is cleaned. Grain that a camera or tape smeared and a codec squeezed, and grain
in the dark, used to measure as almost nothing: the clean-up went light, and brightening then lifted the grain too."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E


def scene(i, w=480, h=360):
    """Something like a room: soft shading, a few objects, a textured part, all drifting slowly."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x = x + i * 1.0
    p = 120 + 50 * np.sin(x / 90) * np.cos(y / 70)
    p = np.repeat(p[..., None], 3, 2) * np.array([.8, .95, 1.1], np.float32)
    for cx, cy, r, c in ((130, 120, 60, (60, 90, 190)), (330, 220, 80, (180, 150, 70)), (250, 60, 30, (230, 230, 220))):
        p[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = c
    part = (y > 280)
    p[part] += (25 * np.sin(x / 1.7) * np.sin(y / 1.9))[part][:, None]
    return p.clip(0, 255)


class Noise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def level(self, name, change, crf=24, extra=(), repeat=1, frames=range(24)):
        clip = self.dir / f"{name}.mp4"
        data = b"".join(np.clip(change(scene(i), i) if change.__code__.co_argcount == 2 else change(scene(i)), 0, 255).astype(np.uint8).tobytes() * repeat for i in frames)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "480x360", "-r", str(15 * repeat),
                        "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(clip)], input=data, check=True)
        out = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--dry-run", "--fps", "keep", *extra,
                              "--out", str(self.dir / "out.mp4"), str(clip)], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.shown = [l.strip() for l in out.stdout.splitlines() if "noise" in l or "bright" in l]
        for level in ("full", "light"):
            if f"clean-up of compression and noise: {level}" in out.stdout:
                return level
        return "off"

    def grain(self, sigma, blur=.6, seed=3):
        rng = np.random.default_rng(seed)
        return lambda p: p + cv2.GaussianBlur(rng.normal(0, 1, p.shape[:2]).astype(np.float32), (0, 0), blur)[..., None] * sigma * 1.9

    @staticmethod
    def dark(photons, read, seed=5):
        """The same scene with a twentieth of the light, as a small camera records it."""
        rng = np.random.default_rng(seed)
        def change(p):
            light = (p / 255) ** 2.2 * .045 * photons
            light = rng.poisson(light) + rng.normal(0, read, light.shape)
            return (np.clip(light / photons, 0, 1) ** (1 / 2.2)) * 255
        return change

    def test_smeared_grain_gets_the_full_clean_up(self):
        self.assertEqual(self.level("tape", self.grain(11)), "full")

    def test_the_same_grain_with_every_frame_shown_twice(self):
        self.assertEqual(self.level("twice", self.grain(11), repeat=2), "full")

    def test_grain_in_the_dark_counts_as_bright_as_it_will_be(self):
        self.assertEqual(self.level("night", self.dark(5000, 8), crf=16), "full")

    def test_dark_grain_stays_light_when_nothing_is_brightened(self):
        self.assertEqual(self.level("night_kept", self.dark(5000, 8), crf=16, extra=("--no-color",)), "light")

    def test_dim_noisy_video_that_is_brightened_a_little(self):
        """The light clean-up left blotches on skin and hair."""
        rule = lambda lifted=True, size=(1280, 720), **k: E.automatic_cleanup({"l_lo": .01, "l_mid": .27, "l_p90": .5, "l_hi": .6, "noise": 1.3, "dark_grain": 1.0, "grain": 0.0, "block": 1.0, "bpp": .3, "codec": "h264", **k}, *size, lifted)[1]
        self.assertEqual(rule(), "full")
        self.assertEqual(rule(noise=0.9), "light")                  # clean night video keeps its grass and hair
        self.assertEqual(rule(dark_grain=0.3), "light")             # noise that is hardly there in the dark
        self.assertEqual(rule(lifted=False), "light")
        self.assertEqual(rule(size=(1920, 1080)), "full")
        self.assertEqual(rule(size=(640, 360)), "light")            # gained nothing, and a sunset came out too bright
        self.assertNotEqual(rule(l_mid=0.5, l_p90=0.8), "full")

    def test_a_clean_video_is_not_scrubbed(self):
        self.assertNotEqual(self.level("clean", lambda p: p, crf=6), "full")

    def test_a_clean_dark_video_is_not_scrubbed(self):
        self.assertNotEqual(self.level("dusk", self.dark(200000, 5), crf=4), "full")

    def test_fine_texture_everywhere_is_not_grain(self):
        still = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (360, 480)).astype(np.float32), (0, 0), .7)[..., None] * 25
        self.assertNotEqual(self.level("wall", lambda p: p * 0 + 130 + still, crf=14), "full")

    @staticmethod
    def ground(size=(700, 900), seed=8):
        """Grass or gravel: fine detail everywhere, no calm spot, and no grain."""
        rng = np.random.default_rng(seed)
        return sum(cv2.GaussianBlur(rng.normal(0, 1, size).astype(np.float32), (0, 0), s) * s * k for s, k in ((.8, 30), (2, 26), (7, 40))) + 118

    def test_moving_over_fine_texture_is_not_grain(self):
        g = self.ground()
        def pan(p, i):
            shift = np.float32([[1, 0, -3.3 * i - 20], [0, 1, -1.7 * i - 20]])
            return cv2.warpAffine(g, shift, (480, 360), flags=cv2.INTER_CUBIC)[..., None].repeat(3, 2)
        self.assertNotEqual(self.level("pan", pan, crf=12), "full")

    def test_a_dark_picture_with_fine_detail_is_not_grain(self):
        g = self.ground()[:360, :480, None].repeat(3, 2)
        self.assertNotEqual(self.level("still", lambda p, i: g * .24, crf=8), "full")

    def test_light_that_flashes_is_not_grain(self):
        g = self.ground()[:360, :480, None].repeat(3, 2)
        self.assertNotEqual(self.level("flash", lambda p, i: g * (1 + .25 * np.sin(i * 2.1)), crf=8), "full")

    def test_a_camera_that_stores_each_picture_six_times(self):
        self.assertEqual(self.level("slow", self.grain(11), repeat=6), "full")

    def test_grain_in_the_dark_half_of_a_video(self):
        night = self.dark(5000, 8)
        self.assertEqual(self.level("lamp", lambda p, i: night(p) if i < 150 else p, crf=16, frames=range(300)), "full")
        self.assertEqual(self.level("lamp2", lambda p, i: p if i < 180 else night(p), crf=16, frames=range(300)), "full")

    def test_faster_does_not_skip_smeared_grain(self):
        self.assertEqual(self.level("quick", self.grain(8, .8), extra=("--faster",)), "full")


if __name__ == "__main__":
    unittest.main()
