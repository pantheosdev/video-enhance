"""Wide black bars (an upright phone video in a wide frame, old 4:3 film in a 16:9 one), and frames that come out black."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance


def ff(*args, data=None):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], input=data, capture_output=True, check=True).stdout


class Bars(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        enhance.LOG = self.root / "log.txt"

    def film(self, side, n=6, w=240, h=180):
        """(clean, grainy) moving pictures between two bars of `side` pixels, as planes of 8-bit levels."""
        rng = np.random.default_rng(3)
        scene = cv2.GaussianBlur(rng.normal(0, 1, (h, w + 4 * n)), (0, 0), 4)
        scene = scene / scene.std() * 40 + 120
        clean, grainy = [], []
        for i in range(n):
            y = scene[:, 4 * i:4 * i + w].clip(20, 230)
            noisy = (y + cv2.GaussianBlur(rng.normal(0, 18, y.shape), (0, 0), .7)).clip(16, 235)
            clean.append(y)
            grainy.append(np.pad(noisy, ((0, 0), (side, side)), constant_values=16).round().astype(np.uint8))
        return clean, grainy

    def test_combining_works_as_well_between_bars(self):
        left, bars = {}, {}
        for side in (0, 40, 80, 160):       # 0, 25, 40 and 57% of the frame
            clean, grainy = self.film(side)
            h, w = grainy[0].shape
            grey = np.full((h // 2, w // 2), 128, np.uint8).tobytes() * 2
            prep, made = self.root / f"p{side}.mkv", self.root / f"m{side}.mkv"
            ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "ffv1", prep,
               data=b"".join(y.tobytes() + grey for y in grainy))
            enhance.combine_frames(prep, made, (w, h), 24, "tv", len(grainy), None, grain=9.0,
                                   area=(side, 0, w - 2 * side, h) if side else None)
            out = np.frombuffer(ff("-i", made, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"), np.uint8).reshape(len(grainy), -1)
            out = out[:, :w * h].reshape(-1, h, w).astype(float)
            left[side] = np.sqrt(np.mean([(o[:, side:w - side] - c) ** 2 for o, c in zip(out, clean)]))
            bars[side] = float(np.abs(out[:, :, :side] - 16).max()) if side else 0
        for side in (40, 80, 160):
            self.assertLess(left[side], left[0] * 1.05, f"less grain came out between bars: {left}")
        self.assertLessEqual(max(bars.values()), 1, "the bars changed")

    def test_upright_video_in_a_wide_frame(self):
        rng = np.random.default_rng(2)
        def picture(share, w=320, h=180):
            inner = round(w * share / 2) * 2
            g = np.zeros((h, w), np.float32)
            x = (w - inner) // 2
            g[:, x:x + inner] = rng.uniform(60, 200, (h, inner))
            return g
        for share in (0.316, 0.42, 0.75):       # 9:16, 3:4 and 4:3 in 16:9
            area = enhance.picture_area(np, [picture(share) for _ in range(4)])
            self.assertIsNotNone(area, f"bars around a picture of {share:.0%} not seen")
            self.assertAlmostEqual(area[2] / 320, share, delta=0.03)
        self.assertIsNone(enhance.picture_area(np, [picture(0.1) for _ in range(4)]), "a light in the dark isn't a video between bars")

    def test_black_frames_are_noticed(self):
        """The final check looked at three moments only, so a few black frames anywhere else passed."""
        plan = dict(out_size=[320, 180], out_fps="24", audio=None, analysis={"matrix": "bt601"})
        def video(name, change):
            ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=3", "-vf", change, "-c:v", "libx264", "-pix_fmt", "yuv420p", self.root / name)
            return self.root / name
        def told(result, source):
            return [w for w in enhance.verify_export(result, source, plan, 72)[2] if "is black at" in w]
        source = video("source.mp4", "null")
        one = video("one.mp4", "drawbox=c=black:t=fill:enable='eq(n,20)'")
        some = video("some.mp4", "drawbox=c=black:t=fill:enable='between(n,45,49)'")
        dip = video("dip.mp4", "drawbox=c=black:t=fill:enable='between(n,20,40)'")
        self.assertFalse(told(source, source))
        self.assertEqual(len(told(one, source)), 1)
        self.assertIn("1.88", told(some, source)[0])
        self.assertFalse(told(dip, dip), "black in the original too")


if __name__ == "__main__":
    unittest.main()
