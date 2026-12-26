"""Lost frames follow the path that the real pictures around the gap show (rife.bend). RIFE alone lets everything glide
evenly across a gap, so what was speeding up or slowing down stood in the wrong place."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import cv2
import numpy as np

ROOT = next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "enhance.py").exists())
sys.path.insert(0, str(ROOT))
import enhance as E  # noqa: E402
import torch  # noqa: E402

# Irregular: a repeating pattern looks the same one step further, and then nobody can tell how far it moved
PATTERN = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (128, 128, 3)).astype(np.float32), (0, 0), 5)
PATTERN = 150 + 45 * PATTERN / PATTERN.std()
READY = E.RIFE_BIN.is_file() and (E.RIFE_MODEL / "flownet.bin").is_file() and torch.backends.mps.is_available()


def scene(at, title=False, w=640, h=384):
    """A textured ball that slows down, over a still pattern; with a still title in its way if asked."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    f = np.stack([110 + 25 * np.sin(x / 17 + c) + 20 * np.sin(y / 13 + 2 * c) for c in range(3)], 2)
    cx = 70 + 46 * at - 1.9 * at * at
    inside = np.clip(56 - np.hypot(x - cx, y - 190), 0, 1)[..., None]
    ball = cv2.warpAffine(PATTERN, np.float32([[1, 0, cx - 64], [0, 1, 126]]), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    f = (f * (1 - inside) + ball * inside).clip(0, 255).astype(np.uint8)
    if title:
        cv2.putText(f, "SUMMER 1998", (150, 215), cv2.FONT_HERSHEY_DUPLEX, 1.6, (245, 245, 245), 3, cv2.LINE_AA)
    return f


def closeness(a, b):
    return 10 * np.log10(65025 / max(((a.astype(np.float32) - b) ** 2).mean(), 1e-6))


@unittest.skipUnless(READY, "needs RIFE and the graphics chip")
class LostFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = E.ImageWorker()
        cls.addClassCleanup(cls.worker.close)

    def export(self, pos, n, bend, title=False, held=(), cuts=()):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(E.FALLBACK, {"bend": self.worker if bend else None, "rife_new": None, "apple_motion": False}), \
                mock.patch.object(E, "LOG", Path(d) / "log.txt"):
            d = Path(d)
            (d / "in").mkdir()
            for i, p in enumerate(pos):
                cv2.imwrite(str(d / "in" / f"{i + 1:08d}.png"), scene(p, title))
            E.interpolate(d / "in", d / "out", {"start": 0, "end": n, "cuts": list(cuts), "overlap": 0}, 1, 30, d, pos=pos, held=held)
            self.said = (d / "log.txt").read_text() if (d / "log.txt").exists() else ""
            files = E.frame_files(d / "out")
            self.assertEqual(len(files), n)
            return [cv2.imread(str(f)) for f in files]

    def test_what_slows_down_is_where_it_really_was(self):
        for lost in ([3, 4], [3, 4, 5]):
            pos = [i for i in range(9) if i not in lost]
            plain, bent = self.export(pos, 9, False), self.export(pos, 9, True)
            for i in range(9):
                if i in lost:
                    a, b = closeness(plain[i], scene(i)), closeness(bent[i], scene(i))
                    print(f"lost {lost} picture {i}: {a:.1f} -> {b:.1f} dB")
                    self.assertGreater(b, a + 0.4)
                else:
                    self.assertTrue((bent[i] == scene(i)).all())

    def test_a_still_title_stays_whole(self):
        pos = [0, 1, 2, 5, 6, 7, 8]
        plain, bent = self.export(pos, 9, False, True), self.export(pos, 9, True, True)
        area = np.s_[165:225, 140:500]
        for i in (3, 4):
            a, b = [closeness(z[i][area], scene(i, True)[area]) for z in (plain, bent)]
            print(f"title, picture {i}: {a:.1f} -> {b:.1f} dB")
            self.assertGreater(b, a - 0.3)

    def test_left_to_the_usual_way(self):
        for name, pos, n, more in (("no picture before", [0, 3, 4, 5], 6, {}), ("no picture after", [0, 1, 2, 5], 6, {}),
                                   ("a cut next to it", [0, 1, 2, 3, 5, 6], 7, {"cuts": [3]}), ("a pause before it", [0, 1, 4, 6, 7], 8, {"held": {4}})):
            with self.subTest(name):
                self.export(pos, n, True, **more)
                self.assertNotIn("along their path", self.said)

    def test_a_problem_falls_back(self):
        pos = [0, 1, 2, 4, 5, 6]
        plain = self.export(pos, 7, False)
        with mock.patch.object(E.ImageWorker, "run", return_value=False):
            got = self.export(pos, 7, True)
        self.assertTrue(all((a == b).all() for a, b in zip(got, plain)))


if __name__ == "__main__":
    unittest.main()
