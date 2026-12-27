"""Something that jumps further than its own width where a frame is lost, a hand or a ball, isn't let dissolve (rife.Jumps).
RIFE doesn't see that it is the same thing in both pictures. Everything else must stay as it was, to the last bit."""
from pathlib import Path
import sys
import unittest
from unittest import mock
import cv2
import numpy as np

ROOT = next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "enhance.py").exists())
sys.path.insert(0, str(ROOT))
import enhance as E  # noqa: E402
import rife  # noqa: E402
import torch  # noqa: E402

W, H, SIZE = 1280, 704, 120
READY = (E.RIFE_MODEL / "flownet.bin").is_file() and torch.backends.mps.is_available()


def pattern(seed, w, h, soft, mid, spread):
    p = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), soft)
    return np.float32(mid) + spread * p / p.std()


WALL, HAND = pattern(1, W, H, 9, (95, 120, 90), 14), pattern(2, SIZE, SIZE, 8, (120, 150, 215), 22)


def scene(at, step, stripes=False):
    f = WALL.copy()
    if stripes:
        f[(np.mgrid[:H, :W][1] // 24) % 2 == 0] += 60
    x, y = round(200 + step * at), 260
    yy, xx = np.mgrid[:SIZE, :SIZE]
    inside = np.clip(SIZE / 2 - np.hypot(xx - SIZE / 2, yy - SIZE / 2), 0, 1)[..., None]
    f[y:y + SIZE, x:x + SIZE] = f[y:y + SIZE, x:x + SIZE] * (1 - inside) + HAND * inside
    return f.clip(0, 255).astype(np.uint8), np.s_[y:y + SIZE, x:x + SIZE]


def closeness(a, b):
    return 10 * np.log10(65025 / max(((a.astype(np.float32) - b) ** 2).mean(), 1e-6))


@unittest.skipUnless(READY, "needs RIFE and the graphics chip")
class Jumping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = rife.Flow(str(E.RIFE_MODEL), "mps", torch.float16)

    def made(self, before, gap, step, new=True, size=None, **more):
        def load(at):
            f = scene(at, step, **more)[0]
            f = cv2.resize(f, size, interpolation=cv2.INTER_CUBIC) if size else f
            x = torch.from_numpy(f[..., ::-1].copy()).to("mps").permute(2, 0, 1)[None].half() / 255
            return torch.nn.functional.pad(x, (0, -f.shape[1] % rife.STEP, 0, -f.shape[0] % rife.STEP), mode="replicate")
        with mock.patch.object(rife, "JUMP_GAP", rife.JUMP_GAP if new else 0):
            got = rife.bend(self.net, *(load(at) for at in (before - 1, before, before + gap, before + gap + 1)), gap, 1, 1, [m / gap for m in range(1, gap)])
            return [(y[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()[..., ::-1] for y in got]

    def test_what_jumps_stays_whole(self):
        for gap, step in ((2, 120), (3, 80)):
            old, new = self.made(2, gap, step, False), self.made(2, gap, step)
            for m, (a, b) in enumerate(zip(old, new), 1):
                real, spot = scene(2 + m, step)
                p, q = closeness(a[spot], real[spot]), closeness(b[spot], real[spot])
                print(f"{gap - 1} lost, picture {m}: the thing itself {p:.1f} -> {q:.1f} dB, whole picture {closeness(a, real):.1f} -> {closeness(b, real):.1f}")
                self.assertGreater(q, p + 3)
                self.assertGreater(closeness(b, real), closeness(a, real))

    def test_every_size(self):
        """The export stopped using it at 1080p, where the picture isn't a whole number of cells."""
        squeezed = (1080, 1920), (720, 576)
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (854, 480), *squeezed):
            with self.subTest(size):
                real, _ = scene(3, 120)
                real = cv2.resize(real, size, interpolation=cv2.INTER_CUBIC)
                a, b = (self.made(2, 2, 120, new, size)[0][:size[1], :size[0]] for new in (False, True))
                x, y = size[0] / W, size[1] / H
                spot = np.s_[round(260 * y):round(380 * y), round(560 * x):round(680 * x)]
                print(f"{size}: the thing itself {closeness(a[spot], real[spot]):.1f} -> {closeness(b[spot], real[spot]):.1f} dB")
                self.assertGreaterEqual(closeness(b[spot], real[spot]), closeness(a[spot], real[spot]) + (3 if size not in squeezed else 0))   # there it isn't found, and nothing changes

    def test_what_the_model_follows_itself_stays_the_same(self):
        for name, gap, step, more in (("still", 2, 0, {}), ("slow", 2, 12, {}), ("in front of stripes", 2, 12, {"stripes": True}), ("a long gap", 5, 60, {})):
            with self.subTest(name):
                self.assertTrue(all((a == b).all() for a, b in zip(self.made(2, gap, step, False, **more), self.made(2, gap, step, **more))))


if __name__ == "__main__":
    unittest.main()
