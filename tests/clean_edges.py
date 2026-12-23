"""The clean-up network works on sizes in steps of 64 and used to fill the rest by repeating the last row and column.
In noisy video it took those repeats for stripes and kept noise in a wide band above the edge."""
import sys, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import torch
import restore
from restore_arch import SCUNet


@unittest.skipUnless(E.SCUNET_WEIGHTS.exists(), "needs the model")
class Edges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = SCUNet(in_nc=3, config=[4] * 7, dim=64)
        cls.net.load_state_dict(torch.load(E.SCUNET_WEIGHTS, map_location="cpu", weights_only=True))
        cls.net.eval()
        cls.on = "mps" if torch.backends.mps.is_available() else "cpu"
        cls.net.to(cls.on)

    def clean(self, picture):
        x = torch.from_numpy(picture.transpose(2, 0, 1).copy())[None].to(self.on)
        with torch.inference_mode():
            return restore.run_tiled(torch, self.net, x, 768, 32).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)

    def test_noise_near_the_edges_goes_as_well_as_in_the_middle(self):
        h, w = 270, 330                              # filled up to 320 x 384
        y, x = np.mgrid[:h, :w].astype(np.float32)
        real = np.stack([.35 + .15 * np.sin(x / 80 + c) * np.cos(y / 90) for c in range(3)], 2)
        grain = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (h, w)).astype(np.float32), (0, 0), .6)[..., None] * .16
        off = np.abs(self.clean(np.clip(real + grain, 0, 1).astype(np.float32)) - real).mean(2) * 255
        middle = off[80:180, 80:240].mean()
        for name, part in (("bottom", off[-6:]), ("right", off[:, -6:]), ("top", off[:6])):
            print(f"{name} {part.mean():.2f} middle {middle:.2f}")
            self.assertLess(part.mean(), middle + 1.5, name)

    def test_pictures_smaller_than_the_filling(self):
        for h, w in ((20, 30), (33, 200), (1, 1), (64, 64)):
            self.assertEqual(self.clean(np.full((h, w, 3), .5, np.float32)).shape, (h, w, 3))


if __name__ == "__main__":
    unittest.main()
