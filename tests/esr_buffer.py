"""Check the inference-only Real-ESRGAN prefix buffer against ordinary concatenation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
from esr_arch import ResidualDenseBlock, RRDBNet


class ESRBufferTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(82)
            self.block = ResidualDenseBlock(num_feat=12, num_grow_ch=5).eval()

    def test_prefixes_are_exact_and_do_not_change_the_input(self):
        with torch.inference_mode():
            for h, w in [(8, 8), (17, 31), (1, 13)]:
                x = torch.linspace(-1, 1, 12*h*w).view(1, 12, h, w)
                original = x.clone()
                ref = self.block(x)
                with patch.object(torch, "cat", side_effect=AssertionError("unexpected concatenation")):
                    got = self.block._buffered(x)
                self.assertTrue(torch.equal(ref, got))
                self.assertTrue(torch.equal(x, original))

    def test_normal_batch_and_gradients_still_work(self):
        with patch.object(self.block, "_buffered", side_effect=AssertionError("unexpected fast path")):
            x = torch.randn((2, 12, 10, 10), requires_grad=True)
            self.block.train()
            self.block(x).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.block.eval()
            with torch.no_grad():
                self.assertEqual(self.block(x).shape, x.shape)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_mps_2x_and_4x_match_unbuffered_network(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(91)
            for scale in (2, 4):
                model = RRDBNet(num_block=2, scale=scale).eval().to("mps").half()
                x = torch.rand((1, 3, 40, 48)).to("mps").half()
                with patch.object(torch, "cat", side_effect=AssertionError("MPS inference copied prefixes")):
                    got = model(x).cpu()
                # This network has no normalization or dropout. Training
                # mode makes its dense blocks use the original formula.
                normal = model.train()(x).cpu()
                self.assertTrue(torch.equal(got, normal))
                self.assertTrue(torch.isfinite(got).all())


if __name__ == "__main__":
    unittest.main()
