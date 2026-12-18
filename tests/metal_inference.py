"""Regression checks for optional single-frame Apple GPU kernels."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import esr_arch
import restore_arch


class MetalTests(unittest.TestCase):
    def test_unavailable_compiler_keeps_framework_path(self):
        for get_kernel in (esr_arch._esr_kernels, restore_arch._score_kernel):
            get_kernel.cache_clear()
            self.addCleanup(get_kernel.cache_clear)
            with patch.object(torch.mps, "compile_shader", create=True, side_effect=RuntimeError("unsupported")):
                self.assertIsNone(get_kernel())

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_scores_match_all_window_edges_and_heads(self):
        with torch.no_grad():
            kernel = restore_arch._score_kernel()
            if kernel is None:
                self.skipTest("Metal score kernel unavailable")
            for h, w in [(1, 1), (1, 4), (3, 1), (3, 5)]:
                for kind in ("W", "SW"):
                    layer = restore_arch.WMSA(64, 64, 32, 8, kind).half().to("mps").eval()
                    scores = torch.linspace(-8, 8, 2*h*w*4096).reshape(2, 1, h*w, 64, 64).half().to("mps")
                    bias = layer.relative_embedding()[:, None, None]
                    expected = scores * layer.scale + bias
                    if kind == "SW":
                        expected.masked_fill_(layer.generate_mask(h, w, 8, 4), float("-inf"))
                    kernel.score(scores, bias, h*w, w if kind == "SW" else 0)
                    self.assertTrue(torch.equal(scores, expected), (h, w, kind))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_dense_layers_match_fallback_and_preserve_inputs(self):
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(213)
            block = esr_arch.RRDB(64).half().to("mps").eval()
            x = torch.randn(1, 64, 13, 19).half().to("mps")
            for frame in (x, x.transpose(2, 3)):
                before = frame.clone()
                with patch.object(esr_arch, "_esr_kernels", return_value=None):
                    expected = block(frame)
                self.assertTrue(torch.equal(expected, block(frame)))
                self.assertTrue(torch.equal(before, frame))


if __name__ == "__main__":
    unittest.main()
