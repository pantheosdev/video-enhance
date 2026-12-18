"""SCUNet temporary reuse must preserve pixels and leave caller inputs untouched."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import restore_arch as arch


class CleanupBufferTests(unittest.TestCase):
    def compare(self, device, dtype):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(711)
            for kind in ("W", "SW"):
                block = arch.ConvTransBlock(64, 64, 32, 8, 0, kind, 64).eval().to(device, dtype)
                x = torch.randn(1, 128, 24, 32).to(device, dtype)
                before = x.clone()
                with patch.object(arch, "_reuse_temporaries", return_value=False):
                    reference = block(x)
                with patch.object(arch, "_reuse_temporaries", return_value=True):
                    for _ in range(2):
                        result = block(x)
                        self.assertTrue(torch.equal(reference, result))
                        self.assertTrue(torch.equal(x, before))
                        self.assertTrue(torch.isfinite(result).all())

    def test_both_window_types_and_repeated_inputs(self):
        self.compare("cpu", torch.float32)

    def test_cpu_uses_original_path(self):
        with torch.no_grad():
            self.assertFalse(arch._reuse_temporaries(torch.nn.Identity().eval(), torch.zeros(1).half()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_mps_outputs_and_fallback_paths(self):
        block = torch.nn.Identity().eval()
        x = torch.zeros(1, 3, 8, 8, device="mps", dtype=torch.float16)
        with torch.enable_grad():
            self.assertFalse(arch._reuse_temporaries(block, x))
        with torch.no_grad():
            self.assertTrue(arch._reuse_temporaries(block, x))
            self.assertFalse(arch._reuse_temporaries(block, x.float()))
            self.assertFalse(arch._reuse_temporaries(block, x.expand(2, -1, -1, -1)))
            self.assertFalse(arch._reuse_temporaries(block.train(), x))
        self.compare("mps", torch.float16)


if __name__ == "__main__":
    unittest.main()
