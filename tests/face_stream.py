"""Face reference, retry and prefetch tests. No learned models required."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
from face_repair import configure_face_parser, read_ahead, read_reference, reference_stream


class FaceStreamTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "pictures with spaces"
        self.src.mkdir()

    def test_mask_only_optimization_is_specific_to_metal_parsenet(self):
        class ParseNet:
            out_img_conv = object()
            out_mask_conv = object()

        identity = object()
        torch = SimpleNamespace(nn=SimpleNamespace(Identity=lambda: identity))
        helper = SimpleNamespace(face_parse=ParseNet())
        configure_face_parser(helper, SimpleNamespace(type="cpu"), torch)
        self.assertIs(helper.face_parse.out_img_conv, ParseNet.out_img_conv)
        metal = SimpleNamespace(type="mps")
        configure_face_parser(helper, metal, torch)
        self.assertIs(helper.face_parse.out_img_conv, identity)
        self.assertIs(helper.face_parse.out_mask_conv, ParseNet.out_mask_conv)

        helper.face_parse = SimpleNamespace(out_img_conv=ParseNet.out_img_conv, out_mask_conv=object())
        configure_face_parser(helper, metal, torch)
        self.assertIs(helper.face_parse.out_img_conv, ParseNet.out_img_conv)

    def test_stream_matches_png_resize_and_channel_order(self):
        rng = np.random.default_rng(13)
        for i in range(1, 9):
            data = rng.integers(0, 256, size=(62, 130, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(self.src / f"{i:08d}.png"), data))
        dest = self.root / "resized"
        for w, h in [(194, 92), (260, 124), (208, 108)]:
            enhance.resize(self.src, dest, w, h)
            with reference_stream(self.src, w, h, 8) as pipe:
                for path in sorted(dest.glob("*.png")):
                    np.testing.assert_array_equal(read_reference(pipe, np, w, h), cv2.imread(str(path)))

    def test_missing_frame_fails_safely(self):
        with self.assertRaisesRegex(RuntimeError, "reference frame"):
            read_reference(io.BytesIO(bytes(299)), np, 10, 10)

    def test_order_and_error(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            for reader in (None, pool):
                self.assertEqual(list(read_ahead(reader, str, [])), [])
                self.assertEqual(list(read_ahead(reader, str, [5])), ["5"])
                self.assertEqual(list(read_ahead(reader, str, range(4))), ["0", "1", "2", "3"])
                with self.assertRaises(ZeroDivisionError):
                    list(read_ahead(reader, lambda i: 1 / i, [2, 1, 0, 3]))

    def test_failed_repair_is_never_applied_twice(self):
        for name in ("00000001.png", "00000002.png"):
            (self.src / name).write_bytes(b"original")
        devices = []
        def attempt(cmd, **kwargs):
            devices.append(cmd[cmd.index("--device") + 1])
            out = Path(cmd[cmd.index("--output") + 1])
            self.assertFalse(list(out.iterdir()))
            self.assertTrue(all(p.read_bytes() == b"original" for p in self.src.glob("*.png")))
            if devices[-1] == "auto":
                (out / "00000001.png").write_bytes(b"failed")
                return SimpleNamespace(returncode=1)
            (out / "00000002.png").write_bytes(b"repaired")
            Path(cmd[cmd.index("--state") + 1]).write_bytes(b"tracking")
            Path(cmd[cmd.index("--stats") + 1]).write_text(json.dumps({"faces": 1}))
            return SimpleNamespace(returncode=0)
        with patch.object(enhance, "LOG", self.root / "log.txt"), \
                patch.object(enhance.subprocess, "run", side_effect=attempt):
            stats = enhance.faces(self.src, SimpleNamespace(face_fidelity=0.8), self.root, 1)
        self.assertEqual(devices, ["auto", "cpu"])
        self.assertEqual(stats, {"faces": 1})
        self.assertEqual((self.src / "00000001.png").read_bytes(), b"original")
        self.assertEqual((self.src / "00000002.png").read_bytes(), b"repaired")
        self.assertEqual((self.root / "faces_state_00000.npz").read_bytes(), b"tracking")


if __name__ == "__main__":
    unittest.main()
