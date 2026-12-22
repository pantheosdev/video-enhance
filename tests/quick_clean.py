"""Faster mode's quicker noise removal: tiny differences only, the standard way untouched, one look per job."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import restore
import restore_arch

GPU = torch.backends.mps.is_available()
MODEL = enhance.SCUNET_WEIGHTS.exists()


def network():
    net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
    net.load_state_dict(torch.load(enhance.SCUNET_WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval().half().to("mps")


class Sizes(unittest.TestCase):
    def test_whole_frames_only_up_to_1080p(self):
        def size(h, w, tile=restore.WHOLE_FRAME):
            return restore.size_for(torch.zeros(1, 3, h, w), tile)
        self.assertEqual(size(1080, 1920), restore.WHOLE_FRAME)
        self.assertEqual(size(1088, 1920), restore.WHOLE_FRAME)
        self.assertEqual(size(1920, 1080), restore.WHOLE_FRAME)     # portrait
        self.assertEqual(size(1440, 2560), 768)
        self.assertEqual(size(1200, 1920), 768)
        self.assertEqual(size(1080, 1920, 768), 768)                 # the standard way never changes

    def test_when_it_applies(self):
        on, off = SimpleNamespace(faster=True), SimpleNamespace()
        clean = {"src_size": [640, 360], "cleanup": {"strength": 1.0}}
        self.assertTrue(enhance.quick_clean(clean, on))
        self.assertFalse(enhance.quick_clean(clean, off))
        self.assertFalse(enhance.quick_clean({"src_size": [640, 360], "cleanup": {"strength": None}}, on))


@unittest.skipUnless(GPU and MODEL, "needs the graphics chip and the model")
class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = network()

    def tearDown(self):
        restore_arch.FAST_ATTENTION = False

    def run_net(self, x, fast):
        restore_arch.FAST_ATTENTION = fast
        with torch.no_grad():
            return self.net(x).float().cpu()

    def test_tiny_differences_at_awkward_sizes(self):
        rng = np.random.default_rng(1)
        # one window high at the deepest level, odd sizes, and a frame-sized one
        for h, w in ((64, 200), (72, 136), (136, 264), (360, 640)):
            with self.subTest(size=(h, w)):
                picture = cv2.GaussianBlur(rng.uniform(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 2)
                picture = np.clip(picture + rng.normal(0, 0.05, picture.shape), 0, 1).astype(np.float32)
                x = torch.from_numpy(picture.transpose(2, 0, 1)).unsqueeze(0).to("mps").half()
                standard, quick = self.run_net(x, False), self.run_net(x, True)
                self.assertLess(float((standard - quick).abs().max()) * 255, 1.0)
                self.assertLess(float((standard - quick).abs().mean()) * 255, 0.05)

    def test_channels_last_is_close(self):
        rng = np.random.default_rng(3)
        picture = cv2.GaussianBlur(rng.uniform(0, 1, (360, 640, 3)).astype(np.float32), (0, 0), 2)
        x = torch.from_numpy(picture.transpose(2, 0, 1)).unsqueeze(0).to("mps").half()
        plain = self.run_net(x, True)
        self.net.to(memory_format=torch.channels_last)
        try:
            ordered = self.run_net(x.contiguous(memory_format=torch.channels_last), True)
        finally:
            self.net.to(memory_format=torch.contiguous_format)
        self.assertLess(float((plain - ordered).abs().max()) * 255, 1.0)
        self.assertLess(float((plain - ordered).abs().mean()) * 255, 0.05)

    def one_pass(self, x, windows=False, deep=False):
        self.net.to(memory_format=torch.channels_last)
        restore_arch.ONE_PASS, restore_arch.WINDOWS, restore_arch.DEEP = True, windows, deep
        try:
            return self.run_net(x.contiguous(memory_format=torch.channels_last), True)
        finally:
            restore_arch.ONE_PASS = restore_arch.WINDOWS = restore_arch.DEEP = False
            self.net.to(memory_format=torch.contiguous_format)

    def test_one_pass_is_close_and_really_used(self):
        self.assertIsNotNone(restore_arch._block_kernels())     # checks itself once, before counting
        ways = [(False, False, "_one_pass", 16)]
        if restore_arch._matrix_units():
            self.assertIsNotNone(restore_arch._window_kernels())
            self.assertIsNotNone(restore_arch._deep_kernels())
            ways += [(True, False, "_by_window", 16), (True, True, "_by_layer", 12)]
        rng = np.random.default_rng(4)
        for h, w in ((64, 200), (72, 136), (360, 640)):
            for bright in (1.0, 0.1):
                with self.subTest(size=(h, w), bright=bright):
                    picture = cv2.GaussianBlur(rng.uniform(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 2)
                    picture = np.clip(picture + rng.normal(0, 0.05, picture.shape), 0, 1).astype(np.float32) * bright
                    x = torch.from_numpy(picture.transpose(2, 0, 1)).unsqueeze(0).to("mps").half()
                    standard = self.run_net(x, False)
                    for windows, deep, name, blocks in ways:
                        with mock.patch.object(restore_arch, name, wraps=getattr(restore_arch, name)) as used:
                            quick = self.one_pass(x, windows, deep)
                        self.assertEqual(used.call_count, blocks)
                        self.assertLess(float((standard - quick).abs().max()) * 255, 2.0)
                        self.assertLess(float((standard - quick).abs().mean()) * 255, 0.05)

    def test_one_pass_falls_back(self):
        x = torch.rand(1, 3, 128, 192, device="mps").half()
        source = restore_arch._BLOCK_SOURCE
        with mock.patch.object(restore_arch, "ONE_PASS_SIZES", ()):
            usual = self.one_pass(x)
        # A kernel this Mac can't build, and one that gives wrong pictures
        for bad in ("nonsense", source.replace("+ x[i * 2 * G + j]", "")):
            self.assertNotEqual(bad, source)
            restore_arch._block_kernels.cache_clear()
            try:
                with mock.patch.object(restore_arch, "_BLOCK_SOURCE", bad):
                    self.assertTrue(torch.equal(self.one_pass(x), usual))
            finally:
                restore_arch._block_kernels.cache_clear()
        for kernel in (restore_arch._score_kernel,):
            kernel.cache_clear()
            try:
                with mock.patch.object(torch.mps, "compile_shader", side_effect=SyntaxError("old macOS")):
                    self.assertIsNone(kernel())
            finally:
                kernel.cache_clear()

    def test_windows_fall_back_to_one_pass(self):
        x = torch.rand(1, 3, 128, 192, device="mps").half()
        usual = self.one_pass(x)
        kernels, source = restore_arch._window_kernels, restore_arch._WINDOW_SOURCE
        wrong = source.replace("+ x[o]", "")
        self.assertNotEqual(wrong, source)
        for bad in ({"_matrix_units": lambda: False}, {"_WINDOW_SOURCE": "nonsense"}, {"_WINDOW_SOURCE": wrong}):
            kernels.cache_clear()
            try:
                with mock.patch.multiple(restore_arch, **bad):
                    self.assertTrue(torch.equal(self.one_pass(x, True), usual))
            finally:
                kernels.cache_clear()

    def test_deep_levels_fall_back(self):
        x = torch.rand(1, 3, 128, 192, device="mps").half()
        usual = self.one_pass(x, True)
        kernels, source = restore_arch._deep_kernels, restore_arch._DEEP_SOURCE
        wrong = source.replace("v + before[i * all + c]", "v")
        self.assertNotEqual(wrong, source)
        for bad in ("nonsense", wrong):
            kernels.cache_clear()
            try:
                with mock.patch.object(restore_arch, "_DEEP_SOURCE", bad):
                    self.assertTrue(torch.equal(self.one_pass(x, True, True), usual))
            finally:
                kernels.cache_clear()

    def test_which_chips_have_matrix_units(self):
        for name, has in (("Apple M4 Max", False), ("Apple M5", True), ("Apple M6 Pro", True), ("Apple M10", True),
                          ("Intel(R) Core(TM) i9", False), ("", False)):
            with mock.patch.object(restore_arch.subprocess, "run", return_value=SimpleNamespace(stdout=name + "\n")):
                self.assertEqual(restore_arch._matrix_units(), has, name)

    def test_one_pass_keeps_broken_values_visible(self):
        x = torch.rand(1, 3, 128, 192, device="mps").half()
        x[0, 1, 40, 60] = float("nan")
        self.assertFalse(torch.isfinite(self.one_pass(x)).all().item())
        self.assertFalse(torch.isfinite(self.one_pass(x, True)).all().item())
        self.assertFalse(torch.isfinite(self.one_pass(x, True, True)).all().item())

    def test_standard_way_is_unchanged(self):
        x = torch.rand(1, 3, 128, 192, device="mps").half()
        before = self.run_net(x, False)
        self.run_net(x, True)
        self.assertTrue(torch.equal(before, self.run_net(x, False)))


@unittest.skipUnless(GPU and MODEL, "needs the graphics chip and the model")
class Worker(unittest.TestCase):
    """The worker process is shared between parts, so a quick part must not change the next standard one."""

    def test_shared_worker_and_whole_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            rng = np.random.default_rng(2)
            for i in range(2):
                cv2.imwrite(str(root / "in" / f"{i:08d}.png"), rng.integers(0, 255, (300, 1000, 3), np.uint8))
            base = [str(root / "in"), None, "--weights", str(enhance.SCUNET_WEIGHTS), "--device", "mps"]
            models, sizes = {}, []
            real = restore.run_tiled

            def record(torch_, net, x, tile, pad):
                sizes.append(restore.size_for(x, tile))
                return real(torch_, net, x, tile, pad)

            def run(name, *extra, shared=True):
                argv = list(base)
                argv[1] = str(root / name)
                with mock.patch.object(restore, "run_tiled", record), contextlib.redirect_stdout(io.StringIO()):
                    restore.main(argv + list(extra), models if shared else {})
                return [(root / name / f"{i:08d}.png").read_bytes() for i in range(2)]

            with mock.patch.object(restore, "enough_memory", return_value=True):
                fresh = run("fresh", shared=False)
                sizes.clear()
                quick = run("quick", "--quick")
                self.assertEqual(sizes, [restore.WHOLE_FRAME] * 2)
                (_, net_half), = models.values()
                weight = next(p for p in net_half.parameters() if p.dim() == 4)
                self.assertTrue(weight.is_contiguous(memory_format=torch.channels_last))
                sizes.clear()
                self.assertEqual(run("after", shared=True), fresh)
                self.assertTrue(weight.is_contiguous())
                self.assertEqual(sizes, [768] * 2)
                self.assertNotEqual(quick, fresh)
            with mock.patch.object(restore, "enough_memory", return_value=False):
                sizes.clear()
                run("small_mac", "--quick")
                self.assertEqual(sizes, [768] * 2)


class Export(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=8:d=4", "-vf", "noise=alls=20:allf=t",
                        "-c:v", "libx264", str(self.src)], check=True)

    def run_engine(self, *extra, stop_after=None):
        cmd = [sys.executable, enhance.__file__, "--cleanup", "light", "--scale", "2", "--model", "lanczos",
               "--fps", "keep", "--chunk-seconds", "1", *map(str, extra), str(self.src)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = ""
        for line in p.stdout:
            text += line
            if stop_after and stop_after in line:
                p.send_signal(2)
        p.wait()
        return p.returncode, text

    def test_estimate_and_hints(self):
        def dry(*extra):
            code, text = self.run_engine("--dry-run", *extra)
            self.assertEqual(code, 0, text)
            return text
        self.assertNotIn("no effect", dry("--faster"))
        more = " or AI upscaling of video up to 1920×1088" if enhance.matrix_units() else ""
        self.assertIn(f"Faster has no effect here: it needs noise removal, Repair faces, in-between frames{more}.", dry("--faster", "--cleanup", "off"))
        self.assertNotIn("no effect", dry("--faster", "--cleanup", "off", "--faces"))

    @unittest.skipUnless(GPU and MODEL, "needs the graphics chip and the model")
    def test_one_look_per_job(self):
        code, text = self.run_engine("--faster", "--out", self.root / "whole.mp4")
        self.assertEqual(code, 0, text)
        self.assertIn("quicker noise removal", text)
        self.assertIn("(light, Faster)", (self.root / "whole.summary.txt").read_text())
        # An unfinished job from before this version continues the standard way
        code, text = self.run_engine("--faster", "--out", self.root / "b.mp4", stop_after="part 2/4")
        self.assertEqual(code, 130, text)
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"])
        self.assertTrue(state["one_pass"] and state["windows"] and state["deep"])
        del state["quick_clean"], state["one_pass"], state["windows"], state["deep"]
        (work / "state.json").write_text(json.dumps(state))
        code, text = self.run_engine("--faster", "--out", self.root / "b.mp4")
        self.assertEqual(code, 0, text)
        self.assertNotIn("quicker noise removal", text)
        self.assertNotIn("Faster", (self.root / "b.summary.txt").read_text().split("Done:")[1].split("\n")[0])
        self.assertIn("Reused verified part", text)
        # Stopped and continued in this version: the same file as without the stop
        code, text = self.run_engine("--faster", "--out", self.root / "c.mp4", stop_after="part 3/4")
        self.assertEqual(code, 130, text)
        code, text = self.run_engine("--faster", "--out", self.root / "c.mp4")
        self.assertEqual(code, 0, text)
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())


if __name__ == "__main__":
    unittest.main()
