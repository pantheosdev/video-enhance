"""Faster's upscaler on the matrix units: nearly the same picture, the usual way when it can't, one look per job."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
ENGINE = HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"
sys.path.insert(0, str(ENGINE))
import enhance
import esr_arch
import upscale_esr

UNITS = enhance.matrix_units() and torch.backends.mps.is_available()


def picture(h, w, seed=1):
    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(rng.uniform(0, 255, (h, w, 3)).astype(np.float32), (0, 0), 2)
    return np.clip((x - 127) * 4 + 127 + rng.normal(0, 4, x.shape), 0, 255).round().astype(np.uint8)


@unittest.skipUnless(UNITS, "needs an Apple M5 or later")
class Network(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, esr_arch, "UNITS", False)
        self.addCleanup(esr_arch._unit_kernels.cache_clear)

    def run_net(self, net, x, units):
        esr_arch.UNITS = units
        with torch.no_grad():
            return net(x)

    def input(self, size):
        return torch.from_numpy(picture(*size).transpose(2, 0, 1).copy())[None].to("mps").half().div_(255)

    def net(self, scale, blocks=2):
        torch.manual_seed(3)
        return esr_arch.RRDBNet(scale=scale, num_block=blocks).eval()

    def test_real_models_stay_close_at_awkward_sizes(self):
        self.assertIsNotNone(esr_arch._unit_kernels())
        models = [(2, enhance.BACKUP_WEIGHTS, ((90, 160), (128, 66), (202, 374))), (4, enhance.ESR_TORCH_WEIGHTS, ((33, 32), (75, 131)))]
        for scale, weights, sizes in models:
            if not weights.exists():
                self.skipTest("needs the models")
            net = esr_arch.load_x4plus(str(weights), scale=scale).to("mps")
            exact = {size: self.run_net(net, self.input(size).float(), False).clamp(0, 1) * 255 for size in sizes}
            net.half()
            for size in sizes:
                with self.subTest(scale=scale, size=size):
                    usual, ours = (self.run_net(net, self.input(size), u).float().clamp(0, 1) * 255 for u in (False, True))
                    self.assertEqual(usual.shape, ours.shape)
                    self.assertFalse(torch.equal(usual, ours))          # it was really used
                    off = [float((v - exact[size]).abs().mean()) for v in (usual, ours)]
                    print(f"\n  x{scale} {size}: usual {off[0]:.3f}, matrix units {off[1]:.3f} levels from full precision", end="")
                    self.assertLess(off[1], 1.05 * off[0] + 0.01)
                    self.assertLess(float((ours - exact[size]).abs().max()), 1.5 * float((usual - exact[size]).abs().max()) + 1)

    def test_usual_way_when_it_can_not(self):
        net = self.net(2).to("mps").half()
        x = torch.rand(1, 3, 40, 90, device="mps").half()
        usual = self.run_net(net, x, False)
        source = esr_arch._UNIT_SOURCE
        wrong = source.replace("half(v + skip[at])", "half(v)")
        self.assertNotEqual(source, wrong)
        for bad in ({"_UNIT_SOURCE": "nonsense"}, {"_UNIT_SOURCE": wrong}):
            esr_arch._unit_kernels.cache_clear()
            with mock.patch.multiple(esr_arch, **bad):
                self.assertTrue(torch.equal(self.run_net(net, x, True), usual))
        esr_arch._unit_kernels.cache_clear()
        with mock.patch("restore_arch._matrix_units", return_value=False):
            self.assertTrue(torch.equal(self.run_net(net, x, True), usual))
        esr_arch._unit_kernels.cache_clear()
        with mock.patch.object(esr_arch._Units, "__call__", side_effect=RuntimeError("out of memory")):
            self.assertTrue(torch.equal(self.run_net(net, x, True), usual))
        narrow = torch.rand(1, 3, 40, 62, device="mps").half()          # 31 wide after folding
        self.assertTrue(torch.equal(self.run_net(net, narrow, True), self.run_net(net, narrow, False)))

    def test_full_precision_and_broken_values(self):
        net = self.net(2)
        x = torch.rand(1, 3, 40, 90)
        full = net.to("mps")
        with mock.patch.object(esr_arch, "_Units", side_effect=AssertionError):
            self.run_net(full, x.to("mps"), True)
        half = net.half()
        x[0, 1, 20, 40] = float("nan")
        self.assertFalse(torch.isfinite(self.run_net(half, x.to("mps").half(), True)).all().item())


@unittest.skipUnless(UNITS and enhance.BACKUP_WEIGHTS.exists(), "needs an Apple M5 or later and the model")
class Export(unittest.TestCase):
    def test_worker_and_one_look_per_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "in").mkdir()
            for i in range(2):
                cv2.imwrite(str(root / "in" / f"{i + 1:08d}.png"), picture(144, 256, i))
            made = {}
            for name, extra in (("usual", []), ("units", ["--units"]), ("again", [])):
                upscale_esr.main([str(root / "in"), str(root / name), "--weights", str(enhance.BACKUP_WEIGHTS), "--scale", "2", *extra])
                made[name] = [cv2.imread(str(f)).astype(int) for f in sorted((root / name).glob("*.png"))]
            self.assertTrue(np.array_equal(made["usual"], made["again"]))
            gap = np.abs(np.subtract(made["usual"], made["units"]))
            self.assertTrue(0 < gap.mean() < 1 and gap.max() < 20, (gap.mean(), gap.max()))

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=0.5", "-pix_fmt",
                            "yuv420p", src], check=True)

            # Without the Neural Engine's files the graphics chip upscales alone. First without the lighter upscaler
            tools = root / "tools"
            tools.mkdir()
            for item in enhance.TOOLS.iterdir():
                if item.name not in ("faster", "upscale"):
                    (tools / item.name).symlink_to(item)
            (tools / "upscale").mkdir()
            (tools / "upscale" / enhance.ESR_TORCH_WEIGHTS.name).symlink_to(enhance.ESR_TORCH_WEIGHTS)

            def go(*extra):
                r = subprocess.run([sys.executable, ENGINE / "enhance.py", "--cleanup", "off", "--scale", "2", "--overwrite",
                                    "--no-color", *extra, "--out", root / "out.mp4", src], capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL, env=dict(os.environ, ENHANCE_TOOLS=str(tools)))
                self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1000:])
                return r.stdout
            # Every export uses the matrix units, so Faster alone changes nothing here
            self.assertIn("no effect", go("--dry-run", "--faster"))
            self.assertNotIn("Faster", go())
            usual = (root / "out.mp4").read_bytes()
            self.assertIn("The result is the standard one", go("--faster"))
            self.assertEqual((root / "out.mp4").read_bytes(), usual)
            if not enhance.LIGHT_WEIGHTS.exists():
                return
            # With it Faster has an effect, and normal exports stay as they were
            (tools / "upscale" / enhance.LIGHT_WEIGHTS.name).symlink_to(enhance.LIGHT_WEIGHTS)
            self.assertNotIn("no effect", go("--dry-run", "--faster"))
            go()
            self.assertEqual((root / "out.mp4").read_bytes(), usual)
            self.assertNotIn("The result is the standard one", go("--faster"))
            self.assertNotEqual((root / "out.mp4").read_bytes(), usual)
            self.assertIn("realesr-general-x4v3", (root / "out.summary.txt").read_text())

    def test_unfinished_job_keeps_its_way(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            src = root / "clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=3", "-pix_fmt",
                            "yuv420p", src], check=True)

            def go(out, stop=None):
                p = subprocess.Popen([sys.executable, enhance.__file__, "--cleanup", "off", "--scale", "2", "--fps", "keep",
                                      "--chunk-seconds", "1", "--out", root / out, src], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
                text = ""
                for line in p.stdout:
                    text += line
                    if stop and stop in line:
                        p.send_signal(2)
                self.assertEqual(p.wait(), 130 if stop else 0, text[-2000:])
            go("whole.mp4")
            for name, change, same in (("a.mp4", False, True), ("b.mp4", True, False)):
                go(name, "part 2/3")
                work, = root.glob(".enhance-*.work")
                state = json.loads((work / "state.json").read_text())
                self.assertTrue(state["units"] and state["done"])
                if change:      # begun before 1.12: no such note, so the rest is made the usual way
                    del state["units"]
                    (work / "state.json").write_text(json.dumps(state))
                go(name)
                self.assertEqual((root / name).read_bytes() == (root / "whole.mp4").read_bytes(), same)


class Rules(unittest.TestCase):
    def test_when(self):
        plan = {"ai_model": "realesrgan-x2plus"}
        args = enhance.parse_args(["a.mp4"])
        with mock.patch.object(enhance, "matrix_units", return_value=True):
            self.assertTrue(enhance.quick_upscale(plan, args))
            self.assertFalse(enhance.quick_upscale({"ai_model": "realesr-animevideov3"}, args))
        with mock.patch.object(enhance, "matrix_units", return_value=False):
            self.assertFalse(enhance.quick_upscale(plan, args))


if __name__ == "__main__":
    unittest.main()
