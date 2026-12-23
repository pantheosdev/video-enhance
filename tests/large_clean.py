"""Faster clean-up for 4K, slow processors that must not count as stuck, and finding an unfinished job's folder."""
import contextlib
import fcntl
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import restore

GPU = torch.backends.mps.is_available()


def plan(w=3840, h=2160, strength=1.0):
    return {"src_size": [w, h], "cleanup": {"strength": strength}}


class SlowProcessor(unittest.TestCase):
    """The worker takes 8 seconds for its only frame. The stuck timer is set to 1, looked at every 2 seconds."""

    def run_worker(self, device):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            (root / "up").mkdir()
            worker = root / "worker.py"
            worker.write_text("import sys,time,pathlib\ntime.sleep(8)\n"
                              "pathlib.Path(sys.argv[2],'00000001.png').write_bytes(b'x')\n")
            with mock.patch.multiple(enhance, ESR_TORCH_SCRIPT=worker, ESR_STALL_SECONDS=1, LOG=root / "log.txt"), \
                    mock.patch.dict(enhance.FALLBACK, clear=False):
                return enhance.upscale_torch_esr(root / "in", root / "up", 1, "weights", 2, device=device)

    def test_slow_processor_is_left_to_finish(self):
        self.assertTrue(self.run_worker("cpu"))

    def test_stuck_graphics_chip_is_still_stopped(self):
        self.assertFalse(self.run_worker("mps"))


class Scope(unittest.TestCase):
    def test_only_4k_with_faster_and_noise_removal(self):
        on, off = SimpleNamespace(faster=True, ai_4x=False, cleanup="auto"), SimpleNamespace()
        self.assertTrue(enhance.half_clean(plan(), on))
        self.assertTrue(enhance.half_clean(plan(2160, 3840), on))
        self.assertTrue(enhance.half_clean(plan(strength=0.6), on))
        self.assertFalse(enhance.half_clean(plan(), off))
        self.assertFalse(enhance.half_clean(plan(strength=None), on))
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            self.assertFalse(enhance.half_clean(plan(*size), on))      # not enlarged; tests/light_noise.py has the rest

    def test_the_worker_is_told(self):
        for half in (False, True):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(enhance, "torch_step", return_value="auto") as step:
                enhance.restore(Path(d), Path(d) / "out", plan() | {"tone": None}, half=half)
                self.assertEqual("--half-size" in step.call_args.args[0], half)


class Picture(unittest.TestCase):
    def test_odd_sizes_and_flat_frames(self):
        class Same(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return x
        for shape in ((1, 3, 65, 97), (1, 3, 64, 96)):
            for x in (torch.full(shape, 0.5), torch.zeros(shape)):
                with torch.no_grad():
                    y = restore.clean_half(torch, Same(), x, 768, 32)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.allclose(x, y, atol=1e-4))

    @unittest.skipUnless(GPU and enhance.SCUNET_WEIGHTS.exists(), "needs the graphics chip and the model")
    def test_close_to_the_full_way(self):
        import cv2
        rng = np.random.default_rng(5)
        clean = np.full((1080, 1440, 3), 90, np.uint8)
        for i in range(60):
            p, q = rng.integers(0, 1080, 2), rng.integers(0, 1080, 2)
            cv2.line(clean, tuple(map(int, p)), tuple(map(int, q)), tuple(map(int, rng.integers(40, 230, 3))), 4, cv2.LINE_AA)
            cv2.circle(clean, tuple(map(int, q)), int(rng.integers(15, 90)), tuple(map(int, rng.integers(40, 230, 3))), -1, cv2.LINE_AA)
        clean = cv2.GaussianBlur(clean, (0, 0), 1.3)     # as soft as a camera lens; graphics lose more
        noisy = np.clip(clean + rng.normal(0, 14, clean.shape), 0, 255).astype(np.uint8)

        def psnr(a):
            return 10 * np.log10(65025 / np.mean((a.astype(float) - clean) ** 2))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            for n in (1, 2, 3):
                cv2.imwrite(str(root / f"in/{n:08d}.png"), noisy)
            got, models = {}, {}
            for name, extra in (("full", []), ("half", ["--half-size"])):
                with contextlib.redirect_stdout(io.StringIO()):
                    restore.main([str(root / "in"), str(root / name), "--weights", str(enhance.SCUNET_WEIGHTS)] + extra, models)
                files = sorted((root / name).glob("*.png"))
                self.assertEqual([f.name for f in files], [f"{n:08d}.png" for n in (1, 2, 3)])
                self.assertEqual(len({f.read_bytes() for f in files}), 1)
                got[name] = psnr(cv2.imread(str(files[0])))
        self.assertGreater(got["half"], psnr(noisy) + 6)
        # 39.5 and 36.4 dB; the full way was 39.1 until its edges were mirrored in 1.21, the half way 36.4 as well
        self.assertGreater(got["half"], got["full"] - 3.4)


class WorkFolder(unittest.TestCase):
    def test_found_only_for_the_same_settings_when_idle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            src = root / "a.mp4"
            src.write_bytes(b"video")

            def ask(*extra, code=0):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(enhance.main([*extra, "--work-folder", "--out", str(root / "b.mp4"), str(src)]), code)
                return out.getvalue().strip()
            self.assertEqual(ask(), "")
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["a.mp4"])
            # A stopped run leaves its folder behind
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(enhance, "process_job", side_effect=KeyboardInterrupt):
                self.assertEqual(enhance.main(["--out", str(root / "b.mp4"), str(src)]), 130)
            work, = root.glob(".enhance-*.work")
            self.assertEqual(ask(), str(work))
            self.assertEqual(ask("--faces"), "")
            with (work / ".owner").open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertEqual(ask(code=3), "")          # running, not missing
            os.utime(src, (1, 1))                          # still found after the source changed
            self.assertEqual(ask(), str(work))
            (work / ".owner").write_text("someone else")
            self.assertEqual(ask(), "")


class Resume(unittest.TestCase):
    """Real short exports. The size limit is lowered so a small clip takes the 4K route."""

    def run_engine(self, root, limit, *extra, stop_after=None):
        code = ("import sys;sys.path.insert(0,sys.argv[1]);import enhance;"
                f"enhance.HALF_CLEAN_PIXELS={limit};sys.exit(enhance.main(sys.argv[2:]))")
        cmd = [sys.executable, "-c", code, str(Path(enhance.__file__).parent), "--faster", "--cleanup", "full", "--scale", "2", "--model", "lanczos",
               "--fps", "keep", "--chunk-seconds", "1", *extra, str(root / "a.mp4")]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = ""
        for line in p.stdout:
            text += line
            if stop_after and stop_after in line:
                p.send_signal(2)
        p.wait()
        return p.returncode, text

    @unittest.skipUnless(GPU and enhance.SCUNET_WEIGHTS.exists(), "needs the graphics chip and the model")
    def test_one_look_across_a_resumed_job(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=8:d=4", "-vf", "noise=alls=20:allf=t",
                            "-c:v", "libx264", str(root / "a.mp4")], check=True)
            code, text = self.run_engine(root, 1, "--out", str(root / "whole.mp4"))
            self.assertEqual(code, 0, text)
            self.assertIn("at half size", (root / "whole.summary.txt").read_text())
            # Started the standard way (as an older version would), then continued: stays standard
            code, text = self.run_engine(root, 10 ** 9, "--out", str(root / "b.mp4"), stop_after="part 3/4")
            self.assertEqual(code, 130, text)
            work, = root.glob(".enhance-*.work")
            state = json.loads((work / "state.json").read_text())
            self.assertTrue(state["done"])
            del state["half_clean"]
            (work / "state.json").write_text(json.dumps(state))
            code, text = self.run_engine(root, 1, "--out", str(root / "b.mp4"))
            self.assertEqual(code, 0, text)
            self.assertIn("Reused verified part", text)
            self.assertNotIn("half size", text)
            # Started at half size and continued: the same file as without the stop
            code, text = self.run_engine(root, 1, "--out", str(root / "c.mp4"), stop_after="part 3/4")
            self.assertEqual(code, 130, text)
            code, text = self.run_engine(root, 1, "--out", str(root / "c.mp4"))
            self.assertEqual(code, 0, text)
            self.assertIn("Reused verified part", text)
            self.assertEqual((root / "c.mp4").read_bytes(), (root / "whole.mp4").read_bytes())


if __name__ == "__main__":
    unittest.main()
