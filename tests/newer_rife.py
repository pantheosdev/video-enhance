"""RIFE 4.25 (rife.py), on trial only: right moments, real frames untouched, one look per job, a backup, and never by itself."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
import cv2
import numpy as np

ROOT = next(p for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "video-enhance") if (p / "rife.py").exists())
sys.path.insert(0, str(ROOT))
import enhance  # noqa: E402
import rife  # noqa: E402
import torch  # noqa: E402

NEW = all((enhance.RIFE_NEW / f"flownet.{k}").is_file() for k in ("param", "bin"))
OLD = enhance.RIFE_BIN.is_file() and (enhance.RIFE_MODEL / "flownet.bin").is_file()
CHIP = torch.backends.mps.is_available()


def picture(at, w=334, h=190):
    """A textured disc that moves 9 pixels a frame over a still pattern."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    f = np.stack([110 + 40 * np.sin(x / 11 + c) + 30 * np.sin(y / 9 + 2 * c) for c in range(3)], 2)
    cx = 50 + 9 * at
    inside = np.clip(31 - np.hypot(x - cx, y - 95), 0, 1)[..., None]
    disc = np.stack([190 + 40 * np.sin((x - cx) / 5 + c) for c in range(3)], 2)
    return (f * (1 - inside) + disc * inside).clip(0, 255).astype(np.uint8)


def closeness(a, b):
    return 10 * np.log10(65025 / max(((a.astype(np.float32) - b) ** 2).mean(), 1e-6))


def folder(root, count, **size):
    d = Path(root) / "in"
    d.mkdir()
    for i in range(count):
        cv2.imwrite(str(d / f"{i + 1:08d}.png"), picture(i, **size))
    return d


class Clock(unittest.TestCase):
    def test_moments(self):
        self.assertEqual(rife.moments(3, 6), [(0, 0), (0, Fraction(1, 2)), (1, 0), (1, Fraction(1, 2)), (2, 0), (2, 0)])
        self.assertEqual(rife.moments(4, 5)[1:3], [(0, Fraction(4, 5)), (1, Fraction(3, 5))])


@unittest.skipUnless(NEW and CHIP, "needs the RIFE 4.25 files and the graphics chip")
class Pictures(unittest.TestCase):
    def test_right_moment_and_untouched_frames(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = folder(d, 4), Path(d) / "out"
            out.mkdir()
            rife.process([str(src), str(out), 16, str(enhance.RIFE_NEW)], {})
            for i in range(12):
                made = cv2.imread(str(out / f"{i + 1:08d}.png"))
                self.assertEqual(made.shape, (190, 334, 3))
                if i % 4 == 0:
                    self.assertEqual((out / f"{i + 1:08d}.png").read_bytes(), (src / f"{i // 4 + 1:08d}.png").read_bytes())
                else:
                    here = closeness(made, picture(i / 4))
                    self.assertGreater(here, 31, i)
                    self.assertGreater(here, max(closeness(made, picture(i / 4 + s)) for s in (-.25, .25)) + 2, i)

    @unittest.skipUnless(OLD, "needs the older program")
    def test_same_pictures_as_the_older_program(self):
        """With the older model the layers here must give the program's own pictures, also from 24 to 30."""
        with tempfile.TemporaryDirectory() as d:
            src = folder(d, 8, w=320, h=192)
            for name in ("mine", "program"):
                (Path(d) / name).mkdir()
            rife.process([str(src), str(Path(d) / "mine"), 10, str(enhance.RIFE_MODEL)], {})
            subprocess.run([str(enhance.RIFE_BIN), "-i", str(src), "-o", str(Path(d) / "program"), "-m", str(enhance.RIFE_MODEL), "-n", "10", "-f", "%08d.png"],
                           capture_output=True, check=True)
            for i in range(1, 11):
                a, b = (cv2.imread(str(Path(d) / n / f"{i:08d}.png")) for n in ("mine", "program"))
                self.assertGreater(closeness(a, b), 45, i)


class Choice(unittest.TestCase):
    def test_a_failure_falls_back_for_good(self):
        class Worker:
            asked = 0

            def run(self, stage, argv, log, out, n):
                self.asked += 1
                (Path(out) / "00000001.png").write_bytes(b"half")
                return False
        with tempfile.TemporaryDirectory() as d:
            out, worker, before = Path(d) / "out", Worker(), dict(enhance.FALLBACK)
            out.mkdir()
            try:
                enhance.LOG = Path(d) / "log.txt"
                enhance.FALLBACK.update(rife_new=worker, rife=False)
                self.assertFalse(enhance.newer_rife(Path(d), 4, out))
                self.assertEqual(list(out.iterdir()), [])
                self.assertFalse(enhance.newer_rife(Path(d), 4, out))
                self.assertEqual(worker.asked, 1)
            finally:
                enhance.LOG = None
                enhance.FALLBACK.clear()
                enhance.FALLBACK.update(before)


    @unittest.skipUnless(OLD, "needs the older program")
    def test_failing_halfway_keeps_one_frame_size(self):
        """Two scenes in one part: the newer AI makes the first, then fails. The older program pads its frames."""
        class Worker:
            asked = 0

            def run(self, stage, argv, log, out, n):
                self.asked += 1
                if self.asked > 1:
                    return False
                for i in range(1, n + 1):
                    cv2.imwrite(str(Path(out) / f"{i:08d}.png"), picture(0))
                return True
        with tempfile.TemporaryDirectory() as d:
            before, chunk = dict(enhance.FALLBACK), {"start": 0, "end": 8, "cuts": [4], "overlap": False}
            src = folder(d, 8)
            try:
                enhance.LOG = Path(d) / "log.txt"
                enhance.FALLBACK.update(rife_new=Worker(), rife=False, apple_motion=False)
                late = enhance.can_defer_motion_crop(chunk, None, 334, 190)
                enhance.interpolate(src, Path(d) / "made", chunk, 2, 24, Path(d), defer_crop=late)
                sizes = {enhance.png_size(f) for f in enhance.frame_files(Path(d) / "made")}
                self.assertEqual(sizes, {(334, 190)})
            finally:
                enhance.LOG = None
                enhance.FALLBACK.clear()
                enhance.FALLBACK.update(before)


@unittest.skipUnless(NEW and OLD and CHIP, "needs both versions and the graphics chip")
class Export(unittest.TestCase):
    SIZE = 640, 360

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "in.mp4"
        frames = [picture(i % 24, *self.SIZE) for i in range(45)]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "15", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-c:v", "libx264", "-crf", "8", str(self.src)], input=b"".join(f.tobytes() for f in frames), check=True)

    def command(self, out, engine="enhance.py"):
        return [sys.executable, str(ROOT / engine), "--model", "lanczos", "--cleanup", "off", "--sharpen", "0", "--no-audio", "--no-color", "--fps", "30", "--res", "720",
                "--chunk-seconds", "1", "--keep-temp", "--out", str(out), str(self.src)]

    def run_it(self, out, **env):
        r = subprocess.run(self.command(out), capture_output=True, text=True, env={**os.environ, "ENHANCE_RIFE_NEW": "1", **env})
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-500:])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
        return r.stdout, np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280, 3)

    def test_stop_and_resume_gives_the_same_frames(self):
        _, whole = self.run_it(self.root / "whole.mp4")
        self.assertEqual(len(whole), 90)
        out = self.root / "stopped.mp4"
        p = subprocess.Popen(self.command(out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, env={**os.environ, "ENHANCE_RIFE_NEW": "1"})
        for line in p.stdout:
            if "part 2/" in line:
                os.killpg(p.pid, signal.SIGINT)
                break
        p.communicate(timeout=60)
        self.assertFalse(out.exists())
        said, resumed = self.run_it(out)
        self.assertIn("Reused verified part 1", said)
        self.assertLess(np.abs(whole.astype(int) - resumed).max(), 3)

    def test_only_on_trial(self):
        self.run_it(self.root / "usual.mp4", ENHANCE_RIFE_NEW="")
        work, = self.root.glob(".enhance-*.work")
        self.assertFalse(json.loads((work / "state.json").read_text())["rife_new"])

    def test_a_broken_model_still_exports(self):
        tools = self.root / "tools"
        shutil.copytree(enhance.TOOLS, tools, symlinks=True, ignore=shutil.ignore_patterns("rife", "rebuild", "CodeFormer", "downloads"))
        (tools / "rife").mkdir()
        for f in (enhance.TOOLS / "rife").iterdir():
            if f.name != "rife-v4.25":
                (tools / "rife" / f.name).symlink_to(f.resolve())
        (tools / "rife" / "rife-v4.25").mkdir()
        for k in ("param", "bin"):
            (tools / "rife" / "rife-v4.25" / f"flownet.{k}").write_bytes(b"damaged")
        said, frames = self.run_it(self.root / "out.mp4", ENHANCE_TOOLS=str(tools))
        self.assertIn("using the older one for the rest", said)
        self.assertEqual(said.count("using the older one for the rest"), 1)
        self.assertEqual(len(frames), 90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
