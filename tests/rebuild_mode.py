"""Rebuild (1.16): a large AI rebuilds one frame in 15 and a small one carries it through the rest."""
import io
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"
sys.path.insert(0, str(ROOT))
import enhance
import rebuild
import torch

W, H = 128, 72
NEWS = Path("/Applications/iMovie.app/Contents/Resources/Newscast.mov")
READY = enhance.rebuild_problem() is None and torch.backends.mps.is_available()


def scene(i, look=0, w=W, h=H):
    y, x = np.mgrid[:h, :w]
    x = x + 2 * i
    g = 0.5 + 0.3 * np.sin(x / (9.0 + 5 * look)) * np.cos(y / 11.0) + 0.2 * np.sin((x + y) / 23.0)
    c = [(230, 200, 150), (90, 160, 230)][look]
    return np.stack([k * g for k in c], 2).clip(0, 255).astype(np.uint8)


def write(path, pictures, rate=24):
    h, w = pictures[0].shape[:2]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate), "-i", "-", "-c:v",
                    "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)], input=b"".join(p.tobytes() for p in pictures), check=True)


def read(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(float)


class Schedule(unittest.TestCase):
    def frames(self, n, cuts, parts):
        """{frame: its two key frames and what came before}, checking that each part makes its frames once, in order."""
        found = {}
        for a, b in parts:
            first, last, stretches = rebuild.schedule(a, b, cuts, n)
            made = []
            for earlier, k0, k1, lo, hi in stretches:
                self.assertTrue(first <= min([k0, *earlier]) and k1 <= last < n and k0 <= lo < hi <= k1 + 1)
                self.assertFalse(any(k0 < c <= k1 for c in cuts), "key frames of two scenes")
                self.assertFalse(any(e < c <= k0 for c in cuts for e in earlier), "an earlier scene")
                made += range(lo, hi)
                found.update({i: (k0, k1) for i in range(lo, hi)})
            self.assertEqual(made, list(range(a, b)))
        return found

    def test_part_borders_change_nothing(self):
        rnd = random.Random(1)
        for _ in range(1500):
            n = rnd.randint(1, 120)
            some = lambda most: sorted(rnd.sample(range(1, n), min(n - 1, rnd.randint(0, most))))
            cuts, ends = some(4), some(3)
            whole = self.frames(n, cuts, [(0, n)])
            parts = self.frames(n, cuts, list(zip([0, *ends], [*ends, n])))
            for i, keys in whole.items():
                if i not in keys:                 # a key frame itself may belong to either side
                    self.assertEqual(parts[i], keys, (n, cuts, ends, i))

    def test_a_part_starts_with_the_key_frames_before_it(self):
        first, last, stretches = rebuild.schedule(240, 260, [100], 700)
        self.assertEqual(stretches[0][:3], ([190, 205, 220], 235, 250))
        self.assertEqual((first, last), (190, 265))
        self.assertEqual(stretches[1][0], [])        # goes on from the stretch before

    def test_size(self):
        self.assertEqual(rebuild.feed_size(320, 180, 1920, 1080), (320, 180))      # never more than there is
        self.assertEqual(rebuild.feed_size(640, 360, 1280, 720), (480, 270))
        for size in ((1920, 1080, 3840, 2160), (1080, 1920, 2160, 3840), (3840, 2160, 3840, 2160)):
            w, h = rebuild.feed_size(*size)
            self.assertLess(w * h, 640 * 480 * 1.01)
            self.assertLess(abs(w / h - size[0] / size[1]), 0.02)


class Windows(unittest.TestCase):
    def test_same_as_plain_attention(self):
        """The quick way of looking at neighbours only gives the same numbers as a plain mask."""
        torch.manual_seed(1)
        for h, w, r in ((9, 14, [3]), (20, 35, [6, 6, 2]), (17, 5, [4, 2])):
            q, k, v = torch.randn(4, h * w, 64), torch.randn(4, len(r) * h * w, 64), torch.randn(4, len(r) * h * w, 64)
            y, x = (g.flatten() for g in torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"))
            dy, dx = y[None] - y[:, None], x[None] - x[:, None]
            mask = torch.cat([(dy >= -n) & (dy < n) & (dx >= -n) & (dx < n) for n in r], 1)
            plain = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            self.assertLess((rebuild.Windows(h, w, r, "cpu", tile=8)(q, k, v) - plain).abs().max().item(), 1e-5)


class Finish(unittest.TestCase):
    def test_colours_come_from_the_video(self):
        src = torch.rand(1, 3, 1, 1) * torch.ones(1, 3, 40, 60) - 0.3
        big = src.repeat_interleave(4, 2).repeat_interleave(4, 3) + 0.1          # a colour shift by the AI
        fine = (torch.arange(240) % 2 * 0.2 - 0.1).view(1, 1, 1, -1)
        out = rebuild.finish(big + fine, src, 240, 160)
        self.assertLess((out.mean((2, 3)) - src.mean((2, 3))).abs().max().item(), 0.005)
        self.assertGreater(out.std(3).mean().item(), 0.05)                                    # its detail stays
        self.assertLess((rebuild.finish(big + fine, src, 240, 160, mix=0.0) - src.mean((2, 3), keepdim=True)).abs().max().item(), 1e-4)

    def test_blotchy_colour_of_grainy_video_stays_out(self):
        """The colour of tape and brightened dark video is blotchy. It came back over the AI's clean picture."""
        g = torch.Generator().manual_seed(3); w = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        spots = torch.nn.functional.interpolate(torch.randn(1, 3, 24, 32, generator=g) * 0.1, size=(96, 128), mode="bicubic")
        spots = spots - (spots * w).sum(1, keepdim=True)                                # colour only, no light
        big = torch.zeros(1, 3, 384, 512); left = lambda rough: rebuild.finish(big, spots, 512, 384, rough=rough).std().item()
        self.assertLess(left(True), 0.55 * left(False))
        src = torch.full((1, 3, 96, 128), 0.3) + torch.tensor([0.2, 0.0, -0.2]).view(1, 3, 1, 1)
        self.assertLess((rebuild.finish(big, src, 512, 384, rough=True) - src.mean((2, 3), keepdim=True)).abs().max().item(), 0.005)

    def test_the_edge_is_mirrored(self):
        """Rows repeated up to a multiple of 8 came out as a comb of streaks along the bottom edge."""
        x = torch.arange(20.0).view(1, 1, 20, 1).repeat(1, 3, 1, 21); y = rebuild.pad(x)
        self.assertEqual(tuple(y.shape), (1, 3, 24, 24))
        self.assertEqual(y[0, 0, 20:, 0].tolist(), [18.0, 17.0, 16.0, 15.0])
        self.assertEqual(tuple(rebuild.pad(x[..., :16, :16]).shape), (1, 3, 16, 16))

    def test_uneven_sizes_on_the_graphics_chip(self):
        """862x454 made 1920x1012 failed: that chip can't average over uneven blocks. All sizes give the video's colours."""
        for chip in ["cpu"] + ["mps"] * torch.backends.mps.is_available():
            for (w, h), (W, H) in (((720, 379), (1920, 1012)), ((480, 270), (1280, 720)), ((426, 240), (1278, 720)), ((320, 180), (1280, 720))):
                with self.subTest(chip=chip, source=(w, h)):
                    src = (torch.linspace(-.8, .8, w).view(1, 1, 1, w) * torch.linspace(.3, 1, h).view(1, 1, h, 1)).repeat(1, 3, 1, 1).to(chip)
                    big = torch.nn.functional.interpolate(src, scale_factor=4, mode="bilinear") + 0.1
                    out = rebuild.finish(big, src, W, H)
                    self.assertEqual(tuple(out.shape), (1, 3, H, W))
                    want = torch.nn.functional.interpolate(src, size=(H, W), mode="bilinear")
                    self.assertLess((out - want).abs().max().item(), 0.03)


class Choice(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "small.mp4"
        write(self.src, [scene(i) for i in range(24)])

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *options):
        said = io.StringIO()
        with redirect_stdout(said), redirect_stderr(said):
            try:
                code = enhance.main([*options, str(self.src)])
            except SystemExit as e:
                code = e.code
        return code, said.getvalue()

    def plan(self, *options):
        made, real = [], enhance.build_plan
        with mock.patch.object(enhance, "build_plan", lambda *a: made.append(real(*a)) or made[-1]):
            _, said = self.run_main("--dry-run", *options)
        self.assertTrue(made, said)
        return made[0], said

    def test_only_when_asked_for(self):
        plan, _ = self.plan()
        self.assertEqual(plan["ai_model"], "realesrgan-x4plus")
        self.assertNotIn("feed", plan)

    def test_plan(self):
        with mock.patch.object(enhance, "rebuild_problem", lambda: None):
            plan, said = self.plan("--model", "rebuild", "--faces", "--faster")
        self.assertEqual((plan["ai_model"], plan["faces"], plan["cleanup"]["strength"]), ("relayvsr", True, None))
        self.assertIn("faces and small text can change", said)
        self.assertNotIn("cas=", plan["post_filters"])

    def test_grainy_video_is_cleaned_and_combined_first(self):
        rng = np.random.default_rng(5)
        write(self.src, [(scene(i, w=320, h=180) + rng.normal(0, 26, (180, 320, 3))).clip(0, 255).astype(np.uint8) for i in range(24)])
        with mock.patch.object(enhance, "rebuild_problem", lambda: None):
            plan, said = self.plan("--model", "rebuild")
            self.assertEqual((plan["rough"], plan["cleanup"]["strength"], plan["combine"]), (True, 0.6, True))
            self.assertIn("Automatic noise removal selects Light", said)
            plan, _ = self.plan("--model", "rebuild", "--faster")                       # Faster changes nothing here
            self.assertTrue(plan["combine"])
            plan, _ = self.plan("--model", "rebuild", "--cleanup", "off")               # the user's choice stays
            self.assertEqual((plan["rough"], plan["cleanup"]["strength"], plan.get("combine")), (True, None, None))
            plan, said = self.plan()
            self.assertNotIn("rough", plan)
            self.assertEqual(plan["mix"], enhance.mix_share(plan))                            # since 1.32 half of it comes by itself
            self.assertNotIn("Rebuild under", said)
            self.assertIn("Rebuild under Upscaling often draws faces", self.plan("--model", "real")[1])
        with mock.patch.object(enhance, "rebuild_problem", lambda: "no files"):
            self.assertNotIn("Rebuild under", self.plan()[1])

    def test_brightness_follows_what_is_cleaned(self):
        """Dark video is lifted as after a full clean-up, but not when the user keeps its grain."""
        made, real = [], enhance.tone_plan
        rng = np.random.default_rng(5)
        write(self.src, [(scene(i, w=320, h=180) * 0.6 + rng.normal(0, 26, (180, 320, 3))).clip(0, 255).astype(np.uint8) for i in range(24)])
        with mock.patch.object(enhance, "rebuild_problem", lambda: None), \
             mock.patch.object(enhance, "tone_plan", lambda a, cleaned=False, *b, **k: made.append(cleaned) or real(a, cleaned, *b, **k)):
            for options, want in ((("--model", "rebuild"), True), (("--model", "rebuild", "--cleanup", "off"), False)):
                made.clear(); self.plan(*options)
                self.assertEqual(made[-1], want)

    def test_missing_files_and_small_macs(self):
        with mock.patch.object(enhance, "REBUILD_WEIGHTS", self.root / "none"):
            code, said = self.run_main("--model", "rebuild", "--out", str(self.root / "o.mp4"))
        self.assertTrue(code)
        self.assertIn("Rebuild needs its AI files", said)
        self.assertFalse((self.root / "o.mp4").exists())
        (self.root / "w").mkdir()
        for n in ("wan.safetensors", "flash.safetensors"):
            (self.root / "w" / n).touch()
        with mock.patch.object(enhance, "REBUILD_WEIGHTS", self.root / "w"), mock.patch.object(enhance.subprocess, "check_output", lambda *a, **k: b"17179869184"):
            self.assertIn("This one has 16 GB", enhance.rebuild_problem())

    def test_never_in_an_evidence_copy(self):
        plan, said = self.plan("--model", "rebuild", "--evidence")
        self.assertIsNone(plan["ai_model"])


@unittest.skipUnless(READY, "needs the Rebuild files and a Mac with 24 GB")
class Export(unittest.TestCase):
    def test_export_stop_and_resume(self):
        """Two scenes in short parts: right order and colours, and the same frames after a stop."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, frames = root / "small.mp4", [scene(i) for i in range(28)] + [scene(i, 1) for i in range(20)]
            write(src, frames)
            made = {}
            for name in ("whole", "stopped"):
                out = root / f"{name}.mp4"
                cmd = [sys.executable, str(ROOT / "enhance.py"), "--model", "rebuild", "--res", "720", "--no-color", "--chunk-seconds", "1", "--out", str(out), str(src)]
                if name == "stopped":
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                    for line in p.stdout:
                        if "part 2/" in line:
                            time.sleep(1)
                            os.killpg(p.pid, signal.SIGINT)
                            break
                    p.communicate(timeout=60)
                    self.assertFalse(out.exists())
                run = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-500:])
                self.assertIn("rebuilt by AI", run.stdout)
                if name == "stopped":
                    self.assertIn("Reused verified part 1", run.stdout)
                made[name] = read(out)
            whole, real = made["whole"], np.stack(frames).astype(float)
            self.assertEqual(whole.shape, real.shape)
            self.assertLess(abs(whole - real).mean((1, 2, 3)).max(), 9)
            self.assertLess(abs(whole.mean((1, 2)) - real.mean((1, 2))).max(), 3)
            self.assertLess(abs(whole - made["stopped"]).max(), 1)

    @unittest.skipUnless(NEWS.is_file() and enhance.CODEFORMER.is_dir(), "needs a video with a face and the face model")
    def test_faces_get_half_from_the_face_repair(self):
        """From the right frame, also in later parts, which bring key frames from before them: no further from the real face."""
        def news(path, start=0):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", "30", "-vf", "fps=15,scale=640:360",
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
        with tempfile.TemporaryDirectory() as tmp:
            root, real = Path(tmp), news(NEWS, 12)
            src, rng = root / "small.mp4", np.random.default_rng(2)
            damage = lambda f: cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.4), (320, 180), interpolation=cv2.INTER_AREA) + \
                cv2.GaussianBlur(rng.normal(0, 1, (180, 320)).astype(np.float32), (0, 0), .6)[..., None] * 20
            write(src, [damage(f).clip(0, 255).astype(np.uint8) for f in real], 15)
            made = []
            for more in ([], ["--faces"]):
                out = root / f"out{len(more)}.mp4"
                run = subprocess.run([sys.executable, str(ROOT / "enhance.py"), "--model", "rebuild", "--scale", "2", "--fps", "keep", "--no-color",
                                      "--chunk-seconds", "1", *more, "--out", str(out), str(src)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-500:])
                made.append(news(out))
            self.assertRegex(run.stdout, r"faces repaired in (2[5-9]|30) of 30 frames")
            find = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            x, y, w, h = max(find.detectMultiScale(cv2.cvtColor(real[0], cv2.COLOR_RGB2GRAY), 1.1, 5), key=lambda b: b[2])
            soft = lambda f: cv2.GaussianBlur(f[y:y + h, x:x + w].astype(np.float32), (0, 0), 1)
            alone, both = ([float(((soft(a) - soft(b)) ** 2).mean()) for a, b in zip(m, real)] for m in made)
            print("face error, Rebuild alone and with face repair, by part:", *(f"{np.mean(alone[i:i + 15]):.0f} {np.mean(both[i:i + 15]):.0f}" for i in (0, 15)))
            for i in (0, 15):
                self.assertLess(np.mean(both[i:i + 15]), 1.05 * np.mean(alone[i:i + 15]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
