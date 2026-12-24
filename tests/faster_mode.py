"""Check the optional Faster mode without rendering a movie: when it applies, its order of work and its failures."""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import faster


def job(**changes):
    plan = dict(src_size=[1280, 720], out_size=[1920, 1080], ai_model="realesrgan-x2plus", ai_scale=2,
                analysis={"bits": 8}, cleanup={"strength": 1.0})
    plan.update(changes)
    return plan


ARGS = argparse.Namespace(ai_mix=1.0, ai_free=False)


def good(path):
    return {faster.WEIGHTS_X4: faster.X4_DIGEST, faster.LIGHT: faster.LIGHT_DIGEST}.get(path) or faster.DIGESTS[path]


class Suitable(unittest.TestCase):
    def setUp(self):
        # The rules don't depend on the helper, which the installer doesn't download
        if not faster.HELPER.exists():
            stand_in = mock.patch.object(faster, "HELPER", Path(sys.executable))
            stand_in.start()
            self.addCleanup(stand_in.stop)

    def test_supported(self):
        for strength in (1.0, 0.6):
            self.assertIsNone(faster.unsuitable(job(cleanup={"strength": strength}), ARGS, True, good))

    def test_other_sizes_and_the_4x_upscaler(self):
        for change in (dict(src_size=[720, 1280]), dict(out_size=[2560, 1440]), dict(src_size=[960, 540]),
                       dict(src_size=[640, 360], ai_model="realesrgan-x4plus", ai_scale=4),
                       dict(src_size=[854, 480], ai_model="realesrgan-x4plus", ai_scale=4),
                       dict(src_size=[720, 576], ai_model="realesrgan-x4plus", ai_scale=4)):
            self.assertIsNone(faster.unsuitable(job(**change), ARGS, True, good), change)
        self.assertEqual(faster.layout(job(src_size=[854, 480], ai_model="realesrgan-x4plus", ai_scale=4))[1:],
                         (faster.WEIGHTS_X4, 480, 854))
        self.assertEqual(faster.model_path(2, 360, 640), faster.MODEL)
        self.assertNotEqual(faster.model_path(4, 360, 640), faster.MODEL)

    def test_everything_else_uses_the_standard_path(self):
        for change in (dict(src_size=[1920, 1080]), dict(src_size=[1281, 720]), dict(src_size=[200, 120], ai_model="realesrgan-x4plus", ai_scale=4),
                       dict(src_size=[1280, 720], ai_model="realesrgan-x4plus", ai_scale=4),
                       dict(ai_model="realbasicvsr", ai_scale=4), dict(ai_model="realesrgan-x4plus-anime", ai_scale=4),
                       dict(ai_model=None), dict(analysis={"bits": 10}), dict(cleanup={"strength": 0}), dict(cleanup=None)):
            self.assertIsNotNone(faster.unsuitable(job(**change), ARGS, True, good), change)
        self.assertIsNotNone(faster.unsuitable(job(), ARGS, False, good))
        for args in (argparse.Namespace(ai_mix=0.7, ai_free=False), argparse.Namespace(ai_mix=1.0, ai_free=True)):
            self.assertIsNotNone(faster.unsuitable(job(), args, True, good))

    def test_odd_sizes_are_named(self):
        self.assertIn("size", faster.unsuitable(job(src_size=[1279, 720]), ARGS, True, good))
        self.assertIn("settings", faster.unsuitable(job(ai_model="realesrgan-x4plus-anime"), ARGS, True, good))

    def test_job_begun_before_keeps_the_old_rule(self):
        small = job(src_size=[640, 360], ai_model="realesrgan-x4plus", ai_scale=4)
        self.assertIsNone(faster.unsuitable(small, ARGS, True, good))
        self.assertIsNotNone(faster.unsuitable(small, ARGS, True, good, sizes=False))
        self.assertIsNone(faster.unsuitable(job(), ARGS, True, good, sizes=False))

    def test_both_chips(self):
        # 1080p and video without noise removal, on a Mac with matrix units
        hd = job(src_size=[1920, 1080], out_size=[3840, 2160])
        for gb, fits in ((24, True), (16, False), (0, False)):
            with mock.patch.object(faster, "memory", lambda: gb):
                self.assertEqual(faster.unsuitable(hd, ARGS, True, good, both=True) is None, fits, gb)
                for plain in (job(cleanup={"strength": 0}), job(cleanup=None)):
                    self.assertIsNone(faster.unsuitable(plain, ARGS, True, good, both=True))
        with mock.patch.object(faster, "memory", lambda: 64):
            for change in (dict(src_size=[2560, 1440]), dict(src_size=[3840, 2160]),
                           dict(src_size=[1920, 1080], ai_model="realesrgan-x4plus", ai_scale=4)):
                self.assertIn("size", faster.unsuitable(job(**change), ARGS, True, good, both=True))
            self.assertIn("8-bit", faster.unsuitable(job(analysis={"bits": 10}), ARGS, True, good, both=True))
        self.assertEqual(set(faster.SHARE), {(scale, clean) for scale in (2, 4) for clean in (True, False)})

    def test_lighter_upscaler(self):
        # Works at the video's own size, so also for odd sizes and 1280x720 made 4x
        for change in ({}, dict(src_size=[1279, 719]), dict(src_size=[1280, 720], ai_model="realesrgan-x4plus", ai_scale=4),
                       dict(src_size=[640, 360], ai_model="realesrgan-x4plus", ai_scale=4)):
            self.assertIsNone(faster.unsuitable(job(**change), ARGS, True, good, light=True), change)
        w, h = job()["src_size"]
        self.assertEqual(faster.layout(job(), light=True), (2, faster.LIGHT, h, w))
        for gb, fits in ((24, True), (16, False)):
            with mock.patch.object(faster, "memory", lambda: gb):
                hd = job(src_size=[1920, 1080], out_size=[3840, 2160])
                self.assertEqual(faster.unsuitable(hd, ARGS, True, good, both=True, light=True) is None, fits, gb)
        for change in (dict(src_size=[2560, 1440]), dict(src_size=[200, 120]), dict(analysis={"bits": 10}),
                       dict(ai_model="realbasicvsr", ai_scale=4), dict(ai_model=None)):
            self.assertIsNotNone(faster.unsuitable(job(**change), ARGS, True, good, light=True), change)
        self.assertIn("damaged", faster.unsuitable(job(), ARGS, True, lambda p: "wrong" if p == faster.LIGHT else good(p), light=True))
        self.assertIsNone(faster.unsuitable(job(), ARGS, True, lambda p: "wrong" if p == faster.LIGHT else good(p)))
        self.assertEqual(set(faster.LIGHT_SHARE), {True, "half", False})

    @unittest.skipUnless(faster.LIGHT.exists(), "needs the lighter upscaler")
    def test_when_the_lighter_upscaler_is_used(self):
        on = argparse.Namespace(faster=True, ai_4x=False)
        self.assertTrue(enhance.light_upscale(job(), on))
        self.assertTrue(enhance.light_upscale(job(analysis={"bits": 10}, src_size=[3840, 2160]), on))
        for args in (argparse.Namespace(ai_4x=False), argparse.Namespace(faster=False, ai_4x=False), argparse.Namespace(faster=True, ai_4x=True)):
            self.assertFalse(enhance.light_upscale(job(), args))
        for model in (None, "realbasicvsr", "realesrgan-x4plus-anime"):
            self.assertFalse(enhance.light_upscale(job(ai_model=model), on))
        self.assertFalse(enhance.light_upscale(job(worn_full=True), on))        # heavy grain: the full one, up to 0.2 dB closer
        self.assertTrue(enhance.light_upscale(job(worn=True), on))              # a job begun before 1.30 goes on as it was
        for wrong in (Path("/nowhere"), Path(__file__)):        # missing or damaged: the larger upscaler
            with mock.patch.object(enhance, "LIGHT_WEIGHTS", wrong):
                self.assertFalse(enhance.light_upscale(job(), on))

    def test_damaged_or_missing_files(self):
        self.assertIn("damaged", faster.unsuitable(job(), ARGS, True, lambda p: "wrong"))
        x4 = job(src_size=[640, 360], ai_model="realesrgan-x4plus", ai_scale=4)
        self.assertIn("damaged", faster.unsuitable(x4, ARGS, True, lambda p: "wrong" if p == faster.WEIGHTS_X4 else good(p)))
        self.assertIsNone(faster.unsuitable(job(), ARGS, True, lambda p: "wrong" if p == faster.WEIGHTS_X4 else good(p)))
        with mock.patch.object(faster, "HELPER", Path("/nowhere")):
            self.assertIn("missing", faster.unsuitable(job(), ARGS, True, good))

    @unittest.skipUnless(faster.HELPER.exists(), "needs the Faster files")
    def test_installed_files_match(self):
        self.assertIsNone(faster.unsuitable(job(), ARGS, True, enhance.digest))


class Options(unittest.TestCase):
    def test_off_leaves_saved_jobs_unchanged(self):
        self.assertNotIn("faster", vars(enhance.parse_args(["a.mp4"])))
        self.assertTrue(enhance.parse_args(["--faster", "a.mp4"]).faster)

    def test_not_with_evidence(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            enhance.parse_args(["--faster", "--evidence", "a.mp4"])


class Upscaler:
    """Records the order of work and the thread each step ran on."""

    def __init__(self, fail=None):
        self.steps, self.fail = [], fail

    def note(self, name, n):
        self.steps.append((name, n, threading.current_thread() is threading.main_thread()))
        if self.fail == (name, n):
            raise RuntimeError("test")

    def begin(self, bgr):
        self.note("begin", int(bgr[0, 0, 0]))
        return bgr, bgr

    def middle(self, x):
        self.note("middle", int(x[0, 0, 0]))
        return x

    def alone(self, bgr):
        self.note("alone", int(bgr[0, 0, 0]))
        return bgr

    def finish(self, features, middle):
        self.note("finish", int(middle[0, 0, 0]))
        return middle


class Order(unittest.TestCase):
    def run_frames(self, upscaler, frames=range(4), share=0):
        saved = []
        with mock.patch.object(faster, "save", lambda a, b, target, size, free: (self.assertEqual(free, 0.5), saved.append((int(a[0, 0, 0]), int(b[0, 0, 0]), target.name)))):
            p = faster.Pipeline(upscaler, Path("up"), share=share, free=0.5)
            try:
                for n in frames:
                    p.submit(f"clean/{n}.png", np.full((2, 2, 3), n, np.uint8))
            finally:
                p.close()
        return saved

    def test_frames_stay_matched_and_metal_stays_on_one_thread(self):
        u = Upscaler()
        self.assertEqual(self.run_frames(u), [(n, n, f"{n}.png") for n in range(4)])
        self.assertTrue(all(main == (name != "middle") for name, _, main in u.steps))

    def test_graphics_chip_takes_its_share(self):
        for share, own in ((1 / 4, [4, 8, 12]), (3 / 8, [3, 6, 8, 11, 14])):
            u = Upscaler()
            saved = self.run_frames(u, range(1, 16), share)
            self.assertEqual(sorted(saved), [(n, n, f"{n}.png") for n in range(1, 16)])
            self.assertEqual([n for name, n, _ in u.steps if name == "alone"], own)
            self.assertEqual([n for name, n, _ in u.steps if name == "middle"], [n for n in range(1, 16) if n not in own])
            self.assertTrue(all(main == (name != "middle") for name, _, main in u.steps))
        for fail in (("alone", 3), ("middle", 4), ("finish", 5)):
            with self.assertRaises(RuntimeError):
                self.run_frames(Upscaler(fail), range(1, 9), 3 / 8)

    def test_errors_are_not_hidden(self):
        for fail in (("begin", 2), ("middle", 3), ("finish", 3)):
            with self.assertRaises(RuntimeError):
                self.run_frames(Upscaler(fail))


class Fallback(unittest.TestCase):
    def test_failed_part_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            (root / "in/1.png").touch()

            class Images:
                def run(self, stage, argv, log, outdir, n):
                    assert stage == "faster"
                    (root / "up/1.png").touch()
                    return False
            with mock.patch.object(enhance, "LOG", root / "log.txt"):
                plan = dict(job(), tone=None)
                self.assertFalse(enhance.restore(root / "in", root / "clean", plan, None, Images(), up=root / "up"))
            self.assertFalse((root / "up").exists() or (root / "clean").exists())

    def test_model_that_cannot_be_made_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "in").mkdir()
            (root / "in/1.png").touch()

            class Images:
                def run(self, *a):
                    raise AssertionError("must not run")
            with mock.patch.object(enhance, "LOG", root / "log.txt"), \
                    mock.patch.object(faster, "prepare", side_effect=RuntimeError("no room")):
                self.assertFalse(enhance.restore(root / "in", root / "clean", dict(job(), tone=None), None, Images(), up=root / "up"))
            self.assertFalse((root / "up").exists() or (root / "clean").exists())


@unittest.skipUnless(faster.MODEL.exists() and faster.WEIGHTS_X4.exists(), "needs the Faster files")
class Variants(unittest.TestCase):
    """Neural Engine copies for other sizes and the 4x upscaler, made from the installed model."""

    def test_same_weights_give_the_same_file(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "x2.mlmodelc"
            with mock.patch.object(faster, "WEIGHTS_X4", faster.WEIGHTS):
                faster.make_variant(4, faster.WEIGHTS, 360, 640, dest)     # x2 numbers through the 4x route
            self.assertEqual((dest / "weights/weight.bin").read_bytes(), (faster.MODEL / "weights/weight.bin").read_bytes())
            self.assertEqual((dest / "model.mil").read_text(), (faster.MODEL / "model.mil").read_text())

    def test_damaged_copy_is_made_again(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(faster, "SIZES", Path(d)):
            plan = job(src_size=[192, 128], ai_model="realesrgan-x4plus", ai_scale=4)
            with mock.patch.object(faster, "layout", return_value=(4, faster.WEIGHTS_X4, 128, 192)):
                path, shape = faster.prepare(plan)
                self.assertEqual(shape, (1, 64, 128, 192))
                self.assertTrue(faster.variant_ok(path))
                self.assertIn("128, 192]", (path / "model.mil").read_text())
                blob = bytearray((path / "weights/weight.bin").read_bytes())
                blob[5000] ^= 1
                (path / "weights/weight.bin").write_bytes(bytes(blob))
                self.assertFalse(faster.variant_ok(path))
                self.assertEqual(faster.prepare(plan)[0], path)
                self.assertTrue(faster.variant_ok(path))

    def test_only_the_latest_copies_are_kept(self):
        import os
        import time
        with tempfile.TemporaryDirectory() as d, mock.patch.object(faster, "SIZES", Path(d)):
            now = time.time()
            for i in range(9):
                p = Path(d) / f"x4-{200 + i}x320.mlmodelc"
                p.mkdir()
                (p / "made.json").write_text("{}")
                os.utime(p / "made.json", (now - 100 * i, now - 100 * i))
            stale = Path(d) / "x2-180x320.mlmodelc.part"
            stale.mkdir()
            os.utime(stale, (now - 7200, now - 7200))
            fresh = Path(d) / "x2-190x320.mlmodelc.part"
            fresh.mkdir()
            oldest = Path(d) / "x4-208x320.mlmodelc"
            faster.prune(oldest)
            left = sorted(p.name for p in Path(d).iterdir())
            self.assertIn(oldest.name, left)         # the one in use stays
            self.assertNotIn(stale.name, left)
            self.assertIn(fresh.name, left)           # may still be being written
            self.assertEqual(len([n for n in left if n.endswith(".mlmodelc")]), faster.KEEP_SIZES)
            self.assertIn("x4-200x320.mlmodelc", left)
            self.assertNotIn("x4-207x320.mlmodelc", left)

    @unittest.skipUnless(sys.platform == "darwin", "needs the Neural Engine")
    def test_4x_on_the_neural_engine_matches_the_graphics_chip(self):
        import torch
        from esr_arch import load_x4plus
        if not torch.backends.mps.is_available():
            self.skipTest("needs the graphics chip")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x4.mlmodelc"
            faster.make_variant(4, faster.WEIGHTS_X4, 128, 192, path)
            up = faster.SplitUpscaler(4, faster.WEIGHTS_X4, path, (1, 64, 128, 192), units=True)
            units = up.units
            self.assertEqual(units is not None, enhance.matrix_units())
            try:
                y, x = np.mgrid[0:128, 0:192]
                frame = np.stack([(x * 2.6) % 256, (y * 3.9) % 256, ((x + y) * 1.7) % 256], -1).astype(np.uint8)
                features, start = up.begin(frame)
                middle = up.middle(start)
                made = [up.finish(features, middle)]
                if units:
                    made.append(up.alone(frame))
                    up.units = None
                    made.append(up.finish(features, middle))        # the way before 1.10
            finally:
                up.middle.proc.kill()
            net = load_x4plus(str(faster.WEIGHTS_X4), scale=4).to("mps").half()
            with torch.no_grad():
                t = torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1))).float().div(255)
                ref = net(t.unsqueeze(0).to("mps").half()).float().clamp(0, 1)[0].cpu().numpy()
            ref = np.rint(ref * 255).astype(np.uint8)[::-1].transpose(1, 2, 0)
            for got in made:
                self.assertEqual(got.shape, (512, 768, 3))
                diff = np.abs(got.astype(int) - ref)
                self.assertLess(diff.mean(), 0.5)
                self.assertLessEqual(diff.max(), 12)



@unittest.skipUnless(faster.LIGHT.exists(), "needs the lighter upscaler")
class Light(unittest.TestCase):
    """The lighter upscaler against the published network, on every chip."""

    @classmethod
    def setUpClass(cls):
        import torch
        from restore_arch import SRVGGNetCompact
        y, x = np.mgrid[0:130, 0:194]
        cls.frame = np.stack([(x * 2.6) % 256, (y * 3.9) % 256, ((x + y) * 1.7) % 256], -1).astype(np.uint8)
        net = SRVGGNetCompact(num_conv=32, upscale=4)
        net.load_state_dict(torch.load(faster.LIGHT, map_location="cpu", weights_only=True)["params"])
        cls.x = torch.from_numpy(np.ascontiguousarray(cls.frame[:, :, ::-1].transpose(2, 0, 1))).float().div(255)[None]
        with torch.no_grad():
            big = net.eval()(cls.x)
        cls.reference = {4: big, 2: torch.nn.functional.avg_pool2d(big, 2)}

    def close(self, got, scale, limit=3):
        want = np.rint(self.reference[scale][0].clamp(0, 1).numpy() * 255)[::-1].transpose(1, 2, 0)
        self.assertEqual(got.shape, want.shape)
        diff = np.abs(got.astype(int) - want)
        self.assertLess(diff.mean(), 0.2)
        self.assertLessEqual(diff.max(), limit)

    def test_processor_makes_the_published_picture(self):
        import torch
        import esr_arch
        for scale in (2, 4):
            with torch.no_grad():
                got = esr_arch.load_light(faster.LIGHT, scale)(self.x)
            self.assertLess(float((got - self.reference[scale]).abs().max()), 1e-4)

    @unittest.skipUnless(sys.platform == "darwin", "needs a Mac")
    def test_graphics_chip_and_tiles(self):
        import cv2
        import torch
        import upscale_esr
        if not torch.backends.mps.is_available():
            self.skipTest("needs the graphics chip")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "in").mkdir()
            cv2.imwrite(f"{d}/in/00000001.png", self.frame)
            for scale in (2, 4):
                for name, more in (("usual", []), ("units", ["--units"]), ("tiles", ["--units", "--tile", "80"])):
                    upscale_esr.main([f"{d}/in", f"{d}/{name}{scale}", "--weights", str(faster.LIGHT), "--light", "--scale",
                                      str(scale), "--device", "mps", "--require-gpu", *more], {})
                    self.close(cv2.imread(f"{d}/{name}{scale}/00000001.png"), scale)

    @unittest.skipUnless(faster.MODEL.exists(), "needs the Faster files")
    def test_strips_only_at_measured_sizes(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(faster, "SIZES", Path(d)):
            def convolutions(w, h, units):
                path, _ = faster.prepare(job(src_size=[w, h]), True, units)
                return (path / "model.mil").read_text().count(" = conv(")
            self.assertEqual(convolutions(1280, 720, True), 32 * 8)
            self.assertEqual(convolutions(1280, 720, False), 32)        # older chips
            self.assertEqual(convolutions(640, 360, True), 32)          # macOS needed 100 seconds for this one

    @unittest.skipUnless(sys.platform == "darwin" and faster.HELPER.exists() and faster.MODEL.exists() and enhance.matrix_units(),
                         "needs the Neural Engine of an M5 or later")
    def test_strips_give_the_same_numbers(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(faster, "SIZES", Path(d)):
            made = []
            for units in (False, True):
                model, shape = faster.prepare(job(), True, units)
                x = (np.random.default_rng(1).standard_normal(shape, np.float32) * 0.5).astype(np.float16)
                engine = faster.NeuralEngine(model, shape)
                try:
                    made.append(engine(x))
                finally:
                    engine.proc.kill()
            np.testing.assert_array_equal(*made)

    @unittest.skipUnless(sys.platform == "darwin" and faster.HELPER.exists() and faster.MODEL.exists(), "needs the Neural Engine")
    def test_neural_engine(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(faster, "SIZES", Path(d)):
            for scale in (2, 4):
                model, shape = faster.prepare(job(src_size=[194, 130], ai_model=f"realesrgan-x{scale}plus", ai_scale=scale), True)
                self.assertTrue(faster.variant_ok(model))
                self.assertFalse(list(Path(d).glob("*.part")))
                up = faster.LightUpscaler(scale, model, shape, units=True)
                self.assertEqual(up.units is not None, enhance.matrix_units())
                try:
                    x, start = up.begin(self.frame)
                    self.close(up.finish(x, up.middle(start)), scale)
                    if up.units:
                        self.close(up.alone(self.frame), scale)
                finally:
                    up.middle.proc.kill()


@unittest.skipUnless(sys.platform == "darwin" and faster.unsuitable(
    job(src_size=[320, 180], out_size=[1280, 720], ai_model="realesrgan-x4plus", ai_scale=4), ARGS, True,
    enhance.digest) is None, "needs the Neural Engine and the Faster files")
class SmallVideo(unittest.TestCase):
    """A 320x180 video made 1280x720: the 4x upscaler with its middle on the Neural Engine. The lighter
    upscaler's file is missing here, so this is also what happens then."""
    light = False

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=8:d=4", "-vf",
                        "noise=alls=12:allf=t,format=yuv420p", "-c:v", "libx264", str(self.src)], check=True)
        # Its own tools folder, so the copy made for this size isn't left in the real one
        tools = self.root / "tools"
        (tools / "faster").mkdir(parents=True)
        for item in faster.TOOLS.iterdir():
            if item.name not in ("faster", "upscale"):
                (tools / item.name).symlink_to(item)
        (tools / "upscale").mkdir()
        for item in (faster.WEIGHTS_X4, *([faster.LIGHT] if self.light else [])):
            (tools / "upscale" / item.name).symlink_to(item)
        for item in ("neural", "body.mlmodelc"):
            (tools / "faster" / item).symlink_to(faster.TOOLS / "faster" / item)
        self.env = dict(os.environ, ENHANCE_TOOLS=str(tools))

    def run_engine(self, out, *extra, stop_after=None):
        cmd = [sys.executable, enhance.__file__, "--cleanup", "light", "--res", "720", "--fps", "keep",
               "--chunk-seconds", "1", *extra, "--out", str(out), str(self.src)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=self.env)
        text = ""
        for line in p.stdout:
            text += line
            if stop_after and stop_after in line:
                p.send_signal(2)
        p.wait()
        return p.returncode, text

    def test_faster_matches_and_resumes(self):
        code, text = self.run_engine(self.root / "standard.mp4")
        self.assertEqual(code, 0, text[-3000:])
        code, text = self.run_engine(self.root / "whole.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertIn("realesrgan-x4plus", (self.root / "whole.summary.txt").read_text())
        self.assertIn("with the Neural Engine", (self.root / "whole.summary.txt").read_text())
        self.assertTrue((self.root / "tools/faster/sizes/x4-180x320.mlmodelc/made.json").exists())
        psnr = subprocess.run(["ffmpeg", "-i", str(self.root / "whole.mp4"), "-i", str(self.root / "standard.mp4"),
                               "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
        self.assertGreater(float(psnr.split("average:")[1].split()[0]), 40)
        # Stopped and continued: the same file as without the stop
        code, text = self.run_engine(self.root / "c.mp4", "--faster", stop_after="part 3/4")
        self.assertEqual(code, 130, text[-3000:])
        code, text = self.run_engine(self.root / "c.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # A job begun before this version doesn't switch to the Neural Engine halfway
        code, text = self.run_engine(self.root / "b.mp4", "--faster", stop_after="part 2/4")
        self.assertEqual(code, 130, text[-3000:])
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"])
        del state["faster_sizes"]
        (work / "state.json").write_text(json.dumps(state))
        code, text = self.run_engine(self.root / "b.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertNotIn("Neural Engine", (self.root / "b.summary.txt").read_text())

    @unittest.skipUnless(enhance.matrix_units(), "needs an M5 or later")
    def test_without_noise_removal(self):
        def off(name, *extra, **stop):
            code, text = self.run_engine(self.root / name, "--cleanup", "off", *extra, **stop)
            self.assertEqual(code, 130 if stop else 0, text[-3000:])
            return text if stop else (self.root / name).with_suffix(".summary.txt").read_text()
        off("standard.mp4")
        self.assertIn("with the Neural Engine", off("whole.mp4", "--faster"))
        psnr = subprocess.run(["ffmpeg", "-i", str(self.root / "whole.mp4"), "-i", str(self.root / "standard.mp4"),
                               "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
        self.assertGreater(float(psnr.split("average:")[1].split()[0]), 40)
        off("c.mp4", "--faster", stop_after="part 3/4")
        off("c.mp4", "--faster")
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # Begun before this version: carries on with the graphics chip alone
        off("b.mp4", "--faster", stop_after="part 2/4")
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"] and state["both_chips"])
        del state["both_chips"]
        (work / "state.json").write_text(json.dumps(state))
        self.assertNotIn("Neural Engine", off("b.mp4", "--faster"))
        # The Neural Engine fails: the graphics chip does the rest
        helper = self.root / "tools/faster/neural"
        helper.unlink()
        helper.write_text("#!/bin/sh\nexit 1\n")
        helper.chmod(0o755)
        digests = {k: v for k, v in faster.DIGESTS.items() if k != faster.HELPER}
        self.assertEqual(digests, faster.DIGESTS)       # the helper itself isn't checked, so this gets as far as running it
        self.assertNotIn("Neural Engine", off("d.mp4", "--faster"))
        self.assertIn("Done:", (self.root / "d.summary.txt").read_text())


@unittest.skipUnless(faster.LIGHT.exists(), "needs the lighter upscaler")
class SmallVideoLight(SmallVideo):
    """The same video with the lighter upscaler."""
    light = True

    def psnr(self, a, b):
        text = subprocess.run(["ffmpeg", "-i", str(self.root / a), "-i", str(self.root / b), "-lavfi", "psnr", "-f", "null", "-"],
                              capture_output=True, text=True).stderr
        return float(text.split("average:")[1].split()[0])

    def export(self, name, *extra, stop_after=None):
        code, text = self.run_engine(self.root / name, *extra, stop_after=stop_after)
        self.assertEqual(code, 130 if stop_after else 0, text[-3000:])
        return text if stop_after else (self.root / name).with_suffix(".summary.txt").read_text()

    def begun_before(self, name, *extra):
        """Stop after the first part, then remove what 1.13 saves about its upscaler."""
        self.export(name, "--faster", *extra, stop_after="part 2/4")
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"] and state["light"])
        del state["light"]
        (work / "state.json").write_text(json.dumps(state))
        return self.export(name, "--faster", *extra)

    def test_faster_matches_and_resumes(self):
        self.assertIn("realesrgan-x4plus", self.export("standard.mp4"))         # normal exports keep the larger one
        report = self.export("whole.mp4", "--faster")
        self.assertIn("realesr-general-x4v3", report)
        self.assertIn("with the Neural Engine", report)
        self.assertTrue((self.root / "tools/faster/sizes/light-180x320.mlmodelc/made.json").exists())
        self.assertGreater(self.psnr("whole.mp4", "standard.mp4"), 26)          # other small details, the same video
        self.export("c.mp4", "--faster", stop_after="part 3/4")
        self.export("c.mp4", "--faster")
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        report = self.begun_before("b.mp4")
        self.assertIn("realesrgan-x4plus", report)
        self.assertNotIn("general", report)

    @unittest.skipUnless(enhance.matrix_units(), "needs an M5 or later")
    def test_without_noise_removal(self):
        off = ("--cleanup", "off")
        self.export("whole.mp4", "--faster", *off)
        self.export("c.mp4", "--faster", *off, stop_after="part 3/4")
        self.export("c.mp4", "--faster", *off)
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # The Neural Engine fails: the graphics chip carries on with the same network, so the look stays
        helper = self.root / "tools/faster/neural"
        helper.unlink()
        helper.write_text("#!/bin/sh\nexit 1\n")
        helper.chmod(0o755)
        report = self.export("d.mp4", "--faster", *off)
        self.assertIn("realesr-general-x4v3", report)
        self.assertNotIn("Neural Engine", report)
        self.assertGreater(self.psnr("d.mp4", "whole.mp4"), 45)

    def test_video_the_neural_engine_cannot_take(self):
        """10-bit video goes through the graphics chip alone, also with the lighter network."""
        deep = self.root / "deep.mov"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.src), "-t", "1", "-pix_fmt", "yuv422p10le", "-c:v", "prores_ks",
                        str(deep)], check=True)
        self.src = deep
        report = self.export("e.mp4", "--faster", "--cleanup", "off")
        self.assertIn("realesr-general-x4v3", report)
        self.assertNotIn("Neural Engine", report)


if __name__ == "__main__":
    unittest.main()
