"""Faster mode's half-precision face model: the codebook lookup, the saved choice and a real face."""
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import face_repair
import faster

LESSON = Path("/Library/Application Support/GarageBand/Learn to Play/Basic Lessons/Guitar Lesson 1.mwand/Media/GuitarLesson1_All2.mov")
CODEFORMER = Path(enhance.CODEFORMER)
WEIGHTS = CODEFORMER / "weights" / "CodeFormer" / "codeformer.pth"
try:
    import torch
    GPU = torch.backends.mps.is_available()
except ImportError:
    GPU = False


class Codebook(unittest.TestCase):
    def test_same_numbers_at_full_precision(self):
        import torch
        registry, _, _ = face_repair.load_codeformer(str(CODEFORMER))
        from basicsr.archs.vqgan_arch import VectorQuantizer
        torch.manual_seed(1)
        q = VectorQuantizer(1024, 256, 0.25)
        idx = torch.randint(0, 1024, (2, 256, 1))
        want = q.get_codebook_feat(idx, [2, 16, 16, 256])
        got = face_repair.codebook_feat(q, idx, [2, 16, 16, 256])
        self.assertTrue(torch.equal(want, got))
        q.half()
        self.assertEqual(face_repair.codebook_feat(q, idx, [2, 16, 16, 256]).dtype, torch.float16)

    def test_broken_half_result_is_redone_at_full_precision(self):
        import torch

        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor([0.5]))

            def forward(self, x, w, adain):
                y = x * self.gain
                return (y * float("nan") if x.dtype == torch.float16 else y,)
        net = Fake().half()
        x = torch.full((1, 3, 4, 4), 0.25)
        out = face_repair.face_model(torch, np, net, x, 0.7, True)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.allclose(out, 0.125))
        self.assertEqual(net.gain.dtype, torch.float16)
        self.assertTrue(np.allclose(face_repair.face_model(torch, np, Fake(), x, 0.7, False), 0.125))

    def test_option(self):
        out = subprocess.run([sys.executable, face_repair.__file__, "--help"], capture_output=True, text=True).stdout
        self.assertIn("--half", out)


PARSER = CODEFORMER / "weights" / "facelib" / "parsing_parsenet.pth"


@unittest.skipUnless(PARSER.exists(), "needs the face parser")
class Paste(unittest.TestCase):
    """The engine's own paste gives exactly CodeFormer's frames, only sooner."""

    @classmethod
    def setUpClass(cls):
        import copy
        import torch
        cls.copy, cls.torch = copy, torch
        _, helper_cls, _ = face_repair.load_codeformer(str(CODEFORMER))
        old = os.getcwd()
        os.chdir(CODEFORMER)
        try:
            cls.helper = helper_cls(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                    save_ext="png", use_parse=True, device=torch.device("cpu"))
        finally:
            os.chdir(old)

    def frame_with_faces(self, rng, placements):
        import cv2
        h = self.helper
        h.clean_all()
        y, x = np.mgrid[0:1080, 0:1920]
        img = np.stack([(x * 0.13) % 256, (y * 0.21) % 256, ((x + y) * 0.07) % 256], -1).astype(np.uint8)
        h.read_image(img)
        for cx, cy, size, angle in placements:
            face = cv2.GaussianBlur((rng.random((512, 512, 3)) * 255).astype(np.uint8), (0, 0), 6)
            cv2.circle(face, (256, 256), 180, (90, 120, 200), -1)
            cv2.circle(face, (190, 220), 20, (20, 20, 20), -1)
            cv2.circle(face, (320, 220), 20, (20, 20, 20), -1)
            s = size / 512
            m = cv2.getRotationMatrix2D((256, 256), angle, s)
            m[:, 2] += (cx - 256, cy - 256)
            h.add_restored_face(face, face)
            h.inverse_affine_matrices.append(m)
            h.affine_matrices.append(cv2.invertAffineTransform(m))
        return h

    def test_same_frames_as_codeformer(self):
        rng = np.random.default_rng(5)
        cases = [[], [(960, 540, 300, 0)], [(400, 300, 180, 17), (1500, 700, 420, -25)],
                 [(100, 20, 260, 40)], [(1850, 1060, 350, -60)], [(960, 540, 1300, 5)], [(700, 900, 90, 3)]]
        for placements in cases:
            h = self.frame_with_faces(rng, placements)
            snapshot = self.copy.copy(h)
            snapshot.inverse_affine_matrices = [m.copy() for m in h.inverse_affine_matrices]
            want = snapshot.paste_faces_to_input_image()
            got = face_repair.paste_faces(h, np, __import__("cv2"), self.torch)
            self.assertTrue(np.array_equal(want, got), placements)

    def test_other_cases_use_codeformer(self):
        h = self.frame_with_faces(np.random.default_rng(1), [(960, 540, 300, 0)])
        h.upscale_factor = 2
        try:
            with unittest.mock.patch.object(type(h), "paste_faces_to_input_image", return_value="theirs"):
                self.assertEqual(face_repair.paste_faces(h, np, __import__("cv2"), self.torch), "theirs")
        finally:
            h.upscale_factor = 1


@unittest.skipUnless(GPU and WEIGHTS.exists(), "needs the graphics chip and the face model")
class Model(unittest.TestCase):
    def test_half_precision_is_close(self):
        import torch
        registry, _, _ = face_repair.load_codeformer(str(CODEFORMER))
        net = registry.get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                         connect_list=["32", "64", "128", "256"])
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["params_ema"])
        net = net.to("mps").eval()
        y, x = np.mgrid[0:512, 0:512] / 512.0
        face = np.stack([0.6 + 0.2 * np.sin(6 * x), 0.5 + 0.2 * np.cos(5 * y), 0.45 + 0.1 * x * y], 0)
        face[:, 180:220, 150:220] = 0.1         # eyes and a mouth, roughly
        face[:, 180:220, 290:360] = 0.1
        face[:, 350:380, 200:310] = 0.3
        t = torch.from_numpy(face).float().unsqueeze(0).mul(2).sub(1).to("mps")
        with torch.inference_mode():
            full = net(t, w=0.7, adain=True)[0].float().clamp(-1, 1).cpu()
            net.half()
            net.quantize.get_codebook_feat = types.MethodType(face_repair.codebook_feat, net.quantize)
            half = net(t.half(), w=0.7, adain=True)[0].float().clamp(-1, 1).cpu()
        diff = (half - full).abs() * 127.5
        self.assertLess(float(diff.mean()), 1.0)
        self.assertLess(float((diff > 16).float().mean()), 0.002)

    def test_half_parser_is_close(self):
        import torch
        _, helper_cls, _ = face_repair.load_codeformer(str(CODEFORMER))
        old = os.getcwd()
        os.chdir(CODEFORMER)
        try:
            helper = helper_cls(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                save_ext="png", use_parse=True, device=torch.device("mps"))
        finally:
            os.chdir(old)
        face_repair.configure_face_parser(helper, torch.device("mps"), torch)
        y, x = np.mgrid[0:512, 0:512] / 512.0
        t = torch.from_numpy(np.stack([np.sin(7 * x), np.cos(4 * y), x * y - 0.5], 0)).float().unsqueeze(0).to("mps")
        with torch.no_grad():
            full = helper.face_parse(t)[0].argmax(dim=1).cpu()
            half_net = face_repair.half_parser(torch, helper.face_parse)
            out = half_net(t)[0]
            self.assertEqual(out.dtype, torch.float32)
            half = out.argmax(dim=1).cpu()
        self.assertGreater(float((full == half).float().mean()), 0.99)


@unittest.skipUnless(GPU and WEIGHTS.exists() and faster.HELPER.exists(), "needs the Neural Engine helper")
class Neural(unittest.TestCase):
    """The networks written for the Neural Engine, and sharing the faces of a part."""

    @classmethod
    def setUpClass(cls):
        import cv2
        import torch
        rng = np.random.default_rng(3)
        y, x = np.mgrid[0:512, 0:512].astype(np.float32)
        face = np.full((512, 512, 3), (95, 120, 150), np.uint8)
        cv2.ellipse(face, (256, 270), (150, 200), 0, 0, 360, (130, 165, 215), -1, cv2.LINE_AA)
        for cx in (193, 319):
            cv2.ellipse(face, (cx, 240), (28, 13), 0, 0, 360, (235, 240, 240), -1, cv2.LINE_AA)
            cv2.circle(face, (cx, 240), 11, (50, 40, 35), -1, cv2.LINE_AA)
            cv2.ellipse(face, (cx, 205), (38, 8), 0, 180, 360, (45, 55, 70), 6, cv2.LINE_AA)
        cv2.ellipse(face, (256, 375), (48, 16), 0, 0, 360, (85, 80, 180), -1, cv2.LINE_AA)
        cv2.line(face, (250, 250), (243, 318), (100, 130, 180), 5, cv2.LINE_AA)
        light = 0.75 + 0.35 * x / 512
        cls.face = np.clip(cv2.GaussianBlur(face, (0, 0), 2) * light[..., None] + rng.normal(0, 3, face.shape), 0, 255).astype(np.uint8)
        cls.tensor = torch.from_numpy(cls.face[:, :, ::-1].transpose(2, 0, 1).copy()).float() / 127.5 - 1

    def test_parser(self):
        import neural_faces
        face_repair.load_codeformer(str(CODEFORMER))
        from facelib.parsing import init_parsing_model
        import torch
        old = os.getcwd()
        os.chdir(CODEFORMER)
        try:
            net = init_parsing_model("parsenet", device="cpu")
        finally:
            os.chdir(old)
        with torch.no_grad():
            classes = net(self.tensor[None])[0].argmax(1)[0].numpy()
        want = np.array(face_repair.PARSE_COLOURS)[classes]
        skin = neural_faces.Skin()
        self.addCleanup(skin.close)
        got = skin(self.face)
        self.assertGreater((want > 0).mean(), 0.05)
        self.assertGreater((got == want).mean(), 0.995)

    def test_repair(self):
        import neural_faces
        import torch
        registry, _, _ = face_repair.load_codeformer(str(CODEFORMER))
        net = registry.get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                         connect_list=["32", "64", "128", "256"])
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["params_ema"])
        net = net.to("mps").eval()
        second = neural_faces.Repair(net)
        self.addCleanup(second.close)
        results = []
        for fidelity in (0.7, 1.0):
            with torch.inference_mode():
                want = net(self.tensor[None].to("mps"), w=fidelity, adain=True)[0][0].float().clamp(-1, 1).cpu().numpy()
            got = second(self.tensor.numpy(), fidelity)
            off = np.abs(got - want) * 127.5
            self.assertLess(off.mean(), 2.5)
            self.assertLess((off > 24).mean(), 0.01)
            results.append(got)
        self.assertGreater(np.abs(results[0] - results[1]).mean() * 127.5, 0.05)      # the fidelity arrives

    def test_damaged_model_is_made_again(self):
        import neural_faces
        path = neural_faces.PARSER
        neural_faces.Skin().close()
        with tempfile.TemporaryDirectory() as folder:
            mine = Path(folder) / path.name
            subprocess.run(["cp", "-R", str(path), str(mine)], check=True)
            with open(mine / "weights" / "weight.bin", "r+b") as f:
                f.seek(5000)
                f.write(b"broken")
            with unittest.mock.patch.object(neural_faces, "PARSER", mine):
                self.assertFalse(faster.variant_ok(mine))
                neural_faces.Skin().close()
                self.assertTrue(faster.variant_ok(mine))
            for name in ("model.mil", "coremldata.bin", "weights/weight.bin"):
                self.assertEqual((mine / name).read_bytes(), (path / name).read_bytes(), name)
            self.assertEqual([p.name for p in Path(folder).iterdir()], [path.name])


@unittest.skipUnless(GPU and LESSON.exists() and WEIGHTS.exists(), "needs GarageBand's guitar lesson and the graphics chip")
class Export(unittest.TestCase):
    """A real face: the teacher in GarageBand's guitar lesson, made noisy."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", "60", "-i", str(LESSON), "-t", "4", "-an", "-vf",
                        "crop=640:360:250:0,fps=15,noise=c0s=6:allf=t,format=yuv420p", "-c:v", "libx264", "-crf", "26",
                        str(self.src)], check=True)

    def run_engine(self, out, *extra, stop_after=None):
        cmd = [sys.executable, enhance.__file__, "--faces", "--cleanup", "off", "--res", "720", "--fps", "keep",
               "--chunk-seconds", "1", *extra, "--out", str(out), str(self.src)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = ""
        for line in p.stdout:
            text += line
            if stop_after and stop_after in line:
                p.send_signal(2)
        p.wait()
        return p.returncode, text

    def test_faster_faces_and_one_way_per_job(self):
        code, text = self.run_engine(self.root / "plain.mp4")
        self.assertEqual(code, 0, text[-3000:])
        code, text = self.run_engine(self.root / "whole.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertIn("faces repaired", (self.root / "whole.summary.txt").read_text())
        self.assertNotEqual((self.root / "plain.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # An unfinished job from an older version continues at full precision
        code, text = self.run_engine(self.root / "b.mp4", "--faster", stop_after="part 2/4")
        self.assertEqual(code, 130, text[-3000:])
        work, = self.root.glob(".enhance-*.work")
        log = (work / "log.txt").read_text()
        self.assertIn("--half", log)
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"] and state["face_half"])
        del state["face_half"]
        (work / "state.json").write_text(json.dumps(state))
        code, text = self.run_engine(self.root / "b.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertIn("Reused verified part", text)
        self.assertNotEqual((self.root / "b.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # One begun before 1.12 keeps the graphics chip alone
        code, text = self.run_engine(self.root / "d.mp4", "--faster", stop_after="part 2/4")
        self.assertEqual(code, 130, text[-3000:])
        work, = self.root.glob(".enhance-*.work")
        self.assertIn("--neural", (work / "log.txt").read_text())
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["face_neural"])
        del state["face_neural"]
        (work / "state.json").write_text(json.dumps(state))
        before = (work / "log.txt").read_text().count("--neural")
        code, text = self.run_engine(self.root / "d.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        # Stopped and continued in this version: the same file as without the stop
        code, text = self.run_engine(self.root / "c.mp4", "--faster", stop_after="part 3/4")
        self.assertEqual(code, 130, text[-3000:])
        code, text = self.run_engine(self.root / "c.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())

    @unittest.skipUnless(faster.HELPER.exists(), "needs the Neural Engine helper")
    def test_neural_engine_fails_midway(self):
        import cv2
        import neural_faces
        from contextlib import ExitStack
        frames = self.root / "in"
        frames.mkdir()
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.src), "-frames:v", "24", "-vf", "scale=1280:-2",
                        str(frames / "%08d.png")], check=True)
        made, asked = {}, []

        def go(name):
            (self.root / name).mkdir()
            models = {}
            with ExitStack() as resources, unittest.mock.patch.object(face_repair, "NEURAL_FACES", 5):
                face_repair.repair(resources, [str(frames), "--codeformer-dir", str(CODEFORMER), "--src-scale", "2", "--device",
                                               "mps", "--half", "--neural", "--output", str(self.root / name)], models)
            made[name] = {p.name: cv2.imread(str(p)).astype(int) for p in sorted((self.root / name).glob("*.png"))}
            return models
        models = go("both")
        self.assertTrue(models["second"] and models["helper"].skin)
        models["second"].close()
        models["helper"].skin[0].close()
        usual = neural_faces._Network.run

        def failing(network, pictures):
            asked.append(type(network).__name__)
            if asked.count(asked[-1]) == 3:
                network.engine.proc.kill()
                network.engine.proc.wait()
            return usual(network, pictures)
        with unittest.mock.patch.object(neural_faces._Network, "run", failing):
            models = go("failed")
        self.assertEqual((asked.count("Repair"), asked.count("Skin")), (3, 3))
        self.assertFalse(models["second"] or models["helper"].skin)
        with unittest.mock.patch.object(neural_faces.faster, "HELPER", self.root / "missing"):
            go("absent")
        self.assertGreater(len(made["both"]), 10)
        for name in ("failed", "absent"):
            self.assertEqual(made[name].keys(), made["both"].keys())
            for frame, picture in made["both"].items():
                self.assertLess(np.abs(picture - made[name][frame]).mean(), 0.2, (name, frame))


if __name__ == "__main__":
    unittest.main()
