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
        # Stopped and continued in this version: the same file as without the stop
        code, text = self.run_engine(self.root / "c.mp4", "--faster", stop_after="part 3/4")
        self.assertEqual(code, 130, text[-3000:])
        code, text = self.run_engine(self.root / "c.mp4", "--faster")
        self.assertEqual(code, 0, text[-3000:])
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())


if __name__ == "__main__":
    unittest.main()
