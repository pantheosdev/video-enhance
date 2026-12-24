"""Faces in brightened dark video came out orange when the camera had darkened the shadows itself, which makes all
colours stronger. A lower setting for every video turned others grey, so the faces themselves are measured."""
import subprocess, sys, tempfile, unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import face_colour

PHOTO = E.CODEFORMER / "inputs" / "whole_imgs" / "02.png"
WEIGHTS = E.CODEFORMER / "weights" / "facelib" / "detection_Resnet50_Final.pth"
LIFT = {"mid_before": 0.08, "mid_after": 0.32, "sat": 1.0}


class Choice(unittest.TestCase):
    def ease(self, answer, phases=None):
        plan = {"analysis": {"matrix": "bt709", "range": "tv", "video_index": 0}, "notes": [], "src_size": (64, 36), "tone": dict(LIFT), "tone_phases": phases}
        result = mock.Mock(stdout=answer) if isinstance(answer, bytes) else None
        with mock.patch.object(E, "grab_frames", return_value=[np.zeros((36, 64, 3), np.uint8)] * 3), mock.patch.object(E, "log"), \
                mock.patch.object(E.Path, "is_file", return_value=True), \
                mock.patch.object(E.subprocess, "run", return_value=result, side_effect=None if result else answer):
            E.ease_colours(plan, "x", Namespace(), {"start": 0.0, "dur": 4.0})
        return plan

    def test_only_what_no_skin_has_is_eased(self):
        plan = self.ease(b"faces [0.8, 0.82, 0.78]\n")
        self.assertAlmostEqual(plan["tone"]["sat"], 0.65 / 0.8, delta=0.002)
        self.assertEqual(len(plan["notes"]), 1)
        for answer in (b"faces [0.5, 0.6, 0.66]\n", b"faces []\n", b"faces [0.9]\n"):
            self.assertEqual(self.ease(answer)["tone"], LIFT, answer)

    def test_never_grey(self):
        self.assertGreaterEqual(self.ease(b"faces [1.9, 2.0, 2.1]\n")["tone"]["sat"], 0.6)

    def test_the_export_goes_on_when_it_fails(self):
        for answer in (b"something else\n", subprocess.TimeoutExpired("x", 1), OSError("gone")):
            self.assertEqual(self.ease(answer)["tone"], LIFT)

    def test_dark_parts_only(self):
        parts = [{"t0": -1e9, "t1": 2.0, "tone": None}, {"t0": 2.0, "t1": 1e9, "tone": dict(LIFT)}]
        plan = self.ease(b"faces [0.8, 0.8, 0.8]\n", parts)
        self.assertIsNone(plan["tone_phases"][0]["tone"])
        self.assertLess(plan["tone_phases"][1]["tone"]["sat"], 0.85)


@unittest.skipUnless(PHOTO.is_file() and WEIGHTS.is_file(), "needs CodeFormer's pictures and face finder")
class Export(unittest.TestCase):
    def test_faces_at_night_are_less_orange(self):
        real = cv2.resize(cv2.imread(str(PHOTO)), (640, 336), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            data = b"".join((np.clip(real ** 1.8 * 0.45 * 255 + rng.normal(0, 5, real.shape), 0, 255)).astype(np.uint8).tobytes() for _ in range(8))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x336", "-r", "8", "-i", "-",
                            "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", f"{d}/a.mp4"], input=data, check=True)
            p = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--model", "lanczos", "--scale", "2", "--fps", "keep",
                                "--out", f"{d}/b.mp4", f"{d}/a.mp4"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-500:])
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", f"{d}/b.mp4", "-frames:v", "1", "-vf", "scale=640:336", "-f", "rawvideo",
                                  "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        got = np.frombuffer(raw, np.uint8).reshape(336, 640, 3).astype(np.float32) / 255
        much = lambda im: face_colour.strength(np, cv2, im[108:138, 222:264])
        print(f"colour of the face: real {much(real[..., ::-1]):.2f}, export {much(got):.2f}")
        self.assertIn("colours eased", p.stdout)
        self.assertLess(much(got), 0.75)        # 0.81 before, 0.49 in the real picture


if __name__ == "__main__":
    unittest.main()
