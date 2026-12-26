"""Faces in grainy video. The repair kept the video's own shapes there, blur and noise included, and barely
touched faces of the size old video has. Checked against the same faces before they were damaged."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E

CLIP = Path("/Applications/iMovie.app/Contents/Resources/Newscast.mov")
N = 8


def read(path, w, h, start=0):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", str(N), "-vf",
                          f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


@unittest.skipUnless(CLIP.is_file() and E.SCUNET_WEIGHTS.exists() and E.CODEFORMER.is_dir(), "needs a video with a face and the models")
class WornFaces(unittest.TestCase):
    def export(self, folder, frames, name):
        h, w = frames[0].shape[:2]
        src, out = Path(folder) / f"{name}.mp4", Path(folder) / f"{name}_out.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "15", "-i", "-",
                        "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in frames), check=True)
        run = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--faces", "--scale", "2", "--fps", "keep", "--keep-temp",
                              "--out", str(out), str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])
        self.log = "".join(p.read_text(errors="replace") for p in Path(folder).glob(".enhance-*/log.txt"))
        return run.stdout, read(out, 640, 360)

    def test_a_grainy_face_comes_back_closer_and_sharper(self):
        real, rng = read(CLIP, 640, 360, 5), np.random.default_rng(2)
        small = [cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.4), (320, 180), interpolation=cv2.INTER_AREA) for f in real]
        grain = lambda: cv2.GaussianBlur(rng.normal(0, 1, (180, 320)).astype(np.float32), (0, 0), .6)[..., None] * 20
        said, got = self.export(self.dir, [np.clip(f + grain(), 0, 255).astype(np.uint8) for f in small], "worn")
        match, amount = self.compare(got, real)
        print(f"match {match:.3f} amount {amount:.2f}")
        self.assertGreater(match, 0.74)       # 0.731 and 0.75 before
        self.assertGreater(amount, 0.78)
        self.assertIn("fidelity 0.8, smaller faces too in grainy video" if E.DICFACE.is_file() else "fidelity 0.5, stronger for grainy video", said)
        # The repair starts from the cleaned picture enlarged plainly, not from the upscaler's
        self.assertIn("--from-anchor", self.log)

    def test_a_clean_face_is_repaired_as_before(self):
        real = read(CLIP, 640, 360, 5)
        said, _ = self.export(self.dir, [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in real], "clean")
        self.assertNotIn("grainy video", said)

    def test_a_higher_fidelity_keeps_the_videos_own_shapes(self):
        from argparse import Namespace
        from unittest import mock
        for fidelity, wanted in ((0.8, True), (0.6, True), (1.0, False)):
            with mock.patch.object(E, "run", side_effect=RuntimeError) as run, mock.patch.object(E, "log") as log:
                folder = Path(self.dir) / f"{fidelity}" / "frames"
                folder.mkdir(parents=True)
                try:
                    E.faces(folder, Namespace(face_fidelity=fidelity), Path(self.dir), 1.0, worn=True, worn_plain=True, anchor=folder)
                except BaseException:
                    pass
            self.assertEqual("--worn" in log.call_args_list[0].args[0], wanted, fidelity)
            self.assertEqual("--from-anchor" in log.call_args_list[0].args[0], wanted, fidelity)

    def compare(self, got, real):
        y, x = slice(100, 195), slice(258, 342)        # eyes, nose and mouth
        m, a = [], []
        for g, r in zip(got[2:], real[2:]):
            p, q = [(lambda z: cv2.GaussianBlur(z, (0, 0), .8) - cv2.GaussianBlur(z, (0, 0), 3))(f.astype(np.float32).mean(2))[y, x] for f in (g, r)]
            m.append((p * q).sum() / np.sqrt((p * p).sum() * (q * q).sum()))
            a.append(p.std() / q.std())
        return float(np.mean(m)), float(np.mean(a))

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = t.name


class OnlySeen(unittest.TestCase):
    """In brightened night video the repair drew hairs across foreheads that weren't there."""

    def test_drawn_hairs_go_and_the_eyes_stay(self):
        import face_repair as F
        video = np.full((512, 512, 3), 120, np.uint8)
        for x in (193, 319):
            cv2.circle(video, (x, 242), 14, (60, 60, 60), -1)
        video = cv2.GaussianBlur(video, (0, 0), 9)
        drawn = video.copy()
        for i in range(5):
            cv2.line(drawn, (150 + 30 * i, 90), (230 + 30 * i, 150), (70, 70, 70), 2, cv2.LINE_AA)     # hairs
        for x in (193, 319):
            cv2.circle(drawn, (x, 242), 14, (40, 40, 40), -1)                                          # sharp eyes
            cv2.circle(drawn, (x + 4, 238), 3, (230, 230, 230), -1)
        got = F.only_seen(cv2, np, video, drawn)
        change = lambda im, y0, y1, x0, x1: float(np.abs(im[y0:y1, x0:x1].astype(float) - cv2.GaussianBlur(im, (0, 0), 5)[y0:y1, x0:x1]).mean())
        self.assertLess(change(got, 90, 150, 170, 340), 0.4 * change(drawn, 90, 150, 170, 340))
        self.assertGreater(change(got, 228, 256, 179, 207), 0.9 * change(drawn, 228, 256, 179, 207))

    def test_only_when_much_brightened(self):
        lift = lambda a, b: {"mid_before": a, "mid_after": b}
        self.assertTrue(E.much_lifted({"tone": lift(0.08, 0.32)}))
        self.assertTrue(E.much_lifted({"tone": None, "tone_phases": [{"tone": None}, {"tone": lift(0.08, 0.32)}]}))
        for plan in ({}, {"tone": None}, {"tone": lift(0.24, 0.33)}):
            self.assertFalse(E.much_lifted(plan))

if __name__ == "__main__":
    unittest.main()
