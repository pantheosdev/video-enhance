"""Face repair with DicFace, which sees five frames of a face at once, and the second try on the processor."""
import os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E

CLIP = Path("/Applications/iMovie.app/Contents/Resources/Newscast.mov")
DICFACE = getattr(E, "DICFACE", E.TOOLS / "DicFace" / "bfr_100k.pth")
N = 12


def read(path, w, h, start=0):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", str(N), "-vf",
                          f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def repair(folder, frames, *options):
    """face_repair.py on its own: enlarged frames in, the ones it changed out."""
    src, out = Path(folder) / "in", Path(folder) / "out"
    src.mkdir(); out.mkdir()
    for i, f in enumerate(frames):
        cv2.imwrite(str(src / f"{i + 1:08d}.png"), f)
    run = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "face_repair.py"), str(src), "--codeformer-dir", str(E.CODEFORMER),
                          "--src-scale", "2", "--output", str(out), *map(str, options)], capture_output=True, text=True)
    return run, {int(p.stem) - 1: cv2.imread(str(p)) for p in out.glob("*.png")}


@unittest.skipUnless(CLIP.is_file() and E.CODEFORMER.is_dir(), "needs a video with a face and the models")
class FiveFaces(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); self.dir = Path(folder.name)

    def damaged(self):
        real, rng = read(CLIP, 640, 360, 5), np.random.default_rng(2)
        worn = []
        for f in real:
            x = cv2.resize(cv2.GaussianBlur(f, (0, 0), 2.2), (320, 180), interpolation=cv2.INTER_AREA) + rng.normal(0, 3, (180, 320, 3))
            worn.append(cv2.resize(np.clip(x, 0, 255).astype(np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC))
        return real, worn

    def test_the_processor_can_take_over(self):
        real, worn = self.damaged()
        run, got = repair(self.dir, worn[:2], "--device", "cpu", "--min-track", "1")
        self.assertEqual(run.returncode, 0, run.stderr[-600:])      # "Input type (MPSFloatType) and weight type" before
        self.assertEqual(len(got), 2)

    @unittest.skipUnless(DICFACE.is_file(), "needs DicFace")
    def test_closer_to_the_real_face_than_codeformer(self):
        real, worn = self.damaged()
        score = {}
        for name, extra in (("one", ()), ("five", ("--dicface", DICFACE)), ("again", ("--dicface", DICFACE))):
            folder = self.dir / name; folder.mkdir()
            run, got = repair(folder, worn, "--worn", "--half", *extra)
            self.assertEqual(run.returncode, 0, run.stderr[-600:])
            self.assertGreaterEqual(len(got), N - 2)
            score[name] = got
        both = sorted(set(score["one"]) & set(score["five"]))
        where = {i: np.abs(score["one"][i].astype(int) - worn[i]).max(-1) > 4 for i in both}
        loss = {k: np.mean([((score[k][i].astype(float) - real[i]) ** 2)[where[i]].mean() for i in both]) for k in ("one", "five")}
        print({k: round(float(v), 1) for k, v in loss.items()})
        self.assertLess(loss["five"], loss["one"] * 0.95)       # 244 against 267
        self.assertTrue(all((score["five"][i] == score["again"][i]).all() for i in score["five"]), "the same video must give the same faces")

    @unittest.skipUnless(DICFACE.is_file(), "needs DicFace")
    def test_a_short_run_and_the_same_faces_again(self):
        import torch, face_repair as F, dicface
        here = os.getcwd()
        try:
            os.chdir(E.CODEFORMER); F.load_codeformer(str(E.CODEFORMER))
        finally:
            os.chdir(here)
        net = dicface.load(DICFACE)
        faces = [torch.rand(3, 512, 512) * 2 - 1 for _ in range(2)]
        a, b = (dicface.repair(net, faces, .5, False) for _ in range(2))
        self.assertEqual([x.shape for x in a], [(3, 512, 512)] * 2)
        self.assertTrue(all((x == y).all() for x, y in zip(a, b)))


class Choice(unittest.TestCase):
    def test_codeformer_without_the_file_or_with_a_broken_one(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(E, "DICFACE", Path(folder) / "none.pth"):
                self.assertFalse(E.five_frames({"ai_model": "x4plus"}))
            broken = Path(folder) / "half.pth"; broken.write_bytes(b"x" * 100)
            with mock.patch.object(E, "DICFACE", broken):
                self.assertFalse(E.five_frames({"ai_model": "x4plus"}))


if __name__ == "__main__":
    unittest.main()
