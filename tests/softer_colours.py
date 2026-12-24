"""Softer colours (--softer-colors): all colours a third weaker, light and shapes untouched. For night video whose faces
come out too orange, which can't be told from the picture itself."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout


class Softer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.src = f"{cls.dir.name}/a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=0.6", "-vf", "eq=saturation=0.7", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", "-crf", "12", cls.src], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def export(self, *extra, ok=True):
        out = f"{self.dir.name}/b.mp4"
        p = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--overwrite", "--scale", "2", "--fps", "keep", "--model", "lanczos",
                            "--cleanup", "off", *extra, "--out", out, self.src], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if not ok:
            return p
        self.assertEqual(p.returncode, 0, p.stdout[-500:] + p.stderr[-500:])
        raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"], capture_output=True, check=True).stdout, np.uint8)
        return raw.reshape(-1, 3, 360, 640)[3].astype(np.float32), p.stdout

    def test_only_colours_change(self):
        (plain, said), (soft, told) = self.export(), self.export("--softer-colors")
        self.assertIn("softer colours", told)
        self.assertNotIn("softer colours", said)
        self.assertLess(np.abs(plain[0] - soft[0]).mean(), 0.6)
        a, b = plain[1:] - 128, soft[1:] - 128
        self.assertAlmostEqual(float((a * b).sum() / (a * a).sum()), 0.7, delta=0.03)
        self.assertLess(abs(float(b.mean() - 0.7 * a.mean())), 0.5)          # greys stay grey

    def test_not_with_the_original_colours(self):
        for other in ("--no-color", "--evidence"):
            p = self.export("--softer-colors", other, ok=False)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("softer-colors", p.stderr)


if __name__ == "__main__":
    unittest.main()
