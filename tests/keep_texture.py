"""Even grain in well-lit video: the full clean-up wiped fine detail along with it. Part of the grain now stays
where there is texture. Checked against the same pictures before the grain was added."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import restore as R

CLIP = Path("/Applications/iMovie.app/Contents/Resources/Newscast.mov")
N = 8


def read(path, w, h, start=0):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", str(N), "-vf",
                          f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


class Mix(unittest.TestCase):
    def test_smooth_places_stay_clean_and_texture_gets_part_back(self):
        rng = np.random.default_rng(1)
        clean = np.full((360, 640, 3), 0.5, np.float32)
        clean[:, 400:] += np.where(np.arange(240) // 2 % 2, 0.1, -0.1)[None, :, None].astype(np.float32)
        noisy = clean + rng.normal(0, 0.05, clean.shape).astype(np.float32)
        got = R.keep_texture(np, cv2, noisy, clean, 0.4)
        self.assertLess(float(np.abs(got - clean)[:, :340].max()), 0.002)
        np.testing.assert_allclose(got[:, 460:], (clean + 0.4 * (noisy - clean))[:, 460:], atol=1e-4)
        self.assertEqual(got.dtype, np.float32)
        same = R.keep_texture(np, cv2, clean, clean, 0.4)            # nothing taken away: nothing to give back
        np.testing.assert_allclose(same, clean, atol=1e-6)


@unittest.skipUnless(CLIP.is_file() and E.SCUNET_WEIGHTS.exists(), "needs a real video and the models")
class Exports(unittest.TestCase):
    def video(self, grain, crf, light=1.0, w=320, h=180):
        real, rng = read(CLIP, 2 * w, 2 * h, 5), np.random.default_rng(3)
        small = [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) * light for f in real]
        frames = [np.clip(f + cv2.GaussianBlur(rng.normal(0, grain, f.shape).astype(np.float32), (0, 0), .5), 0, 255).astype(np.uint8) for f in small]
        src = Path(self.dir) / f"v{grain}_{crf}_{light}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "15", "-i", "-",
                        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in frames), check=True)
        return real, src

    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.dir = t.name

    def export(self, src, *options):
        out = Path(self.dir) / "out.mp4"
        run = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--overwrite", "--scale", "2", "--fps", "keep", *options,
                              "--out", str(out), str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])
        return read(out, 1280, 720)

    def test_grainy_video_comes_closer_to_the_real_picture(self):
        real, src = self.video(20, 18, w=640, h=360)
        db = lambda got: float(np.mean([10 * np.log10(65025 / np.mean((a.astype(np.float32) - b) ** 2)) for a, b in zip(got, real)]))
        for mode in ([], ["--faster"]):
            before, now = db(self.export(src, "--model", "real", "--cleanup", "full", *mode)), db(self.export(src, "--model", "real", *mode))    # full: as before
            print(f"\n{mode or 'normal'}: {before:.2f} -> {now:.2f} dB", end=" ")
            self.assertGreater(now, before + 0.05)

    def plan(self, src, *options):
        """The share that stays, as the engine plans it."""
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import enhance as E; keep = E.build_plan\n"
                "def told(*a, **k):\n    p = keep(*a, **k); print('PLAN', json.dumps([p.get('texture'), p['worn']])); return p\n"
                "E.build_plan = told; sys.argv = ['enhance.py'] + sys.argv[2:]; E.main()")
        run = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(ROOT), "--dry-run", "--scale", "2", *options, str(src)],
                             capture_output=True, text=True)
        line = [l for l in run.stdout.splitlines() if l.startswith("PLAN")]
        self.assertTrue(line, run.stdout[-1500:] + run.stderr[-1500:])
        return json.loads(line[-1][5:])

    def test_only_even_grain_with_bits_to_spare(self):
        _, even = self.video(20, 18)
        self.assertEqual(self.plan(even), [E.TEXTURE, True])
        for option in (["--cleanup", "full"], ["--cleanup", "light"], ["--cleanup", "off"]):
            self.assertIsNone(self.plan(even, *option)[0], option)
        _, squeezed = self.video(20, 32)            # compression ate the grain, as in old film and tape
        self.assertIsNone(self.plan(squeezed)[0])
        _, dark = self.video(12, 18, 0.2)           # brightened after: what stays would be lifted with it
        self.assertIsNone(self.plan(dark)[0])


if __name__ == "__main__":
    unittest.main()
