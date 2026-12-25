"""Small, grainy video (old film, tape, night): a share of the picture comes from Rebuild (1.32), which brings back eyes,
hair and texture that the clean-up wipes. Checked against the same pictures before they were damaged."""
import json, os, signal, subprocess, sys, tempfile, time, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E
import torch

CLIP = Path("/Applications/iMovie.app/Contents/Resources/Newscast.mov")
READY = E.rebuild_problem() is None and torch.backends.mps.is_available() and CLIP.is_file()


def read(path, w, h, start=0, n=999, rate=15):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-vf", f"fps={rate},scale={w}:{h}:flags=lanczos",
                          "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def db(a, b):
    return float(np.mean([10 * np.log10(65025 / np.mean((x.astype(np.float32) - y) ** 2)) for x, y in zip(a, b)]))


class Mix(unittest.TestCase):
    def test_frames_are_matched_and_blended(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a", Path(t) / "b"
            a.mkdir(); b.mkdir()
            for i in range(1, 4):
                cv2.imwrite(str(a / f"{i:08d}.png"), np.full((8, 8, 3), 40 * i, np.uint8))
            for i in range(1, 6):
                cv2.imwrite(str(b / f"{i:08d}.png"), np.full((8, 8, 3), 20 * i, np.uint8))
            with self.assertRaises(E.Stop):
                E.mix_frames(a, b, 0.5)
            E.mix_frames(a, b, 0.5, pos=[0, 2, 4])          # the video repeats frames 2 and 4
            self.assertEqual([int(cv2.imread(str(f))[0, 0, 0]) for f in E.frame_files(a)], [30, 70, 110])
            self.assertEqual(len(list(a.iterdir())), 3)


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.dir = Path(t.name)

    def video(self, n=12, grain=20, w=320, h=180, name="old", twice=False, bars=0, light=None):
        real, rng = read(CLIP, 2 * w, 2 * h, 5, n), np.random.default_rng(2)
        if twice:           # the camera moves, so that every picture is clearly another one
            real = np.stack([np.roll(real[0], 14 * i, 1) for i in range(n)])
        small = [cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.4), (w, h), interpolation=cv2.INTER_AREA) for f in real]
        spots = lambda: cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .6)[..., None] * grain
        frames = [np.clip(f + spots(), 0, 255).astype(np.uint8) for f in small]
        if light:           # a camera with too little light, and compression that wipes most of its noise
            rng2 = np.random.default_rng(4)
            frames = [(np.clip((f / 255.0) ** 2.2 * light + rng2.normal(0, .0008, f.shape), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8) for f in small]
        if bars:
            for f in frames:
                f[:bars] = f[-bars:] = 0
        if twice:
            frames = [f for f in frames for _ in (0, 1)]
        src = self.dir / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30" if twice else "15", "-i", "-",
                        "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in frames), check=True)
        return real, src

    def command(self, src, out, *options):
        return [sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--scale", "2", "--fps", "keep", "--faster", *options, "--out", str(out), str(src)]

    def export(self, src, *options, name="out", env=None):
        out = self.dir / f"{name}.mp4"
        run = subprocess.run(self.command(src, out, "--overwrite", *options), capture_output=True, text=True, env={**os.environ, **(env or {})})
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])
        return out, run.stdout


@unittest.skipUnless(CLIP.is_file(), "needs a real video")
class Choice(Base):
    def plan(self, src, *options, problem=None):
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import enhance as E; keep = E.build_plan\n"
                f"E.rebuild_problem = lambda: {problem!r}\n"
                "def told(*a, **k):\n    p = keep(*a, **k); print('PLAN', json.dumps([p.get('mix'), p['worn'], p['post_filters']])); return p\n"
                "E.build_plan = told; sys.argv = ['enhance.py'] + sys.argv[2:]; E.main()")
        run = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(ROOT), "--dry-run", "--scale", "2", *options, str(src)], capture_output=True, text=True)
        line = [l for l in run.stdout.splitlines() if l.startswith("PLAN")]
        self.assertTrue(line, run.stdout[-1500:] + run.stderr[-1500:])
        self.assertEqual("% of the picture comes from Rebuild" in run.stdout, json.loads(line[-1][5:])[0] is not None)
        return json.loads(line[-1][5:])

    def test_when_it_is_used(self):
        _, old = self.video()
        mix, worn, post = self.plan(old)
        self.assertEqual((mix, worn), (0.5, True))
        self.assertNotIn("cas=", post)                      # Rebuild's half is crisp already
        for options in (["--model", "real"], ["--model", "fast"], ["--cleanup", "light"], ["--cleanup", "off"], ["--ai-free"], ["--evidence"]):
            self.assertIsNone(self.plan(old, *options)[0], options)
        mix, _, post = self.plan(old, problem="no files")   # not installed, or a Mac with less memory: as before
        self.assertIsNone(mix)
        self.assertIn("cas=", post)
        _, clean = self.video(grain=0, name="clean")
        self.assertIsNone(self.plan(clean)[0])
        _, night = self.video(name="night", light=.05)      # 1.34: its grain is too dark to count, but brightening shows the smears
        mix, worn, _ = self.plan(night, "--cleanup", "auto")
        self.assertEqual((mix, worn), (0.5, False))
        self.assertIsNone(self.plan(night, "--no-color")[0])      # not brightened
        _, dusk = self.video(name="dusk", light=.4)
        self.assertIsNone(self.plan(dusk)[0])
        for grain, light in ((20, None), (0, .05)):         # 1.36: more of a larger video's own detail is real, so a third
            _, wide = self.video(n=6, w=640, h=360, grain=grain, light=light, name="wide")
            self.assertEqual(self.plan(wide)[0], 0.35, light)
        _, large = self.video(n=6, w=1280, h=720, name="large")
        self.assertIsNone(self.plan(large)[0])


@unittest.skipUnless(READY, "needs the Rebuild files and a Mac with 24 GB")
class Exports(Base):
    def test_closer_to_the_real_picture(self):
        real, src = self.video()
        before, now = self.export(src, "--model", "real", name="before"), self.export(src, name="now")
        self.assertIn("50% of the picture from Rebuild", now[1])
        self.assertNotIn("from Rebuild", before[1])
        a, b = (db(read(x[0], 640, 360), real) for x in (before, now))
        print(f"\nold film: {a:.2f} -> {b:.2f} dB", end=" ")
        self.assertGreater(b, a + 0.15)

    def test_night_is_closer_too(self):
        real, src = self.video(name="night", light=.05)
        def fit(film):          # the same light and contrast as the real pictures, so that only the detail counts
            out = []
            for a, b in zip(film, real):
                x, y = (cv2.resize(p, (160, 90), interpolation=cv2.INTER_AREA).astype(float) for p in (a, b))
                out.append(np.clip(np.stack([a[..., k] * (q := np.polyfit(x[..., k].ravel(), y[..., k].ravel(), 1))[0] + q[1] for k in range(3)], -1), 0, 255))
            return out
        w, h = real.shape[2], real.shape[1]
        mixed = db(fit(read(self.export(src, name="mixed")[0], w, h)), real)
        plain = db(fit(read(self.export(src, "--model", "real", name="plain")[0], w, h)), real)
        print(f"night: {plain:.2f} -> {mixed:.2f} dB", end=" ")
        self.assertGreater(mixed, plain + 0.15)

    def test_a_third_is_closer_than_half_at_640(self):
        """1.35 took the full clean-up and half of Rebuild's picture here: further from the real picture than 1.20 was."""
        parts = [read(CLIP.parent / f"{n}.mov", 640, 360, t, 6, 30) for n, t in (("Newscast", 5), ("News", 6), ("PhotoAlbum", 4), ("Travel", 5))]
        real = np.concatenate([np.concatenate(parts[:2], 2), np.concatenate(parts[2:], 2)], 1)       # sharp to the pixel at 1280x720
        rng, dark = np.random.default_rng(5), []
        for f in real:
            x = (cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) / 255.0) ** 2.2 * .05
            x = cv2.GaussianBlur((rng.poisson(x * 5000) / 5000 + rng.normal(0, .0016, x.shape)).astype(np.float32), (0, 0), .6)
            dark.append((np.clip(x, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8))
        src, old, new = (self.dir / f"{n}.mp4" for n in ("small_night", "old", "new"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "23",
                        "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in dark), check=True)
        before = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import enhance as E\n"
                  "E.mix_share = lambda plan: 0.5; E.clean_night = lambda *a: False; E.main()")
        run = subprocess.run([sys.executable, "-W", "ignore", "-c", before, str(ROOT), *self.command(src, old)[4:]], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-1500:])
        self.export(src, name="new")
        got, blur = [], lambda p: cv2.GaussianBlur(p, (0, 0), 24)
        for film in (old, new):
            close = []
            for x, y in zip(read(film, 1280, 720, rate=30).astype(np.float32), real.astype(np.float32)):
                x, y = x[..., 1], y[..., 1]
                m, n = blur(x), blur(y)             # light and contrast matched, so that only the detail counts
                close.append(10 * np.log10(65025 / (((x - m) * np.clip(blur((x - m) * (y - n)) / (blur((x - m) ** 2) + 4), .3, 3) + n - y) ** 2).mean()))
            got.append(float(np.mean(close)))
        print("small night at 640x360: %.2f -> %.2f dB" % tuple(got), end=" ")
        self.assertGreater(got[1], got[0] + .1)

    def test_stop_and_resume_gives_the_same_frames(self):
        _, src = self.video(n=40)
        whole, _ = self.export(src, "--chunk-seconds", "1", name="whole")
        out = self.dir / "stopped.mp4"
        cmd = self.command(src, out, "--chunk-seconds", "1")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        for line in p.stdout:
            if "part 2/" in line:
                time.sleep(4)
                os.killpg(p.pid, signal.SIGINT)
                break
        p.communicate(timeout=60)
        self.assertFalse(out.exists())
        run = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-500:])
        self.assertIn("Reused verified part 1", run.stdout)
        a, b = (read(x, 640, 360).astype(int) for x in (whole, out))
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(len(a), 40)
        self.assertLessEqual(abs(a - b).max(), 1)

    def test_repeated_frames_and_black_bars(self):
        real, src = self.video(n=10, twice=True, name="twice")
        out, said = self.export(src)
        self.assertIn("50% of the picture from Rebuild", said)
        got = read(out, 640, 360, rate=30)
        self.assertEqual(len(got), 20)
        match = [int(np.argmax([db([f], [r]) for r in real])) for f in got]
        self.assertEqual(match, [i for i in range(10) for _ in (0, 1)])
        real, src = self.video(n=10, bars=24, name="bars")
        out, said = self.export(src, name="bars_out")
        got = read(out, 640, 360)
        self.assertIn("50% of the picture from Rebuild", said)
        self.assertLess(got[:, :40].mean(), 3)
        self.assertGreater(db(got[:, 60:300], real[:, 60:300]), 22)


@unittest.skipUnless(CLIP.is_file() and E.SCUNET_WEIGHTS.exists() and sys.platform == "darwin", "needs a real video and the models")
class Failures(Base):
    def test_goes_on_without_it(self):
        """Damaged files or too little memory: the export is finished as before 1.32, and says so."""
        _, src = self.video(n=40)
        tools = self.dir / "tools"
        tools.mkdir()
        for f in E.TOOLS.iterdir():
            if f.name != "rebuild":
                (tools / f.name).symlink_to(f)
        (tools / "rebuild").mkdir()
        for n in ("wan.safetensors", "flash.safetensors"):
            (tools / "rebuild" / n).write_bytes(b"damaged")
        if int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) < E.REBUILD_MEMORY:
            self.skipTest("Rebuild is never used on this Mac")
        out, said = self.export(src, "--chunk-seconds", "1", env={"ENHANCE_TOOLS": str(tools)})
        self.assertEqual(said.count("Going on without its part"), 1)        # once, not for every part
        self.assertNotIn("% of the picture from Rebuild", said.split("Done:")[1])
        self.assertEqual(len(read(out, 640, 360)), 40)
        plain, _ = self.export(src, "--chunk-seconds", "1", "--model", "real", name="plain")
        self.assertTrue(np.array_equal(read(out, 640, 360), read(plain, 640, 360)), "not the same as a normal export: less sharp")

    def test_a_failed_clean_up_does_not_stop_the_export(self):
        """Rebuild's half has a clean-up of its own. When only that failed, the whole export stopped."""
        _, src = self.video(n=30)
        out = self.dir / "mended.mp4"
        run = self.dir / "run.py"
        run.write_text(f"""import sys
sys.path.insert(0, {str(ROOT)!r})
import enhance as E
real, calls = E.restore, []
def restore(i, o, *a, **k):
    if o.name == "mix_clean":
        calls.append(1)
        if len(calls) == 2:
            raise E.Stop("The AI clean-up failed.")
    return real(i, o, *a, **k)
E.restore = restore
sys.exit(E.main(sys.argv[1:]) or 0)
""")
        r = subprocess.run([sys.executable, "-W", "ignore", str(run), "--overwrite", "--scale", "2", "--fps", "keep", "--faster",
                            "--chunk-seconds", "1", "--out", str(out), str(src)], capture_output=True, text=True, env={**os.environ})
        self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
        self.assertEqual(len(read(out, 640, 360)), 30)


if __name__ == "__main__":
    unittest.main()
