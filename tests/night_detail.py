"""Large night video took few bits, which was read as damage: the full clean-up then wiped grass, hair and hands that
were really there, and brightening showed it. Checked against the same pictures before they were darkened."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import enhance as E

CLIPS = Path("/Applications/iMovie.app/Contents/Resources")
N = 8


def read(path, w, h, start=0, rate=None):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-map", "0:v:0", "-vf", (f"fps={rate}," if rate else "") + f"scale={w}:{h}",
                          "-frames:v", str(N), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


class Rule(unittest.TestCase):
    def test_which_video_it_is_for(self):
        night = {"l_mid": .11, "noise": .4, "block": 1.3, "bpp": .07, "grain": .3, "codec": "h264"}
        for change, size, want in (({}, (1920, 1080), "light"), ({"bpp": .02, "block": 2.0}, (1280, 720), "light"), ({"block": 2.6}, (1280, 720), "full"),
                                   ({"noise": 1.5}, (1280, 720), "full"), ({"grain": 4.0}, (1280, 720), "full"), ({}, (640, 360), "light"), ({"bpp": .04}, (640, 360), "full"),
                                   # leaves and gravel are no noise, but real noise measures as grain in the dark too
                                   ({"noise": 1.8, "dark_grain": .1}, (1920, 1080), "light"), ({"noise": 1.8, "dark_grain": 1.1}, (1920, 1080), "full"),
                                   ({"noise": 1.8, "dark_grain": .1}, (640, 360), "full"),
                                   ({"l_mid": .45, "noise": .4, "bpp": .1}, (1920, 1080), "off")):
            self.assertEqual(E.automatic_cleanup({**night, **change}, *size, lifted=False)[1], want, (change, size))

    def test_faint_things_that_move_leave_no_trail(self):
        """Night flicker is blended away where nothing moves. Something barely brighter than the dark must not go with it."""
        import combine
        rng, clean = np.random.default_rng(3), []
        for i in range(9):
            y = np.full((180, 320), 24, np.float32) + 6 * np.sin(np.arange(320, dtype=np.float32) / 40)
            y[60:120, 40 + 6 * i:64 + 6 * i] += 5                # 5 of 255 levels
            clean.append(cv2.GaussianBlur(y, (0, 0), 1))
        noisy = [y + cv2.GaussianBlur(rng.normal(0, 1.2, y.shape), (0, 0), .8).astype(np.float32) for y in clean]
        grey = np.full((90, 160), 128, np.float32)
        made = [p[0] for p in combine.stream(iter([[y, grey, grey] for y in noisy]), None, 0.3, True)]
        off = lambda film, part: float(np.sqrt(np.mean([(a[part(i)] - c[part(i)]) ** 2 for i, (a, c) in enumerate(zip(film, clean)) if 2 <= i < 7])))
        mover = lambda i: np.s_[55:125, 20 + 6 * i:84 + 6 * i]
        self.assertLess(off(made, mover), off(noisy, mover) * 1.02)                      # no worse than left alone
        self.assertLess(off(made, lambda i: np.s_[:, 200:]), off(noisy, lambda i: np.s_[:, 200:]) * .75)      # and calmer beside it


@unittest.skipUnless((CLIPS / "Newscast.mov").is_file(), "needs real video")
class Night(unittest.TestCase):
    def test_closer_and_just_as_bright(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        d = Path(folder.name)
        a, b, c, e = (read(CLIPS / f"{n}.mov", 640, 360, t, 30) for n, t in (("Newscast", 5), ("News", 6), ("PhotoAlbum", 4), ("Travel", 5)))
        real = np.concatenate([np.concatenate([a, b], 2), np.concatenate([c, e], 2)], 1)      # sharp to the pixel at 1280x720
        rng, dark = np.random.default_rng(5), []
        for f in real:
            x = (f / 255.0) ** 2.2 * .05
            x = cv2.GaussianBlur((rng.poisson(x * 5000) / 5000 + rng.normal(0, .0016, x.shape)).astype(np.float32), (0, 0), .6)
            dark.append((np.clip(x, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8))
        src = d / "night.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "23",
                        "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in dark), check=True)
        got = {}
        for name, options in (("auto", []), ("full", ["--cleanup", "full"])):
            out = d / f"{name}.mp4"
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--overwrite", "--res", "720", "--fps", "keep", "--faster", *options,
                                "--out", str(out), str(src)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
            film, close = read(out, 1280, 720).astype(np.float32), []
            for x, y in zip(film, real.astype(np.float32)):
                x, y = x[..., 1], y[..., 1]
                blur = lambda p: cv2.GaussianBlur(p, (0, 0), 24)
                m, n = blur(x), blur(y)                  # light and contrast matched, so that only the detail counts
                z = (x - m) * np.clip(blur((x - m) * (y - n)) / (blur((x - m) ** 2) + 4), .3, 3) + n
                close.append(10 * np.log10(65025 / ((z - y) ** 2).mean()))
            got[name] = float(np.mean(close)), float(film.mean())
        print("night at 720p: full %.2f dB, automatic %.2f dB, light %.0f and %.0f" % (got["full"][0], got["auto"][0], got["full"][1], got["auto"][1]), end=" ")
        self.assertGreater(got["auto"][0], got["full"][0] + .15)
        self.assertLess(abs(got["auto"][1] - got["full"][1]), 2)


    def test_no_specks_where_it_is_plain(self):
        """Squeezing hides the noise of dim video from the measurement. The light clean-up left it, and brightening showed it."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        d, rng, dark = Path(folder.name), np.random.default_rng(4), []
        a, b, c, e = (read(CLIPS / f"{n}.mov", 640, 360, t, 30) for n, t in (("Newscast", 5), ("News", 6), ("PhotoAlbum", 4), ("Travel", 5)))
        real = np.concatenate([np.concatenate([a, b], 2), np.concatenate([c, e], 2)], 1)
        real = real.copy()
        real[:, :, :640] = [cv2.GaussianBlur(f, (0, 0), 14)[:, :640] for f in real]          # plain on the left, detail on the right
        for f in real:
            x = ((f / 255.0) ** 2.2 * .07).astype(np.float32)
            x += rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(.0036 ** 2 + .0009 * x)
            dark.append((np.clip(x, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8))
        src = d / "dim.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "26",
                        "-pix_fmt", "yuv420p", str(src)], input=b"".join(f.tobytes() for f in dark), check=True)
        rough = lambda p: np.sqrt(np.maximum(cv2.blur((p - cv2.GaussianBlur(p, (0, 0), 2.5)) ** 2, (16, 16)), 0))
        got = {}
        for name, options in (("auto", []), ("light", ["--cleanup", "light", "--combine"])):
            out = d / f"{name}.mp4"
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--overwrite", "--res", "720", "--fps", "keep", "--faster", *options,
                                "--out", str(out), str(src)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
            left = []
            for x in read(out, 1280, 720).astype(np.float32):
                left.append(rough(x[..., 1])[40:320, 40:600].mean())
            got[name] = float(np.mean(left))
            if name == "light" or "own network" not in r.stdout:
                self.assertIn("(light", r.stdout)           # it is this kind of dark video
        print("specks in plain places: light %.2f, automatic %.2f" % (got["light"], got["auto"]), end=" ")
        self.assertLess(got["auto"], got["light"] * .8)


if __name__ == "__main__":
    unittest.main()
