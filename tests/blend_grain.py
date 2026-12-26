"""Combining neighbouring frames of video with smeared grain. The noise measure in combine.py hardly saw such grain,
so the frames looked unrelated and were left alone: it did nothing on the video it was made for."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
sys.path.insert(0, str(ROOT))
import combine
import enhance as E

H, W = 240, 320


def scene(i, other=False):
    y, x = np.mgrid[:H, :W].astype(np.float32)
    x = x + 1.5 * i
    p = 120 + 45 * np.sin(x / 9) * np.cos(y / 13) + 25 * np.sin(x / 40)
    if other:
        p = 110 + 60 * np.sign(np.sin(y / 11 + x / 60)) * np.cos(x / 70)
    return p


def grainy(p, rng, sigma=11):
    return np.clip(p + cv2.GaussianBlur(rng.normal(0, 1, p.shape).astype(np.float32), (0, 0), .8) * sigma * 2.4, 0, 255).astype(np.float32)


class Blend(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        flat = [np.full((H // 2, W // 2), 128, np.float32)] * 2
        self.frames = [[grainy(scene(i), rng), *flat] for i in range(7)]
        self.cut = [[grainy(scene(i, True), rng), *flat] for i in range(7)]
        self.grain = E.frame_noise(np, cv2, [f[0] for f in self.frames])[0]

    def off(self, planes, i, other=False):
        return float(np.sqrt(((planes[0] - scene(i, other)) ** 2)[20:-20, 20:-20].mean()))

    def test_smeared_grain_is_averaged_away(self):
        self.assertGreater(self.grain, E.GRAIN_FULL)
        out = list(combine.stream(iter(self.frames), None, self.grain))
        self.assertLess(self.off(out[3], 3), 0.62 * self.off(self.frames[3], 3))

    def test_frames_of_another_shot_stay_out(self):
        out = list(combine.stream(iter(self.frames + self.cut), None, self.grain))
        for i, other in ((6, False), (7, True)):
            source = (self.frames + self.cut)[i]
            at = i - 7 if other else i
            self.assertLess(self.off(out[i], at, other), self.off(source, at, other))

    def test_a_pale_wall_in_the_shot_before(self):
        """It is as bright as the wall in this shot, so only grain seemed to differ. Bent until it fitted that grain, it drew streaks."""
        rng, (y, x) = np.random.default_rng(6), np.mgrid[:H, :W].astype(np.float32)
        flat = [np.full((H // 2, W // 2), 128, np.float32)] * 2
        hand, face = (np.where(np.hypot(x - a, (y - b) * c) < 60, 60, 150).astype(np.float32) for a, b, c in ((90, 190, 1.6), (230, 200, .8)))
        for sigma in (3, 7, 11):
            shots = [combine.Frame([grainy(p, rng, sigma), *flat]) for p in [hand] * 3 + [face] * 3]
            work = combine.Combiner(8.0, dark=True)
            for i, before, after in ((3, shots[1:3], shots[4:6]), (2, shots[3:5], shots[:2])):     # the first of a shot, the last of one
                self.assertTrue(np.array_equal(work.combine(shots[i], before + after)[0], work.combine(shots[i], after)[0]), sigma)
                self.assertFalse(np.array_equal(work.combine(shots[i], after)[0], shots[i].planes[0]))

    def test_nothing_comes_from_beyond_the_edge(self):
        """The last row of the other picture, drawn out, fits a plain wall: it left streaks like hairs at the top."""
        rng, x = np.random.default_rng(8), np.mgrid[:H, :W][1].astype(np.float32)
        flat = [np.full((H // 2, W // 2), 128, np.float32)] * 2
        here, there = (combine.Frame([grainy(120 + 60 * np.sin((x + s) / 9), rng, 3), *flat]) for s in (0, 5))
        work = combine.Combiner(6.0, dark=True)
        work.combine(here, [there])
        way = np.dstack([np.full((H, W), -5, np.float32), np.full((H, W), -40, np.float32)])      # it came down 40 rows
        work.own.flow = mock.Mock(calc=lambda *a: way)
        trust = work.neighbour(here, there)[1]
        self.assertGreater(np.median(trust[60:, 20:]), 0.5)
        self.assertLess(np.median(trust[:36, 20:]), 0.01)

    def test_strong_bending_is_seen(self):
        flow = np.zeros((60, 80, 2), np.float32)
        flow[..., 0] = np.linspace(0, 8, 80)            # a zoom: a tenth of a pixel from one to the next
        self.assertLess(combine.bending(flow).max(), 0.2)
        flow[..., 1] = -np.arange(60)[:, None]          # one line of the other picture, drawn out over all of this one
        self.assertGreater(combine.bending(flow)[10:-10, 10:-10].min(), 0.9)

    def test_a_clean_shot_is_left_alone(self):
        out = list(combine.stream(iter(self.frames + self.cut), None, self.grain, leave=set(range(7, 14))))
        self.assertTrue(all(np.array_equal(p, q) for a, b in zip(out[7:], self.cut) for p, q in zip(a, b)))
        self.assertFalse(np.array_equal(out[3][0], self.frames[3][0]))

    def test_the_same_result_every_time(self):
        a, b = (list(combine.stream(iter(self.frames), None, self.grain)) for _ in range(2))
        self.assertTrue(all(np.array_equal(p, q) for x, y in zip(a, b) for p, q in zip(x, y)))


    def test_things_of_the_same_brightness_are_not_mixed(self):
        """In the dark a red ribbon was as bright as the hair behind it, and was averaged into it as it moved past."""
        rng = np.random.default_rng(5)

        def frame(i):
            u, v = np.full((H // 2, W // 2), 128, np.float32), np.full((H // 2, W // 2), 128, np.float32)
            v[:, 20 + 18 * i:50 + 18 * i] = 150
            y = 24 + 6 * np.sin(np.mgrid[:H, :W][1] / 9)
            return [grainy(y, rng, 1.5)] + [np.clip(c + rng.normal(0, 1, c.shape), 0, 255).astype(np.float32) for c in (u, v)], v
        made = [frame(i) for i in range(7)]
        out = list(combine.stream(iter([m[0] for m in made]), None, 1.6))
        for i in range(2, 5):
            self.assertLess(float(np.abs(out[i][2] - made[i][1]).mean()), 1.0)
            inside = out[i][2][:, 24 + 18 * i:46 + 18 * i]
            self.assertGreater(float(inside.mean()), 148.5)

    def test_grain_is_even_where_nothing_could_be_blended(self):
        """A plain ribbon swept past too fast to follow. It kept all its grain in a picture that was otherwise nearly
        clean, and the clean-up took that for texture and drew cracks on it."""
        rng, made = np.random.default_rng(9), []
        for i in range(5):
            y, at = scene(0), 20 + 60 * i
            y[:, at:at + 50] = 205 - 25 * i          # and its light changes
            made.append([grainy(y, rng), np.full((H // 2, W // 2), 128, np.float32), np.full((H // 2, W // 2), 128, np.float32)])
        out = list(combine.stream(iter(made), None, self.grain))[2][0]
        ribbon, still = (slice(20, -20), slice(150, 180)), (slice(20, -20), slice(205, 310))
        left = [float(np.std((out - cv2.GaussianBlur(out, (0, 0), 2.5))[s] - k * (scene(0) - cv2.GaussianBlur(scene(0), (0, 0), 2.5))[s]))
                for s, k in ((ribbon, 0), (still, 1))]
        self.assertLess(left[0], 1.5 * left[1])
        # and its edge is still an edge
        self.assertGreater(float(out[20:-20, 150:180].mean() - out[20:-20, 128:134].mean()), 0.8 * float(made[2][0][20:-20, 150:180].mean() - made[2][0][20:-20, 128:134].mean()))

    def test_near_copies_do_not_spoil_the_rest(self):
        """Film stored at 30 frames a second: a compressed copy of the same picture fits so well that every real
        neighbour looked wrong beside it, and the grain came and went in a pulse."""
        rng, frames, copies = np.random.default_rng(8), [], []
        for i, f in enumerate(self.frames):
            frames.append(f)
            if i % 3 == 1:
                copies += [len(frames) - 1, len(frames)]
                frames.append([np.clip(p + rng.normal(0, .4, p.shape), 0, 255).astype(np.float32) for p in f])
        out = list(combine.stream(iter(frames), None, self.grain))
        left = [combine.noise_level(o[0]) / combine.noise_level(f[0]) for f, o in zip(frames, out)]
        pairs = np.mean([left[i] for i in copies if 1 < i < len(left) - 2])
        others = np.mean([left[i] for i in range(2, len(left) - 2) if i not in copies])
        self.assertLess(pairs, 1.35 * others)

    def test_a_lone_neighbour_is_not_used(self):
        work = combine.Combiner(self.grain)
        frames = [combine.Frame(p) for p in (self.frames[3], self.frames[2], self.cut[4], self.cut[5], self.cut[6])]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(work.combine(frames[0], frames[1:]), self.frames[3])))


class FullDisk(unittest.TestCase):
    """Combining needs a second temporary copy. An export nobody asked it for must not stop because of that."""

    def run_until_step_2(self, *extra):
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as d:
            data = b"".join(grainy(scene(i), rng).astype(np.uint8).tobytes() for i in range(60))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "15", "-i", "-",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{d}/a.mp4"], input=data, check=True)
            code = f"""
import sys; sys.path.insert(0, {str(ROOT)!r})
import enhance as E
say, real = E.say, E.free_space
said = [""]
def heard(text=""):
    say(text); said.append(str(text))
    if "Step 2 of 4" in text: raise SystemExit("REACHED STEP 2")
E.say = heard
space = E.combined_space
def full(*a):
    need = space(*a)
    def once(path):
        E.free_space = real
        return need * .9
    if any("Step 1 of 4" in x for x in said): E.free_space = once     # not yet for the estimate at the start
    return need
E.combined_space = full
sys.exit(E.main(sys.argv[1:]))
"""
            out = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "--fps", "keep", *extra, "--out", f"{d}/b.mp4", f"{d}/a.mp4"],
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL)
            return out.stdout + out.stderr

    def test_goes_on_without_it(self):
        text = self.run_until_step_2()
        self.assertIn("exported without it", text)
        self.assertIn("REACHED STEP 2", text)

    def test_a_choice_by_hand_still_says_so(self):
        self.assertIn("Not enough free disk space", self.run_until_step_2("--combine"))


class Choice(unittest.TestCase):
    """Used by itself with strong grain only, and never against the user's choice."""

    def plan(self, sigma, *extra):
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as d:
            data = b"".join((grainy(scene(i), rng, sigma) if sigma else scene(i)).clip(0, 255).astype(np.uint8).tobytes() for i in range(20))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "15", "-i", "-",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{d}/a.mp4"], input=data, check=True)
            out = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "enhance.py"), "--dry-run", "--fps", "keep", *extra,
                                  "--out", f"{d}/b.mp4", f"{d}/a.mp4"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            return "combined with its neighbours" in out.stdout

    def test_when_it_is_used(self):
        self.assertTrue(self.plan(11))
        self.assertFalse(self.plan(0))
        self.assertTrue(self.plan(0, "--combine", "--cleanup", "light"))
        self.assertTrue(self.plan(11, "--faster"))          # without it Faster was 0.6 to 1.0 dB worse on such video
        for option in ("--no-combine", "--evidence"):
            self.assertFalse(self.plan(11, option), option)

    def large(self, sigma, *extra, engine=ROOT, size=(1920, 1080)):
        """A bright 1080p video, clean but for its grain: too good for the AI clean-up."""
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as d:
            still = cv2.resize(scene(0), size, interpolation=cv2.INTER_CUBIC) + 25
            data = b"".join(np.clip(still + cv2.GaussianBlur(rng.normal(0, 1, still.shape).astype(np.float32), (0, 0), .7) * sigma, 0, 255)
                            .astype(np.uint8).tobytes() for _ in range(12))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "%dx%d" % size, "-r", "15", "-i", "-",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{d}/a.mp4"], input=data, check=True)
            out = subprocess.run([sys.executable, "-W", "ignore", str(engine / "enhance.py"), "--dry-run", "--fps", "keep", *extra,
                                  "--out", f"{d}/b.mp4", f"{d}/a.mp4"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            return "combined with its neighbours" in out.stdout, "AI clean-up of" in out.stdout

    def test_large_video_with_light_grain_is_blended_only(self):
        """Its grain was left in the export: 1 to 3 dB further from the real picture than with blending."""
        self.assertEqual(self.large(5), (True, False))
        self.assertEqual(self.large(5, size=(1280, 720)), (True, False))
        self.assertEqual(self.large(5, "--faster"), (True, False))
        self.assertEqual(self.large(6, size=(640, 360)), (False, False))       # 0.6 dB further off in one small scene
        self.assertEqual(self.large(0), (False, False))
        for option in (["--no-combine"], ["--evidence"], ["--cleanup", "off"]):
            self.assertEqual(self.large(5, *option), (False, False), option)


if __name__ == "__main__":
    unittest.main()
