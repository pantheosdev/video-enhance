#!/usr/bin/env python3
"""A video whose light changes for good is measured part by part, and no function reads a name that nothing defines."""
import builtins
import json
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
if not (ENGINE / "enhance.py").exists():        # the Git checkout keeps the engine next to the tests
    ENGINE = ENGINE / "video-enhance"
sys.path.insert(0, str(ENGINE))


class Light(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.root = Path(self.box.name)
        self.addCleanup(self.box.cleanup)

    def export(self, *options, bright=(0.18, 0.75)):
        """Twelve seconds, a lamp goes on after six."""
        src, out = self.root / "lamp.mp4", self.root / "out.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=12", "-vf",
                        f"format=gray,geq=lum='16+(lum(X,Y)-16)*if(lt(T,6),{bright[0]},{bright[1]})',format=yuv420p",
                        "-c:v", "libx264", "-crf", "12", str(src)], check=True)
        r = subprocess.run([sys.executable, str(ENGINE / "enhance.py"), "--overwrite", "--model", "lanczos", "--cleanup", "off", "--scale", "2",
                            "--fps", "keep", *options, "--out", str(out), str(src)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
        return r.stdout, out

    def test_lamp_goes_on(self):
        said, out = self.export()
        self.assertIn("lighting changes 1 time(s)", said)
        count = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                                                    "stream=nb_read_frames", "-of", "json", str(out)]))["streams"][0]["nb_read_frames"]
        self.assertEqual(int(count), 120)

    def test_lamp_goes_off_in_a_preview(self):
        said, _ = self.export("--preview", "--start", "4", "--preview-seconds", "3", bright=(0.75, 0.18))
        self.assertIn("lighting changes 1 time(s)", said)

    def test_steady_light(self):
        said, _ = self.export("--dry-run", bright=(0.6, 0.6))
        self.assertNotIn("lighting changes", said)

    def shots(self, second, gain, dark=range(45, 90)):
        """Three shots, a second and a half each if not said otherwise. The one in the middle is dark."""
        src, out = self.root / "shots.mp4", self.root / "out.mp4"
        rng, frames = np.random.default_rng(4), []
        first = np.kron(rng.integers(20, 236, (9, 16)), np.ones((20, 20)))
        other = first if second == "same place" else np.kron(rng.integers(20, 236, (12, 20)), np.ones((15, 16)))
        for i in range(135):
            place, light = (other, gain) if i in dark else (first, 1.0)
            frames.append((np.roll(place, i, 1) * light).round().astype(np.uint8).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180", "-r", "30", "-i", "-",
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(src)], input=b"".join(frames), check=True)
        r = subprocess.run([sys.executable, str(ENGINE / "enhance.py"), "--overwrite", "--model", "lanczos", "--cleanup", "off", "--scale", "2",
                            "--sharpen", "0", "--fps", "keep", "--out", str(out), str(src)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])

        def light(path):
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=320:180:flags=area,format=gray", "-f", "rawvideo", "-"])
            return np.frombuffer(raw, np.uint8).reshape(135, -1).mean(1)
        return r.stdout, light(src), light(out)

    def test_a_short_dark_shot_between_two_others(self):
        said, before, after = self.shots("another place", 0.25)
        self.assertIn("lighting changes 2 time(s)", said)
        lit = np.r_[0:45, 90:135]
        self.assertLess(np.abs(after[lit] - before[lit]).max(), 2)          # the shots around it stay as they are, to the frame
        self.assertGreater(after[45:90].min(), 1.8 * before[45:90].max())   # and it is brighter from its first frame to its last

    def test_a_lamp_off_for_a_moment(self):
        """The same place, darker for over a second, is brightened as long as it is dark; a flicker isn't."""
        said, before, after = self.shots("same place", 0.25)
        self.assertIn("lighting changes 2 time(s)", said)
        lit = np.r_[0:45, 90:135]
        self.assertLess(np.abs(after[lit] - before[lit]).max(), 2)
        self.assertGreater(after[45:90].min(), 1.8 * before[45:90].max())
        said, before, after = self.shots("same place", 0.25, range(45, 63))
        self.assertNotIn("lighting changes", said)
        self.assertLess(np.abs(after - before).max(), 2)


class Shares(unittest.TestCase):
    """The grain of a dark shot doesn't decide the clean-up of the normal shots around it."""
    def plan(self, *shares, usual=1.0):
        parts = [dict(t0=float(i), t1=float(i + 1), tone=None, **({} if s is None else {"share": s})) for i, s in enumerate(shares)]
        parts[0]["t0"], parts[-1]["t1"] = -1e9, 1e9
        return {"tone_phases": parts, "cleanup": {"strength": usual}}

    def test_each_frame_gets_the_share_of_its_shot(self):
        import enhance as E
        slots = [0, 9, 10, 19, 20, 29]
        self.assertEqual(E.phase_shares(self.plan(0.0, None, 0.6), slots, 10, 0.0), [0.0, 0.0, 1.0, 1.0, 0.6, 0.6])
        self.assertIsNone(E.phase_shares(self.plan(None, None), slots, 10, 0.0))        # a job begun before this: all the same
        self.assertIsNone(E.phase_shares(self.plan(1.0, None), slots, 10, 0.0))
        self.assertIsNone(E.phase_shares(self.plan(0.0, None, usual=None), slots, 10, 0.0))     # no clean-up at all
        self.assertIsNone(E.phase_shares({"cleanup": {"strength": 1.0}}, slots, 10, 0.0))

    def test_the_clean_up_follows_the_list(self):
        try:
            import cv2
            import torch
            import restore
            import restore_arch  # noqa: F401
        except ImportError as e:
            self.skipTest(f"{e.name} is not installed")
        with tempfile.TemporaryDirectory() as box:
            box = Path(box)
            (box / "in").mkdir()
            (box / "weights").touch()
            for i in range(3):
                cv2.imwrite(str(box / "in" / f"{i:06d}.png"), np.full((64, 64, 3), 200, np.uint8))
            (box / "shares.json").write_text("[0.0, 1.0, 0.5]")
            asked = []

            def black(x):               # stands in for the clean-up network
                asked.append(1)
                return x * 0
            restore.main([str(box / "in"), str(box / "out"), "--weights", str(box / "weights"), "--device", "cpu", "--share-list", str(box / "shares.json")],
                         {("cleanup", str(box / "weights"), torch.device("cpu"), False): (black, None)})
            means = [cv2.imread(str(box / "out" / f"{i:06d}.png")).mean() for i in range(3)]
            self.assertEqual([round(m) for m in means], [200, 0, 100])
            self.assertEqual(len(asked), 2)             # and no time goes into the frames that stay as they are

    def test_clean_shots_keep_their_own_picture(self):
        """Rebuild's part and the freer upscaler are for the grainy shots only."""
        try:
            import cv2
            import enhance as E
            import faithful
        except ImportError as e:
            self.skipTest(f"{e.name} is not installed")
        plan = self.plan(0.0, None)
        with tempfile.TemporaryDirectory() as box:
            box = Path(box)
            def folder(name, values):
                (box / name).mkdir()
                for i, v in enumerate(values, 1):
                    cv2.imwrite(str(box / name / f"{i:08d}.png"), v if isinstance(v, np.ndarray) else np.full((16, 16, 3), v, np.uint8))
                return box / name
            read = lambda d: [int(cv2.imread(str(f))[0, 0, 0]) for f in E.frame_files(d)]
            sized = folder("sized", [10, 20, 30, 40])
            shares = E.phase_shares(plan, range(4), 2, 0.0)
            self.assertEqual(shares, [0.0, 0.0, 1.0, 1.0])
            self.assertEqual(E.own_frames(plan, shares, sized), ["00000001.png", "00000002.png"])
            self.assertEqual(E.own_frames(plan, None, sized), [])
            E.mix_frames(sized, folder("made", [130, 140]), 0.5, slots=[2, 3], own={0, 1})     # made for the last two only
            self.assertEqual(read(sized), [10, 20, 80, 90])
            E.mix_frames(folder("fewer", [10, 30, 40]), folder("again", [110, 120, 130, 140]), 0.5, pos=[0, 2, 3], slots=[0, 1, 2, 3], own={0})
            self.assertEqual(read(box / "fewer"), [10, 80, 90])
            with self.assertRaises(E.Stop):
                E.mix_frames(sized, box / "made", 0.5, slots=[1, 2, 3])
            rng = np.random.default_rng(3)
            small, drawn = (rng.integers(0, 256, (n, n, 3)).astype(np.uint8) for n in (16, 32))
            src = folder("src", [small, small])
            for name, own in (("a", ()), ("b", ["00000001.png"])):
                faithful.frames(str(src), str(folder("ai_" + name, [drawn, drawn])), str(box / name), 32, 32, free=0.5, own=own)
            a, b = ([cv2.imread(str(f)) for f in E.frame_files(box / n)] for n in "ab")
            self.assertTrue(np.array_equal(a[1], b[1]))
            self.assertFalse(np.array_equal(a[0], b[0]))
            self.assertTrue(np.array_equal(b[0], faithful.fit_frame(small, drawn, 32, 32, 1.0, -1.0)))


class Exact(unittest.TestCase):
    def test_16_bit_frames_keep_their_brightness(self):
        """FFmpeg's white there is 65280. Read as 65535, 10-bit and combined video came out up to one level darker."""
        try:
            import cv2
            import enhance as E
            import restore
        except ImportError as e:
            self.skipTest(f"{e.name} is not installed")
        with tempfile.TemporaryDirectory() as box:
            box = Path(box)
            levels = [64, 300, 600, 900, 940]
            data = b"".join(np.concatenate([np.full(64 * 64, v), np.full(64 * 32, 512)]).astype("<u2").tobytes() for v in levels)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "64x64", "-r", "10", "-i", "-", "-c:v", "ffv1",
                            str(box / "deep.mkv")], input=data, check=True)
            E.extract(box / "deep.mkv", 0, len(levels), 10, "bt709", "tv", box / "in", deep=True)
            self.assertEqual(cv2.imread(str(E.frame_files(box / "in")[0]), cv2.IMREAD_UNCHANGED).dtype, np.uint16)
            restore.main([str(box / "in"), str(box / "out"), "--device", "cpu"], {})
            for f, v in zip(E.frame_files(box / "out"), levels):
                self.assertAlmostEqual(float(cv2.imread(str(f)).mean()), (v / 4 - 16) / 219 * 255, delta=0.51)


class Names(unittest.TestCase):
    def test_every_name_is_defined(self):
        found = []
        for path in sorted(ENGINE.glob("*.py")):
            top = symtable.symtable(path.read_text(), str(path), "exec")
            known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            known |= set(dir(builtins)) | {"__file__"}

            def tables(t):
                yield t
                for c in t.get_children():
                    yield from tables(c)
            every = list(tables(top))
            known |= {s.get_name() for t in every for s in t.get_symbols() if s.is_declared_global() and s.is_assigned()}
            found += [f"{path.name}: {t.get_name()} (line {t.get_lineno()}) reads {s.get_name()}" for t in every for s in t.get_symbols()
                      if s.is_referenced() and s.is_global() and s.get_name() not in known]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
