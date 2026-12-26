"""Frames a recorder lost and replaced by the old picture are found and filled; film, drawings, still scenes and good frames are left alone."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "enhance.py").exists() else HERE.parent / "video-enhance"
sys.path.insert(0, str(ROOT))
import enhance as E

W, H, N = 320, 192, 48


class Frozen(unittest.TestCase):
    def found(self, show, light=60, noise=3.0, speed=4, traces=0.4):
        """show: for every frame of the file, which moment it shows. A moment shown again keeps its noise."""
        rng = np.random.default_rng(5)
        wide = cv2.GaussianBlur(rng.normal(0, 1, (H, W + 64 * 8)).astype(np.float32), (0, 0), 4)
        wide = np.clip(light + wide / wide.std() * light / 3, 0, 255)
        last, picture, raw = None, None, b""
        for moment in show:
            if moment != last:
                picture, last = wide[:, moment * speed:moment * speed + W] + rng.normal(0, noise, (H, W)), moment
            raw += np.clip(picture + rng.normal(0, traces, (H, W)), 0, 255).astype(np.uint8).tobytes()
        with tempfile.TemporaryDirectory() as d:
            prep = Path(d) / "prep.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                            "-c:v", "ffv1", str(prep)], input=raw, check=True)
            return E.frozen_frames(prep, "0" * len(show), (W, H))

    def losing(self, lost):
        show = []
        for i in range(N):
            show.append(show[-1] if i in lost else i)
        return show

    def test_lost_frames_are_found_in_light_and_dark(self):
        lost = {7, 13, 14, 22, 30, 31, 32, 41}
        for light, noise in ((120, 2.0), (60, 3.0), (25, 3.0)):
            got = self.found(self.losing(lost), light, noise)
            self.assertLessEqual(got, lost)                         # never a good frame
            self.assertGreaterEqual(len(got), 7, (light, sorted(got)))

    def small_mover(self, show, traces=0.6):
        """Somebody walks through a still scene, strongly compressed: the copies differ by a third of what a new picture brings."""
        rng = np.random.default_rng(6)
        back = np.clip(60 + 25 * cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 5) * 9, 0, 255)
        skin = np.clip(140 + 400 * cv2.GaussianBlur(rng.normal(0, 1, (50, 34)).astype(np.float32), (0, 0), 3), 0, 255)
        last, picture, raw = None, None, b""
        for moment in show:
            if moment != last:
                picture, last = back + rng.normal(0, 0.7, (H, W)), moment
                picture[80:130, 10 + 4 * moment:44 + 4 * moment] = skin
            raw += np.clip(picture + rng.normal(0, traces, (H, W)), 0, 255).astype(np.uint8).tobytes()
        with tempfile.TemporaryDirectory() as d:
            prep = Path(d) / "prep.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                            "-c:v", "ffv1", str(prep)], input=raw, check=True)
            return E.frozen_frames(prep, "0" * len(show), (W, H))

    def test_lost_frames_are_found_in_strongly_compressed_video(self):
        lost = {7, 13, 14, 22, 30, 31, 32, 41}
        got = self.small_mover(self.losing(lost))
        self.assertLessEqual(got, lost)
        self.assertGreaterEqual(len(got), 7, sorted(got))
        self.assertEqual(self.small_mover(range(N)), set())
        self.assertEqual(self.small_mover([i - (i + 1) // 5 for i in range(N)]), set())      # film stored at 30 fps

    def test_nothing_is_found_where_nothing_is_lost(self):
        self.assertEqual(self.found(range(N)), set())
        self.assertEqual(self.found(range(N), speed=0), set())      # a still scene with noise

    def test_film_and_drawings_are_left_alone(self):
        self.assertEqual(self.found([i - (i + 1) // 5 for i in range(N)]), set())       # film stored at 30 fps
        self.assertEqual(self.found([i // 2 for i in range(N)]), set())                 # drawn on twos

    def test_losses_in_a_steady_rhythm_are_found_by_the_jump_after_them(self):
        """A recorder that loses every sixth picture was taken for film, and nothing was filled."""
        for every in (4, 5, 6):
            lost = set(range(every - 1, N - 3, every))
            for light, noise in ((60, 3.0), (25, 4.0)):
                self.assertEqual(self.found(self.losing(lost), light=light, noise=noise), lost, (every, light))
        for every in (4, 5, 6):                 # film: held just as often, but the movement goes on without a jump
            for speed in (2, 4, 7):
                self.assertEqual(self.found([i - (i + 1) // every for i in range(N)], speed=speed), set(), (every, speed))

    def test_a_short_piece_of_film_is_enough(self):
        show = [0]
        for i in range(1, N):
            show.append(show[-1] + (i not in (20, 25, 30)))
        self.assertEqual(self.found(show), set())

    def test_nothing_is_found_next_to_a_cut(self):
        """The new scene was compared with the old one, where more happened."""
        scenes = [i for i in range(24)] + [60 + i // 24 for i in range(24)]
        self.assertEqual(self.found(scenes, speed=8, noise=0.6), set())

    def test_a_freeze_without_movement_is_left_alone(self):
        self.assertEqual(self.found(self.losing({9, 20, 33}), speed=0), set())


class Gaps(unittest.TestCase):
    def test_gaps_are_filled_by_the_ai_that_keeps_titles(self):
        """Apple's quicker way tore a still title apart where frames were missing."""
        asked = []

        def made(indir, numframe, workdir, defer_crop=False, gap=False):
            asked.append(gap)
            out = Path(workdir) / "seg_out"
            out.mkdir(exist_ok=True)
            for i in range(1, numframe + 1):
                (out / f"{i:08d}.png").write_bytes(b"x")
            return sorted(out.glob("*.png"))
        for pos, ratio, wanted in (([0, 1, 4, 5], 1, {True}), ([0, 1, 2, 3], 2, {False})):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(E, "rife_run", made):
                d, asked[:] = Path(d), []
                (d / "in").mkdir()
                for i in range(len(pos)):
                    (d / "in" / f"{i + 1:08d}.png").write_bytes(b"x")
                n = pos[-1] + 1
                E.interpolate(d / "in", d / "out", {"start": 0, "end": n, "cuts": [], "overlap": 0}, ratio, 30, d, pos=pos)
                self.assertEqual(len(list((d / "out").glob("*.png"))), n * ratio)
                self.assertEqual(set(asked), wanted, pos)


if __name__ == "__main__":
    unittest.main()
