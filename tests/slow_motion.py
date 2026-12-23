"""Slow motion: the right length, the video's own pictures kept, and sound that stays in step at the same pitch."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE = next(p for p in (HERE.parent, HERE.parent / "video-enhance") if (p / "enhance.py").is_file())
sys.path.insert(0, str(ENGINE))
import enhance  # noqa: E402

PLAIN = ["--res", "720", "--model", "lanczos", "--cleanup", "off", "--denoise", "off", "--no-color", "--sharpen", "0"]
SIZE = 320, 180


def ff(*args):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True).stdout


class SlowMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def source(self, fps, seconds=2):
        """A white block moving right 2 pixels a frame. At 1 s the picture gets a white bar and the sound a tone."""
        path = self.dir / f"s{fps}.mp4"
        if not path.exists():
            w, h = SIZE
            frames = np.full((fps * seconds, h, w), 40, np.uint8)
            for i, f in enumerate(frames):
                f[60:100, 20 + 2 * i % 240:60 + 2 * i % 240] = 220
                f[150:170] = 230 if i >= fps else 40
            raw = self.dir / "raw"
            raw.write_bytes(frames.tobytes())
            ff("-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", fps, "-i", raw, "-f", "lavfi", "-i",
               f"sine=440:r=48000:d={seconds},volume='if(gte(t,1),1,0)':eval=frame", "-c:v", "libx264", "-crf", "8",
               "-pix_fmt", "yuv420p", "-c:a", "aac", path)
        return path

    def export(self, src, *args):
        out = self.dir / f"{src.stem}{''.join(args)}.mp4"
        r = subprocess.run([sys.executable, ENGINE / "enhance.py", *PLAIN, *args, "--out", out, "--overwrite", src],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", out],
                                         check=True, capture_output=True).stdout)["streams"]
        w, h = SIZE
        pics = np.frombuffer(ff("-i", out, "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"),
                             np.uint8).reshape(-1, h, w)
        sound = np.frombuffer(ff("-i", out, "-vn", "-ac", 1, "-ar", 48000, "-f", "f32le", "-"), np.float32)
        return info, pics, sound, r.stdout

    def places(self, pics):
        """Left edge of the moving block in each picture."""
        row = pics[:, 70:90].astype(float).mean(1)
        return np.array([np.interp(130, r[:int(r.argmax()) + 1], np.arange(int(r.argmax()) + 1)) for r in row])

    def check_sound(self, pics, sound, rate):
        bar = int(np.argmax(pics[:, 155:165].mean((1, 2)) > 130)) / rate
        loud = np.abs(sound) > 0.25 * np.abs(sound).max()
        self.assertAlmostEqual(np.argmax(loud) / 48000, bar, delta=0.08 if enhance.have_filter("rubberband") else 0.15)
        part = sound[int((bar + 0.3) * 48000):int((bar + 1.3) * 48000)]
        self.assertAlmostEqual(np.abs(np.fft.rfft(part * np.hanning(len(part)))).argmax(), 440, delta=3)

    def test_fast_source_uses_only_its_own_pictures(self):
        info, pics, sound, text = self.export(self.source(60), "--slow", "2")
        self.assertEqual(info[0]["avg_frame_rate"], "30/1")
        self.assertEqual(len(pics), 120)
        self.assertAlmostEqual(float(info[0]["duration"]), 4, delta=0.01)
        self.assertIn("no in-between frames needed", text)
        self.assertTrue(np.allclose(self.places(pics), self.places(pics)[0] + 2 * np.arange(120), atol=0.6))
        self.check_sound(pics, sound, 30)

    def test_in_between_frames_lie_halfway(self):
        info, pics, sound, text = self.export(self.source(30), "--slow", "2")
        self.assertEqual(info[0]["avg_frame_rate"], "30/1")
        self.assertEqual(len(pics), 120)
        self.assertAlmostEqual(float(info[0]["duration"]), 4, delta=0.01)
        at = self.places(pics)
        self.assertLess(np.abs(at[:118] - at[0] - np.arange(118)).max(), 1.0)
        self.check_sound(pics, sound, 30)
        self.assertIn("slowed to half speed", text)

    def test_quarter_speed_with_original_sound(self):
        info, pics, sound, _ = self.export(self.source(30), "--slow", "4", "--keep-audio")
        self.assertEqual(len(pics), 240)
        self.assertAlmostEqual(float(info[0]["duration"]), 8, delta=0.01)
        self.assertAlmostEqual(float(info[1]["duration"]), 8, delta=0.05)
        self.check_sound(pics, sound, 30)

    def test_preview_from_the_middle(self):
        info, pics, sound, _ = self.export(self.source(30), "--slow", "2", "--preview", "--preview-seconds", "1", "--start", "0.5")
        self.assertEqual(len(pics), 60)
        self.assertAlmostEqual(float(info[1]["duration"]), 2, delta=0.05)
        bar = int(np.argmax(pics[:, 155:165].mean((1, 2)) > 130)) / 30
        self.assertAlmostEqual(bar, 1, delta=0.04)
        loud = np.abs(sound) > 0.25 * np.abs(sound).max()
        self.assertAlmostEqual(np.argmax(loud) / 48000, bar, delta=0.08)

    def test_quarter_speed_of_a_fast_source(self):
        info, pics, _, _ = self.export(self.source(60), "--slow", "4")
        self.assertEqual(info[0]["avg_frame_rate"], "30/1")      # half the pictures are real, not a quarter
        self.assertEqual(len(pics), 240)
        at = self.places(pics)
        # The bar at 1 s counts as a scene change, so the picture just before it is held, one step behind.
        off = np.abs(at[:236] - at[0] - np.arange(236))
        self.assertLess(off[119], 1.1)
        self.assertLess(np.delete(off, 119).max(), 0.25)

    def test_normal_speed_job_is_the_same_as_before(self):
        args = enhance.parse_args(["x.mp4"])
        self.assertFalse(hasattr(args, "slow"))       # the names of unfinished jobs depend on the settings

    def test_not_for_evidence(self):
        with self.assertRaises(SystemExit):
            with open(os.devnull, "w") as quiet:
                old, sys.stderr = sys.stderr, quiet
                try:
                    enhance.parse_args(["--evidence", "--slow", "2", "x.mp4"])
                finally:
                    sys.stderr = old


if __name__ == "__main__":
    unittest.main()
