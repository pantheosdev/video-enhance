"""ProRes export: the right format, tags, length and picture, also after a stop, and MP4 stays the default."""
import contextlib
import io
import json
import os
import signal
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

PLAIN = ["--res", "720", "--model", "lanczos", "--cleanup", "off", "--denoise", "off", "--no-color", "--sharpen", "0",
         "--chunk-seconds", "1"]


def call(*args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, stdin=subprocess.DEVNULL, **kw)


class ProRes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.src = cls.dir / "clip.mp4"
        call("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3", "-f", "lavfi", "-i",
             "sine=440:r=48000:d=3", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-c:a", "aac", cls.src, check=True)
        r = call(sys.executable, ENGINE / "enhance.py", *PLAIN, "--prores", cls.src, text=True)
        cls.text = r.stdout + r.stderr
        cls.out = cls.dir / "clip_enhanced.mov"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pictures(self, path):
        raw = call("ffmpeg", "-v", "error", "-i", path, "-vf", "scale=320:180:flags=area:in_color_matrix=bt709,format=rgb24",
                   "-f", "rawvideo", "-", check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3).astype(float)

    def test_format_and_length(self):
        self.assertTrue(self.out.is_file(), self.text[-3000:])
        video, sound = json.loads(call("ffprobe", "-v", "error", "-show_streams", "-count_packets", "-of", "json",
                                       self.out).stdout)["streams"][:2]
        self.assertEqual((video["codec_name"], video["profile"], video["pix_fmt"], video["codec_tag_string"]),
                         ("prores", "HQ", "yuv422p10le", "apch"))
        self.assertEqual([video[k] for k in ("color_space", "color_transfer", "color_primaries")], ["bt709"] * 3)
        self.assertEqual((video["width"], video["height"], video["nb_read_packets"]), (1280, 720, "90"))
        self.assertAlmostEqual(float(video["duration"]), 3, delta=0.001)
        self.assertAlmostEqual(float(sound["duration"]), 3, delta=0.03)
        self.assertIn("ProRes 422 HQ", self.text)
        self.assertFalse(list(self.dir.glob(".enhance-*")))

    def test_same_picture_as_the_source(self):
        a, b = self.pictures(self.src), self.pictures(self.out)
        self.assertEqual(a.shape, b.shape)
        self.assertLess(np.abs(a - b).mean(), 2.5)
        self.assertLess(np.abs((a - b).mean((0, 1, 2))).max(), 1)

    def test_with_the_ai_upscaler(self):
        if not enhance.BACKUP_WEIGHTS.exists():
            self.skipTest("needs the model")
        r = call(sys.executable, ENGINE / "enhance.py", "--preview", "--preview-seconds", "0.3", "--cleanup", "off", "--prores",
                 self.src, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertTrue((self.dir / "clip_preview.mov").is_file())

    def test_picks_up_after_a_stop(self):
        out = self.dir / "again.mov"
        args = [sys.executable, "-u", str(ENGINE / "enhance.py"), *PLAIN, "--prores", "--out", str(out), str(self.src)]
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                             start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        for line in p.stdout:
            if "30/90 frames" in line:
                os.killpg(p.pid, 2)
                break
        p.stdout.read()
        p.wait()
        self.assertFalse(out.exists())
        r = call(*args, text=True)
        self.assertIn("Picking up where the last run stopped", r.stdout)
        self.assertEqual(self.pictures(out).tobytes(), self.pictures(self.out).tobytes())

    def test_names_and_settings_that_do_not_fit(self):
        for bad in (["--prores", "--evidence"], ["--prores", "--out", "x.mp4"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                enhance.parse_args([*bad, "clip.mp4"])
        self.assertFalse(hasattr(enhance.parse_args(["clip.mp4"]), "prores"))
        self.assertIn("libx264", enhance.encode_command([], 1, 30, "null", 17, "a.mp4"))


if __name__ == "__main__":
    unittest.main()
