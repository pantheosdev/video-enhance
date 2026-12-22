"""Scrolling pages aren't interlaced video, real interlaced video still is, and odd folder names join."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

FIELDS = ("-flags", "+ilme+ildct")


class Scrolling(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.page = np.full((1400, 720), 235, np.uint8)
        for i in range(60):
            cv2.putText(self.page, f"Credits line {i} and some more words", (30, 24 * i + 18), 0, 0.6, 20, 1)
        noise = np.random.default_rng(3).uniform(0, 255, (1400, 720)).astype(np.float32)
        self.wall = np.clip((cv2.GaussianBlur(noise, (0, 0), 1.6) - 127) * 3.5 + 127, 0, 255).astype(np.uint8)

    def clip(self, picture, step, fields="", *extra, down=False):
        n = 200 if "tinterlace" in fields else 100
        frames = [picture[int(i * step):int(i * step) + 576] for i in range(n)]
        src = self.root / "a.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "720x576", "-r", str(n // 4), "-i", "-",
                        *(["-vf", fields] if fields else []), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", *extra, str(src)],
                       input=np.stack(frames[::-1] if down else frames).tobytes(), check=True)
        return src

    def interlaced(self, *args, **more):
        """What the older check says, and what the new one says."""
        src = self.clip(*args, **more)
        info = enhance.ffprobe(src)
        vs = next(s for s in info["streams"] if s["codec_type"] == "video")
        out, err = enhance.run(["ffmpeg", "-hide_banner", "-i", src, "-vf", "idet", "-f", "null", "-"], "x", capture=True)
        tff, bff, prog = enhance.parse_idet(out + err)
        return max(tff, bff) > 3 * prog, enhance.scrolls(src, "0:0", 0.5, vs)

    def test_scrolling_pages(self):
        fooled = 0
        for step in (1, 2, 3):
            for down in (False, True):
                with self.subTest(step=step, down=down):
                    looks, scrolls = self.interlaced(self.page, step, down=down)
                    fooled += looks
                    self.assertTrue(scrolls)
        self.assertGreater(fooled, 3)          # what the older check takes for interlaced

    def test_real_fields(self):
        for picture, step, order, noise in ((self.wall, 1, "top", ""), (self.page, 2, "top", ""), (self.page, 1, "bottom", ""),
                                            (self.wall, 1, "top", "noise=alls=25:allf=t,"), (self.page, 1.5, "bottom", "")):
            with self.subTest(step=step, order=order, noise=noise):
                looks, scrolls = self.interlaced(picture, step, f"{noise}tinterlace=interleave_{order}", *FIELDS)
                self.assertTrue(looks)
                self.assertFalse(scrolls)

    def test_whole_export_keeps_every_line(self):
        src = self.clip(self.page, 1)
        out = self.root / "line\nbreak"
        out.mkdir()
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = enhance.main(["--cleanup", "off", "--model", "lanczos", "--res", "720", "--fps", "keep", "--no-color",
                                 "--out", str(out / "b's.mp4"), str(src)])
        self.assertEqual(code, 0, text.getvalue()[-1500:])
        self.assertNotIn("deinterlaced", text.getvalue())
        self.assertTrue((out / "b's.mp4").exists())


if __name__ == "__main__":
    unittest.main()
