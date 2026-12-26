#!/usr/bin/env python3
"""Settings and backups that few people use, each measured: hum, shake, other upscalers, no graphics chip."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ENGINE = HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"


class Seldom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.root = Path(cls.box.name)
        cls.addClassCleanup(cls.box.cleanup)
        cls.make("small.mp4", "testsrc2=s=160x90:r=10:d=0.6")

    @classmethod
    def make(cls, name, picture, *options, sound=None):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", picture, *(["-f", "lavfi", "-i", sound, "-c:a", "aac"] if sound else []),
                        *options, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(cls.root / name)], check=True)
        return name

    def export(self, src, *options, **env):
        out = self.root / "out.mp4"
        r = subprocess.run([sys.executable, str(ENGINE / "enhance.py"), "--overwrite", "--cleanup", "off", "--scale", "2", *options,
                            "--out", str(out), str(self.root / src)], capture_output=True, text=True, env={**os.environ, **env})
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-900:])
        return r.stdout, out

    def pictures(self, path, w=320, h=180):
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"])
        return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)

    def test_hum_goes(self):
        tone = "+".join(f"{v}*sin(2*PI*{f}*t)" for f, v in ((60, .12), (120, .08), (180, .06), (240, .05)))
        said, out = self.export(self.make("hum.mp4", "testsrc2=s=160x90:r=10:d=4", sound=f"aevalsrc='{tone}+0.004*random(0)':d=4"), "--model", "lanczos")
        self.assertIn("60 Hz hum removed", said)

        def level(path):
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"])
            x = np.frombuffer(raw, np.float32)
            s, f = np.abs(np.fft.rfft(x * np.hanning(len(x)))) / len(x), np.fft.rfftfreq(len(x), 1 / 8000)
            return np.array([20 * np.log10(s[abs(f - h) < 2].max()) for h in (60, 120, 180, 240)])
        self.assertTrue((level(self.root / "hum.mp4") - level(out) > 6).all())

    def test_shake_is_steadied(self):
        # A still scene. The moving shapes of FFmpeg's test pattern mislead its simple steadying, which Macs without vidstab use
        rng = np.random.default_rng(4)
        scene = np.full((360, 640), 120, np.uint8)
        for _ in range(60):
            x, y, w, h = rng.integers((-40, -40, 30, 30), (620, 340, 160, 140))
            cv2.rectangle(scene, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(20, 235)), -1)
        cv2.imwrite(str(self.root / "scene.png"), scene)
        src = "shake.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "30", "-t", "2", "-i", str(self.root / "scene.png"), "-vf",
                        "crop=600:340:x='20+16*sin(n)':y='10+8*cos(n*1.3)'", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(self.root / src)], check=True)
        said, out = self.export(src, "--model", "lanczos", "--stabilize", "--fps", "keep")
        self.assertIn("steadied", said)

        def shake(path):
            p = [q[40:140, 60:260].copy() for q in self.pictures(path)]
            return np.abs([cv2.phaseCorrelate(a, b)[0] for a, b in zip(p, p[1:])]).mean()
        self.assertLess(shake(out), shake(self.root / src) / 2)

    def test_short_light_change_joins_its_neighbour(self):
        # A middle level between dark and light: reached little by little, or only for a moment, it belongs to a neighbour.
        # A sharp step that lasts is a lamp of its own (tests/lighting.py)
        for name, middle, parts in (("slow", "if(lt(T,9),0.2+0.35*(T-8),if(lt(T,10),0.55,if(lt(T,11),0.55+0.4*(T-10),0.95)))", 2),
                                    ("moment", "if(lt(T,8.7),0.55,0.95)", 2), ("lamp", "if(lt(T,10.5),0.55,0.95)", 3)):
            with self.subTest(name):
                src = self.make(name + ".mp4", "testsrc2=s=320x180:r=10:d=20", "-vf",
                                f"format=gray,geq=lum='16+(lum(X,Y)-16)*if(lt(T,8),0.2,{middle})'")
                said, _ = self.export(src, "--model", "lanczos", "--dry-run")
                self.assertIn(f"lighting changes {parts - 1} time(s)", said)

    def test_every_upscaler_and_backup(self):
        usual = self.pictures(self.export("small.mp4", "--fps", "keep")[1])
        for options, env in ((("--ai-4x",), {}), (("--ai-free",), {}), (("--ai-mix", "0.5"), {}), (("--model", "anime"), {}), (("--model", "fast"), {}),
                             (("--model", "video"), {}), ((), {"ENHANCE_FORCE_BACKUP": "1"}), ((), {"ENHANCE_NO_TORCH_UPSCALE": "1"})):
            with self.subTest(options=options, **env):
                said, out = self.export("small.mp4", "--fps", "keep", *options, **env)
                self.assertNotIn("instead", said)
                now = self.pictures(out)
                self.assertEqual(now.shape, usual.shape)
                self.assertGreater(10 * np.log10(65025 / max(((now - usual) ** 2).mean(), 1e-3)), 24)

    def test_in_between_frames_on_the_processor(self):
        a = self.pictures(self.export("small.mp4", "--model", "lanczos", "--fps", "30")[1])
        b = self.pictures(self.export("small.mp4", "--model", "lanczos", "--fps", "30", ENHANCE_RIFE_CPU="1")[1])
        self.assertEqual(len(a), 18)
        self.assertEqual(a.shape, b.shape)
        self.assertLess(np.abs(a - b).mean(), 1)

    def test_rates_sizes_and_grain(self):
        self.make("fast.mp4", "testsrc2=s=160x90:r=300:d=0.5")
        self.make("film.mp4", "testsrc2=s=160x90:r=24000/1001:d=2")
        for src, options, frames in (("fast.mp4", ("--fps", "keep"), 120), ("film.mp4", ("--slow", "4"), 192), ("film.mp4", ("--fps", "60"), 120),
                                     ("film.mp4", ("--grain", "6", "--fps", "keep"), 48)):
            with self.subTest(options=options):
                out = self.export(src, "--model", "lanczos", *options)[1]
                got = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                                                          "stream=nb_read_frames", "-of", "json", str(out)]))["streams"][0]["nb_read_frames"]
                self.assertEqual(int(got), frames)


if __name__ == "__main__":
    unittest.main()
