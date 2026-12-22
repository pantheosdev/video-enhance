"""Bugs found by the December 2026 review: old AVI and FLV files, mono sound that starts silent, RGB video,
late speed changes, dead helpers and damaged progress files. Every frame carries its number as 16 blocks."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ENGINE = os.environ.get("ENHANCE_ENGINE") or str(next(p for p in (HERE / "enhance.py", HERE / "video-enhance/enhance.py") if p.exists()))
W, H = 320, 180
FAST = ["--model", "lanczos", "--cleanup", "off", "--no-color", "--res", "720", "--sharpen", "0", "--fps", "keep"]


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def picture(i):
    f = np.full((H, W, 3), (110, 120, 130), np.uint8)
    for b in range(16):
        y, x = H // 4 + (b // 8) * (H // 4), (b % 8) * (W // 8)
        f[y:y + H // 4, x:x + W // 8] = 235 if i >> b & 1 else 20
    f[3 * H // 4:, (i * 3) % 300:(i * 3) % 300 + 20] = (200, 60, 60)
    return f


def film(path, count, *encoder, rate=30, sound=True):
    beeps = ["-f", "lavfi", "-i", f"aevalsrc='if(lt(mod(t,2),.1),.5*sin(2*PI*880*t),0)|0.1*sin(2*PI*200*t)':s=44100:d={count / rate}"] if sound else []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(rate),
                          "-i", "-", *beeps, *encoder, str(path)], stdin=subprocess.PIPE)
    for i in range(count):
        p.stdin.write(picture(i).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def numbers(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-vf",
                          f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"], stdout=subprocess.PIPE).stdout
    found = []
    for f in np.frombuffer(raw, np.uint8).reshape(-1, H, W):
        found.append(sum(int(f[H // 4 + (b // 8) * (H // 4) + 18:H // 4 + (b // 8) * (H // 4) + 26,
                               (b % 8) * (W // 8) + 16:(b % 8) * (W // 8) + 24].mean() > 127) << b for b in range(16)))
    return found


def colour(path, x):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", "scale=1280:720,format=rgb24",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(720, 1280, 3)[360, x].astype(int)


class Review(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def command(self, src, out, *options):
        return [sys.executable, "-u", ENGINE, str(src), "--out", str(out), *options]

    def export(self, src, *options, code=0, timeout=150):
        out = self.root / "out.mp4"
        p = subprocess.run(self.command(src, out, *options, "--overwrite"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        self.assertEqual(p.returncode, code, p.stdout[-2000:])
        return out, p.stdout

    def test_old_avi_and_flv_keep_every_frame(self):
        kinds = {"divx.avi": ["-c:v", "mpeg4", "-bf", "2", "-g", "300", "-q:v", "2", "-c:a", "mp3"],
                 "h264.avi": ["-c:v", "libx264", "-g", "300", "-pix_fmt", "yuv420p", "-c:a", "mp3"],
                 "h264.flv": ["-c:v", "libx264", "-g", "300", "-pix_fmt", "yuv420p", "-c:a", "aac"],
                 "old.flv": ["-c:v", "flv", "-g", "300", "-q:v", "2", "-c:a", "mp3"]}
        for name, encoder in kinds.items():
            for options in (FAST, ["--evidence"]):
                with self.subTest(name=name, options=options[0]):
                    film(self.root / name, 90, *encoder)
                    out, _ = self.export(self.root / name, *options)
                    self.assertEqual(numbers(out), list(range(90)))

    def test_mono_sound_that_starts_silent(self):
        src = self.root / "mono.mp4"
        ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=6", "-f", "lavfi", "-i",
           "aevalsrc='if(gte(t,1),.25*sin(2*PI*220*t)+.1*(2*random(0)-1),0)':s=48000:d=6", "-c:v", "libx264", "-c:a", "aac", src)
        self.export(src, *FAST, timeout=90)

    def test_rgb_video_keeps_its_colours(self):
        src = self.root / "screen.mov"
        ff("-f", "lavfi", "-i", "color=red:s=640x720:r=30:d=1[a];color=0x00ff00:s=640x720:r=30:d=1[b];[a][b]hstack", "-c:v", "png", src)
        for options in (FAST, ["--evidence"]):
            out, _ = self.export(src, *options)
            for x in (200, 1000):
                self.assertLessEqual(np.abs(colour(out, x) - colour(src, x)).max(), 6)

    def test_a_late_speed_up_keeps_its_frames(self):
        film(self.root / "slow.mp4", 640, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "30000", rate=10, sound=False)
        ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=10", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "30000", self.root / "fast.mp4")
        (self.root / "list.txt").write_text("file 'slow.mp4'\nfile 'fast.mp4'\n")
        ff("-f", "concat", "-i", self.root / "list.txt", "-c", "copy", self.root / "camera.mp4")
        _, text = self.export(self.root / "camera.mp4", *FAST, "--dry-run")
        self.assertIn("30 fps", text)

    def test_unreadable_sound_is_reported_first(self):
        src = self.root / "a.mov"
        ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2", "-f", "lavfi", "-i", "sine=r=48000:d=2", "-c:v", "libx264", "-c:a", "pcm_s16le", src)
        data = src.read_bytes()
        src.write_bytes(data.replace(b"sowt", b"zzzz"))
        _, text = self.export(src, *FAST, code=1)
        self.assertIn("--no-audio", text)
        self.assertNotIn("Step 1", text)

    def run_until(self, trigger, action, src, *options):
        p = subprocess.Popen(self.command(src, self.root / "k.mp4", *options), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        text = b""
        while trigger not in text:
            byte = p.stdout.read(1)
            self.assertTrue(byte, text[-1500:].decode(errors="replace"))
            text += byte
        action(p)
        return p

    def test_a_dead_helper_or_closed_app_is_handled(self):
        src = self.root / "noisy.mp4"
        ff("-f", "lavfi", "-i", "testsrc2=s=192x108:r=10:d=6,noise=alls=25:allf=t", "-c:v", "libx264", "-crf", "12", src)

        def kill_helper(p):
            rows = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], stdout=subprocess.PIPE, text=True).stdout.splitlines()
            helpers = [int(r.split()[0]) for r in rows if int(r.split()[1]) == p.pid and "--image-worker" in r]
            self.assertEqual(len(helpers), 1)
            os.kill(helpers[0], signal.SIGKILL)
        p = self.run_until(b"part took", kill_helper, src, *FAST[:2], "--cleanup", "light", "--fps", "keep", "--chunk-seconds", "2")
        p.stdout.read()
        self.assertEqual(p.wait(120), 0)
        # The app reading the messages is gone: stop, keep the parts, leave no process behind
        (self.root / "k.mp4").unlink()
        (self.root / "k.summary.txt").unlink()
        p = self.run_until(b"part took", lambda p: p.stdout.close(), src, *FAST, "--chunk-seconds", "1")
        self.assertEqual(p.wait(60), 130)
        self.assertFalse((self.root / "k.mp4").exists())
        self.assertEqual(len(list(self.root.glob(".enhance-*.work/chunk_*.mp4"))) > 0, True)

    def test_a_damaged_progress_file_does_not_block_the_job(self):
        src = self.root / "a.mp4"
        film(src, 120, "-c:v", "libx264", "-pix_fmt", "yuv420p")
        p = self.run_until(b"part 3/4", lambda p: os.kill(p.pid, signal.SIGKILL), src, *FAST, "--chunk-seconds", "1")
        p.wait()
        state, = self.root.glob(".enhance-*.work/state.json")
        self.assertTrue(json.loads(state.read_text())["done"])
        state.write_bytes(b"")
        p = subprocess.run(self.command(src, self.root / "k.mp4", *FAST, "--chunk-seconds", "1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:])
        self.assertIn("Picking up", p.stdout)
        self.assertEqual(numbers(self.root / "k.mp4"), list(range(120)))


if __name__ == "__main__":
    unittest.main()
