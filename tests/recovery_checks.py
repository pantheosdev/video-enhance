"""Nearly full disks, external drives, awkward folder names and damaged sources.

Uses generated clips only. Run with ~/video-enhance/venv/bin/python tests/recovery_checks.py.
From the Git checkout, set ENHANCE_TOOLS=~/video-enhance/tools first.
"""
from collections import namedtuple
from pathlib import Path
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance

enhance.use_full_ffmpeg()
PLAIN = ["--model", "lanczos", "--cleanup", "off", "--res", "720", "--fps", "keep", "--shadows", "off"]


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, timeout=120)


def movie(path, seconds=4, sound=False, extra=""):
    ff("-f", "lavfi", "-i", f"testsrc2=s=320x180:r=10:d={seconds}{extra}",
       *(["-f", "lavfi", "-i", f"anoisesrc=d={seconds}:a=0.3", "-c:a", "aac"] if sound else []),
       "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path)
    return path


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def export(self, *args, ok=True):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = enhance.main([str(a) for a in args])
        self.assertEqual(code, 0 if ok else 1, text.getvalue()[-3000:])
        return text.getvalue()

    def frames(self, path):
        return int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path]))


class FolderTests(Base):
    def test_folder_names(self):
        # Clean-up and in-between frames cover ffmpeg, the Python helpers and RIFE.
        for name in ("Trip [2010]", "100% done", "50%d [x] 'a'"):
            with self.subTest(folder=name):
                folder = self.root / name
                folder.mkdir()
                src = movie(folder / "clip.mp4", 1)
                self.export("--cleanup", "light", "--model", "real", "--res", "720", "--fps", "25", "--shadows", "off", src)
                self.assertEqual(self.frames(folder / "clip_enhanced.mp4"), 25)
                self.assertFalse(list(folder.glob(".enhance-*")))

    def test_hidden_companions_are_not_frames(self):
        for name in ("00000001.png", "00000002.png", "._00000001.png"):
            (self.root / name).write_bytes(b"x")
        self.assertEqual([f.name for f in enhance.frame_files(self.root)], ["00000001.png", "00000002.png"])
        self.assertEqual(enhance.count_files(self.root), 2)

    @unittest.skipUnless(sys.platform == "darwin", "Uses a macOS disk image")
    def test_exfat_drive(self):
        image, drive = self.root / "drive.dmg", self.root / "drive"
        subprocess.run(["hdiutil", "create", "-quiet", "-size", "400m", "-fs", "ExFAT", "-volname", "VETEST", image], check=True)
        subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-mountpoint", drive, image], check=True)
        self.addCleanup(subprocess.run, ["hdiutil", "detach", "-quiet", "-force", drive])
        src = movie(drive / "clip.mp4", 2, sound=True)
        self.export("--cleanup", "light", "--model", "real", "--res", "720", "--fps", "25", "--chunk-seconds", "1", src)
        self.assertEqual(self.frames(drive / "clip_enhanced.mp4"), 50)
        self.assertFalse(list(drive.glob(".enhance-*")))
        # Every in-between frame must be a real picture, as on an ordinary drive.
        home = self.root / "clip.mp4"
        shutil.copyfile(src, home)
        for model in ("real", "fast"):
            pictures = []
            for folder, clip in ((drive, src), (self.root, home)):
                out = folder / f"{model}.mp4"
                self.export("--cleanup", "light", "--model", model, "--res", "720", "--fps", "25", "--chunk-seconds", "1", "--out", out, clip)
                pictures.append(subprocess.check_output(["ffmpeg", "-v", "error", "-i", out, "-map", "0:v", "-f", "hash", "-"]))
            self.assertEqual(*pictures, model)
        before = (drive / "clip_enhanced.mp4").read_bytes()
        self.assertIn("Already exists", self.export(*PLAIN, src, ok=False))
        self.assertEqual((drive / "clip_enhanced.mp4").read_bytes(), before)
        self.export(*PLAIN, "--overwrite", src)
        self.assertNotEqual((drive / "clip_enhanced.mp4").read_bytes(), before)


class DiskTests(Base):
    """A pretend disk whose free space shrinks by whatever the folder really holds."""

    def setUp(self):
        super().setUp()
        self.src = movie(self.root / "clip.mp4", 12)
        self.capacity = 10 ** 15
        self.asked = []
        usage = namedtuple("usage", "total used free")
        check = enhance.disk_check

        def free(_):
            return usage(self.capacity, self.used(), max(0, self.capacity - self.used()))

        def record(path, need, *rest):
            self.asked.append(need)
            return check(path, need, *rest)
        for patcher in (patch.object(shutil, "disk_usage", free), patch.object(enhance, "disk_check", record)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def used(self):
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def work(self):
        return next(self.root.glob(".enhance-*.work"))

    def run_until(self, text):
        say = enhance.say

        def stop(msg=""):
            say(msg)
            if text in str(msg):
                raise KeyboardInterrupt
        with patch.object(enhance, "say", stop), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(enhance.main([*PLAIN, "--chunk-seconds", "2", str(self.src)]), 130)

    def resume(self):
        out = self.export(*PLAIN, "--chunk-seconds", "2", self.src)
        self.assertEqual(self.frames(self.root / "clip_enhanced.mp4"), 120)
        return out

    def test_stop_then_resume_on_a_tight_disk(self):
        self.run_until("part 1/")
        shutil.rmtree(self.work() / "tmp", ignore_errors=True)
        self.capacity = self.used() + self.asked[-1] + 300_000       # just enough for a fresh start
        self.run_until("part 6/")
        self.assertEqual(self.resume().count("Reused verified part"), 5)

    def test_crash_leftovers_are_not_counted(self):
        self.run_until("part 2/")
        need = self.asked[-1]
        for name in ("encoding", "tmp"):
            (self.work() / name).mkdir(exist_ok=True)
            (self.work() / name / "00000001.png").write_bytes(bytes(30_000_000))
        self.capacity = self.used() + need - 50_000_000
        self.resume()

    def test_unfinished_clean_up_copy_is_not_counted(self):
        self.run_until("Step 1 of 4")
        need = self.asked[0] if self.asked else 320 * 180 * 0.5 * 120
        (self.work() / "prep.mkv").write_bytes(bytes(int(need)))
        self.capacity = self.used() + 40_000_000
        with patch.object(enhance, "estimate_space", lambda *a: (0, 1_000_000, 1_000_000)):
            self.capacity = self.used() + int(need / 2)
            self.run_until("Step 2 of 4")
        self.capacity = 10 ** 15
        self.resume()

    def test_stop_gives_space_back(self):
        self.run_until("part 2/")
        work = self.work()
        self.assertFalse((work / "tmp").exists() or (work / "encoding").exists())
        self.assertTrue((work / "chunk_00000.mp4").is_file())
        real = enhance.run

        def full(cmd, what, *args, **kw):
            if what == "Cleaning up the picture":
                Path(cmd[-1]).write_bytes(b"partial")
                raise enhance.Stop("ran out of disk space")
            return real(cmd, what, *args, **kw)
        other = movie(self.root / "other.mp4", 1)
        with patch.object(enhance, "run", full):
            self.export(*PLAIN, other, ok=False)
        self.assertEqual(len(list(self.root.glob(".enhance-*.work/prep.mkv"))), 1)

    def test_joining_checks_space_first(self):
        self.run_until("Step 4 of 4")
        self.capacity = self.used() + 1000
        self.assertIn("finished parts are kept", self.export(*PLAIN, "--chunk-seconds", "2", self.src, ok=False))
        self.capacity = 10 ** 15
        self.assertEqual(self.resume().count("Reused verified part"), 6)


class DamagedSourceTests(Base):
    def test_incomplete_source_is_reported(self):
        whole = movie(self.root / "whole.mp4", 20, extra=",noise=alls=30:allf=t")
        self.assertNotIn("early", self.export(*PLAIN, whole))
        for suffix in (".mp4", ".mkv"):
            cut = self.root / ("cut" + suffix)
            if suffix == ".mkv":
                ff("-i", whole, "-c", "copy", cut)
            else:
                shutil.copyfile(whole, cut)
            os.truncate(cut, cut.stat().st_size * 2 // 5)
            with self.subTest(suffix=suffix):
                self.assertIn("The source picture stops", self.export(*PLAIN, cut))
                report = (self.root / "cut_enhanced.summary.txt").read_text()
                self.assertIn("1 item(s) to review", report)
                (self.root / "cut_enhanced.mp4").unlink()
                (self.root / "cut_enhanced.summary.txt").unlink()

    def test_longer_sound_or_late_picture_is_not_incomplete(self):
        ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=3", "-f", "lavfi", "-i", "sine=d=8",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", self.root / "long.mkv")
        ff("-itsoffset", "2", "-i", self.root / "long.mkv", "-i", self.root / "long.mkv", "-map", "0:v", "-map", "1:a",
           "-c", "copy", self.root / "late.mp4")
        for name in ("long.mkv", "late.mp4"):
            with self.subTest(name=name):
                self.assertNotIn("early", self.export(*PLAIN, self.root / name))

    def test_left_out_tracks_are_reported(self):
        src, subs = self.root / "clip.mkv", self.root / "s.srt"
        subs.write_text("1\n00:00:00,500 --> 00:00:01,500\nHello\n")
        ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=3", "-f", "lavfi", "-i", "sine=d=8", "-f", "lavfi", "-i", "sine=f=900:d=3",
           "-i", subs, "-map", "0", "-map", "1", "-map", "2", "-map", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", src)
        expected = ("has 2 sound tracks", "sound goes on for 5.0s after", "has subtitles")
        for mode in (PLAIN, ["--evidence", "--res", "720"]):
            self.export(*mode, "--overwrite", src)
            report = (self.root / "clip_enhanced.summary.txt").read_text()
            self.assertIn("3 item(s) to review", report)
            for text in expected:
                self.assertIn(text, report)
        plan = self.export(*PLAIN, "--dry-run", src)
        self.assertTrue(all(text in plan for text in expected))
        short = self.export(*PLAIN, "--preview", "--start", "0", "--preview-seconds", "1", src)
        self.assertNotIn("goes on for", short)
        self.assertNotIn("sound", "".join(l for l in self.export(*PLAIN, "--no-audio", "--dry-run", src).splitlines() if "⚠" in l))

    def test_ordinary_file_has_no_left_out_notice(self):
        src = movie(self.root / "clip.mp4", 3, sound=True)
        self.assertNotIn("⚠", self.export(*PLAIN, "--dry-run", src))
        ff("-i", src, "-c", "copy", "-output_ts_offset", "1000", self.root / "late clock.ts")
        self.assertNotIn("left out", self.export(*PLAIN, self.root / "late clock.ts"))

    def test_one_damaged_sound_packet(self):
        src = movie(self.root / "clip.mp4", 6, sound=True)
        packets = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "packet=pos,size", "-of", "json", src]))["packets"]
        bad = packets[len(packets) // 2]
        data = bytearray(src.read_bytes())
        at, size = int(bad["pos"]), int(bad["size"])
        data[at:at + size] = b"\xff" * size
        src.write_bytes(data)
        self.assertIn("copied sound has damaged moments", self.export("--evidence", "--res", "720", src))
        self.assertEqual(self.frames(self.root / "clip_enhanced.mp4"), 60)

    def test_damaged_picture_is_still_refused(self):
        src = movie(self.root / "clip.mp4", 6, sound=True)
        real = enhance.run

        def spoil(cmd, what, *args, **kw):
            result = real(cmd, what, *args, **kw)
            if what == "Putting the video and sound together":
                out = Path(cmd[-1])
                data = bytearray(out.read_bytes())
                middle = len(data) // 2
                data[middle:middle + 20000] = b"\x00" * 20000
                out.write_bytes(data)
            return result
        with patch.object(enhance, "run", spoil):
            self.assertIn("left untouched", self.export("--evidence", "--res", "720", src, ok=False))
        self.assertFalse((self.root / "clip_enhanced.mp4").exists())


class FasterFilesTests(Base):
    def test_missing_module_uses_the_standard_way(self):
        src = movie(self.root / "clip.mp4", 1)
        with patch.dict(sys.modules, {"faster": None}):
            self.assertIn("Faster has no effect here", self.export("--dry-run", *PLAIN, "--faster", src))
            self.assertIn("Faster mode isn't used", self.export(*PLAIN, "--faster", src))

    def test_installer_copies_every_module(self):
        installer = root / "video-enhance" / "install.sh"
        if not installer.is_file():
            self.skipTest("Needs the Git checkout")
        for line in installer.read_text().splitlines():
            if line.startswith("for f in enhance.py"):
                for module in installer.parent.glob("*.py"):
                    self.assertIn(module.name, line.split())


if __name__ == "__main__":
    unittest.main(verbosity=2)
