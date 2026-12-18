"""Run with ~/video-enhance/venv/bin/python tests/export_safety.py."""
from pathlib import Path
import json
import subprocess
import tempfile
import sys
import unittest

import numpy as np


def run(*args):
    return subprocess.check_output(args, timeout=60)


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "clip.mp4"
        self.ff("-f", "lavfi", "-i", "testsrc2=s=128x96:r=24:d=4", "-f", "lavfi",
                "-i", "aevalsrc=sin(2*PI*(300+100*t)*t)*0.2:d=4:s=48000",
                "-c:v", "libx264", "-g", "120", "-c:a", "aac", "clip.mp4")

    def ff(self, *args):
        return subprocess.check_output(["ffmpeg", "-v", "error", *args], cwd=self.root, timeout=30)

    def export(self, *args, blocked=False):
        result = subprocess.run(["enhance-video", "--evidence", "--scale", "2", *args],
                                cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, int(blocked), result.stdout + result.stderr)
        return result.stdout

    def test_partial_input(self):
        src = self.source.rename(self.root / "movie.partial.mp4")
        original = src.read_bytes()
        self.export("--out", "movie.mp4", src)
        self.assertEqual(src.read_bytes(), original)

    def test_unrelated_directory(self):
        old = self.root / ".clip_enhanced.work"
        old.mkdir()
        marker = old / "important"
        marker.write_text("keep")
        self.export(self.source)
        self.assertEqual(marker.read_text(), "keep")

    def test_resume(self):
        args = ["--keep-temp", "--chunk-seconds", "1", self.source]
        self.export(*args)
        chunk = next(self.root.glob(".enhance-*.work/chunk_00001.mp4"))
        chunk.write_bytes(b"broken")
        self.assertIn("Rebuilding", self.export("--overwrite", *args))
        result = self.root / "clip_enhanced.mp4"
        self.assertEqual(int(run("ffprobe", "-v", "error", "-select_streams", "v:0",
                                 "-count_frames", "-show_entries", "stream=nb_read_frames",
                                 "-of", "csv=p=0", result)), 96)

    def test_resume_cleaned_video(self):
        args = ["--keep-temp", "--chunk-seconds", "1", self.source]
        self.export(*args)
        prep = next(self.root.glob(".enhance-*.work/prep.mkv"))
        def pixels():
            return self.ff("-i", "clip_enhanced.mp4", "-map", "0:v", "-f", "hash", "-")
        original = pixels()
        for damage in ("missing", "changed"):
            with self.subTest(damage=damage):
                if damage == "missing":
                    prep.unlink()
                else:
                    # A playable replacement with the same number of frames.
                    self.ff("-y", "-f", "lavfi", "-i", "color=black:s=128x96:r=24:d=4",
                            "-c:v", "ffv1", str(prep))
                (prep.parent / "chunk_00002.mp4").unlink()
                log = self.export("--overwrite", *args)
                self.assertIn("Rebuilding the missing or unverified", log)
                self.assertEqual(log.count("Reused verified part"), 3)
                self.assertEqual(original, pixels())

    def test_colour(self):
        self.ff("-f", "lavfi", "-i",
                "nullsrc=s=320x180:r=24:d=2,geq=lum=120:cb='90+70*gte(N,24)':cr=128",
                "-c:v", "libx264", "-crf", "0", "colour.mp4")
        self.export("colour.mp4")
        u = self.ff("-i", "colour_enhanced.mp4", "-vf", "extractplanes=u", "-f", "rawvideo", "-")
        means = np.frombuffer(u, np.uint8).reshape(48, -1).mean(axis=1)
        np.testing.assert_allclose(means, np.repeat([90, 160], 24), atol=4)

    def test_full_range_resize(self):
        self.ff("-i", "clip.mp4", "-vf", "scale=out_range=pc,format=yuvj420p",
                "-color_range", "pc", "-c:v", "libx264", "-crf", "16", "-an", "pc.mp4")
        self.export("--chunk-seconds", "1", "pc.mp4")

        def rgb(name):
            raw = self.ff("-i", name, "-vf", "scale=320:180:flags=area,format=rgb24",
                          "-f", "rawvideo", "-")
            return np.frombuffer(raw, np.uint8).reshape(96, 180, 320, 3)

        errors = np.abs(rgb("pc.mp4").astype(np.int16) - rgb("pc_enhanced.mp4"))
        self.assertLessEqual(errors[:5].mean(), 4)
        self.assertLessEqual(errors.mean(), 4)

    def test_hdr(self):
        full = next((Path(prefix) / "opt/ffmpeg-full/bin/ffmpeg"
                     for prefix in ("/opt/homebrew", "/usr/local")
                     if (Path(prefix) / "opt/ffmpeg-full/bin/ffmpeg").exists()), None)
        if not full:
            self.skipTest("Requires Homebrew ffmpeg-full")
        for trc in ("smpte2084", "arib-std-b67"):
            with self.subTest(transfer=trc):
                src = self.root / (trc + ".mp4")
                run(full, "-v", "error", "-i", self.source, "-vf",
                    "zscale=pin=709:min=709:tin=709:rin=limited:p=2020:m=2020_ncl:"
                    f"t={trc}:r=limited:npl=100,format=yuv420p10le", "-c:v", "libx264",
                    "-x264-params", f"colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc",
                    "-an", src)
                self.assertIn("HDR converted to SDR", self.export(src))
                dest = self.root / (trc + "_enhanced.mp4")
                stream = json.loads(run("ffprobe", "-v", "error", "-show_streams",
                                        "-of", "json", dest))["streams"][0]
                for field in ("color_space", "color_transfer", "color_primaries"):
                    self.assertEqual(stream[field], "bt709")
                self.assertEqual(int(stream["nb_frames"]), 96)

    def test_preview(self):
        self.export("--preview", "--start", "2", "--preview-seconds", "1", self.source)
        samples = self.ff("-i", "clip_preview.mp4", "-f", "f32le", "-")
        a = np.frombuffer(samples, np.float32)[:48000].reshape(10, 4800)
        hz = np.argmax(abs(np.fft.rfft(a)), axis=1) * 10
        np.testing.assert_allclose(hz, np.arange(710, 900, 20), atol=10)

    def test_delayed(self):
        self.ff("-i", "clip.mp4", "-itsoffset", "1", "-i", "clip.mp4",
                "-map", "0:v", "-map", "1:a", "-c", "copy", "late.mp4")
        self.export("late.mp4")
        samples = self.ff("-i", "late_enhanced.mp4", "-f", "f32le", "-")
        onset = np.flatnonzero(abs(np.frombuffer(samples, np.float32)) > .02)[0]
        self.assertAlmostEqual(onset / 48000, 1, delta=.025)

    def test_still_and_silent(self):
        self.ff("-f", "lavfi", "-i", "color=blue:s=128x96:r=24:d=3", "-f", "lavfi",
                "-i", "anullsrc=r=48000:cl=stereo:d=3", "-c:v", "libx264", "-c:a", "aac", "still.mp4")
        output = self.export("--chunk-seconds", "1", "still.mp4")
        self.assertIn("72/72 frames (100%)", output)
        report = (self.root / "still_enhanced.summary.txt").read_text()
        self.assertIn("nearly silent", report)
        self.assertIn("Picture still", report)
        self.assertTrue((self.root / "still_enhanced.mp4").is_file())

    def test_invalid_preview(self):
        self.assertIn("beyond the video", self.export("--preview", "--start", "5", self.source, blocked=True))
        self.assertFalse((self.root / "clip_preview.mp4").exists())

    def test_mixed_batch(self):
        invalid = self.root / "broken.mp4"
        invalid.write_bytes(b"invalid video file")
        output = self.export(invalid, self.source, blocked=True)
        self.assertIn("Cannot read broken.mp4", output)
        self.assertIn("1 succeeded, 1 failed", output)
        self.assertIn("Decoded all 96 video frames", output)

    def test_missing_file(self):
        message = self.export("missing.mp4", blocked=True)
        self.assertIn("Can't find the file", message)
        self.assertNotIn("Drag a video", message)

    def test_quality_checks(self):
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
        try:
            import enhance
        finally:
            sys.path.pop(0)
        plan = dict(out_size=[128, 96], out_fps="24", audio={"clean": False},
                    analysis={"matrix": "bt601"})
        self.ff("-f", "lavfi", "-i", "color=white:s=128x96:r=24:d=4", "-c:v", "libx264", "white.mp4")
        white = self.root / "white.mp4"
        with self.assertRaisesRegex(enhance.Stop, "Audio tracks"):
            enhance.verify_export(white, self.source, plan, 96)
        plan["audio"] = None
        with self.assertRaisesRegex(enhance.Stop, "duration"):
            enhance.verify_export(white, self.source, plan, 48)
        _, _, warnings = enhance.verify_export(white, self.source, plan, 96)
        self.assertTrue(any("brightness" in msg for msg in warnings))

    def test_batch(self):
        second = self.root / "clip_enhanced.mp4"
        second.write_bytes(self.source.read_bytes())
        self.assertIn("conflict", self.export("--overwrite", self.source, second, blocked=True))
        self.assertEqual(second.read_bytes(), self.source.read_bytes())
        self.assertFalse((self.root / "clip_enhanced.summary.txt").exists())
        self.assertIn("Already exists", self.export(self.source, blocked=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
