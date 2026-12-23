"""Detect loss, duplication, leading audio loss and padding across MP4 joins."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


class SourceRateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_tool(self, *args):
        return subprocess.check_output(args, cwd=self.root, timeout=60)

    def ff(self, *args):
        return self.run_tool("ffmpeg", "-v", "error", *args)

    def audio_hashes(self, path, track=0):
        return [self.ff("-i", path, "-map", f"0:a:{track}", "-c:a", codec, "-f", "hash", "-")
                for codec in ("copy", "pcm_s16le")]

    def luma(self, path):
        return self.ff("-i", path, "-vf", "extractplanes=y,crop=1:1:0:0",
                       "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-")

    def test_evidence_preserves_source_clock_and_each_frame(self):
        for rate in ("240", "120000/1001", "59/2"):
            with self.subTest(rate=rate):
                self.ff("-y", "-f", "lavfi", "-i",
                        f"nullsrc=size=128x96:rate={rate}:duration=2.1,geq=lum='32+16*mod(N,12)':cb=128:cr=128",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=2.1:sample_rate=44100",
                        "-c:v", "libx264", "-crf", "0", "-c:a", "aac", "in.mp4")
                report = self.run_tool("enhance-video", "--overwrite", "--evidence", "--scale", "2",
                              "--chunk-seconds", "1", "--out", "out.mp4", "in.mp4")
                self.assertIn(b"brightness shift 0.0/255", report)
                actual = self.run_tool("ffprobe", "-v", "error", "-select_streams", "v:0",
                                       "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", "out.mp4")
                self.assertEqual(Fraction(actual.decode().strip()), Fraction(rate))
                self.assertEqual(self.luma("in.mp4"), self.luma("out.mp4"))
                self.assertEqual(self.audio_hashes("in.mp4"), self.audio_hashes("out.mp4"))

    def test_keep_audio_retains_main_stream_and_gapless_end(self):
        # The track the file marks as its main one, as players do (no mark at all: second_review.py)
        for codec, marked in (("aac", 1), ("ac3", 1), ("aac", 0), ("ac3", 0)):
            with self.subTest(codec=codec, marked=marked):
                self.ff("-y", "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000:duration=2",
                        "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24:duration=2",
                        "-f", "lavfi", "-i", "sine=frequency=1500:sample_rate=48000:duration=2",
                        "-map", "0:a", "-map", "1:v", "-map", "2:a", "-c:v", "libx264", "-c:a", codec,
                        "-disposition:a:0", "default" if marked == 0 else "0",
                        "-disposition:a:1", "default" if marked == 1 else "0", "tracks.mp4")
                flags = json.loads(self.run_tool("ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                                 "stream_disposition=default", "-of", "json", "tracks.mp4"))["streams"]
                self.assertEqual([s["disposition"]["default"] for s in flags], [int(marked == n) for n in (0, 1)])
                self.run_tool("enhance-video", "--overwrite", "--keep-audio", "--fps", "keep",
                              "--cleanup", "off", "--denoise", "off", "--model", "lanczos",
                              "--scale", "2", "--out", "out.mp4", "tracks.mp4")
                self.assertEqual(self.audio_hashes("tracks.mp4", marked), self.audio_hashes("out.mp4"))
                data = json.loads(self.run_tool("ffprobe", "-v", "error", "-select_streams", "a",
                                                "-show_entries", "stream=start_time,duration", "-of", "json", "out.mp4"))
                self.assertEqual(len(data["streams"]), 2)       # the main one first, then the other
                for audio in data["streams"]:
                    self.assertAlmostEqual(float(audio["start_time"]), 0)
                    self.assertAlmostEqual(float(audio["duration"]), 2)


if __name__ == "__main__":
    unittest.main()
