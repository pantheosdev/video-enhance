"""Short deterministic format tests. Requires FFmpeg and the installed launcher."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


class VideoFormatTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_cmd(self, *cmd):
        proc = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=90)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.stdout

    def ffmpeg(self, *options):
        return self.run_cmd("ffmpeg", "-v", "error", *options)

    def streams(self):
        output = self.run_cmd("ffprobe", "-v", "error", "-show_entries",
                              "stream=codec_type,width,height,nb_frames,sample_aspect_ratio,field_order,color_range,color_space,color_transfer,color_primaries",
                              "-of", "json", "out.mp4")
        return json.loads(output)["streams"]

    def test_main10_evidence_resume(self):
        import array
        self.ffmpeg("-f", "lavfi", "-i", "nullsrc=s=640x360:r=24,format=yuv422p10le,"
                    "geq=lum='64+floor(876*X/639)':cb=512:cr=512", "-f", "lavfi", "-i",
                    "sine=sample_rate=48000", "-t", "2", "-c:v", "ffv1", "-c:a", "pcm_s16le",
                    "-colorspace", "bt709", "-color_range", "tv", "input.mkv")
        for options in [[], ["--evidence", "--out", "bad.mov"]]:
            p = subprocess.run(["enhance-video", "--hevc10", *options, "input.mkv"],
                               cwd=self.root, capture_output=True, text=True, timeout=15)
            self.assertEqual(p.returncode, 2)
            self.assertIn("--hevc10 requires", p.stderr)
        cmd = ["enhance-video", "--evidence", "--hevc10", "--chunk-seconds", "1",
               "--out", "out.mp4", "--keep-temp", "input.mkv"]
        self.run_cmd(*cmd)
        part = next(self.root.glob(".enhance-*.work/chunk_00001.mp4"))
        part.rename(self.root / "saved-part.mp4")
        log = self.run_cmd(*cmd, "--overwrite")
        self.assertIn("Picking up", log)
        self.assertIn("Reused verified part 1/2", log)
        self.assertIn("Rebuilding missing or damaged part 2", log)
        self.assertEqual(part.read_bytes(), (self.root / "saved-part.mp4").read_bytes())
        info = json.loads(self.run_cmd("ffprobe", "-v", "error", "-show_streams", "-of", "json", "out.mp4"))
        video, audio = info["streams"]
        self.assertEqual([video[k] for k in ("codec_name", "codec_tag_string", "pix_fmt", "nb_frames",
                                            "color_space", "color_range")],
                         ["hevc", "hvc1", "yuv420p10le", "48", "bt709", "tv"])
        self.assertAlmostEqual(float(audio["duration"]), 2, places=3)
        row = subprocess.check_output(["ffmpeg", "-v", "error", "-i", "out.mp4", "-frames:v", "1",
                                       "-vf", "extractplanes=y,crop=iw:1:0:100", "-f", "rawvideo", "-"],
                                      cwd=self.root, timeout=15)
        self.assertGreater(len(set(array.array("H", row))), 256)

    def test_alternate_video_track_cannot_supply_dimensions(self):
        self.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1.25", "-f", "lavfi",
                    "-i", "color=c=black:s=384x216:r=30:d=3", "-map", "0:v", "-map", "1:v",
                    "-c:v", "libx264", "-preset", "veryfast", "-disposition:v:0", "0",
                    "-disposition:v:1", "default", "tracks.mp4")
        report = self.run_cmd("enhance-video", "--evidence", "--scale", "2", "--out", "out.mp4", "tracks.mp4")
        video, = self.streams()
        self.assertEqual((video["width"], video["height"], int(video["nb_frames"])), (320, 240, 30))
        self.assertIn("Export checks passed", report)
        past_end = subprocess.run(
            ["enhance-video", "--preview", "--start", "2", "--out", "too-late.mp4", "tracks.mp4"],
            cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(past_end.returncode, 0)
        self.assertIn("Preview starts beyond the video", past_end.stdout)
        self.assertFalse((self.root / "too-late.mp4").exists())

    def test_evidence_and_enhanced_colour_tags(self):
        self.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=12:d=2", "-c:v", "libx264", "sd.mp4")
        for extra, tag in [(["--evidence"], "smpte170m"),
                           (["--cleanup", "off", "--model", "lanczos", "--fps", "keep"], "bt709")]:
            self.run_cmd("enhance-video", "--overwrite", "--chunk-seconds", "1", "--scale", "2",
                         *extra, "--out", "out.mp4", "sd.mp4")
            video, = self.streams()
            self.assertEqual(video["color_range"], "tv")
            for key in ("color_space", "color_transfer", "color_primaries"):
                self.assertEqual(video[key], tag)

    def test_bottom_field_first_anamorphic_dvd(self):
        self.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=720x576:r=50:d=1.2",
                    "-f", "lavfi", "-i", "sine=f=500:sample_rate=48000:d=1.2",
                    "-vf", "tinterlace=interleave_bottom,setsar=64/45,setfield=bff",
                    "-c:v", "mpeg2video", "-flags", "+ilme+ildct", "-b:v", "4500k",
                    "-c:a", "ac3", "-f", "dvd", "pal.vob")
        report = self.run_cmd("enhance-video", "--model", "lanczos", "--cleanup", "off",
                              "--denoise", "off", "--no-color", "--sharpen", "0",
                              "--res", "720", "--out", "out.mp4", "pal.vob")
        video, audio = self.streams()
        self.assertEqual((video["width"], video["height"], video["sample_aspect_ratio"]), (1280, 720, "1:1"))
        self.assertEqual(video["field_order"], "progressive")
        self.assertEqual(int(video["nb_frames"]), 60)
        self.assertEqual(audio["codec_type"], "audio")
        self.assertIn("deinterlaced to 50 fps", report)

    def test_uhd_hevc_preserves_dimensions(self):
        self.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=3840x2160:r=24:d=0.33334",
                    "-frames:v", "8", "-vf", "format=yuv420p10le",
                    "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "uhd.mp4")
        report = self.run_cmd("enhance-video", "--evidence", "--out", "out.mp4", "uhd.mp4")
        video, = self.streams()
        self.assertEqual((video["width"], video["height"], int(video["nb_frames"])), (3840, 2160, 8))
        self.assertIn("Export checks passed", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
