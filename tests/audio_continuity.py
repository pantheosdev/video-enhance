"""Catch discontinuities inside otherwise correctly timed MP4 audio tracks."""
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class AudioContinuityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def ff(self, *args):
        sp.run(["ffmpeg", "-v", "error", "-nostdin", *args], cwd=self.root, check=True, timeout=20)

    def test_loudness_flush_uses_the_sample_clock(self):
        # A fractional last block used to produce 40 ms of extra packet time
        # at the start of loudnorm's final three seconds on the Mac.
        self.ff("-f", "lavfi", "-i", "sine=frequency=440:duration=6.06:sample_rate=48000",
                "-c:a", "aac", "tone.m4a")
        plan = {"audio": {"index": 0, "clean": True, "chain": "highpass=f=40"}}
        output, _ = enhance.process_audio(str(self.root / "tone.m4a"), plan,
                                          {"start": 0, "limited": False}, self.root)
        data = sp.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "frame=pts,nb_samples:stream=time_base", "-of", "json", output])
        stream = json.loads(data)
        self.assertEqual(stream["streams"][0]["time_base"], "1/48000")
        samples = 0
        for frame in stream["frames"]:
            self.assertEqual(frame["pts"], samples)
            samples += frame["nb_samples"]
        self.assertGreaterEqual(samples, 6.06 * 48000)

    def test_interrupted_audio_and_brightness_advisories(self):
        # The 40 ms gap is internal, and both streams still end at 4 s.
        self.ff("-f", "lavfi", "-i", "testsrc2=s=128x96:r=25:d=4", "-c:v", "libx264", "before.mp4")
        self.ff("-f", "lavfi", "-i", "color=white:s=128x96:r=25:d=4",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=3.96:sample_rate=48000",
                "-af", "asetpts=PTS+if(gte(T\\,2)\\,0.04/TB\\,0)", "-ac", "2",
                "-c:v", "libx264", "-c:a", "aac", "gap.mp4")
        phases = [{"t0": 0, "t1": 10, "tone": None}, {"t0": 10, "t1": 20, "tone": {"k": 1}}]
        plan = dict(out_size=[128, 96], out_fps="25", audio={"clean": True}, analysis={"matrix": "bt601"},
                    tone_phases=phases, check_start=10)
        _, _, warnings = enhance.verify_export(self.root / "gap.mp4", self.root / "before.mp4", plan, 100)
        self.assertTrue(any("0.040 s" in warning for warning in warnings), warnings)
        self.assertTrue(any("brightness change at" in warning and "Shadow lifting" in warning
                            for warning in warnings), warnings)


if __name__ == "__main__":
    unittest.main()
