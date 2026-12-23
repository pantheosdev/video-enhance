#!/usr/bin/env python3
"""Other sound tracks and subtitles stay in the export, at the right moment, and never cost the export."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1]      # in the Git checkout the engine is a folder next to the tests
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

PLAIN = ["--overwrite", "--model", "lanczos", "--cleanup", "off", "--no-color", "--scale", "2", "--fps", "keep"]
TITLES = "1\n00:00:00,500 --> 00:00:01,500\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\nTwo\nlines\n"


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


class Tracks(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.root = Path(self.box.name)
        self.addCleanup(self.box.cleanup)
        (self.root / "s.srt").write_text(TITLES)

    def source(self, name="in.mkv", late=0, titles="srt"):
        """Five seconds; the second sound track is silent but for a beep from 3.0 to 3.2."""
        out = self.root / name
        ff("-itsoffset", late, "-f", "lavfi", "-i", "testsrc2=s=160x90:r=20:d=5", "-f", "lavfi", "-i", "sine=300:d=5",
           "-f", "lavfi", "-i", "aevalsrc='if(between(t,3,3.2),0.5*sin(2*PI*1000*t),0)':d=5:s=48000", "-i", self.root / "s.srt",
           "-map", "0", "-map", "1", "-map", "2", "-map", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", titles,
           "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=spa", "-metadata:s:a:1", "title=Director",
           "-metadata:s:s:0", "language=fra", out)
        return out

    def export(self, src, *options, name="out.mp4"):
        out = self.root / name
        r = subprocess.run([sys.executable, str(Path(enhance.__file__)), *PLAIN, *map(str, options), "--out", str(out), str(src)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
        return out, r.stdout

    def tracks(self, path):
        found = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))["streams"]
        return [(s["codec_type"], s["codec_name"], (s.get("tags") or {}).get("language")) for s in found if s["codec_type"] != "data"]

    def beep(self, path):
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:1", "-af", "aresample=async=1:first_pts=0",
                                       "-ac", "1", "-ar", "8000", "-f", "f32le", "-"])
        loud = np.flatnonzero(abs(np.frombuffer(raw, np.float32)) > 0.1)
        return loud[0] / 8000

    def titles(self, path):
        text = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:s:0", "-f", "srt", "-"], text=True)
        return [(int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000) for h, m, s, ms in re.findall(r"(\d+):(\d+):(\d+),(\d+) -->", text)], text

    def test_kept_with_their_names(self):
        for name, titles in (("in.mkv", "srt"), ("in.mp4", "mov_text"), ("styled.mkv", "ass")):
            with self.subTest(name=name):
                out, said = self.export(self.source(name, titles=titles))
                self.assertEqual(self.tracks(out), [("video", "h264", "und"), ("audio", "aac", "eng"), ("audio", "aac", "spa"),
                                                    ("subtitle", "mov_text", "fra")])
                self.assertIn("kept as they are: 1 other sound track and 1 subtitle track", said)
                self.assertNotIn("⚠", said)
                self.assertAlmostEqual(self.beep(out), 3.0, delta=0.03)
                starts, text = self.titles(out)
                self.assertEqual(starts, [0.5, 3.0])
                self.assertIn("Two\nlines", text)

    def test_picture_and_first_sound_are_the_same_with_and_without(self):
        src = self.source()
        ff("-i", src, "-map", "0:v", "-map", "0:a:0", "-c", "copy", self.root / "one.mkv")
        marks = []
        for path, name in ((src, "a.mp4"), (self.root / "one.mkv", "b.mp4")):
            out, _ = self.export(path, name=name)
            marks.append([subprocess.check_output(["ffmpeg", "-v", "error", "-i", out, "-map", m, "-c", "copy", "-f", "framemd5", "-"]) for m in ("0:v", "0:a:0")])
        self.assertEqual(*marks)

    def test_preview(self):
        out, _ = self.export(self.source(), "--preview", "--start", "2", "--preview-seconds", "2")
        self.assertAlmostEqual(self.beep(out), 1.0, delta=0.03)
        self.assertEqual(self.titles(out)[0], [1.0])

    def test_preview_without_words(self):
        out, said = self.export(self.source(), "--preview", "--start", "1.6", "--preview-seconds", "1")
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "audio", "audio"])
        self.assertNotIn("can't be kept", said)

    def test_slow_motion(self):
        out, _ = self.export(self.source(), "--slow", "2")
        self.assertAlmostEqual(self.beep(out), 6.0, delta=0.08)
        self.assertEqual(self.titles(out)[0], [1.0, 6.0])

    def test_picture_that_starts_late(self):
        out, _ = self.export(self.source(late=1))
        self.assertAlmostEqual(self.beep(out), 2.0, delta=0.06)
        for got, want in zip(self.titles(out)[0], (0.0, 2.0)):
            self.assertAlmostEqual(got, want, delta=0.06)

    def test_mute_prores_and_evidence(self):
        src = self.source()
        out, _ = self.export(src, "--no-audio")
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "subtitle"])
        out, _ = self.export(src, "--prores", name="out.mov")
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "audio", "audio", "subtitle"])
        out = self.root / "e.mp4"
        subprocess.run([sys.executable, str(Path(enhance.__file__)), "--evidence", "--res", "720", "--out", str(out), str(src)], check=True, capture_output=True)
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "audio", "audio", "subtitle"])
        self.assertAlmostEqual(self.beep(out), 3.0, delta=0.03)

    def test_what_mp4_cannot_hold_is_reported(self):
        info = {"streams": [{"index": 0, "codec_type": "video"}, {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2},
                            {"index": 2, "codec_type": "audio", "channels": 4}, {"index": 3, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle"}]}
        args = mock.Mock(no_audio=False)
        self.assertEqual(enhance.more_tracks(info, {"audio": {"index": 1}}, args), ([], [], 1, 1))
        said = " ".join(enhance.lost_tracks(1, 1))
        self.assertIn("1 other sound track can't be kept", said)
        self.assertIn("1 subtitle track can't be kept", said)

    def in_process(self, src, **patches):
        """The export in this process, so that one step can be made to fail."""
        out = self.root / "p.mp4"
        said = []
        with mock.patch.multiple(enhance, say=lambda *a, **k: said.append(" ".join(map(str, a))), **patches), \
                mock.patch.object(sys, "argv", ["enhance", *PLAIN, "--out", str(out), str(src)]):
            try:
                enhance.main()
            except SystemExit as e:
                self.assertIn(e.code, (0, None), said[-5:])
        return out, "\n".join(said)

    def test_a_track_that_fails_does_not_cost_the_export(self):
        src, real = self.source(), enhance.run

        def broken(cmd, what, *a, **k):
            if what in ("Keeping another sound track", "Keeping the subtitles"):
                raise enhance.Stop("broken")
            return real(cmd, what, *a, **k)
        out, said = self.in_process(src, run=broken)
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "audio"])
        self.assertIn("1 other sound track can't be kept", said)
        self.assertIn("1 subtitle track can't be kept", said)

    def test_joining_that_fails_is_done_again_without_them(self):
        real = enhance.track_options
        out, said = self.in_process(self.source(), track_options=lambda *a: (real(*a)[0], ["-map", "77:0"]))
        self.assertEqual([k for k, *_ in self.tracks(out)], ["video", "audio"])
        self.assertIn("can't be kept", said)


if __name__ == "__main__":
    unittest.main()
