"""Sampling order, decoder recovery and optional Metal window packing."""
from pathlib import Path
from types import SimpleNamespace
import sys
import os
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance
import restore_arch


class PreviewEfficiencyTests(unittest.TestCase):
    def test_reordered_decoders_and_missing_sample(self):
        calls = []

        def seek(cmd, **kwargs):
            i = int(float(cmd[cmd.index("-ss") + 1]))
            calls.append(i)
            if i == 1:
                time.sleep(0.03)
            missing = i == 2 or (i == 3 and calls.count(3) == 1)
            return SimpleNamespace(stdout=b"" if missing else bytes([i]))

        with patch.object(enhance.subprocess, "run", side_effect=seek), patch.object(enhance.os, "cpu_count", return_value=4):
            frames = enhance.grab_frames("clip", range(1, 5), "", "gray", 1, 1, {"in": []})
        self.assertEqual([int(a[0, 0]) for a in frames], [1, 3, 4])
        self.assertEqual(sorted(calls), [1, 2, 2, 3, 3, 4])

    def test_serial_for_large_sources(self):
        with patch.object(enhance, "ThreadPoolExecutor", side_effect=AssertionError("parallel decoder")), \
                patch.object(enhance.subprocess, "run", return_value=SimpleNamespace(stdout=b"abc")):
            frames = enhance.grab_frames("clip", [0, 1], "", "rgb24", 1, 1, {"in": [], "serial_samples": True})
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].shape, (1, 1, 3))

    @unittest.skipUnless(os.name == "posix", "Uses FFmpeg output descriptors")
    def test_three_views_from_one_seek(self):
        calls = []
        views = (("", "gray", 3, 1), ("scale=2:2", "yuv444p", 2, 2), ("scale=2:2", "rgb24", 2, 2))

        def sample(cmd, pass_fds, **kwargs):
            i = int(cmd[cmd.index("-ss") + 1].split(".")[0])
            calls.append(i)
            if i == 1:
                time.sleep(.025)
            self.assertEqual(cmd.count("-map"), 3)
            self.assertEqual(cmd.count("0:2"), 3)
            for j, fd in enumerate(pass_fds, 1):
                os.write(fd, bytes([i + 10 * j]) * 12)
            return SimpleNamespace(stdout=bytes([i]) * 3, returncode=0)

        with patch.object(enhance.subprocess, "run", side_effect=sample):
            result = enhance.analysis_frames("movie", [1, 2, 3], {"in": []}, 2, views)
        self.assertEqual(sorted(calls), [1, 2, 3])
        self.assertEqual([frames[0].shape for frames in result], [(1, 3), (3, 2, 2), (2, 2, 3)])
        for j, frames in enumerate(result):
            self.assertEqual([int(f.flat[0]) for f in frames], [i + 10 * j for i in (1, 2, 3)])

    @unittest.skipUnless(os.name == "posix", "Uses FFmpeg output descriptors")
    def test_combined_filter_outputs_equal_independent_decodes(self):
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / "two tracks.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1",
                            "-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1",
                            "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-c:a", "aac", clip],
                           check=True, timeout=20)
            views = (("", "gray", 160, 120), ("scale=80:-2", "yuv444p", 80, 60),
                     ("scale=80:60:in_color_matrix=bt601:in_range=tv:flags=area,format=rgb24", "rgb24", 80, 60))
            times, window = [0.05, 0.45, 0.9], {"in": []}
            independent = [enhance.grab_frames(clip, times, *v, window, 1) for v in views]
            with patch.object(enhance, "grab_frames", side_effect=AssertionError("unexpected fallback")):
                combined = enhance.analysis_frames(clip, times, window, 1, views)
            for expected, actual in zip(independent, combined, strict=True):
                self.assertEqual(len(expected), len(times))
                for a, b in zip(expected, actual, strict=True):
                    self.assertEqual(a.shape, b.shape)
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_4k_samples_are_read_together_with_enough_memory(self):
        views = (("", "gray", 3840, 2160), ("scale=80:60", "yuv444p", 80, 60), ("scale=80:60,format=rgb24", "rgb24", 80, 60))
        for gigabytes, together in ((8, False), (16, True), (24, True)):
            pages = {"SC_PHYS_PAGES": gigabytes * 2**16, "SC_PAGE_SIZE": 2**14}
            with self.subTest(gigabytes=gigabytes), patch.object(enhance.os, "sysconf", side_effect=pages.get):
                self.assertEqual(enhance.side_by_side() >= 3840 * 2160, together)
                self.assertGreaterEqual(enhance.side_by_side(), 1920 * 1080)
        with patch.object(enhance.os, "sysconf", side_effect=OSError()):
            self.assertEqual(enhance.side_by_side(), 1920 * 1080)
        with tempfile.TemporaryDirectory() as folder:
            clip = str(Path(folder) / "clip.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=3840x2160:r=10:d=1",
                            "-c:v", "libx264", "-preset", "ultrafast", clip], check=True)
            found = []
            for limit in (1920 * 1080, 4096 * 2304):
                with patch.object(enhance, "side_by_side", return_value=limit):
                    found.append(enhance.analysis_frames(clip, [0.15, 0.75], {"in": []}, 0, views))
            for one, other in zip(*found, strict=True):
                self.assertEqual(len(one), 2)
                self.assertEqual([a.tobytes() for a in one], [a.tobytes() for a in other])

    def test_group_falls_back_for_missing_plane_or_resource(self):
        views = (("", "gray", 2, 2), ("", "yuv444p", 2, 2), ("", "rgb24", 2, 2))
        for large, failure in [(True, AssertionError("parallel decoder")), (False, OSError()),
                               (False, None)]:
            with self.subTest(large=large, failure=failure), patch.object(
                    enhance.subprocess, "run", side_effect=failure,
                    return_value=SimpleNamespace(returncode=0, stdout=b"abcd")), patch.object(
                    enhance, "grab_frames", side_effect=[1, 2, 3]) as fallback:
                result = enhance.analysis_frames("movie", [0], {"in": [], "serial_samples": large}, 0, views)
                self.assertEqual(result, (1, 2, 3))
                self.assertEqual(fallback.call_count, 3)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple GPU")
    def test_shifted_and_regular_windows_match_framework(self):
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            if restore_arch._score_kernel() is None:
                self.skipTest("Metal kernel unavailable")
            torch.manual_seed(192)
            for kind in ("W", "SW"):
                layer = restore_arch.WMSA(64, 64, 32, 8, kind).half().to("mps").eval()
                for h, w in ((8, 8), (16, 40), (32, 8)):
                    x = torch.randn(1, h, w, 64).half().to("mps")
                    with patch.object(restore_arch, "_score_kernel", return_value=None):
                        expected = layer(x)
                    self.assertTrue(torch.equal(layer(x), expected), (kind, h, w))


if __name__ == "__main__":
    unittest.main()
