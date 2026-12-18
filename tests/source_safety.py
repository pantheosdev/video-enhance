"""Exercise source replacement during processing and between restarts."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class SourceSafety(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "source.mp4"
        self.dest = self.root / "export.mp4"
        self.report = self.dest.with_suffix(".summary.txt")
        self.args = ["--evidence", "--keep-temp", "--overwrite", "--scale", "2",
                     "--out", str(self.dest), str(self.src)]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=s=160x120:r=24:d=1", "-f", "lavfi", "-i",
                        "sine=frequency=420:sample_rate=48000:duration=1", "-c:v", "libx264",
                        "-c:a", "aac", "-metadata", "title=TestSource1", str(self.src)],
                       check=True, timeout=30)
        self.orig = self.src.read_bytes()
        self.assertIn(b"TestSource1", self.orig)
        self.dest.write_bytes(b"previous export")
        self.report.write_bytes(b"previous report")

    def replace(self, data):
        st = self.src.stat()
        replacement = self.root / "replacement.mp4"
        replacement.write_bytes(data)
        os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(replacement, self.src)

    def export(self, status):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture), patch.object(enhance, "LOG", None), \
                patch.object(enhance, "FALLBACK", {}), patch.dict(os.environ):
            result = enhance.main(self.args)
        self.assertEqual(result, status, capture.getvalue())
        return capture.getvalue()

    def test_changed_after_verification_preserves_destinations(self):
        original = enhance.verify_export
        def replace_after_verify(*args):
            checks = original(*args)
            self.replace(self.orig.replace(b"TestSource1", b"TestSource2"))
            return checks
        with patch.object(enhance, "verify_export", replace_after_verify):
            self.assertIn("source changed", self.export(1).lower())
        self.assertEqual(self.dest.read_bytes(), b"previous export")
        self.assertEqual(self.report.read_bytes(), b"previous report")
        self.replace(self.orig)
        self.assertIn("Reused verified part", self.export(0))

    def test_changed_before_sound_never_combines_different_sources(self):
        original = enhance.encode_evidence
        def change_after_encode(*args):
            original(*args)
            self.src.unlink()
        with patch.object(enhance, "encode_evidence", change_after_encode), \
                patch.object(enhance, "process_audio", side_effect=AssertionError("read new audio")):
            self.assertIn("source changed", self.export(1).lower())
        self.assertEqual(self.dest.read_bytes(), b"previous export")
        self.assertEqual(self.report.read_bytes(), b"previous report")

    def test_same_size_and_timestamp_cannot_reuse_wrong_source(self):
        self.export(0)
        before = (self.dest.read_bytes(), self.report.read_bytes())
        self.replace(self.orig.replace(b"TestSource1", b"TestSource2"))
        self.assertIn("source changed", self.export(1).lower())
        self.assertEqual(before, (self.dest.read_bytes(), self.report.read_bytes()))
        self.replace(self.orig)
        self.assertIn("Reused verified part", self.export(0))


if __name__ == "__main__":
    unittest.main()
