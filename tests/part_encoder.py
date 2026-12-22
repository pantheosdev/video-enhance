"""Checks for the overlapped part encoder. Run in a staged trial, from its tests folder."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


def py(code):
    return [sys.executable, "-c", code]


class PartEncoderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.scratch = Path(folder.name) / "encoding"
        self.scratch.mkdir()
        self.saved = []
        self.encoder = enhance.PartEncoder()
        self.addCleanup(self.encoder.close)

    def start(self, code, name="part"):
        self.encoder.start(py(code), self.scratch, lambda: self.saved.append(name))

    def test_records_only_after_finishing(self):
        self.start("import time; time.sleep(0.6)")
        self.encoder.collect(wait=False)
        self.assertEqual(self.saved, [])
        self.assertTrue(self.scratch.exists())
        self.encoder.collect()
        self.encoder.collect()
        self.assertEqual(self.saved, ["part"])
        self.assertFalse(self.scratch.exists())

    def test_order(self):
        self.start("import time; time.sleep(0.4)", 1)
        self.scratch.mkdir(exist_ok=True)
        self.start("pass", 2)
        self.encoder.collect()
        self.assertEqual(self.saved, [1, 2])

    def test_failure_is_explained_and_not_recorded(self):
        for text, expected in (
            ("broken input", "broken input"),
            ("No space left on device", "disk space"),
        ):
            with self.subTest(text=text):
                self.start(f"import sys; print({text!r}); sys.exit(3)")
                with self.assertRaisesRegex(enhance.Stop, expected):
                    self.encoder.collect()
                self.assertEqual(self.saved, [])
                self.assertIsNone(self.encoder.job)

    def test_bad_length_is_not_lost_silently(self):
        def record():
            raise enhance.Stop("wrong frame count")

        self.encoder.start(py("pass"), self.scratch, record)
        with self.assertRaisesRegex(enhance.Stop, "wrong frame count"):
            self.encoder.collect()

    def test_close_saves_a_finishing_part(self):
        self.start("import time; time.sleep(0.4)")
        self.encoder.close()
        self.assertEqual(self.saved, ["part"])

    def test_close_gives_up_on_a_stuck_encoder(self):
        self.encoder.STOP_SECONDS = 0.3
        self.start("import time; time.sleep(60)")
        proc = self.encoder.job[0]
        since = time.monotonic()
        self.encoder.close()
        self.assertLess(time.monotonic() - since, 5)
        self.assertIsNotNone(proc.poll())
        self.assertEqual(self.saved, [])

    def test_separate_session(self):
        self.start("import time; time.sleep(0.5)")
        pid = self.encoder.job[0].pid
        group = subprocess.check_output(
            ["ps", "-o", "pgid=", "-p", str(pid)], text=True
        )
        self.assertEqual(int(group), pid)


if __name__ == "__main__":
    unittest.main()
