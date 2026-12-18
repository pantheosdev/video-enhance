"""Exercise the shared AI process without model downloads or a GPU."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class ImageWorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        script = self.directory / "standin.py"
        script.write_text("""
import json, sys, time
from pathlib import Path
for line in sys.stdin:
    stage, args = json.loads(line)
    if stage == 'fail':
        sys.exit(2)
    if stage == 'upscale' and Path(args[0]).with_suffix('.wait').exists():
        time.sleep(30)
    Path(args[0]).write_text(stage)
    print('PART_COMPLETE', flush=True)
""")
        target = patch.object(enhance, "__file__", str(script))
        target.start()
        self.addCleanup(target.stop)
        self.worker = enhance.ImageWorker()
        self.addCleanup(self.worker.close)

    def submit(self, stage, expected=1):
        return self.worker.run(stage, [str(self.directory / "1.png")],
                               subprocess.DEVNULL, self.directory, expected)

    def test_reuse_and_recovery(self):
        self.assertTrue(self.submit("cleanup"))
        first = self.worker.proc
        self.assertTrue(self.submit("upscale"))
        self.assertIs(first, self.worker.proc)
        self.assertEqual((self.directory / "1.png").read_text(), "upscale")
        self.assertFalse(self.submit("fail"))
        self.assertEqual(first.poll(), 2)
        self.assertTrue(self.submit("cleanup"))
        self.assertFalse(self.submit("upscale", 2))
        self.assertIsNone(self.worker.proc)

    def test_watchdog(self):
        with patch.object(enhance, "ESR_STALL_SECONDS", 0):
            (self.directory / "1.wait").touch()
            self.assertFalse(self.submit("upscale"))
            self.assertIsNone(self.worker.proc)


if __name__ == "__main__":
    unittest.main()
