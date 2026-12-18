"""Check reuse, shutdown and recovery without requiring a GPU."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class WorkerTest(unittest.TestCase):
    def test_parts_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "standin.py"
            script.write_text("""
import json, sys
for line in sys.stdin:
    action, path = json.loads(line)
    if action == 'fail':
        sys.exit(2)
    with open(path, 'a') as f:
        f.write(action)
    print('PART_COMPLETE', flush=True)
""")
            target = Path(tmp) / "file with spaces"
            worker = enhance.FaceWorker()
            self.addCleanup(worker.close)
            with patch.object(enhance, "FACE_SCRIPT", script):
                def submit(action):
                    return worker.run_part([action, str(target)], subprocess.DEVNULL)

                self.assertTrue(submit("first"))
                process = worker.proc
                self.assertTrue(submit("second"))
                self.assertIs(process, worker.proc)
                self.assertFalse(submit("fail"))
                self.assertEqual(process.poll(), 2)
                self.assertTrue(submit("third"))
                replacement = worker.proc
                self.assertIsNot(replacement, process)
                worker.close()
                self.assertEqual(replacement.poll(), 0)
                self.assertEqual(target.read_text(), "firstsecondthird")


if __name__ == "__main__":
    unittest.main()
