"""Face repair from the video before AI clean-up: the plain copy, the option, and one way per job."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import face_repair
import restore

LESSON = Path("/Library/Application Support/GarageBand/Learn to Play/Basic Lessons/Guitar Lesson 1.mwand/Media/GuitarLesson1_All2.mov")
TONE = json.dumps({"black": 0.02, "white": 0.6, "k": 3.0, "chroma_blur": 1.2})


class PlainCopy(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "in").mkdir()
        rng = np.random.default_rng(4)
        for i in range(3):
            picture = cv2.GaussianBlur(rng.integers(0, 120, (72, 104, 3)).astype(np.uint8), (0, 0), 1.5)
            cv2.imwrite(str(self.root / "in" / f"{i:08d}.png"), picture)

    def run_restore(self, out, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            restore.main([str(self.root / "in"), str(self.root / out), "--tone", TONE, "--device", "cpu", *extra], {})
        return {p.name: p.read_bytes() for p in sorted((self.root / out).glob("*.png"))}

    @unittest.skipUnless(enhance.SCUNET_WEIGHTS.exists(), "needs the model")
    def test_plain_copy_is_the_no_ai_picture_and_changes_nothing_else(self):
        ai = ["--weights", str(enhance.SCUNET_WEIGHTS)]
        cleaned = self.run_restore("a", *ai)
        with_plain = self.run_restore("b", *ai, "--plain", str(self.root / "plain"))
        no_ai = self.run_restore("c")
        self.assertEqual(cleaned, with_plain)
        self.assertEqual({p.name: p.read_bytes() for p in sorted((self.root / "plain").glob("*.png"))}, no_ai)
        self.assertNotEqual(cleaned, no_ai)

    @unittest.skipUnless(enhance.SCUNET_WEIGHTS.exists(), "needs the model")
    def test_a_reused_frame_still_gets_its_plain_copy(self):
        ai = ["--weights", str(enhance.SCUNET_WEIGHTS)]
        cleaned = self.run_restore("a", *ai)
        (self.root / "b").mkdir()
        (self.root / "b" / "00000000.png").write_bytes(b"reused")
        self.run_restore("b", *ai, "--plain", str(self.root / "plain"))
        self.assertEqual((self.root / "b" / "00000000.png").read_bytes(), b"reused")
        self.assertEqual(len(list((self.root / "plain").glob("*.png"))), 3)
        self.assertEqual((self.root / "b" / "00000001.png").read_bytes(), cleaned["00000001.png"])

    def test_option_needs_an_anchor(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            face_repair.repair(contextlib.ExitStack(), [str(self.root / "in"), "--codeformer-dir", "x", "--from-anchor"], {})


@unittest.skipUnless(LESSON.is_file() and enhance.SCUNET_WEIGHTS.exists() and enhance.CODEFORMER.is_dir(),
                     "needs a video with a face and the models")
class Export(unittest.TestCase):
    """A real face: the teacher in GarageBand's guitar lesson, made noisy."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", "60", "-i", str(LESSON), "-t", "4", "-an", "-vf",
                        "crop=640:360:250:0,fps=15,noise=c0s=6:allf=t,format=yuv420p", "-c:v", "libx264", "-crf", "26",
                        str(self.src)], check=True)

    def run_engine(self, out, stop_after=None):
        cmd = [sys.executable, enhance.__file__, "--faces", "--cleanup", "full", "--res", "720", "--fps", "keep",
               "--chunk-seconds", "1", "--out", str(out), str(self.src)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = ""
        for line in p.stdout:
            text += line
            if stop_after and stop_after in line:
                p.send_signal(2)
        p.wait()
        return p.returncode, text

    def test_repairs_from_the_source_and_keeps_one_way_per_job(self):
        code, text = self.run_engine(self.root / "whole.mp4")
        self.assertEqual(code, 0, text[-3000:])
        self.assertIn("faces repaired", (self.root / "whole.summary.txt").read_text())
        # An unfinished job from an older version continues the old way
        code, text = self.run_engine(self.root / "b.mp4", stop_after="part 2/4")
        self.assertEqual(code, 130, text[-3000:])
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        self.assertTrue(state["done"])
        del state["face_source"]
        (work / "state.json").write_text(json.dumps(state))
        log = (work / "log.txt").read_text()
        self.assertIn("--from-anchor", log)
        self.assertIn("--plain", log)
        code, text = self.run_engine(self.root / "b.mp4")
        self.assertEqual(code, 0, text[-3000:])
        self.assertIn("Reused verified part", text)
        self.assertNotEqual((self.root / "b.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        self.assertFalse(list(self.root.glob(".enhance-*")))
        # Stopped and continued in this version: the same file as without the stop
        code, text = self.run_engine(self.root / "c.mp4", stop_after="part 3/4")
        self.assertEqual(code, 130, text[-3000:])
        code, text = self.run_engine(self.root / "c.mp4")
        self.assertEqual(code, 0, text[-3000:])
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())


if __name__ == "__main__":
    unittest.main()
