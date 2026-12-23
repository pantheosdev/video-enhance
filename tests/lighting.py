#!/usr/bin/env python3
"""A video whose light changes for good is measured part by part, and no function reads a name that nothing defines."""
import builtins
import json
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
if not (ENGINE / "enhance.py").exists():        # the Git checkout keeps the engine next to the tests
    ENGINE = ENGINE / "video-enhance"


class Light(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.root = Path(self.box.name)
        self.addCleanup(self.box.cleanup)

    def export(self, *options, bright=(0.18, 0.75)):
        """Twelve seconds, a lamp goes on after six."""
        src, out = self.root / "lamp.mp4", self.root / "out.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=12", "-vf",
                        f"format=gray,geq=lum='16+(lum(X,Y)-16)*if(lt(T,6),{bright[0]},{bright[1]})',format=yuv420p",
                        "-c:v", "libx264", "-crf", "12", str(src)], check=True)
        r = subprocess.run([sys.executable, str(ENGINE / "enhance.py"), "--overwrite", "--model", "lanczos", "--cleanup", "off", "--scale", "2",
                            "--fps", "keep", *options, "--out", str(out), str(src)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
        return r.stdout, out

    def test_lamp_goes_on(self):
        said, out = self.export()
        self.assertIn("lighting changes 1 time(s)", said)
        count = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                                                    "stream=nb_read_frames", "-of", "json", str(out)]))["streams"][0]["nb_read_frames"]
        self.assertEqual(int(count), 120)

    def test_lamp_goes_off_in_a_preview(self):
        said, _ = self.export("--preview", "--start", "4", "--preview-seconds", "3", bright=(0.75, 0.18))
        self.assertIn("lighting changes 1 time(s)", said)

    def test_steady_light(self):
        said, _ = self.export("--dry-run", bright=(0.6, 0.6))
        self.assertNotIn("lighting changes", said)


class Names(unittest.TestCase):
    def test_every_name_is_defined(self):
        found = []
        for path in sorted(ENGINE.glob("*.py")):
            top = symtable.symtable(path.read_text(), str(path), "exec")
            known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            known |= set(dir(builtins)) | {"__file__"}

            def tables(t):
                yield t
                for c in t.get_children():
                    yield from tables(c)
            every = list(tables(top))
            known |= {s.get_name() for t in every for s in t.get_symbols() if s.is_declared_global() and s.is_assigned()}
            found += [f"{path.name}: {t.get_name()} (line {t.get_lineno()}) reads {s.get_name()}" for t in every for s in t.get_symbols()
                      if s.is_referenced() and s.is_global() and s.get_name() not in known]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
