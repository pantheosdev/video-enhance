"""Exports that go straight from video to video (plain resizing) must carry the output's colour labels, not the source's.

Old video names its colours differently from HD. FFmpeg passes those names along with the pictures, and they won over the
ones asked for, so the final check refused the finished export."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "enhance.py").exists() else ROOT / "video-enhance"        # the Git checkout
ENGINE = ROOT / "enhance.py"
PLAIN = "--model", "lanczos", "--cleanup", "off", "--no-color"


def make(path, size, kind, matrix):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=25:d=0.4", "-vf",
                    f"format=yuv420p,setparams=range=limited:colorspace={matrix}:color_primaries={kind}:color_trc={kind}",
                    "-c:v", "libx264", "-crf", "12", str(path)], check=True, stdin=subprocess.DEVNULL)


def red(path, size, named):
    """A plain red picture, written as its exact HD numbers: 63 in brightness, 102 and 240 in colour."""
    w, h = map(int, size.split("x"))
    frame = bytes([63]) * (w * h) + bytes([102]) * (w * h // 4) + bytes([240]) * (w * h // 4)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size, "-r", "25", "-i", "-",
                    *(["-vf", f"setparams=colorspace={named}"] if named else []), "-c:v", "libx264", "-crf", "8", str(path)], input=frame * 10, check=True)


def middle(path):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "crop=16:16", "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
    return raw[100], raw[256 + 30], raw[320 + 30]


def labels(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                   "stream=color_space,color_transfer,color_primaries", "-of", "json", str(path)])
    return set(json.loads(out)["streams"][0].values())


class ColourTags(unittest.TestCase):
    def run_engine(self, engine, src, out, *options):
        return subprocess.run([sys.executable, "-W", "ignore", str(engine), *options, "--fps", "keep", "--no-audio",
                               "--out", str(out), str(src)], stdin=subprocess.DEVNULL, capture_output=True, text=True)

    def enhance(self, src, out, *options):
        r = self.run_engine(ENGINE, src, out, *options)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-600:])
        return r.stdout

    def export(self, size, kind, matrix, want, *options):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "in.mp4", Path(d) / "out.mp4"
            make(src, size, kind, matrix)
            self.enhance(src, out, *options)
            self.assertEqual(labels(out), {want})

    def test_american_sd(self):
        self.export("320x240", "smpte170m", "smpte170m", "bt709", "--scale", "2", *PLAIN)

    def test_european_sd(self):
        self.export("320x240", "bt470bg", "bt470bg", "bt709", "--scale", "2", *PLAIN)

    def test_mixed_labels(self):
        self.export("320x240", "bt470bg", "smpte170m", "bt709", "--scale", "2", *PLAIN)

    def test_faithful_copy(self):
        for kind in ("smpte170m", "bt470bg"):
            with self.subTest(kind):
                self.export("320x240", kind, kind, "smpte170m", "--evidence")

    def test_unnamed_hd_keeps_its_colours(self):
        """Much HD video names no colours. FFmpeg took it for SD, and faithful copies came out in slightly other colours."""
        for options in (("--evidence",), PLAIN):
            with self.subTest(options), tempfile.TemporaryDirectory() as d:
                src, out = Path(d) / "in.mp4", Path(d) / "out.mp4"
                red(src, "1280x720", None)
                self.enhance(src, out, *options)
                for got, want in zip(middle(out), (63, 102, 240)):
                    self.assertAlmostEqual(got, want, delta=2)

    def test_rare_kinds_are_converted(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "in.mp4", Path(d) / "out.mp4"
            red(src, "1280x720", "smpte240m")
            self.enhance(src, out, "--evidence")
            self.assertNotEqual(middle(out), middle(src))
            self.assertEqual(labels(out), {"bt709"})

    def test_an_export_that_failed_before_can_be_finished(self):
        """Its parts are kept and used again. They carry the source's names, and naming only new parts wasn't enough."""
        with tempfile.TemporaryDirectory() as d:
            src, out, old = Path(d) / "in.mp4", Path(d) / "out.mp4", Path(d) / "old"
            make(src, "320x240", "smpte170m", "smpte170m")
            shutil.copytree(ROOT, old, ignore=lambda folder, names: [n for n in names if not n.endswith(".py")] if Path(folder) == ROOT else names)
            for name in ("tools", "venv"):
                if (ROOT / name).exists():
                    (old / name).symlink_to(ROOT / name)
            text = (old / "enhance.py").read_text()
            before = re.sub(r'    filters = f"\{filters\},setparams=[^\n]*\n', "", text, count=1)
            before = before.replace('"-colorspace", colour, "-color_primaries", colour, "-color_trc", colour, "-t"', '"-t"', 1)
            self.assertLess(len(before), len(text) - 150)
            (old / "enhance.py").write_text(before)
            failed = self.run_engine(old / "enhance.py", src, out, "--scale", "2", *PLAIN)
            self.assertIn("colour tags do not match", failed.stdout + failed.stderr)
            again = self.enhance(src, out, "--scale", "2", *PLAIN)
            self.assertRegex(again, "(?i)reus|resum|continu")
            self.assertEqual(labels(out), {"bt709"})

    def test_sharpening_keeps_light_and_colour(self):
        """The filter rounds down. In 8 bits every sharpened export lost a level of light and turned slightly green."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "grainy.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=0.4", "-vf",
                            "eq=saturation=0.5,noise=alls=12:allf=t,format=yuv420p,setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                            "-c:v", "libx264", "-crf", "8", str(src)], check=True, stdin=subprocess.DEVNULL)

            def means(path):
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=640:360:flags=area", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
                n, size = 640 * 360, 640 * 360 * 3 // 2
                planes = [b"".join(raw[i + a:i + b] for i in range(0, len(raw), size)) for a, b in ((0, n), (n, n * 5 // 4), (n * 5 // 4, size))]
                return [sum(q) / len(q) for q in planes]
            for options in ((), ("--grain", "3"), ("--prores",)):
                got = []
                for sharpen in ("0", "0.3"):
                    out = Path(tmp) / f"out{len(options)}{sharpen}{''.join(options[:1])}.{'mov' if '--prores' in options else 'mp4'}"
                    subprocess.run([sys.executable, str(ENGINE), *PLAIN, *options, "--sharpen", sharpen, "--fps", "keep", "--scale", "2", "--out", str(out), str(src)],
                                   check=True, capture_output=True)
                    got.append(means(out))
                for soft, sharp in zip(*got):
                    self.assertAlmostEqual(soft, sharp, delta=0.2, msg=str(options))

    def test_hd_is_unchanged(self):
        self.export("1280x720", "bt709", "bt709", "bt709", *PLAIN)


if __name__ == "__main__":
    unittest.main()
