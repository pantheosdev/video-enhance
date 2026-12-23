"""Bugs found by the second December 2026 review: 10-bit colour fixes, changing text, film on interlaced video,
black bars, and wide HD without a colour tag."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ENGINE = os.environ.get("ENHANCE_ENGINE") or str(next(p for p in (HERE / "enhance.py", HERE / "video-enhance/enhance.py") if p.exists()))
sys.path.insert(0, str(Path(ENGINE).parent))
import enhance

W, H = 320, 180
PLAIN = ["--model", "lanczos", "--cleanup", "off", "--res", "720", "--sharpen", "0", "--fps", "keep", "--no-audio"]


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def write(path, pictures, *encoder, rate="24", tool="ffmpeg"):
    h, w = pictures[0].shape[:2]
    subprocess.run([tool, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", rate, "-i", "-",
                    *encoder, str(path)], input=b"".join(p.tobytes() for p in pictures), check=True)


def read(path, w=W, h=H, pix="rgb24"):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3 if pix == "rgb24" else 1)


def scene(i, w=W, h=H, lo=20, hi=230):
    """A textured picture that moves sideways."""
    y, x = np.mgrid[:h, :w]
    x = x + 3 * i
    g = 0.5 + 0.25 * np.sin(x / 9.0) + 0.25 * np.sin(y / 7.0 + x / 31.0)
    return np.stack([lo + (hi - lo) * g, lo + (hi - lo) * g * 0.9, lo + (hi - lo) * (0.2 + 0.7 * g)], 2).astype(np.uint8)


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def export(self, src, *options):
        out = self.root / "out.mp4"
        run = subprocess.run([sys.executable, ENGINE, *options, "--out", str(out), "--overwrite", str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-1500:])
        return out, run.stdout



class TenBit(Case):
    def faded(self, name, *encoder):
        src = self.root / name
        write(src, [scene(i, lo=70, hi=200) for i in range(24)], *encoder)
        return src

    def test_faded_video_keeps_its_light(self):
        """The levels fix used 8-bit numbers on 10-bit video, which came out nearly black."""
        results = {}
        for name, pix in (("eight.mkv", "yuv420p"), ("ten.mkv", "yuv420p10le"), ("twelve.mkv", "yuv422p12le")):
            src = self.faded(name, "-vf", f"format={pix}", "-c:v", "ffv1")
            out, said = self.export(src, *PLAIN)
            self.assertIn("levels", said)
            results[name] = read(out).astype(float)
        for name in ("ten.mkv", "twelve.mkv"):
            self.assertLess(abs(results[name] - results["eight.mkv"]).mean(), 2.5, name)
        self.assertGreater(results["ten.mkv"].mean(), 100)

    def test_colour_cast_and_pale_colours(self):
        def pictures():
            for i in range(24):
                g = scene(i).mean(axis=2, keepdims=True) * 0.7 + 40
                yield np.clip(g + np.array([14, 0, -14]), 0, 255).astype(np.uint8)
        frames, got = list(pictures()), {}
        for pix in ("yuv420p", "yuv420p10le"):
            src = self.root / f"{pix}.mkv"
            write(src, frames, "-vf", f"format={pix}", "-c:v", "ffv1")
            out, said = self.export(src, *PLAIN)
            self.assertIn("colour cast", said)
            got[pix] = read(out).astype(float)
        self.assertLess(abs(got["yuv420p"] - got["yuv420p10le"]).mean(), 2.5)

    def test_a_ruined_preparation_is_noticed(self):
        """The final check compared the result with the prepared picture only, so it called a black export good."""
        src = self.faded("clip.mkv", "-vf", "format=yuv420p", "-c:v", "ffv1")
        code = ("import sys;sys.path.insert(0,%r);import enhance;old=enhance.build_plan\n"
                "def dark(*a):\n p=old(*a);p['pre_filters']+=\",lutyuv=y='val*0.3'\";return p\n"
                "enhance.build_plan=dark;sys.exit(enhance.main(sys.argv[1:]))" % str(Path(ENGINE).parent))
        run = subprocess.run([sys.executable, "-c", code, *PLAIN, "--out", str(self.root / "dark.mp4"), str(src)], capture_output=True, text=True)
        self.assertIn("than the original", run.stdout, run.stderr[-800:])


class Text(Case):
    def counter(self, i):
        import cv2
        f = np.full((H, W, 3), (70, 90, 105), np.uint8)
        cv2.putText(f, f"{10 + i // 10}:{(i // 10 * 37) % 60:02d}", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, (240, 240, 240), 5)
        return f

    def test_changing_text_is_not_melted(self):
        frames = [self.counter(i) for i in range(60)]
        for name, codec in (("exact.mkv", ["-c:v", "ffv1"]), ("small.mp4", ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"])):
            src = self.root / name
            write(src, frames, *codec)
            out, _ = self.export(src, *PLAIN, "--no-color")
            was, now = read(src).astype(float), read(out).astype(float)
            self.assertEqual(len(now), len(was))
            worst = max(abs(a - b).mean() for a, b in zip(was, now))
            self.assertLess(worst, 2.5, f"{name}: a picture that was never in the video")

    def test_dropped_camera_frames_are_still_filled(self):
        frames = [scene(i) for i in range(36)]
        for i in (9, 17, 18, 27):
            frames[i] = frames[i - 1]
        src = self.root / "camera.mkv"
        write(src, frames, "-c:v", "ffv1")
        out, said = self.export(src, *PLAIN, "--no-color")
        self.assertIn("fill", said)
        now = read(out).astype(float)
        for i in (9, 17, 27):
            self.assertGreater(abs(now[i] - now[i - 1]).mean(), 3, f"frame {i} still stands still")
            self.assertLess(abs(now[i] - scene(i).astype(float)).mean(), 8, i)

    def test_rule(self):
        pics = lambda moves: np.stack([scene(m, 64, 36)[:, :, 1] for m in moves]).astype(np.float32)
        self.assertEqual(enhance.held_gaps(np, pics([0, 1, 1, 3, 4]), "00100"), [])
        self.assertEqual(enhance.held_gaps(np, pics([0, 0, 40, 40, 80, 80]), "010101"), [])      # evenly spaced pictures: a slow camera
        text = np.zeros((9, 36, 64), np.float32)
        text[3:6, 10:15, 10:20] = 200
        text[6:, 10:15, 30:40] = 200
        self.assertEqual(enhance.held_gaps(np, text, "011011011"), [3, 6])

    def test_small_things_that_move(self):
        """A person far from a camera that skips frames stopped and jumped: too little of the picture changed."""
        y, x = np.mgrid[:360, :640]
        ground = 60 + 20 * np.sin(x / 90) + 15 * np.cos(y / 70)

        def person(i, speed):
            return np.where((abs(x - 100 - i * speed) < 9) & (abs(y - 200) < 26), 200, ground)

        def clock(i, row):
            f = ground.copy()
            f[300:340, 560:584] = np.where(np.random.default_rng(1000 * row + i).integers(0, 2, (5, 3)).repeat(8, 0).repeat(8, 1), 235, 20)
            return f

        def typing(i, _):
            f = ground.copy()
            letters = np.random.default_rng(5)
            for k in range(i // 3 + 1):
                f[100:120, 40 + 16 * k:52 + 16 * k] = np.where(letters.integers(0, 2, (5, 3)).repeat(4, 0).repeat(4, 1), 235, 20)
            return f

        def held(draw, how, repeats):
            pics, real = [], 0
            for i, r in enumerate(repeats):
                real = i if r == "0" else real
                pics.append(draw(real, how).reshape(36, 10, 64, 10).mean((1, 3)).astype(np.float32) if real == i else pics[-1])
            return len(enhance.held_gaps(np, np.stack(pics), repeats))
        for repeats in ("01100" * 9, "01" * 22, "011" * 15):
            for speed in (3, 5):
                self.assertEqual(held(person, speed, repeats), 0, (repeats[:5], speed))
        def three(i, _):
            f = ground
            for vx, vy, x0, y0 in ((4, 0, 80, 60), (-3, 1, 500, 150), (1, -3, 330, 300)):
                f = np.where((abs(x - x0 - i * vx) < 9) & (abs(y - y0 - i * vy) < 14), 200, f)
            return f
        for repeats in ("01100" * 9, "01" * 22, "011" * 15):
            self.assertLessEqual(held(three, 0, repeats), 1, repeats[:5])       # each its own way
        for row in range(5):
            self.assertEqual(held(clock, row, "011" * 15), 14, row)
        noise = np.random.default_rng(1).normal(0, 4, (45, 360, 640))
        self.assertEqual(held(lambda i, row: clock(i, row) + noise[i], 0, "011" * 15), 14)
        self.assertEqual(held(typing, 0, "011" * 15), 14)

    def test_shape_on_a_plain_ground_glides(self):
        """RIFE 4.25 let it stand still and then jump, at moments other than halfway."""
        frames = []
        for i in range(16):
            f = np.full((360, 640, 3), 20, np.uint8)
            f[120:172, 60 + 24 * i:78 + 24 * i] = (230, 200, 160)
            frames.append(f)
        src = self.root / "shape.mkv"
        write(src, frames, "-c:v", "ffv1", rate="15")
        out, _ = self.export(src, *PLAIN, "--no-color", "--fps", "60")
        now = read(out, 640, 360).astype(float)
        self.assertEqual(len(now), 64)
        for i in range(2, 58):
            row = now[i][146].mean(1) > 100
            self.assertTrue(row.any(), i)
            self.assertLess(abs(np.flatnonzero(row).mean() - (68.5 + 6 * i)), 3, i)

    def test_busy_picture_at_25(self):
        """The test pattern at 25 pictures a second with two of five missing: two gaps stood still."""
        src, whole = self.root / "skip.mp4", "testsrc2=s=640x360:r=25:d=3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", whole, "-vf", "select='not(eq(mod(n\\,5)\\,1))*not(eq(mod(n\\,5)\\,2))'",
                        "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
        out, said = self.export(src, *PLAIN, "--no-color")
        now = read(out).astype(float)
        self.assertIn("fill", said)
        self.assertLessEqual(sum(abs(a - b).mean() < 0.25 for a, b in zip(now[4:-4], now[5:-4])), 2)

    def test_thin_moving_bar_is_filled(self):
        frames = []
        for i in range(60):
            f = np.full((360, 640, 3), 20, np.uint8)
            k = i - (i % 5 if i % 5 in (1, 2) else 0)
            f[:, 6 * k:6 * k + 6] = 255
            frames.append(f)
        src = self.root / "bar.mkv"
        write(src, frames, "-c:v", "ffv1")
        out, _ = self.export(src, *PLAIN, "--no-color")
        now = read(out).astype(float)
        still = sum(abs(a - b).mean() < 0.25 for a, b in zip(now[4:-4], now[5:-4]))
        self.assertLessEqual(still, 2)


class Film(Case):
    def test_film_on_interlaced_video(self):
        """24 pictures a second stored as 59.94 fields: every real picture back, none made twice."""
        film = self.root / "film.mkv"
        write(film, [scene(i, 720, 480) for i in range(150)], "-c:v", "ffv1", rate="24000/1001")
        src = self.root / "tape.mpg"
        ff("-i", film, "-vf", "telecine=first_field=top:pattern=23,setfield=tff,format=yuv420p", "-c:v", "mpeg2video", "-q:v", "2", "-flags",
           "+ilme+ildct", "-r", "30000/1001", src)
        out, said = self.export(src, *PLAIN, "--no-color", "--fps", "auto")
        rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(out)],
                              capture_output=True, text=True).stdout.strip()
        self.assertEqual(Fraction(rate), Fraction(24000, 1001))
        real, got = read(film).astype(float), read(out).astype(float)
        self.assertLess(abs(len(got) - len(real)), 4)
        offset = min(range(-2, 3), key=lambda o: abs(got[20] - real[20 + o]).mean())
        errors = [abs(got[i] - real[i + offset]).mean() for i in range(5, 140)]
        self.assertLess(max(errors), 6)

    def test_real_interlaced_video_keeps_every_field(self):
        fields = self.root / "fields.mkv"
        write(fields, [scene(i, 720, 480) for i in range(240)], "-c:v", "ffv1", rate="60000/1001")
        src = self.root / "tape.mpg"
        ff("-i", fields, "-vf", "interlace=scan=tff,setfield=tff,format=yuv420p", "-c:v", "mpeg2video", "-q:v", "2", "-flags", "+ilme+ildct", src)
        out, _ = self.export(src, *PLAIN, "--no-color", "--fps", "auto")
        self.assertGreater(len(read(out)), 230)


class Bars(Case):
    def test_black_bars_do_not_change_the_treatment(self):
        rng = np.random.default_rng(3)
        noisy = [np.clip(scene(i, 640, 268).astype(float) + rng.normal(0, 5, (268, 640, 1)), 0, 255).astype(np.uint8) for i in range(30)]
        found = {}
        for name, vf in (("plain", "null"), ("bars", "pad=640:360:0:46"), ("pillars", "pad=960:268:160:0")):
            src = self.root / f"{name}.mp4"
            write(src, noisy, "-vf", f"{vf},format=yuv420p", "-c:v", "libx264", "-crf", "14")
            found[name] = self.measure(src)
        for name in ("bars", "pillars"):
            for key, most in dict(noise=0.4, l_mid=0.02, l_p90=0.02, bpp=0.05, y_lo=4).items():
                self.assertLess(abs(found[name][key] - found["plain"][key]), most, (name, key, found))

    def test_dark_scenes_are_not_bars(self):
        rng = np.random.default_rng(3)
        dark = scene(0, 640, 360).astype(float) * 0.5
        dark[:60] = 3
        dark = [np.clip(dark + rng.normal(0, 3, dark.shape), 0, 255).astype(np.uint8) for _ in range(5)]
        gray = [f.mean(axis=2).astype(np.uint8) for f in dark]
        self.assertIsNone(enhance.picture_area(np, gray))
        still = [np.zeros((360, 640), np.uint8)] * 5
        self.assertIsNone(enhance.picture_area(np, still))
        barred = [np.pad(g[60:300], ((60, 60), (0, 0))) for g in gray]
        self.assertEqual(enhance.picture_area(np, barred), (0, 62, 640, 236))      # two lines inside the soft edge

    def measure(self, src):
        out = subprocess.run([sys.executable, "-c", f"""
import sys, json; sys.path.insert(0, {str(Path(ENGINE).parent)!r}); import enhance
real = enhance.build_plan
def keep(*a):
    p = real(*a); print('@@' + json.dumps({{k: v for k, v in p['analysis'].items() if isinstance(v, (int, float))}})); return p
enhance.build_plan = keep; enhance.main(['--dry-run', {str(src)!r}])"""], capture_output=True, text=True)
        line = [x for x in out.stdout.splitlines() if x.startswith("@@")]
        self.assertTrue(line, out.stdout[-800:] + out.stderr[-800:])
        return json.loads(line[0][2:])


class Colour(Case):
    def test_untagged_wide_hd(self):
        """1280x536 without a colour tag is HD video, whatever its height."""
        bars = np.zeros((536, 1280, 3), np.uint8)
        for i, c in enumerate(((200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (180, 180, 180))):
            bars[:, i * 256:(i + 1) * 256] = c
        src = self.root / "wide.mp4"
        write(src, [bars] * 12, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "8", "-bsf:v",
              "h264_metadata=matrix_coefficients=2:colour_primaries=2:transfer_characteristics=2")
        out, _ = self.export(src, *PLAIN, "--no-color")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=1280:536:in_color_matrix=bt709,format=rgb24",
                              "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        got = np.frombuffer(raw, np.uint8).reshape(536, 1280, 3)
        for i in range(5):
            self.assertLess(abs(got[268, i * 256 + 128].astype(int) - bars[268, i * 256 + 128]).max(), 8, i)

    def patches(self, path, w=1280, h=720):
        """The middle of each of eight upright bars."""
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", f"scale={w}:{h}:in_color_matrix=bt709:flags=area,format=rgb24",
                              "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        f = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        return f[h // 2, w // 16::w // 8].astype(int)

    def coded(self, name, levels, trc, *tags):
        """Grey bars with these 10-bit signal levels (0..1)."""
        y = np.tile(np.repeat(np.round(64 + np.array(levels) * 876).astype("<u2"), 80), (360, 1))
        src = self.root / name
        params = "" if "file-only" in tags else f":colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc"
        named = ["-color_primaries", "bt2020", "-color_trc", trc, "-colorspace", "bt2020nc", "-tag:v", "hvc1"]
        made = self.root / ("plain_" + name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "640x360", "-r", "24", "-i", "-", "-c:v", "libx265",
                        "-x265-params", "log-level=error" + params, *named, str(made)],
                       input=(y.tobytes() + np.full(640 * 360 // 2, 512, "<u2").tobytes()) * 12, check=True)
        ff("-i", made, "-c", "copy", *named, src)       # now the file names the colours, whatever the frames say
        self.assertEqual(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=color_transfer", "-of", "csv=p=0", str(src)],
                                        capture_output=True, text=True).stdout.strip(), trc)
        return src

    def test_hdr_white_is_white(self):
        """Normal white (203 nits) came out light grey and everything else dim. Levels follow the standards."""
        if not any(Path(p).exists() for p in ("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", "/usr/local/opt/ffmpeg-full/bin/ffmpeg")):
            self.skipTest("Requires Homebrew ffmpeg-full")

        def pq(n):
            x = (n / 10000) ** 0.1593017578125
            return ((0.8359375 + 18.8515625 * x) / (1 + 18.6875 * x)) ** 78.84375
        nits = [0.005, 20, 50, 100, 203, 400, 700, 1000]
        for name, levels, trc, *tags in (("pq.mp4", [pq(n) for n in nits], "smpte2084"), ("tag.mp4", [pq(n) for n in nits], "smpte2084", "file-only"),
                                         ("hlg.mp4", [0.0, 0.34, 0.5, 0.63, 0.75, 0.86, 0.945, 1.0], "arib-std-b67")):
            out, _ = self.export(self.coded(name, levels, trc, *tags), *PLAIN, "--no-color")
            got = self.patches(out)
            self.assertLess(np.ptp(got, axis=1).max(), 4, name)                      # grey stays grey
            grey = got.mean(axis=1)
            self.assertLess(grey[0], 12, name)
            self.assertTrue((np.diff(grey) > 0).all(), (name, grey))                # brighter light stays brighter
            self.assertLess(abs(grey[2] - 255 * (50 / 203) ** (1 / 2.4)), 6, (name, grey))     # as a normal screen shows it
            self.assertGreater(grey[4], 228, (name, grey))

    def test_wide_colours(self):
        """BT.2020 colours in normal video were read as HD colours: red became orange-brown, all of it pale."""
        # Homebrew's plain ffmpeg can't make this clip
        full = next((p for p in ("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", "/usr/local/opt/ffmpeg-full/bin/ffmpeg") if Path(p).exists()), None)
        if not full:
            self.skipTest("Requires Homebrew ffmpeg-full")
        colours = [(200, 40, 40), (40, 180, 40), (40, 40, 200), (200, 190, 40), (180, 180, 180), (220, 150, 120), (20, 20, 20), (120, 60, 140)]
        f = np.repeat(np.array(colours, np.uint8)[None], 720, 0).repeat(160, 1)
        for pri, mat, zmat in (("bt2020", "bt2020nc", "bt2020nc"), ("smpte432", "bt709", "bt709")):
            src = self.root / f"{pri}.mp4"
            write(src, [f] * 12, "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le,setparams=color_trc=bt709:color_primaries=bt709:colorspace=bt709:range=tv,zscale=t=linear:npl=100,format=gbrpf32le,"
                  f"zscale=p={pri}:t=bt709:m={zmat}:r=tv,format=yuv420p10le", "-c:v", "libx265", "-x265-params", "log-level=error", "-color_primaries", pri,
                  "-color_trc", "bt709", "-colorspace", mat, "-tag:v", "hvc1", tool=full)
            out, said = self.export(src, *PLAIN, "--no-color")
            self.assertIn("wide colours", said)
            self.assertLess(abs(self.patches(out) - np.array(colours)).max(), 9, pri)

    def test_scene_colours_are_left_alone(self):
        self.assertEqual(self.fixes(y_lo=36, y_hi=226, chroma=6.2, chroma_hi=34, u_off=.4, v_off=-.8, calm_mag=1.2), [])       # dark shirt, white wall
        self.assertEqual(self.fixes(y_lo=34, y_hi=235, chroma=47, chroma_hi=91, u_off=-.1, v_off=7.9, calm_mag=12.5), [])     # colourful, warm wall
        self.assertEqual(self.fixes(y_lo=45, y_hi=190, chroma=8, chroma_hi=30, u_off=7, v_off=-5, calm_mag=8.8), ["levels", "colour cast"])

    def test_dark_things_in_good_light_are_not_lifted(self):
        """Black hair and clothes turned grey in daylight video. Now offered as Gentle, not done by itself."""
        light = dict(l_mid=.36, l_p90=.91, local_share=.27, zone_share=.52, shade_near=.79)
        plan = self.made(**light)
        self.assertIsNone(plan["zones"])
        self.assertTrue(plan["shade_hint"])
        self.assertTrue(self.made("--shadows", "gentle", **light)["zones"]["local"])
        self.assertGreater(self.made("--shadows", "strong", **light)["zones"]["max"], 3)
        self.assertIsNotNone(self.made(l_mid=.33, l_p90=.7, local_share=.3, zone_share=.5, shade_near=.45)["zones"])         # a backlit room

    def made(self, *options, **measured):
        """The plan of a plain clip with these measurements put in."""
        if not hasattr(self, "clip"):
            self.clip = self.root / "clip.mkv"
            write(self.clip, [scene(i) for i in range(12)], "-c:v", "ffv1")
        code = f"""
import sys, json; sys.path.insert(0, {str(Path(ENGINE).parent)!r}); import enhance
look, build = enhance.analyse_video, enhance.build_plan
def seen(*a):
    r = look(*a); r.update(json.loads({json.dumps(measured)!r})); return r
def keep(*a):
    p = build(*a); print('@@' + json.dumps(p, default=str)); return p
enhance.analyse_video, enhance.build_plan = seen, keep; enhance.main(['--dry-run', *{list(options)!r}, {str(self.clip)!r}])"""
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        line = [x for x in out.stdout.splitlines() if x.startswith("@@")]
        self.assertTrue(line, out.stdout[-600:] + out.stderr[-600:])
        return json.loads(line[0][2:])

    def fixes(self, **measured):
        return self.made("--shadows", "off", l_mid=.5, l_p90=.8, **measured)["color"]


class Files(Case):
    def test_every_size_can_be_prepared(self):
        """ffv1 refuses four slices when a side is 4n+3 pixels, so those videos failed at once."""
        for w, h in [(w, 66) for w in range(64, 80)] + [(66, h) for h in range(64, 80)] + [(853, 479), (1279, 719), (606, 1079)]:
            run = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=gray:s={w}x{h}:r=10:d=0.2", "-pix_fmt", "yuv420p", "-c:v", "ffv1", "-level", "3", "-g", "1",
                                  *enhance.slices(w, h), "-f", "null", "-"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, (w, h, run.stderr[-200:]))
        self.assertEqual(enhance.slices(1920, 1080), ["-slices", "4"])
        src = self.root / "odd.mkv"
        write(src, [scene(i, 427, 239) for i in range(8)], "-c:v", "ffv1", "-pix_fmt", "yuv444p")
        self.export(src, *PLAIN)

    def test_skipped_frames_keep_the_rate(self):
        """30 a second with every 20th picture missing was exported at 28.65, without some real pictures."""
        for skip in (30, 20, 10):
            src = self.root / f"skip{skip}.mp4"
            ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=5", "-vf", f"select='mod(n+7,{skip})'", "-fps_mode", "vfr", "-enc_time_base", "1/90000", "-c:v", "libx264", src)
            r, avg = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate,avg_frame_rate", "-of", "csv=p=0", str(src)],
                                    capture_output=True, text=True).stdout.strip().split(",")
            self.assertEqual(enhance.frame_rate_from_times(src, 0, 5, 0, Fraction(r)), 30, (skip, r, avg))
        night = self.root / "night.mp4"       # really slower: 30 by day, 12 at night, half of the time each
        ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=60:d=6", "-vf", "select='if(lt(t,1),not(mod(n,2)),not(mod(n,5)))'", "-fps_mode", "vfr", "-enc_time_base", "1/90000", "-c:v", "libx264", night)
        self.assertGreaterEqual(enhance.frame_rate_from_times(night, 0, 6, 0, Fraction(60)), 29)

    def test_main_sound_track(self):
        """The track marked as the main one; without a mark, the first."""
        for mark, tone in (("default", 2000), ("0", 300)):
            with self.subTest(mark=mark):
                src = self.root / f"two-{mark}.mkv"
                ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=2", "-f", "lavfi", "-i", "sine=f=300:d=2", "-f", "lavfi", "-i", "sine=f=2000:d=2", "-map", "0", "-map", "1", "-map", "2",
                   "-c:v", "libx264", "-c:a", "aac", "-default_mode", "passthrough", "-disposition:a:0", "0", "-disposition:a:1", mark, src)
                out, _ = self.export(src, *[o for o in PLAIN if o != "--no-audio"], "--keep-audio")
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
                x = np.frombuffer(raw, "<i2")[8000:24000].astype(float)
                self.assertLess(abs(np.argmax(abs(np.fft.rfft(x))) - tone), 20)

    def test_chapters_and_timecode(self):
        plain, marks, src = self.root / "plain.mp4", self.root / "marks.txt", self.root / "film.mov"
        ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=2", "-c:v", "libx264", plain)
        marks.write_text(";FFMETADATA1\n" + "".join(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={a}\nEND={a + 1000}\ntitle={n}\n" for a, n in ((0, "One\\; a"), (1000, "Two"))))
        ff("-i", plain, "-i", marks, "-map", "0:v", "-map_chapters", "1", "-c", "copy", "-timecode", "01:02:03:04", src)

        def look(*options):
            out = self.root / ("out.mov" if "--prores" in options else "out.mp4")
            run = subprocess.run([sys.executable, ENGINE, *PLAIN, *options, "--out", str(out), "--overwrite", str(src)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout[-900:])
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-of", "json", "-show_chapters", "-show_streams", str(out)], capture_output=True, text=True).stdout)
            codes = {(s.get("tags") or {}).get("timecode") for s in info["streams"]} - {None}
            return [(c["tags"]["title"], round(float(c["start_time"]), 1), round(float(c["end_time"]), 1)) for c in info["chapters"]], codes
        self.assertEqual(look("--prores"), ([("One; a", 0, 1), ("Two", 1, 2)], {"01:02:03:04"}))
        self.assertEqual(look("--slow", "2"), ([("One; a", 0, 2), ("Two", 2, 4)], set()))
        self.assertEqual(look("--preview", "--start", "0.5", "--preview-seconds", "1")[0], [("One; a", 0, .5), ("Two", .5, 1)])

    def test_unreadable_file_leaves_nothing_behind(self):
        src = self.root / "broken.mp4"
        src.write_bytes(b"not a video" * 500)
        run = subprocess.run([sys.executable, ENGINE, *PLAIN, "--out", str(self.root / "o.mp4"), str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertEqual([p.name for p in self.root.iterdir()], ["broken.mp4"], run.stdout)

    def test_full_disk_is_named(self):
        src = self.root / "clip.mkv"
        write(src, [scene(i) for i in range(12)], "-c:v", "ffv1")
        code = (f"import sys;sys.path.insert(0,{str(Path(ENGINE).parent)!r});import enhance\n"
                "real=enhance.free_space;left=[None]\n"
                "enhance.free_space=lambda p: 3e6 if left[0] else real(p)\n"
                "def stop(*a,**k):\n left[0]=1; raise enhance.Stop('The AI clean-up failed. Run again with --cleanup off.')\n"
                "enhance.extract=stop;sys.exit(enhance.main(sys.argv[1:]))")
        run = subprocess.run([sys.executable, "-c", code, *PLAIN, "--no-color", "--out", str(self.root / "o.mp4"), str(src)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("The disk is full. Free up space", run.stdout)
        self.assertNotIn("--cleanup off", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
