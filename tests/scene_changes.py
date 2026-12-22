"""Scene changes in dark video are found, and one shot with movement, a flash or a fade isn't cut up."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance

A = "mandelbrot=s=640x360:rate=15:start_scale=0.5:end_scale=0.1:end_pts=300"
B = "smptebars=s=640x360:rate=15,hflip,vflip"
ALIKE = "gradients=s=640x360:rate=15:c0=0x908070:c1=0x202840:x0=100:y0=50:x1=500:y1=300:speed=0.01:seed=3"
C = "testsrc2=s=640x360:rate=15"


class SceneChanges(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def cuts(self, sources, graph):
        film = self.root / "prep.mkv"
        cmd = ["ffmpeg", "-v", "error", "-y"]
        for s in sources:
            cmd += ["-f", "lavfi", "-i", s]
        subprocess.run([*cmd, "-filter_complex", graph, "-c:v", "ffv1", str(film)], check=True)
        found = enhance.scene_cuts(film, 15, enhance.frame_count(film))
        self.assertEqual([p.name for p in self.root.iterdir()], ["prep.mkv"])      # nothing left behind
        return found

    def test_cuts_at_any_brightness(self):
        for bright in (1, 0.3, 0.12):
            for noise in (0, 6):
                with self.subTest(bright=bright, noise=noise):
                    self.assertEqual(self.cuts((A, B, C), "".join(
                        f"[{i}]trim=end_frame=20,format=yuv420p,setsar=1[v{i}];" for i in range(3)) + "[v0][v1][v2]concat=n=3,"
                        f"lutyuv=y='16+(val-16)*{bright}':u='128+(val-128)*{bright}':v='128+(val-128)*{bright}',"
                        f"noise=c0s={noise}:c0f=t"), [20, 40])

    def test_noise_as_strong_as_the_cut(self):
        # Noise makes every pair of frames differ, so the cut hardly stands out until it is averaged away
        self.assertEqual(self.cuts((A, B, C), "".join(
            f"[{i}]trim=end_frame=20,format=yuv420p,setsar=1[v{i}];" for i in range(3)) + "[v0][v1][v2]concat=n=3,"
            "lutyuv=y='16+(val-16)*0.12':u='128+(val-128)*0.12':v='128+(val-128)*0.12',noise=c0s=20:c0f=t"), [20, 40])

    def test_scenes_laid_out_alike(self):
        self.assertEqual(self.cuts((A, ALIKE), "[0]trim=end_frame=20,format=yuv420p,setsar=1[a];[1]trim=end_frame=20,"
                                   "format=yuv420p,setsar=1[b];[a][b]concat=n=2,lutyuv=y='16+(val-16)*0.3'"), [20])

    def test_small_thing_jumping_over_a_plain_background(self):
        # A camera that repeats frames, so every move is a lone jump
        move = "[0][1]overlay=x='80*floor(n/6)':y=0,format=yuv420p"
        self.assertEqual(self.cuts(("color=0x101010:s=640x360:r=15:d=3", "color=0xc0c0c0:s=40x360:r=15:d=3"), move), [])

    def test_one_shot_stays_whole(self):
        dark = "lutyuv=y='16+(val-16)*0.3',noise=c0s=5:c0f=t"
        for name, change in {"plain": "null", "flash": "geq=lum='min(235,lum(X,Y)+70*eq(N,20))':cb='cb(X,Y)':cr='cr(X,Y)'",
                             "lights off": "lutyuv=y='val',geq=lum='16+(lum(X,Y)-16)*(1-0.7*gte(N,20))':cb='cb(X,Y)':cr='cr(X,Y)'",
                             "fade": "fade=out:0:40", "skips": "select='lt(mod(n,10),7)'"}.items():
            with self.subTest(name):
                self.assertEqual(self.cuts((A,), f"[0]trim=end_frame=45,format=yuv420p,{change},{dark}"), [])


if __name__ == "__main__":
    unittest.main()
