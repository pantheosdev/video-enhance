"""Faster leaves light noise in well-lit video to its upscaler (1.14): when, and what a finished export says."""
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance


def plan(cleanup=(0.6, "light"), noise=0.8, peak=1.0, p90=0.7, bpp=0.12, block=1.2, codec="h264", **more):
    made = dict(src_size=[1280, 720], out_size=[1920, 1080], ai_model="realesrgan-x2plus", ai_scale=2,
                cleanup=dict(zip(("strength", "level"), cleanup)),
                analysis=dict(noise=noise, noise_peak=peak, l_p90=p90, l_mid=0.4, bpp=bpp, block=block, codec=codec))
    made.update(more)
    return made


def args(**changes):
    return argparse.Namespace(**{**dict(faster=True, ai_4x=False, cleanup="auto"), **changes})


@unittest.skipUnless(enhance.LIGHT_WEIGHTS.exists(), "needs the lighter upscaler")
class Rule(unittest.TestCase):
    def test_light_noise_is_left(self):
        for made in (plan(), plan(cleanup=(1.0, "full")), plan(bpp=None), plan(noise=1.7, peak=2.5)):
            self.assertTrue(enhance.leave_noise(made, args()), made)
        self.assertTrue(enhance.leave_noise(plan(), args(cleanup="light")))

    def test_everything_else_keeps_noise_removal(self):
        for name, made in dict(noisy=plan(noise=2.1), noisy_part=plan(peak=6.0), dark=plan(p90=0.3), blocky=plan(block=3.0),
                               squeezed=plan(bpp=0.03), brightened=plan(tone={"gamma": 1.4}), shade=plan(zones={"max": 2}),
                               lights_change=plan(tone_phases=[{}]), grain=plan(shadow_grain=True), combine=plan(combine=True),
                               video_model=plan(ai_model="realbasicvsr"), no_upscaling=plan(ai_model=None),
                               off=plan(cleanup=(None, "off"))).items():
            self.assertFalse(enhance.leave_noise(made, args()), name)
        self.assertFalse(enhance.leave_noise(plan(cleanup=(1.0, "full")), args(cleanup="full")))     # asked for by hand
        self.assertFalse(enhance.leave_noise(plan(), args(faster=False)))
        self.assertFalse(enhance.leave_noise(plan(), args(ai_4x=True)))
        with mock.patch.object(enhance, "LIGHT_WEIGHTS", Path("/nowhere")):
            self.assertFalse(enhance.leave_noise(plan(), args()))

    def test_half_size_noise_removal_below_4k(self):
        for made in (plan(noise=5), plan(src_size=[640, 360], noise=5), plan(cleanup=(1.0, "full"), noise=8), plan(bpp=0.02)):
            self.assertTrue(enhance.half_clean(made, args()), made)
        for name, made in dict(dark=plan(p90=0.3), brightened=plan(tone={"gamma": 1.4}), shade=plan(zones={"max": 2}), grain=plan(shadow_grain=True),
                               lights_change=plan(tone_phases=[{}]), combine=plan(combine=True), hd=plan(src_size=[1920, 1080]), upright_hd=plan(src_size=[1080, 1920]),
                               no_upscaling=plan(ai_model=None), video_model=plan(ai_model="realbasicvsr"), off=plan(cleanup=(None, "off"))).items():
            self.assertFalse(enhance.half_clean(made, args()), name)
        self.assertFalse(enhance.half_clean(plan(cleanup=(1.0, "full")), args(cleanup="full")))      # asked for by hand
        self.assertFalse(enhance.half_clean(plan(), args(faster=False)))
        self.assertFalse(enhance.half_clean(plan(), args(ai_4x=True)))

    def test_only_the_plan_of_a_new_job_changes(self):
        with mock.patch.object(enhance, "build_plan", lambda *a: plan()):
            self.assertEqual(enhance.new_plan("a", {}, args(), {})["cleanup"], {"strength": None, "level": "light", "left": True})
            self.assertEqual(enhance.new_plan("a", {}, args(faster=False), {})["cleanup"]["strength"], 0.6)


class Advice(unittest.TestCase):
    def test_no_noise_removal_tip_when_it_is_left_out(self):
        settings = argparse.Namespace(evidence=False, no_color=False, shadows="auto", denoise="auto", cleanup="auto", faster=True, faces=False)
        for left in (True, False):
            made = plan(cleanup=(None, "light") if left else (0.6, "light"))
            made["cleanup"]["left"] = left
            text = " ".join(enhance.setting_suggestions(made, settings))
            (self.assertNotIn if left else self.assertIn)("oise removal", text)


@unittest.skipUnless(enhance.LIGHT_WEIGHTS.exists(), "needs the lighter upscaler")
class Export(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.src = self.root / "a.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=8", "-t", "3", "-vf",
                        "gblur=1,eq=brightness=0.2,format=yuv420p", "-c:v", "libx264", "-crf", "12", str(self.src)], check=True)

    def export(self, name, *extra, stop=None):
        p = subprocess.Popen([sys.executable, enhance.__file__, "--cleanup", "light", "--res", "720", "--fps", "keep", "--chunk-seconds", "1",
                              *extra, "--out", str(self.root / name), str(self.src)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, stdin=subprocess.DEVNULL)
        text = ""
        for line in p.stdout:
            text += line
            if stop and stop in line:
                p.send_signal(2)
        p.wait()
        self.assertEqual(p.returncode, 130 if stop else 0, text[-3000:])
        return text if stop else (self.root / name).with_suffix(".summary.txt").read_text()

    def test_report_stop_and_older_jobs(self):
        report = self.export("whole.mp4", "--faster")
        self.assertIn("light noise left to the upscaler", report)
        self.assertNotIn("noise clean-up (light", report)
        self.export("c.mp4", "--faster", stop="part 2/3")
        self.export("c.mp4", "--faster")
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        # Without Faster nothing changes
        self.assertIn("noise clean-up (light)", self.export("standard.mp4"))
        # A job begun before this version has the separate step in its saved plan, and keeps it
        self.export("b.mp4", "--faster", stop="part 2/3")
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        state["plan"]["cleanup"] = {"strength": 0.6, "level": "light"}
        (work / "state.json").write_text(json.dumps(state))
        self.assertIn("noise clean-up (light", self.export("b.mp4", "--faster"))

    def test_half_size_stop_and_older_jobs(self):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=8", "-t", "3", "-vf",
                        "gblur=1,eq=brightness=0.2,noise=c0s=14:c0f=t,format=yuv420p", "-c:v", "libx264", "-crf", "12", str(self.src)], check=True)
        self.assertIn("(light, at half size)", self.export("whole.mp4", "--faster"))
        self.export("c.mp4", "--faster", stop="part 2/3")
        self.export("c.mp4", "--faster")
        self.assertEqual((self.root / "c.mp4").read_bytes(), (self.root / "whole.mp4").read_bytes())
        self.assertNotIn("half size", self.export("standard.mp4"))
        # A job begun before this version cleaned whole frames, and goes on that way
        self.export("b.mp4", "--faster", stop="part 2/3")
        work, = self.root.glob(".enhance-*.work")
        state = json.loads((work / "state.json").read_text())
        state["half_clean"] = False
        (work / "state.json").write_text(json.dumps(state))
        self.assertNotIn("half size", self.export("b.mp4", "--faster"))


if __name__ == "__main__":
    unittest.main()
