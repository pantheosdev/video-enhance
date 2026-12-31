"""Faster's own network, without its weights: who gets it, what it sees, its quicker sums and its colours.

A small network with chance weights stands in for the real one, so this also runs where the weights aren't installed.
Whole exports are in own_export.py.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE if (HERE / "enhance.py").exists() else HERE / "video-enhance"))
import enhance
import own
import restore

GPU = torch.backends.mps.is_available()


def small(seed=1, half=True):
    torch.manual_seed(seed)
    net = own.network(16, (1, 1, 1)).eval()
    with torch.no_grad():
        net.o[1].weight.mul_(0.2)           # close to the video, as the real one is
    return net.half().to("mps") if half else net


def picture(h, w, seed):
    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(rng.uniform(0, 255, (h, w, 3)).astype(np.float32), (0, 0), 3)
    return np.clip((x - 127) * 6 + 110, 0, 255).round().astype(np.uint8)


class Suitable(unittest.TestCase):
    ARGS = dict(faster=True, evidence=False, ai_4x=False, ai_free=False, ai_mix=1, cleanup="auto", denoise="auto")

    def setUp(self):
        for target, name, value in ((enhance, "digest", lambda p: own.DIM_DIGEST if p == own.DIM_WEIGHTS else own.DIGEST), (enhance.platform, "machine", lambda: "arm64"),
                                    (enhance.sys, "platform", "darwin"),
                                    (enhance.subprocess, "check_output", lambda *a, **k: str(self.memory * 1024**3).encode())):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.memory = 16

    def gets_it(self, args={}, **plan):
        full = dict(src_size=[1280, 720], out_size=[2560, 1440], ai_model="realesrgan-x2plus", cleanup={"strength": 1.0}, analysis={"bits": 8})
        return enhance.own_network({**full, **plan}, argparse.Namespace(**{**self.ARGS, **args}))

    def test_who_gets_it(self):
        for plan in ({}, dict(src_size=[640, 360]), dict(src_size=[1080, 1920]), dict(src_size=[1920, 1088]),
                     dict(ai_model=None), dict(ai_model="realesrgan-x4plus"), dict(cleanup={"strength": 0.6}), dict(cleanup={"strength": None, "level": "light", "left": True}),
                     dict(worn=True, tone={"k": 1}), dict(cleanup={"strength": 0.6}, clean_night=True)):
            self.assertTrue(self.gets_it(**plan), plan)

    def test_dim_video_has_weights_of_its_own(self):
        dim = dict(cleanup={"strength": 0.6}, clean_night=True)
        with mock.patch.object(enhance, "digest", lambda p: {own.WEIGHTS: own.DIGEST}.get(p, "missing")):
            self.assertTrue(self.gets_it())
            self.assertFalse(self.gets_it(**dim))       # never the other weights: they left specks there
        with mock.patch.object(enhance, "digest", lambda p: {own.DIM_WEIGHTS: own.DIM_DIGEST}.get(p, "missing")):
            self.assertTrue(self.gets_it(**dim))
            self.assertFalse(self.gets_it())

    def test_who_does_not(self):
        for args in (dict(faster=False), dict(evidence=True), dict(ai_4x=True), dict(ai_free=True), dict(ai_mix=0.5),
                     dict(cleanup="off"), dict(cleanup="full"), dict(combine=True), dict(denoise="strong")):
            self.assertFalse(self.gets_it(args), args)
        for plan in (dict(src_size=[320, 240]), dict(src_size=[3840, 2160]), dict(analysis={"bits": 10}), dict(mix=0.3), dict(worn=True),
                     dict(ai_model="relayvsr"), dict(ai_model="realbasicvsr"), dict(cleanup={"strength": 0}), dict(cleanup={"strength": None}),
                     dict(ai_model=None, cleanup={"strength": 0})):
            self.assertFalse(self.gets_it(**plan), plan)

    def test_other_macs_and_files(self):
        self.memory = 8
        self.assertFalse(self.gets_it())
        self.memory = 16
        with mock.patch.object(enhance.platform, "machine", lambda: "x86_64"):
            self.assertFalse(self.gets_it())
        with mock.patch.object(enhance, "digest", lambda p: "something else"):
            self.assertFalse(self.gets_it())
        with mock.patch.object(enhance, "digest", mock.Mock(side_effect=FileNotFoundError)):       # weights not installed
            self.assertFalse(self.gets_it())
        with mock.patch.dict(sys.modules, {"own": None}):
            self.assertFalse(self.gets_it())


class SoftVideo(unittest.TestCase):
    """Soft video has weights of its own; every other kind, and soft video without them, goes the way it had."""
    GOOD = {own.WEIGHTS: own.DIGEST, own.DIM_WEIGHTS: own.DIM_DIGEST, own.SOFT_WEIGHTS: own.SOFT_DIGEST}

    def plan(self, digests=GOOD, suitable=True, **plan):
        full = dict(unblur=1.2, unblur_filter="undo", pre_filters="fps=30,undo,format=yuv420p", cleanup={"strength": 1.0, "level": "full"}, notes=[])

        def digest(p):
            if p not in digests:
                raise FileNotFoundError(p)
            return digests[p]
        with mock.patch.object(enhance, "build_plan", lambda *a: {**full, **plan}), mock.patch.object(enhance, "much_lifted", lambda p: False), \
             mock.patch.object(enhance, "own_network", lambda *a: suitable), mock.patch.object(enhance, "leave_noise", lambda *a: False), \
             mock.patch.object(enhance, "digest", digest):
            return enhance.new_plan("a.mp4", {}, argparse.Namespace(shadows="auto", dry_run=False), None)

    def test_soft_video_gets_them_and_no_other_unblur(self):
        plan = self.plan()
        self.assertIs(plan["soft"], True)
        self.assertIsNone(plan["unblur"])
        self.assertEqual(plan["pre_filters"], "fps=30,format=yuv420p")

    def test_other_video_does_not(self):
        self.assertFalse(self.plan(clean_night=True)["soft"])               # soft and dim: the dim weights
        self.assertFalse(self.plan(unblur=None).get("soft"))
        plan = self.plan(suitable=False)                                    # not for the network: the blur is undone as before
        self.assertFalse(plan.get("soft"))
        self.assertEqual((plan["unblur"], plan["pre_filters"]), (1.2, "fps=30,undo,format=yuv420p"))

    def test_without_them_the_general_weights_do_it(self):
        others = {k: v for k, v in self.GOOD.items() if k != own.SOFT_WEIGHTS}
        for digests in (others, {**others, own.SOFT_WEIGHTS: "something else"}):
            plan = self.plan(digests)
            self.assertIs(plan["soft"], False)
            self.assertIsNone(plan["unblur"])

    def test_which_file_is_read(self):
        read = []

        def load(path, **more):
            read.append(path)
            raise OSError("enough")
        with mock.patch.object(torch, "load", load):
            for kind in (dict(), dict(night=True), dict(soft=True), dict(night=True, soft=True)):
                with self.assertRaises(OSError):
                    own.load({}, **kind)
        self.assertEqual(read, [own.WEIGHTS, own.DIM_WEIGHTS, own.SOFT_WEIGHTS, own.DIM_WEIGHTS])
        kept = {"own": 1, "own_dim": 2, "own_soft": 3}                      # one doesn't take another's place in the worker
        self.assertEqual([own.load(kept), own.load(kept, night=True), own.load(kept, soft=True)], [1, 2, 3])


class Seen(unittest.TestCase):
    def test_five_frames_inside_the_shot(self):
        self.assertEqual(own.neighbours(5, -2, 11, []), [3, 4, 5, 6, 7])
        self.assertEqual(own.neighbours(0, 0, 11, []), [0, 0, 0, 1, 2])
        self.assertEqual(own.neighbours(0, -2, 11, []), [-2, -1, 0, 1, 2])
        self.assertEqual(own.neighbours(4, 0, 11, [5]), [2, 3, 4, 4, 4])
        self.assertEqual(own.neighbours(5, 0, 11, [5]), [5, 5, 5, 6, 7])
        self.assertEqual(own.neighbours(0, -2, 3, [0]), [0, 0, 0, 1, 2])
        self.assertEqual(own.neighbours(3, -2, 5, [4]), [1, 2, 3, 3, 3])

    def test_light(self):
        day = np.full((40, 60, 3), 240, np.uint8)
        whole, dark = own.light_of([day])
        self.assertEqual(whole, dark)
        night = np.full((40, 60, 3), 20, np.uint8)
        night[:4, :4] = 255
        whole, dark = own.light_of([night])
        self.assertGreater(whole, 0.95)
        self.assertLess(dark, 0.2)
        self.assertGreaterEqual(min(own.light_of([np.zeros((40, 60, 3), np.uint8)])), 0.05)


class Dim(unittest.TestCase):
    """What only dim video goes through after the network: faint steps in the dark, and flicker."""
    def flat(self, levels):
        return torch.from_numpy(np.asarray(levels, np.float32))[None, None].repeat(1, 3, 1, 1) / 255

    def test_faint_squares_melt_and_real_things_stay(self):
        y = np.full((192, 320), 8, np.float32)
        y[:, 160:] = 10                             # a stored step of two
        y[60:130, 40:44] = 60                       # a lit post in the dark
        out = own.melt_steps(torch, F, self.flat(y))[0, 0].numpy() * 255
        self.assertLess(np.abs(np.diff(out[20], axis=0))[150:170].max(), 0.8)
        self.assertGreater(out[95, 42], 58)
        ring = out[80:110, 46:60]                   # nothing dark or light around it
        self.assertLess(np.abs(ring - 8).max(), 1)

    def test_lighter_places_stay_to_the_bit(self):
        y = torch.rand(1, 3, 96, 128) * 0.5 + 0.2
        self.assertTrue(torch.equal(own.melt_steps(torch, F, y), y))
        self.assertTrue(torch.equal(own.melt_steps(torch, F, y, 1, [0, 0]), y))

    def night(self, shift=0):
        """A nearly black sky stored in squares of eight, two steps apart, and beside it a fence of slats 19 pixels apart. Slats that
        lie exactly on the squares' edges can't be told from them; these don't."""
        rng = np.random.default_rng(6)
        y = 8 + 2 * np.kron(rng.integers(0, 2, (25, 41)), np.ones((8, 8)))[:192, shift:320 + shift].astype(np.float32)
        slats = 7 + 3 * ((np.arange(130) % 19) < 7).astype(np.float32)
        y[:, 190:] = cv2.GaussianBlur(np.tile(slats, (192, 1)), (0, 0), .6)
        return y

    def test_a_faint_fence_stays_where_squares_melt(self):
        contrast = lambda p: float(p.std())
        fence, sky = np.s_[40:150, 215:300], np.s_[40:150, 30:140]
        for shift in (0, 4):            # 4: a black bar of that width was cut off
            y = self.night(shift)
            out = own.melt_steps(torch, F, self.flat(y), 1, [shift, 0])[0, 0].numpy() * 255
            self.assertGreater(contrast(out[fence]), 0.7 * contrast(y[fence]))
            self.assertLess(contrast(out[sky]), 0.45 * contrast(y[sky]))
        unknown = own.melt_steps(torch, F, self.flat(y), 1, None)[0, 0].numpy() * 255          # where the squares lie isn't known
        self.assertLess(contrast(unknown[sky]), 0.45 * contrast(y[sky]))
        self.assertLess(contrast(unknown[fence]), 0.4 * contrast(y[fence]))          # and the test would notice

    def test_squares_melt_in_the_enlarged_picture_too(self):
        y = self.night()
        large = F.interpolate(self.flat(y), scale_factor=2, mode="bilinear")
        out = F.avg_pool2d(own.melt_steps(torch, F, large, 2, [0, 0]), 2)[0, 0].numpy() * 255
        self.assertLess(out[40:150, 30:140].std(), 0.45 * y[40:150, 30:140].std())
        self.assertGreater(out[40:150, 215:300].std(), 0.65 * y[40:150, 215:300].std())

    def test_faint_texture_comes_back_only_where_nothing_moves(self):
        rng = np.random.default_rng(8)
        lawn = 60 + 1.5 * cv2.GaussianBlur(rng.normal(0, 1, (160, 400)).astype(np.float32), (0, 0), 1.2) / .23
        for times in (1, 2):
            made = self.flat(60 + 0.5 * (lawn[:, :240] - 60))                   # half of it taken for noise
            made = made if times == 1 else F.interpolate(made, scale_factor=2, mode="bilinear")
            still = [self.flat(lawn[:, :240] + rng.normal(0, .8, (160, 240)).astype(np.float32)) for _ in range(5)]
            moving = [self.flat(lawn[:, 9 * i:240 + 9 * i]) for i in range(5)]
            left = lambda y: float(((y if times == 1 else F.avg_pool2d(y, 2))[0, 0, 20:140, 20:220].numpy() * 255 - lawn[20:140, 20:220]).std())
            self.assertLess(left(own.faint_detail(torch, F, still, made)), 0.8 * left(made))
            self.assertLess(float((own.faint_detail(torch, F, moving, made) - made).abs().mean()) * 255, 0.1)

    def test_no_texture_is_made_of_noise_and_no_ring_around_a_lamp(self):
        rng = np.random.default_rng(9)
        plain = [self.flat(30 + rng.normal(0, 1, (120, 160)).astype(np.float32)) for _ in range(5)]
        y = self.flat(np.full((120, 160), 30, np.float32))
        self.assertLess(float((own.faint_detail(torch, F, plain, y) - y).abs().max()) * 255, 0.05)
        seen, made = np.full((120, 160), 6, np.float32), np.full((120, 160), 6, np.float32)
        seen[56:64, 76:84], made[56:64, 76:84] = 240, 40            # the network shows less light than there is
        out = own.faint_detail(torch, F, [self.flat(seen)] * 5, self.flat(made))[0, 0].numpy() * 255
        self.assertLess(np.abs(out - made).max(), 0.2)

    def test_squares_that_moved_are_not_looked_for(self):
        plan = dict(pre_filters="fps=30,setpts=N/FRAME_RATE/TB,format=yuv420p")
        self.assertEqual(enhance.stored_grid(plan, None), [0, 0])
        self.assertEqual(enhance.stored_grid(plan, [(140, 0, 1640, 1080), 1]), [4, 0])
        for f in ("deshake=rx=32", "vidstabtransform=input=shake.trf", "scale=w='trunc(iw*sar/2)*2'"):
            self.assertIsNone(enhance.stored_grid(dict(pre_filters=f"{f},format=yuv420p"), None))

    def test_black_goes_down_softly(self):
        y = self.flat(np.repeat(np.arange(0, 12, dtype=np.float32), 20)[None].repeat(96, 0))
        out = own.melt_steps(torch, F, y)[0, 0, 48].numpy() * 255
        self.assertGreaterEqual(np.diff(out).min(), -0.01)          # still in order
        self.assertLess(out[25], 1)

    def test_still_places_settle_and_faint_movers_leave_no_trail(self):
        rng, before, clean, noisy, out = np.random.default_rng(3), None, [], [], []
        for i in range(12):
            y = np.full((180, 320), 24, np.float32)
            y[60:120, 40 + 3 * i:64 + 3 * i] += 3
            clean.append(cv2.GaussianBlur(y, (0, 0), 1))
            noisy.append(clean[-1] + cv2.GaussianBlur(rng.normal(0, 1.2, y.shape), (0, 0), .8).astype(np.float32))
            before = own.settle(torch, F, self.flat(noisy[-1]), before)
            out.append(before[0, 0].numpy() * 255)
        off = lambda film, part: float(np.sqrt(np.mean([(film[i][part(i)] - clean[i][part(i)]) ** 2 for i in range(4, 12)])))
        mover, still = lambda i: np.s_[55:125, 20 + 3 * i:84 + 3 * i], lambda i: np.s_[:, 220:]
        self.assertLess(off(out, mover), off(noisy, mover) * 0.95)
        self.assertLess(off(out, still), off(noisy, still) * 0.6)

    def test_a_slow_fade_neither_lags_nor_jumps_between_parts(self):
        before = None
        for i in range(30):
            y = self.flat(np.full((96, 128), 10 + 0.4 * i, np.float32))
            before = own.settle(torch, F, y, before)
            self.assertLess(float((before - y).abs().max()) * 255, 0.3)        # a new part starts from y itself

    def test_first_frame_of_a_shot_is_its_own(self):
        y = torch.rand(1, 3, 32, 32)
        self.assertIs(own.settle(torch, F, y, None), y)


class Sums(unittest.TestCase):
    def setUp(self):
        self.addCleanup(own.even_kernel.cache_clear)

    @unittest.skipUnless(GPU, "needs the graphics chip")
    def test_kernel_is_as_exact_as_the_usual_way(self):
        kernel = own.even_kernel()
        self.assertIsNotNone(kernel)
        torch.manual_seed(5)
        for c, h, w in ((80, 45, 83), (160, 1, 5), (320, 16, 16)):
            for strength in (0.01, 1, 300):
                x, k = (torch.randn(1, c, h, w) * strength).half(), torch.rand(1, c, 1, 1).half() + 0.5
                exact = x.double() * torch.rsqrt(x.double().square().mean(1, keepdim=True) + 1e-3) * k.double()
                usual = own.usual_even(x.to("mps"), k.to("mps")).cpu().double()
                ours = own.quick_even(kernel, x.to("mps"), k.to("mps")).cpu().double()
                self.assertLess(float((ours - exact).abs().max()), 1.05 * float((usual - exact).abs().max()) + 1e-4, (c, strength))

    @unittest.skipUnless(GPU, "needs the graphics chip")
    def test_parts_of_a_picture_lying_elsewhere_in_memory(self):
        x = torch.randn(1, 24, 20, 30, device="mps").half()
        w = torch.ones(1, 24, 1, 1, device="mps").half()
        for v in (x[:, :, 3:17, 5:22], x.transpose(2, 3), x.to(memory_format=torch.channels_last)):
            off = own.quick_even(own.even_kernel(), v, w).float() - own.usual_even(v, w).float()
            self.assertLess(float(off.abs().max()), 0.01)

    @unittest.skipUnless(GPU, "needs the graphics chip")
    def test_usual_way_when_it_can_not(self):
        net, x = small(), torch.rand(1, 15, 32, 40, device="mps").half()
        with torch.inference_mode():
            quick = net(x).float()
            for source in ("nonsense", own._EVEN_SOURCE.replace("1e-3f", "1.0f")):      # can't be built, or other numbers
                own.even_kernel.cache_clear()
                with mock.patch.object(own, "_EVEN_SOURCE", source):
                    self.assertIsNone(own.even_kernel())
                    usual = net(x).float()
                self.assertGreater(float((quick - usual).abs().max()), 0)
                self.assertLess(float((quick - usual).abs().max()), 0.02)

    def test_own_size_is_the_large_picture_averaged(self):
        net = small(half=False)
        x = torch.rand(1, 15, 48, 40)
        with torch.no_grad():
            large, same = net(x), net(x, own_size=True)
        self.assertEqual(large.shape[2:], (96, 80))
        self.assertEqual(same.shape[2:], (48, 40))
        self.assertLess(float((F.avg_pool2d(large, 2) - same).abs().max()), 1e-5)


class Colours(unittest.TestCase):
    def test_large_areas_keep_the_videos_colour(self):
        now = torch.full((1, 3, 72, 100), 0.3)
        for times in (1, 2):
            green = torch.full((1, 3, 72 * times, 100 * times), 0.3) + torch.tensor([-0.02, 0.04, -0.02]).view(1, 3, 1, 1)
            fixed = green + own.colour_drift(torch, F, now, green)
            self.assertLess(float((fixed - 0.3).abs().max()), 1e-5)
            lighter = now.new_full((1, 3, 72 * times, 100 * times), 0.5)          # how light it is stays the network's
            self.assertLess(float(own.colour_drift(torch, F, now, lighter).abs().max()), 1e-6)

    def test_brightness_curve_is_the_clean_ups(self):
        rgb = np.random.default_rng(3).uniform(0, 1, (40, 50, 3)).astype(np.float32) ** 2
        for t in ({"black": 0.02, "white": 0.7, "k": 6.0}, {"black": 0.0, "white": 0.4, "k": 0.0, "sat": 1.1, "top": 0.9},
                  {"black": 0.03, "white": 0.6, "k": 9.0, "toe": 1.5, "colour": 0.7, "vivid": 0.4, "shadow_grain": 0.5}):
            ours = own.apply_tone(torch, torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None], t)[0].permute(1, 2, 0).numpy()
            self.assertLess(float(np.abs(ours - restore.apply_tone(np, rgb.copy(), t)).max()), 2e-3, t)


@unittest.skipUnless(GPU, "needs the graphics chip")
class Part(unittest.TestCase):
    """One part of a video, as the image worker does it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.count = 0

    def part(self, frames, around={}, cuts=(), times=2, light=(0.9, 0.9), tone=None, extra=False, net=None, size=None, night=False, squares=False, soft=False):
        self.count += 1
        base = self.root / str(self.count)
        for name, some in (("in", {f"{i:08d}": f for i, f in enumerate(frames, 1)}), ("around", around)):
            (base / name).mkdir(parents=True)
            for k, f in some.items():
                cv2.imwrite(str(base / name / f"{k}.png"), f)
        h, w = frames[0].shape[:2]
        n = len(frames)
        job = {"in": str(base / "in"), "around": str(base / "around"), "up": str(base / "up"), "clean": str(base / "clean") if extra else None,
               "plain": str(base / "plain") if extra else None, "out": size or [times * w, times * h], "cuts": list(cuts),
               "light": [list(light)] * n, "tones": [tone] * n, "zones": None, "night": night, "soft": soft, "squares": squares, "grid": [0, 0] if night or squares else None}
        with contextlib.redirect_stdout(io.StringIO()):
            own.process([json.dumps(job)], {"own_dim" if night else "own_soft" if soft else "own": net or small()})
        read = lambda d: [cv2.imread(str(p)) for p in sorted((base / d).glob("*.png"))]
        self.assertFalse(list(base.rglob("*.part")))
        return (read("up"), read("clean"), read("plain")) if extra else read("up")

    def test_sizes(self):
        frames = [picture(74, 98, i) for i in range(3)]         # not in eights
        for times in (1, 2):
            up, clean, plain = self.part(frames, times=times, extra=True)
            self.assertEqual([f.shape for f in up], [(74 * times, 98 * times, 3)] * 3)
            for a, b, c in zip(up, clean, plain):
                self.assertEqual(b.shape, frames[0].shape)
                self.assertLess(np.abs(cv2.resize(a, (98, 74), interpolation=cv2.INTER_AREA).astype(int) - b).max(), 2)
            for a, b in zip(plain, frames):
                self.assertLess(np.abs(a.astype(int) - b).max(), 2)
        self.assertEqual(self.part(frames, size=[148, 111])[0].shape, (111, 148, 3))
        self.assertEqual(self.part(frames, size=[49, 37])[0].shape, (37, 49, 3))

    def test_nothing_crosses_a_cut(self):
        frames = [picture(64, 80, i) for i in range(9)]
        others = [picture(64, 80, 100 + i) for i in range(5)] + frames[5:]
        a, b = self.part(frames, cuts=[5]), self.part(others, cuts=[5])
        for x, y in zip(a[5:], b[5:]):
            np.testing.assert_array_equal(x, y)
        without = self.part(frames), self.part(others)
        self.assertTrue((without[0][5] != without[1][5]).any())         # and the test would notice

    def test_parts_join_without_a_seam(self):
        frames = [picture(64, 80, i) for i in range(9)]
        whole = self.part(frames)
        first = self.part(frames[:4], {"a1": frames[4], "a2": frames[5]})
        second = self.part(frames[4:], {"b1": frames[3], "b2": frames[2]})
        for x, y in zip(whole, first + second):
            np.testing.assert_array_equal(x, y)

    def test_lamps_at_night_get_a_second_look(self):
        frames = [np.full((64, 96, 3), 20, np.uint8) for _ in range(3)]
        for f in frames:
            f[20:44, 30:60] = 250
        for times in (1, 2):
            out = self.part(frames, light=(1.0, 0.12), times=times)[1]
            self.assertGreater(out[32 * times, 45 * times].min(), 225)      # one look would cut it off at 1.3 x 0.12
            self.assertLess(out[5 * times, 5 * times].max(), 45)

    def test_broken_numbers_are_not_saved(self):
        net = small()
        with torch.no_grad():
            net.i.weight.fill_(float("nan"))
        with self.assertRaises(RuntimeError):
            self.part([picture(64, 80, 1)], net=net)
        for step in ("faint_detail", "melt_steps"):         # nor when a step after the network makes them
            with mock.patch.object(own, step, lambda torch, F, y, *more: (more[0] if step == "faint_detail" else y) * float("nan")):
                with self.assertRaises(RuntimeError):
                    self.part([picture(64, 80, 1)], night=True)

    def test_squares_melt_in_squeezed_dark_video_and_lighter_places_stay_to_the_bit(self):
        rng = np.random.default_rng(6)
        y = (6 + 3 * np.kron(rng.integers(0, 2, (24, 32)), np.ones((8, 8)))).astype(np.uint8)
        y[:, 160:] = picture(192, 96, 3)[..., 0] // 2 + 60
        frame = np.repeat(y[..., None], 3, 2)
        same = lambda x, own_size: x[:, 6:9]             # a network that changes nothing: the squares come through it
        before, after = (self.part([frame], times=1, net=same, squares=s)[0].astype(np.float32).mean(2) for s in (False, True))
        self.assertGreater(before[:, :140].std(), 1.2)
        self.assertLess(after[16:-16, 16:140].std(), 0.45 * before[16:-16, 16:140].std())
        self.assertTrue(np.array_equal(before[:, 160:], after[:, 160:]))

    def test_squares_that_come_and_go_do_not_flicker(self):
        rng = np.random.default_rng(8)
        frames = []
        for _ in range(8):          # a step more or less in some squares, another choice in every frame
            y = (7 + np.kron(rng.random((24, 32)) < 0.15, np.ones((8, 8)))).astype(np.uint8)
            y[:, 160:] = rng.integers(60, 200, (192, 96))
            frames.append(np.repeat(y[..., None], 3, 2))
        same = lambda x, own_size: x[:, 6:9]
        shown = lambda s: np.stack(self.part(frames, times=1, net=same, squares=s, tone=dict(black=0.0, white=0.7, k=9.0))).astype(np.float32).mean(3)
        before, after = shown(False), shown(True)
        with mock.patch.object(own, "settle", lambda torch, F, y, last: y):
            loose = shown(True)
        moves = lambda v: np.abs(np.diff(v[2:, 16:-16, 16:140], axis=0)).mean()
        self.assertLess(moves(after), 0.6 * moves(loose))
        self.assertTrue(np.array_equal(before[:, :, 160:], after[:, :, 160:]))

    def test_which_dark_video_has_squares(self):
        dark = dict(l_mid=0.02, block=2.4, bpp=0.016, codec="h264")
        self.assertTrue(enhance.black_squares(dark))
        for other in (dict(l_mid=0.35), dict(block=1.8), dict(bpp=0.2)):         # light, no blocks, well fed: as before
            self.assertFalse(enhance.black_squares({**dark, **other}))

    def test_soft_video_goes_through_with_its_own(self):
        frames = [cv2.GaussianBlur(picture(64, 80, i), (0, 0), 1.5) for i in range(3)]
        with mock.patch.object(torch, "load", mock.Mock(side_effect=AssertionError("other weights were read"))):
            soft, usual = self.part(frames, soft=True, net=small(2)), self.part(frames, net=small(2))
        for a, b in zip(soft, usual):               # only the weights differ, no step after them
            np.testing.assert_array_equal(a, b)

    def test_dim_video_goes_through_at_both_sizes(self):
        frames = [picture(74, 98, i) // 8 for i in range(4)]
        for times in (1, 2):
            self.assertEqual([f.shape for f in self.part(frames, times=times, night=True, light=(0.12, 0.12))], [(74 * times, 98 * times, 3)] * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
