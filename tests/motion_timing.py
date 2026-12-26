"""Verify frame times and cuts without a GPU by modelling the RIFE sampling clock."""
import math
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


def sample(folder, count, tmp, defer_crop=False, gap=False):
    # Each file holds a source position. Restrict the model to one scene.
    row = [Fraction(f.read_text()) for f in sorted(folder.glob("*.png"))]
    assert max(row) // 1000 == min(row) // 1000
    out = tmp / "seg_out"
    out.mkdir(exist_ok=True)
    result = []
    for i in range(count):
        at = Fraction(i * len(row), count)
        k = int(at)
        value = row[k] + (row[min(k + 1, len(row) - 1)] - row[k]) * (at - k)
        path = out / f"{i + 1:08d}.png"
        path.write_text(str(value))
        result.append(path)
    return result


class MotionTiming(unittest.TestCase):
    def check_scene(self, start, n, cuts, ratio, overlap=False, missing=()):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src, out = tmp / "raw", tmp / "out"
            src.mkdir()
            slots = [i for i in range(n + int(overlap)) if i not in missing]
            for i, slot in enumerate(slots, 1):
                scene = sum(c <= slot for c in cuts)
                (src / f"{i:08d}.png").write_text(str(1000 * scene + slot))
            chunk = dict(start=start, end=start + n, cuts=cuts, overlap=overlap)
            with patch.object(enhance, "rife_run", side_effect=sample) as model:
                actual = enhance.interpolate(src, out, chunk, ratio, 24, tmp, pos=slots if missing else None)
            first, end = math.ceil(start * ratio), math.ceil((start + n) * ratio)
            self.assertEqual(actual, end - first)
            self.assertEqual(len(list(out.glob("*.png"))), actual)
            for i, j in enumerate(range(first, end), 1):
                t = Fraction(j) / ratio - start
                scene = sum(c <= t for c in cuts)
                limit = cuts[scene] - 1 if scene < len(cuts) else n - 1 + int(overlap)
                want = 1000 * scene + min(t, limit)
                self.assertEqual(Fraction((out / f"{i:08d}.png").read_text()), want, (j, t))
            self.rendered = sum(call.args[1] for call in model.call_args_list)
            return model.call_count

    def test_delayed_crop_requires_padded_output_in_every_scene(self):
        chunk = dict(start=20, end=30, cuts=[2, 6, 8], overlap=False)
        eligible = enhance.can_defer_motion_crop
        self.assertTrue(eligible(chunk, None, 1920, 1080))
        self.assertFalse(eligible(chunk, None, 1920, 1088))
        self.assertFalse(eligible(chunk, [0, 1, 3, 5, 6, 7, 8, 9], 1920, 1080))
        for cuts in ([1, 5], [3, 4], [4, 9]):
            self.assertFalse(eligible(dict(chunk, cuts=cuts), None, 1920, 1080))
        self.assertTrue(eligible(dict(chunk, cuts=[4, 9], overlap=True), None, 1920, 1080))
        self.assertFalse(eligible(dict(chunk, cuts=[3, 4], overlap=True), None, 1920, 1080))

    def test_all_source_frames_present_at_keep_rate_never_calls_model(self):
        self.assertEqual(self.check_scene(0, 12, [2, 8], Fraction(1), True), 0)

    def test_noninteger_ratios_and_one_frame_scenes(self):
        for ratio in (Fraction(5, 4), Fraction(6, 5), Fraction(5, 2), Fraction(25, 24), Fraction(2)):
            for overlap in (False, True):
                with self.subTest(ratio=ratio, overlap=overlap):
                    self.check_scene(13, 19, [1, 6, 7, 10], ratio, overlap)

    def test_no_speed_change_before_overlap(self):
        self.check_scene(0, 12, [], Fraction(5, 4), True)

    def test_sparse_drop_uses_fine_sampling_only_at_gap(self):
        for ratio in (Fraction(5, 4), Fraction(6, 5)):
            with self.subTest(ratio=ratio):
                self.check_scene(0, 60, [], ratio, False, [22])
                self.assertLessEqual(self.rendered, 100)

    def test_dropped_frame_and_later_cut(self):
        self.check_scene(0, 16, [7], Fraction(5, 4), True, [4])
        self.assertEqual(self.check_scene(0, 16, [7], Fraction(1), True, [4]), 1)


if __name__ == "__main__":
    unittest.main()
