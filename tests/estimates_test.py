"""Time estimates use metadata and checkpoint timings only."""
import copy
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "enhance.py").exists() else root / "video-enhance"))
import enhance


class EstimateTests(unittest.TestCase):
    def test_m6_full_hd_estimate(self):
        plan = dict(src_size=(1280, 720), ai_model="realesrgan-x2plus",
                    cleanup={"strength": 1}, interp=True, faces=True)
        t = enhance.estimate_seconds(plan, {"dur": 200}, 1920, 1080, 4, 24)
        # This stage estimate excludes face repair, which the UI adds by count.
        self.assertTrue(32 * 60 < t < 38 * 60)

    def test_models_and_motion_are_charged_separately(self):
        def seconds(model=None, motion=False, cleanup=0, width=1920):
            plan = dict(src_size=(384, 288), ai_model=model, interp=motion,
                        cleanup={"strength": cleanup})
            return enhance.estimate_seconds(plan, {"dur": 6}, width, 1080, 5, 24)
        self.assertLess(seconds(), seconds("realesrgan-x2plus"))
        self.assertLess(seconds("realesrgan-x2plus"), seconds("realesrgan-x4plus"))
        self.assertGreater(seconds(motion=True), seconds())
        self.assertGreater(seconds(cleanup=1), seconds())
        self.assertGreater(seconds(motion=True), seconds(motion=True, width=1800))

    def test_resume_uses_completed_frame_count_and_ignores_pause(self):
        state = dict(chunks=[dict(start=0, end=40), dict(start=40, end=80), dict(start=80, end=85)],
                     done=[0, 2], time_spent=8000, step_times={"clean": 60, "upscale": 30, "other": 40})
        before = copy.deepcopy(state)
        self.assertEqual(enhance.resume_frame_estimate(state), 80)
        self.assertEqual(state, before)

    def test_pending_frames_excludes_saved_parts_after_a_gap(self):
        chunks = [dict(start=0, end=40), dict(start=40, end=80), dict(start=80, end=87)]
        self.assertEqual(enhance.pending_frames(chunks, []), 87)
        self.assertEqual(enhance.pending_frames(chunks, [2, 0]), 40)
        self.assertEqual(enhance.pending_frames(chunks, [0, 1, 2]), 0)

    def test_no_eta_without_timed_progress_or_after_final_part(self):
        state = dict(chunks=[dict(start=0, end=12), dict(start=12, end=14)], done=[0])
        self.assertIsNone(enhance.resume_frame_estimate(state))
        state["step_times"] = {"faces": 8}
        for done in ([], [0, 1]):
            state["done"] = done
            self.assertIsNone(enhance.resume_frame_estimate(state))


if __name__ == "__main__":
    unittest.main()
