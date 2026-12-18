"""Check association, uncertainty and chunk state without requiring a GPU."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root if (root / "face_repair.py").exists() else root / "video-enhance"))
from face_repair import Detection, read_tracks, smooth_landmarks, track_faces, write_tracks

LANDMARKS = np.array([[-10, 0], [10, 0], [0, 7], [-7, 14], [7, 14]], np.float32)
APPEARANCES = np.array([[1, -1, 1, -1], [1, 1, -1, -1]], np.float32)


def face(x, kind=0):
    return Detection(LANDMARKS + np.array([x, 70], np.float32), 1, APPEARANCES[kind])


class TrackTests(unittest.TestCase):
    def associate(self, frames, slots=None, cuts=(), carried=(), count=None):
        return track_faces(np, frames, slots or list(range(len(frames))), cuts,
                           carried, len(frames) if count is None else count, 3)

    def test_fast_crossing(self):
        # Imperfect detection order and a reversal in which face is leftmost.
        frames = []
        for i in range(6):
            detections = [face(10 + i * 27), face(148 - i * 25, 1)]
            frames.append(detections if i % 2 == 0 else detections[::-1])
        tracks, _, _ = self.associate(frames)
        self.assertEqual(len(tracks), 2)
        for i in range(6):
            for j in range(2):
                self.assertIs(tracks[j].frames[i], frames[i][j ^ (i % 2)])

    def test_confirmed_track_reconnects_without_filling_gap(self):
        frames = [[face(x)] for x in (10, 35, 60, 85)] + [[], [], [], [face(185)]]
        tracks, _, reacquired = self.associate(frames)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(reacquired, 1)
        self.assertEqual(list(tracks[0].frames), [0, 1, 2, 3, 7])
        np.testing.assert_array_equal(smooth_landmarks(np, tracks[0], 7, list(range(8))),
                                      frames[7][0].landmarks)

    def test_ambiguous_and_wrong_appearance_stay_separate(self):
        t, _, _ = self.associate([[face(72), face(88)], [face(80)]])
        self.assertEqual([len(track.frames) for track in t], [1, 1, 1])
        t, _, reacquired = self.associate([[face(50)]] * 3 + [[], [face(50, 1)]])
        self.assertEqual(len(t), 2)
        self.assertEqual(reacquired, 0)

    def test_cuts_and_long_source_gaps_reset_tracks(self):
        t, _, reacquired = self.associate([[face(50)]] * 4, cuts=[3])
        self.assertEqual(len(t), 2)
        self.assertEqual(reacquired, 0)
        t, _, _ = self.associate([[face(50)]] * 4, slots=[0, 1, 2, 8])
        self.assertEqual(len(t), 2)

    def test_committed_state_does_not_include_lookahead(self):
        frames = [[face(10)], [face(32)], [face(54)], [], [face(98)]]
        _, saved, _ = self.associate(frames, count=4)
        self.assertEqual(saved[0].hits, 3)
        self.assertEqual(saved[0].slot, 2)
        with tempfile.TemporaryDirectory() as scratch:
            path = str(Path(scratch) / "track.npz")
            pixels = np.zeros((3, 3, 3), np.uint8)
            write_tracks(np, path, saved, {0: (pixels, pixels + 1, 2)}, end_slot=4)
            resumed = read_tracks(np, path)
            self.assertEqual(resumed[0].slot, -2)
            self.assertEqual(resumed[0].hits, 3)
            self.assertEqual(resumed[0].history[2], -2)
            tracks, _, rejoined = self.associate([[face(98)], [face(120)]], carried=resumed)
            self.assertEqual(len(tracks), 1)
            self.assertEqual(tracks[0].hits, 5)
            self.assertEqual(rejoined, 1)


class GeometryTests(unittest.TestCase):
    def test_eye_distance_is_independent_of_nose(self):
        from face_repair import detect_landmarks
        from unittest.mock import Mock
        good = LANDMARKS.copy()
        good[2, 0] = good[1, 0]
        tiny = LANDMARKS.copy()
        tiny[0] = [8, 0]
        tiny[2] = [-20, 7]
        helper = Mock(all_landmarks_5=[good, tiny], det_faces=[1, 2])
        found = list(detect_landmarks(helper, np, 720, 14, True))
        self.assertEqual([d for _, d in found], [1])
        helper.get_face_landmarks_5.assert_called_once_with(only_center_face=False, resize=720,
                                                            eye_dist_threshold=None)

    def test_rotated_face_and_legacy_threshold(self):
        from face_repair import detect_landmarks
        from unittest.mock import Mock
        lm = LANDMARKS.copy()
        lm[0], lm[1] = [0, 0], [9, 12]
        helper = Mock(all_landmarks_5=[lm], det_faces=[1])
        self.assertEqual(len(list(detect_landmarks(helper, np, 640, 15, True))), 1)
        self.assertEqual(len(list(detect_landmarks(helper, np, 640, 16, True))), 0)
        list(detect_landmarks(helper, np, 640, 16, False))
        helper.get_face_landmarks_5.assert_called_with(only_center_face=False, resize=640,
                                                      eye_dist_threshold=16)


if __name__ == "__main__":
    unittest.main()
