import unittest

import numpy as np
from guard import score, select, thumbnail


class GuardChecks(unittest.TestCase):
    def test_cut(self):
        def read(i):
            self.assertFalse(6 < i < 12)
            return np.full((1, 1, 3), 255.0 if i >= 12 else 0.0)

        self.assertEqual(select(read, 4, [2]), ({}, set()))

    def test_tracking_context(self):
        def read(i):
            return np.full((1, 1, 3), 100.0 if i == 15 else 0.0)

        self.assertEqual(select(read, 7, [2, 5]), ({2: 200.0}, {2, 3, 4}))
        self.assertEqual(select(read, 7, [2, 5], retry_pair=True), ({2: 200.0}, {2, 3}))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            thumbnail(None)
        with self.assertRaises(ValueError):
            select(None, 7, [2, 2])
        with self.assertRaises(ValueError):
            score([])

    def test_steady_ramp(self):
        self.assertEqual(score([np.full((1, 1, 3), i * 30.0) for i in range(7)]), 0.0)
