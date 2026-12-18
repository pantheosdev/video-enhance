import unittest
import numpy as np
from local_changes import peak, shortlist


class LocalTests(unittest.TestCase):
    def test_local_pulse(self):
        a = np.zeros((264, 480), np.float32)
        b = a.copy()
        b[80:88, 160:168] = 24
        for sign in [1, -1]:
            self.assertEqual(peak([a, sign * b, a]), (24, 20, 10))
        self.assertEqual(peak([b, b, b])[0], 0)
        self.assertEqual(peak([a, b, 2 * b])[0], 0)

    def test_spacing(self):
        self.assertEqual(
            shortlist([(3, 1), (4, 2), (2, 26), (1, 80)], 24, 2), [(4, 2), (2, 26)]
        )
        self.assertEqual(shortlist([(0, 1)], 24, 2), [])
