import unittest

import numpy as np

from flicker import score


class ExcursionTests(unittest.TestCase):
    def test_bright_and_dark(self):
        x = np.full((36, 64), 120.0, np.float32)
        for delta in (-30, 20):
            self.assertEqual(score([x] * 3, [x, x + delta, x]), delta)

    def test_motion_cuts_and_source_flashes(self):
        x = np.full((36, 64), 120.0, np.float32)
        y = x.copy()
        y[:, :15] = 240
        for original, result in [
            ([x] * 3, [x, y, x]),
            ([x] * 3, [x, x + 55, x + 55]),
            ([x, y, x], [x, x + 22, x]),
            ([x, x + 24, x], [x, x + 50, x]),
            ([x] * 3, [x + 20, x + 23, x + 21]),
        ]:
            self.assertIsNone(score(original, result))


if __name__ == "__main__":
    unittest.main()
