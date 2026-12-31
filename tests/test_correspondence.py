import unittest

import numpy as np

from vrhaptic.correspondence import assignment, correlate


class MatchingTests(unittest.TestCase):
    def test_orientation_and_scale(self):
        x = np.random.default_rng(42).normal(size=(1500, 3))
        y = x[:, [1, 2, 0]] * [2, -4, 0.25]
        r = correlate(x, y)
        best, gap = assignment(r)
        self.assertEqual(best, (2, 0, 1))
        self.assertGreater(gap, 0.5)
        np.testing.assert_allclose(r[np.arange(3), best], [1, 1, -1])

    def test_tie(self):
        self.assertEqual(assignment(np.ones((3, 3)))[1], 0)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            assignment(np.full((3, 3), np.nan))
