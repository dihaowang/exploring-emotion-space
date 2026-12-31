"""Sanity checks that need no participant files."""

import unittest

import numpy as np

from src import dynamics, erp, task, waves
from src.plots import table


class TestAnalysis(unittest.TestCase):
    def test_waveform_identity(self):
        t, a = erp.expected(3, 1)
        np.testing.assert_allclose(a, erp.expected(5, 0.6)[1])
        self.assertAlmostEqual(erp.expected(5, 1, 160 / 3)[1][t == 300].item(), 3)

    def test_covariance(self):
        dynamics.unit()

    def test_history(self):
        for p in [0.1, 0.15, 0.4]:
            np.testing.assert_allclose(waves.mass(2, p), waves.mass(2, p, True))
            self.assertFalse(np.allclose(waves.mass(3, p), waves.mass(3, p, True)))
            np.testing.assert_allclose(waves.mass(6, p), waves.history(6, p))

    def test_forecast(self):
        x = table("identity").iloc[0]
        self.assertAlmostEqual(
            x.matched_minus_pool, x.matched_minus_mismatched - x.pool_minus_mismatched
        )

    def test_training_center(self):
        y = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(task.errors(np.ones((3, 1)), y, 10), [1.5, 0, 1.5])

    def test_rsa(self):
        ref = table("reconstruction")
        self.assertEqual(len(ref), 10)
        self.assertLess(ref.max_error.max(), 1e-12)
        for t in ["peaks", "rsa"]:
            self.assertEqual(len(table(t)), 20)
            self.assertTrue(table(t).holm.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
