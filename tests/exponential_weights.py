"""Numerical checks of the common event-time integral weights."""

import sys
import unittest
from math import factorial
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toehaz_future import _exp_moments, _exp_weights, _small_target_weights


def integrate(function):
    return quad(function, 0, 1, epsabs=0, epsrel=1e-13)[0]


class ExponentialWeights(unittest.TestCase):
    def test_equal_rates_orientation_and_series_boundary(self):
        z = np.array(
            [
                0,
                1e-12,
                0.125,
                np.nextafter(0.5, 0),
                0.5,
                np.nextafter(0.5, 1),
                1,
                40,
                900,
            ]
        )
        pairs = np.stack((np.zeros_like(z), z), axis=1)
        knots = np.stack((pairs, pairs[:, ::-1]))
        left, right = _exp_weights(knots)
        for k, change in enumerate(z):
            near = integrate(lambda t: (1 - t) * np.exp(-change * t))
            far = integrate(lambda t: t * np.exp(-change * t))
            np.testing.assert_allclose(
                left[:, k, 0], [near, far], atol=0, rtol=2e-14
            )
            np.testing.assert_allclose(
                right[:, k, 0], [far, near], atol=0, rtol=2e-14
            )

    def test_moments_at_zero_and_underflow(self):
        z = np.array([0, 1e-12, 0.5, 10, 64, 64.01, 1e60, 1e150])
        for power, actual in enumerate(_exp_moments(z)):
            expected = [
                integrate(lambda t: t**power * np.exp(-x * t)) for x in z[:6]
            ]
            # High moments can vanish while lower ones remain nonzero.
            for x in z[6:]:
                expected.append(factorial(power) * (1 / x) ** (power + 1))
            np.testing.assert_allclose(actual, expected, atol=0, rtol=3e-14)

    def test_rare_targets_and_untouched_intervals(self):
        a = np.array([[0, 0], [0, 0.1], [1, 21], [0, 71], [1, 2]])
        h = np.array(
            [[1e-16, 1e-16], [1e-9, 0], [0, 1e-7], [9e-6, 3e-6], [0, 0.2]]
        )
        left = np.full((len(a), 1), -1.0)
        right = left.copy()
        _small_target_weights(a, h, left, right)
        for i, ((lo, hi), (start, end)) in enumerate(zip(a[:-1], h[:-1])):

            def incidence(t):
                hazard = lo * (1 - t) + hi * t
                target = start * (1 - t) + end * t
                return np.exp(-hazard) * -np.expm1(-target)

            expected = [
                integrate(lambda t: (1 - t) * incidence(t)),
                integrate(lambda t: t * incidence(t)),
            ]
            np.testing.assert_allclose(
                [left[i, 0], right[i, 0]], expected, atol=0, rtol=3e-14
            )
        self.assertEqual(left[-1, 0], -1)
        self.assertEqual(right[-1, 0], -1)


if __name__ == "__main__":
    unittest.main()
