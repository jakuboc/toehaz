"""One open state with log rates outside the range of direct exponentials."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toehaz_policy import Schedule, _competing


def constant(log_rates, closed=None, width=1.0):
    lp = np.array([[0, *log_rates]], dtype=float)[:, None]
    codes = tuple(np.array([[[k + 1]]]) for k in range(len(log_rates)))
    schedule = Schedule(
        np.array([[0, width]]), codes, (), np.array([0]), np.array([0])
    )
    if closed is None:
        closed = np.zeros(len(log_rates), dtype=bool)
    with np.errstate(over="raise", invalid="raise"):
        p, jac = _competing(
            schedule, lp, np.array([closed]), np.array([width]), True
        )
    return p.item(), jac[0, 0, 0, 1:]


class IncidenceLimits(unittest.TestCase):
    def test_saturated_exposure_and_closed_hazard(self):
        p, g = constant([900, 900, 990], [False, False, True])
        self.assertEqual(p, 0.5)
        np.testing.assert_array_equal(g, [0.25, -0.25, 0.0])
        for rates in ([900], [900, -900]):
            p, g = constant(rates)
            self.assertEqual(p, 1.0)
            np.testing.assert_array_equal(g, 0.0)
        for rates in ([-1000], [-1000, -1000], [-np.inf, -np.inf]):
            p, g = constant(rates)
            self.assertEqual(p, 0.0)
            np.testing.assert_array_equal(g, 0.0)

    def test_small_exposure_retains_competing_gradient(self):
        rate = 1e-21
        p, g = constant(np.log([rate, 3 * rate]))
        np.testing.assert_allclose(p, rate, rtol=2e-14)
        np.testing.assert_allclose(
            g, [rate, -1.5 * rate**2], atol=0, rtol=2e-14
        )

    def test_matching_unit_rates(self):
        for delta in (0.0, -1e-14, 1e-14):
            p, g = constant([delta, delta, delta])
            z = 3 * np.exp(delta)
            self.assertAlmostEqual(p, -np.expm1(-z) / 3)
            cross = (z * np.exp(-z) + np.expm1(-z)) / 9
            np.testing.assert_allclose(
                g, [p + cross, cross, cross], atol=2e-16
            )


if __name__ == "__main__":
    unittest.main()
