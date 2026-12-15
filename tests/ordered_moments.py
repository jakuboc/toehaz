"""Numerical checks of ordered-event moments and batched rate derivatives."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
from scipy.integrate import quad

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo), str(repo / "tests")]

import ordered_benchmark
import toehaz_ordered as ordered
import toehaz_risk as risk
from toehaz_future import _exp_moments, future_batch


def tensor_integral(a, widths):
    """Integrate both times numerically, independent of endpoint formulas."""
    x, w = np.polynomial.legendre.leggauss(48)
    b = np.column_stack(((1 - x) / 2, (1 + x) / 2))
    basis = b * (w / 2)[:, None]
    z = np.einsum("ui,ij,vj->uv", b, a, b)
    f = np.exp(-z) * np.einsum("ui,i->u", b, widths)[:, None]
    return np.einsum("ui,uv,vj->ij", basis, f, basis)


class OrderedMoments(unittest.TestCase):
    def test_equal_wide_reversed_and_collapsed(self):
        # The last panel has no width at either end. Its neighbors
        # have a zero at just one end and must retain their contribution.
        widths = np.array([[0, 0.75, 0.5, 0], [1, 0.25, 0, 0]])
        low = np.array([0.0, 0.0, 0.5, 30.0, 0.0])
        for slope in (0.0, 0.3, 1.5, 2.9):
            high = low + slope
            high[3] = 30 - slope
            knots = np.stack((low, high))
            a = np.broadcast_to(knots, (137, 4, 2, len(low)))
            w = np.broadcast_to(widths, (len(a), 2, 4))
            left, right = ordered._moments(a, w)
            ref = np.stack(
                [
                    tensor_integral(knots[:, k : k + 2], widths[:, k])
                    for k in range(4)
                ],
                axis=1,
            )
            for result, expected in zip((left, right), ref.T):
                np.testing.assert_allclose(
                    result,
                    np.broadcast_to(expected.T, result.shape),
                    rtol=2e-13,
                    atol=0,
                )
                np.testing.assert_array_equal(result[..., -1], 0.0)
            raw = ordered._moments(a, w, compiled=False)
            for x, y in zip((left, right), raw):
                np.testing.assert_allclose(x, y, rtol=2e-14, atol=0)

    def test_steep_and_subnormal_fallback(self):
        w = np.ones((512, 2, 1))
        with patch.object(
            ordered, "_integrate_cells", side_effect=AssertionError
        ):
            for lo, hi in ((0.0, 40.0), (716.0, 716.0)):
                a = np.empty((512, 4, 2, 2))
                a[:, :, 0] = lo
                a[:, :, 1] = hi
                first, second = ordered._moments(a, w)
                total = (first + second).sum(axis=2)
                if hi == lo:
                    self.assertTrue((total > 0).all())
                    np.testing.assert_allclose(
                        total, np.exp(-lo), atol=1e-322, rtol=0
                    )
                else:
                    np.testing.assert_allclose(
                        total, -np.expm1(-hi) / hi, atol=0, rtol=2e-13
                    )
            a[0, 0, 0, 0] = np.inf
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                ordered._moments(a, w)

    def test_rare_series_and_recurrence_boundaries(self):
        z = np.array(
            [0, 1e-16, np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1), 64]
        )
        for k, moment in enumerate(_exp_moments(z)):
            ref = [
                quad(
                    lambda u: u**k * np.exp(-value * u),
                    0,
                    1,
                    epsabs=0,
                    epsrel=1e-13,
                )[0]
                for value in z
            ]
            np.testing.assert_allclose(moment, ref, rtol=3e-14, atol=0)

    def test_batched_forecast_posterior_and_derivatives(self):
        model, beta = ordered_benchmark.example(risk, 128, 3, False)
        ids = model.keep[:17]
        batch = model.batch(ids)
        spec = model.layout, model.baseline

        def forecast(b, gradient):
            lp, weights = risk._parameters(b, batch, *spec)
            p, dp = future_batch(model, ids, np.asarray(lp), gradient)
            if gradient:
                return np.asarray(risk._derivatives(b, batch, p, dp, *spec))
            return np.einsum("ic,ich->h", np.asarray(weights), p)

        direction = np.random.default_rng(42).standard_normal(len(beta))
        step = 2e-5
        with patch.object(
            ordered, "_integrate_cells", wraps=ordered._integrate_cells
        ) as kernel:
            jac = forecast(beta, True)
            if (
                jax.default_backend() == "cpu"
                and not jax.config.jax_disable_jit
            ):
                self.assertGreater(kernel.call_count, 0)
        up = forecast(beta + step * direction, False)
        down = forecast(beta - step * direction, False)
        numeric = (up - down) / (2 * step)
        np.testing.assert_allclose(
            np.einsum("hi,i->h", jac, direction),
            numeric,
            rtol=2e-8,
            atol=1e-11,
        )


if __name__ == "__main__":
    unittest.main()
