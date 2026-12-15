"""Numerical checks of the compiled two-jump risk and score calculation."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo), str(repo / "tests")]

import ordered_benchmark
import toehaz_ordered as ordered
import toehaz_panels as panels
import toehaz_risk as risk
from ordered_accuracy import paths
from ordinary_integrals import fixture
from toehaz_future import _exp_moments, future_batch


def repeated(joint=True, scheduled=False):
    """Replicate the pending history without changing its feature codes."""
    model, beta = fixture(3, joint, scheduled)
    model.pending = np.tile(model.pending, (256, 1))
    ids = np.zeros(17, dtype=int)
    return model, beta, ids


def curves(model, beta, ids, gradient=True):
    batch = model.batch(ids)
    lp, w = risk.forecast_parameters(beta, batch, model.layout, model.baseline)
    p, dp = future_batch(model, ids, np.asarray(lp), gradient)
    mean = np.einsum("ic,ich->h", w, p) / len(ids)
    if not gradient:
        assert dp is None
        return mean, None
    jac = risk._derivatives(beta, batch, p, dp, model.layout, model.baseline)
    return mean, np.asarray(jac) / len(ids)


@unittest.skipUnless(
    jax.default_backend() == "cpu" and not jax.config.jax_disable_jit,
    "The compiled panel calculation requires CPU JIT.",
)
class CompiledPanels(unittest.TestCase):
    def test_expansion_switch(self):
        z = np.r_[0, 1e-14, np.nextafter(2.0, 0), 2, np.nextafter(2.0, 3)]
        z = np.r_[z, np.geomspace(1e-7, 649, 125)]
        values = jax.jit(panels._moments)(z)
        for actual, expected in zip(values, _exp_moments(z)):
            np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)

    def test_rare_scores_against_independent_event_time_integrals(self):
        # Both event orders, either closure and no closure. The independent
        # integral works with time left at the first event, including paths
        # with no second jump. Scale the tolerance by the tiny risk itself.
        model, beta, ids = repeated(joint=False)
        model.h = np.array([0.5, 1, 1.5, 2])
        beta[2] = -34
        for rules in ({1: {0}}, {0: {1}}, {}):
            model.blockers = rules

            def oracle(b):
                return paths(model.h, b, np.zeros(3), rules)

            with patch.object(
                ordered, "blocks", wraps=ordered.blocks
            ) as calls:
                with patch.object(
                    ordered, "_moments", side_effect=AssertionError
                ):
                    actual, jac = curves(model, beta, ids)
            self.assertEqual(calls.call_count, 1 if rules else 2)
            exact = oracle(beta)
            np.testing.assert_allclose(actual, exact, rtol=2e-12, atol=0)
            step = 2e-5
            fd = np.stack(
                [
                    (oracle(beta + v) - oracle(beta - v)) / (2 * step)
                    for v in step * np.eye(len(beta))
                ],
                axis=1,
            )
            self.assertLess(np.max(abs(jac - fd) / exact[:, None]), 1e-8)

    def test_clocks_stops_horizon_order_and_no_gradient(self):
        model, beta, ids = repeated(scheduled=True)
        model.h = np.array([1.3, 0, 0.5, 0.993, 1.3, 0.811])
        model.triggers[0][0][3][1] = 0.11
        for trigger in model.triggers[2]:
            trigger[3][1] = 0.3
        expected = curves(model, beta, ids[:1])
        with patch.object(ordered, "_moments", side_effect=AssertionError):
            predicted = curves(model, beta, ids)
            plain, _ = curves(model, beta, ids, False)
        for a, b in zip(predicted, expected):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-15)
        np.testing.assert_allclose(plain, expected[0], rtol=1e-13, atol=0)

    def test_mixed_schedules_posterior_and_all_horizons(self):
        model, beta = ordered_benchmark.example(risk, 512, 3, False)
        ids = model.keep[:64]
        with patch.object(model, "pending", model.pending[:64]):
            expected = curves(model, beta, ids)
        with patch.object(ordered, "blocks", wraps=ordered.blocks) as calls:
            with patch.object(ordered, "_moments", side_effect=AssertionError):
                actual, jac = curves(model, beta, ids)
                self.assertGreater(calls.call_count, 0)
                step = 2e-5
                direction = np.random.default_rng(16).normal(size=len(beta))
                up, _ = curves(model, beta + direction * step, ids, False)
                down, _ = curves(model, beta - direction * step, ids, False)
        np.testing.assert_allclose(actual, expected[0], rtol=0, atol=2e-14)
        np.testing.assert_allclose(jac, expected[1], rtol=0, atol=2e-14)
        fd = (up - down) / (2 * step)
        np.testing.assert_allclose(jac @ direction, fd, rtol=1e-7, atol=1e-11)

    def test_refined_blocks_keep_original_basis_and_scores(self):
        # The exposure at the first event varies by eight. This requires
        # splitting the first-time panel even with a constant last rate.
        # Integrate the same panel using an independent, longer rule.
        at = np.array([[[0.0, 8.0], [1.0, 8.0]]])
        factor = np.array([[[0.71], [0.26]]])
        grid = np.array([[[0.0, 0.4, 1.0], [0.25, 0.65, 1.0]]])
        lags = np.array([0.0])
        rates = np.full((3, 1, 2, 2), 0.12)
        rates[2, 0, 0] = 1e-14
        args = rates, grid, at, factor, lags

        def rule(n):
            nodes, weights = ordered._gauss(n)
            return np.column_stack((1 - nodes, nodes, weights))

        expected = panels._panel_sums(*args, rule(24), gradient=True)
        self.assertGreater(float(expected[-1][0]), 6)
        for gradient in (True, False):
            values, scores, bounds = panels._evaluate(
                *args, rule(9), gradient=gradient
            )
            self.assertLessEqual(bounds[0], 3)
            np.testing.assert_allclose(values, expected[0], rtol=2e-13, atol=0)
            if gradient:
                # In type two the target has exactly the same rate
                # before and after the second jump. Its incidence is
                # independent of that jump's hazard in both intervals.
                zero = np.zeros_like(scores, dtype=bool)
                zero[1, 0, 1, :] = True
                reference = np.asarray(expected[1])
                for array in (scores, reference):
                    np.testing.assert_allclose(array[zero], 0, atol=1e-18)
                np.testing.assert_allclose(
                    scores[~zero], reference[~zero], rtol=5e-13, atol=0
                )
            else:
                self.assertIsNone(scores)

    def test_steep_panel_discards_prior_contributions(self):
        model, beta = ordered_benchmark.example(risk, 512, 3, False)
        ids = model.keep[:64]
        expected = curves(model, beta, ids)
        evaluate = panels._evaluate

        def reject_long_block(rates, *args, **kwargs):
            result = evaluate(rates, *args, **kwargs)
            if rates.shape[-1] > 8:
                return (*result[:2], np.array([90.0, 95.0]))
            return result

        with patch.object(panels, "_evaluate", side_effect=reject_long_block):
            with patch.object(
                ordered, "_moments", wraps=ordered._moments
            ) as old:
                fallback = curves(model, beta, ids)
        self.assertGreater(old.call_count, 0)
        for a, b in zip(fallback, expected):
            np.testing.assert_allclose(a, b, atol=2e-14, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
