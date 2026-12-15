"""Survival with two intermediate clocks, either order and closure."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo), str(repo / "tests")]

from ordinary_integrals import fixture, oracle
from toehaz_future import future_batch
from toehaz_risk import _derivatives, forecast_parameters
from toehaz_states import StateForecast, reference_state_batch, state_batch


def inputs(model, beta):
    ids = model.keep
    batch = model.batch(ids)
    lp, w = forecast_parameters(beta, batch, model.layout, model.baseline)
    return ids, batch, np.asarray(lp), np.asarray(w)


class TwoJumps(unittest.TestCase):
    def test_histories_and_posterior_scores(self):
        for joint in (False, True):
            model, beta = fixture(3, joint)
            model.stat = "survival"
            ids, batch, lp, w = inputs(model, beta)
            with patch.object(
                StateForecast, "curve", side_effect=AssertionError
            ):
                p, g = state_batch(model, ids, lp, True)
                plain, unused = state_batch(model, ids, lp, False)
            self.assertIsNone(unused)
            np.testing.assert_allclose(plain, p, atol=1e-14)
            expected, _, curves = oracle(model.h, beta, model.grid)
            np.testing.assert_allclose(p, 1 - curves[1], rtol=0, atol=2e-13)
            mean = np.einsum("ic,ich->h", w, p) / len(ids)
            np.testing.assert_allclose(mean, 1 - expected[1], atol=2e-13)
            jac = _derivatives(beta, batch, p, g, model.layout, model.baseline)
            step = 1e-5
            fd = np.stack(
                [
                    (
                        oracle(model.h, beta - delta, model.grid)[0][1]
                        - oracle(model.h, beta + delta, model.grid)[0][1]
                    )
                    / (2 * step)
                    for delta in step * np.eye(len(beta))
                ],
                axis=-1,
            )
            np.testing.assert_allclose(
                np.asarray(jac) / len(ids), fd, atol=1e-9, rtol=0
            )

    def test_both_orders_and_coincident_boundaries(self):
        model, beta = fixture(3, scheduled=True)
        model.stat = "survival"
        model.h = np.array([0.811, 0.993, 1.3, 0, 0.993])
        ids, _, lp, _ = inputs(model, beta)
        for blockers in ({}, {1: {0}}, {0: {1}}, {0: {1}, 1: {0}}):
            model.blockers = blockers
            p, g = state_batch(model, ids, lp, True)
            risk, jac = future_batch(model, ids, lp, True)
            np.testing.assert_allclose(p + risk, 1, atol=2e-13, rtol=0)
            np.testing.assert_allclose(g + jac, 0, atol=2e-13, rtol=0)

    def test_steep_target_keeps_small_survival(self):
        model, beta = fixture(3, joint=False)
        model.stat = "survival"
        model.h = np.array([0.5, 1.5])
        beta[2] = np.log(40)
        beta[3:] = 0
        ids, _, lp, _ = inputs(model, beta)
        exposure = 40 * model.h
        for blockers in ({}, {1: {0}}, {0: {1}, 1: {0}}):
            model.blockers = blockers
            p, g = state_batch(model, ids, lp, True)
            expected = np.broadcast_to(np.exp(-exposure), p.shape)
            np.testing.assert_allclose(p, expected, rtol=5e-14, atol=0)
            np.testing.assert_allclose(
                g[..., 3], -expected * exposure, rtol=5e-14, atol=0
            )

    def test_reference_before_lag_change(self):
        model, beta = fixture(3)
        model.stat = "survival"
        model.h = np.array([0.0, 0.25, 0.5])
        ids, _, lp, _ = inputs(model, beta)
        for blockers in ({}, {1: {0}}, {0: {1}, 1: {0}}):
            model.blockers = blockers
            reference = reference_state_batch(model, ids, lp, True)
            actual = state_batch(model, ids, lp, True)
            for x, y in zip(actual, reference):
                np.testing.assert_allclose(x, y, atol=2e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()
