"""One future intermediate with its own lag clock under two timing policies."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_future as future
import toehaz_risk as risk


def adaptive_arms(model, ids, lp):
    """Condition on the next jump using the original adaptive integral."""
    shape = (len(ids), len(model.grid), len(model.h), 3)
    arms = np.zeros(shape)
    slopes = np.zeros((*shape, lp.shape[-1]))
    for row, obs in enumerate(ids):
        for arm, forced in enumerate((True, False)):
            path = future.Projection(model, obs, force=forced)
            for cell, b in enumerate(lp[row]):
                for k, horizon in enumerate(model.h):
                    if horizon > 0:
                        value, slope = path.timed(b, horizon, True)
                        arms[row, cell, k, arm] = value
                        slopes[row, cell, k, arm] = slope
    arms[..., 2] = arms[..., 0] - arms[..., 1]
    slopes[..., 2, :] = slopes[..., 0, :] - slopes[..., 1, :]
    return arms.reshape(*shape[:2], -1), slopes.reshape(
        *shape[:2], -1, lp.shape[-1]
    )


class SingleIntermediate(unittest.TestCase):
    def setUp(self):
        # Offer (1), upgrade (2) and cancellation (3). Closing a ticket (4)
        # is an optional competing endpoint in the fallback test.
        self.options = {
            "k": "4",
            "times": "offer upgrade cancel ticket",
            "failures": "offered upgraded cancelled closed",
            "outcome": "3",
            "intervene": "1",
            "closeon": "1=2",
            "start": "land",
            "origin": "origin",
            "horizons": "0 .5 1.25 3.8",
            "frailty": "none",
            "shift1": "none",
            "shift2": "@1",
            "shift3": "@2 @1",
            "shift4": "none",
            "closed1": "yes",
            "closed2": "yes",
            "shiftinteract3": "1 2",
            "shiftcuts3": "1.25 2.5",
            "duration2": "4",
            "duration3": "4.5",
            "shiftstops3": "end_upgrade end_offer",
            "scheduled": "yes",
            "calendar": "custom",
            "calendarcuts": "8",
            "extendcalendar": "yes",
        }
        self.data = {
            "offer": [3, 8],
            "upgrade": [4.1, 9],
            "cancel": [10, 12],
            "ticket": [10, 12],
            "offered": [1, 0],
            "upgraded": [1, 0],
            "cancelled": [0, 0],
            "closed": [0, 0],
            "land": [2, 1],
            "origin": [4, 6],
            "end_offer": [5.3, 3.1],
            "end_upgrade": [5.55, 4.65],
            "score": [0.6, -1.1],
        }
        self.terms = ["hazard1", "hazard2", "hazard3", "hazard4", "hazard3"]
        self.b = [-1.6, -1.4, -2.2, -2.5, 0.3]
        self.variables = [".", ".", ".", ".", "score"]
        changes = {
            "post2_1_1": 0.4,
            "post3_1_1": 0.8,
            "post3_1_2": -0.2,
            "post3_1_3": 0.65,
            "post3_2_1": 0.25,
            "post3_2_2": 0.4,
            "post3_2_3": -0.6,
            "postjoint3": -0.45,
            "dur2_2": 0.35,
            "dur3_2": -0.25,
            "calcut1_2": -0.3,
            "calcut1_3": 0.55,
        }
        self.terms.extend(changes)
        self.b.extend(changes.values())
        self.variables.extend(["."] * len(changes))
        self.options.update(
            calendarcuts2="8", calendarcuts3="8", calref1="0", calref4="0"
        )

    def model(self, joint=False):
        terms = self.terms.copy()
        beta = self.b.copy()
        variables = self.variables.copy()
        options = self.options.copy()
        if joint:
            options.update(frailty="joint", cells="p0000 p1111")
            terms.extend(("u1", "u2", "u3", "u4", "p0000"))
            beta.extend((-0.45, -0.8, -0.6, -1.2, 0.2))
            variables.extend(["."] * 5)
        options.update(equations=" ".join(terms), design=" ".join(variables))
        model = risk.RiskDesign(
            lambda key: options.get(key, ""),
            lambda name: np.asarray(self.data[name], dtype=float),
        )
        return model, np.array(beta)

    def test_paired_standardized_risks_gradients_and_covariance(self):
        for joint in (False, True):
            with self.subTest(joint=joint):
                model, beta = self.model(joint)
                ids = model.keep
                batch = model.batch(ids)
                lp, posterior = risk.forecast_parameters(
                    beta, batch, model.layout, model.baseline
                )
                lp = np.asarray(lp)
                if joint:
                    self.assertGreater(
                        abs(posterior[0, 0] - posterior[1, 0]), 0.01
                    )
                reference = adaptive_arms(model, ids, lp)
                with patch.object(
                    future, "quad_vec", side_effect=AssertionError
                ):
                    curves = future.RiskBatches(model, gradient=True)
                    result = curves(ids, lp)
                for actual, expected in zip(result, reference):
                    np.testing.assert_allclose(actual, expected, atol=2e-11)

                # Reuse a joint coefficient covariance, as after a clustered
                # fit. Off-diagonal arm terms enter each difference's SE.
                scores = np.random.default_rng(312).normal(size=(9, len(beta)))
                covariance = scores.T @ scores / 200
                summaries = []
                for p, dp in (result, reference):
                    scale = 1000 / len(ids)
                    point = scale * np.einsum("ic,ich->h", posterior, p)
                    jac = scale * np.asarray(
                        risk._derivatives(
                            beta, batch, p, dp, model.layout, model.baseline
                        )
                    )
                    cov = np.einsum("hi,ij,kj->hk", jac, covariance, jac)
                    summaries.append((point, jac, cov, np.sqrt(np.diag(cov))))
                for actual, expected in zip(*summaries):
                    np.testing.assert_allclose(
                        actual, expected, atol=2e-9, rtol=2e-10
                    )

    def test_short_horizon_uses_transition_matrix(self):
        self.options["horizons"] = "0 .5 1.25"
        model, beta = self.model()
        ids = model.keep[:1]
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        lp = np.asarray(lp)
        expected = adaptive_arms(model, ids, lp)
        original = future.Projection.markov_risks
        with (
            patch.object(future, "quad_vec", side_effect=AssertionError),
            patch.object(
                future.Projection,
                "markov_risks",
                autospec=True,
                side_effect=original,
            ) as transitions,
        ):
            actual = future.paired_batch(model, ids, lp)
        self.assertTrue(transitions.called)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=2e-13)

    def test_event_linked_stop_and_force_closure(self):
        self.options.update(
            eventstop="end_offer=2", shiftstops3=". end_offer", horizons="3.8"
        )
        for rule in ("1=2", "2=1"):
            with self.subTest(closure=rule):
                self.options["closeon"] = rule
                model, beta = self.model()
                ids = model.keep[:1]
                lp, _ = risk.forecast_parameters(
                    beta, model.batch(ids), model.layout, model.baseline
                )
                lp = np.asarray(lp)
                reference = adaptive_arms(model, ids, lp)
                with patch.object(
                    future, "quad_vec", side_effect=AssertionError
                ):
                    actual = future.paired_batch(model, ids, lp)
                for a, b in zip(actual, reference):
                    np.testing.assert_allclose(a, b, atol=2e-11)

    def test_equal_rate_limits_and_rare_outcome(self):
        self.options.update(horizons="3.8", shiftstops3="")
        # A constant hazard still carries the fitted lag coefficients. When
        # the sum of rates before upgrade equals the cancellation rate after
        # upgrade the two exponential terms have coincident exponents.
        for delta in (0.0, 1e-12, -1e-12, None):
            with self.subTest(delta=delta):
                model, beta = self.model()
                beta[:] = 0.0
                x = 0.2
                d = 0.1 if delta is not None else 1e-12
                beta[:4] = np.log([0.3, x, d, 0.05])
                if delta is not None:
                    for k in (1, 2, 3):
                        beta[self.terms.index(f"post3_1_{k}")] = np.log(
                            (d + x + delta) / d
                        )
                ids = model.keep[:1]
                lp, _ = risk.forecast_parameters(
                    beta, model.batch(ids), model.layout, model.baseline
                )
                lp = np.asarray(lp)
                ref_p, ref_j = adaptive_arms(model, ids, lp)
                with patch.object(
                    future, "quad_vec", side_effect=AssertionError
                ):
                    values, slopes = future.paired_batch(model, ids, lp)
                np.testing.assert_allclose(
                    values,
                    ref_p,
                    atol=1e-21 if delta is None else 2e-15,
                    rtol=1e-8,
                )
                np.testing.assert_allclose(
                    slopes, ref_j, atol=1e-16, rtol=1e-8
                )
                if delta is None:
                    z = d * model.h[0]
                    np.testing.assert_allclose(
                        values[0, 0, :2],
                        -np.expm1(-z),
                        rtol=1e-9,
                        atol=1e-23,
                    )
                    np.testing.assert_allclose(
                        slopes[0, 0, :2, model.code["hazard3"]],
                        z * np.exp(-z),
                        rtol=1e-9,
                        atol=1e-23,
                    )

    def test_additional_competing_endpoint_retains_quadrature(self):
        self.options.update(competing="4", horizons="3.8")
        model, beta = self.model()
        ids = model.keep[:1]
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        lp = np.asarray(lp)
        expected = adaptive_arms(model, ids, lp)
        with patch.object(future, "quad_vec", wraps=future.quad_vec) as quad:
            actual = future.paired_batch(model, ids, lp)
        self.assertTrue(quad.called)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=2e-12)


if __name__ == "__main__":
    unittest.main()
