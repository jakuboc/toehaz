"""One future intermediate with its own lag clock under two timing policies."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_future as future
import toehaz_policy as policy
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

    def test_short_horizon_uses_the_same_exact_integral(self):
        self.options["horizons"] = "0 .5 1.25"
        model, beta = self.model()
        ids = model.keep[:1]
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        lp = np.asarray(lp)
        expected = adaptive_arms(model, ids, lp)
        with (
            patch.object(future, "quad_vec", side_effect=AssertionError),
            patch.object(
                future.Projection,
                "markov_risks",
                side_effect=AssertionError,
            ),
            patch.object(
                policy, "_one_event", wraps=policy._one_event
            ) as integral,
        ):
            actual = future.paired_batch(model, ids, lp)
        self.assertEqual(integral.call_count, 2)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=2e-13)

    def test_competing_causes_and_closed_competitor(self):
        self.options.update(competing="4 2", horizons="3.8 0 1.25 .5 1.25")
        self.data["upgrade"][1] = 0.75
        for joint in (False, True):
            model, beta = self.model(joint)
            ids = model.keep
            self.assertEqual(len(ids), 2)
            self.assertTrue(model.closed[ids[1], 1])
            lp, _ = risk.forecast_parameters(
                beta, model.batch(ids), model.layout, model.baseline
            )
            lp = np.asarray(lp)
            for force in (False, True):
                expected = future.reference_batch(model, ids, lp, True, force)
                with patch.object(
                    future, "reference_batch", side_effect=AssertionError
                ):
                    result = future.future_batch(model, ids, lp, True, force)
                    plain, _ = future.future_batch(
                        model, ids, lp, False, force
                    )
                for value, reference in zip(result, expected):
                    np.testing.assert_allclose(value, reference, atol=1e-14)
                np.testing.assert_array_equal(plain, result[0])
                np.testing.assert_array_equal(plain[..., 2], plain[..., 4])
                np.testing.assert_array_equal(plain[..., 1], 0.0)

    def test_shared_schedule_keeps_individual_rates(self):
        # The unobserved future upgrade times differ, as do the scores.
        for key in ("land", "origin", "end_upgrade", "end_offer"):
            self.data[key][1] = self.data[key][0]
        self.options.update(horizons="3.8 .5 1.25 0 .5")
        model, beta = self.model(True)
        ids = model.keep
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        lp = np.asarray(lp)
        for force in (False, True):
            schedule = policy._schedule(
                model, ids, (2, 1), np.unique(model.h), force, 1
            )
            self.assertEqual(len(schedule.edges), 1)
            expected = future.reference_batch(model, ids, lp, True, force)
            actual = future.future_batch(model, ids, lp, True, force)
            for value, reference in zip(actual, expected):
                np.testing.assert_allclose(value, reference, atol=1e-14)
            self.assertNotEqual(actual[0][0, 0, 0], actual[0][1, 0, 0])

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

    def test_many_fixed_cuts_reuse_a_bounded_exposure_grid(self):
        # Exceed the exposure cache limit. A repeated schedule and many
        # redundant cuts must still give the constant-rate solution.
        workers = 12
        points = np.linspace(0, 12, 385)
        edges = np.tile(points, (workers, 1))
        codes = np.ones((workers, len(points) - 1, 1), dtype=np.int32)
        schedule = policy.Schedule(
            edges,
            (codes, 2 * codes),
            (3 * codes, 3 * codes),
            np.array([0.0, 1.5]),
            np.arange(workers),
        )
        t = np.array([1.5, 6, 12])
        beta = np.log([0.08, 0.09, 0.21])

        def solution(b):
            d, x, after = np.exp(b)
            q = d + x
            time = -np.expm1(-q * t) / q
            alive = (
                np.exp(-after * t) * np.expm1((after - q) * t) / (after - q)
            )
            return np.stack((d * time + x * (time - alive), d * time))

        lp = np.tile(np.r_[0, beta], (workers, 1, 1))
        result = policy._one_event(schedule, lp, t, True, True)
        step = 1e-5
        changes = [
            (solution(beta + v) - solution(beta - v)) / (2 * step)
            for v in step * np.eye(len(beta))
        ]
        for k, (value, slope) in enumerate(result):
            np.testing.assert_allclose(
                value[:, 0],
                np.tile(solution(beta)[k], (workers, 1)),
                rtol=0,
                atol=1e-13,
            )
            expected = np.stack(changes, axis=-1)[k]
            np.testing.assert_allclose(
                slope[:, 0, :, 1:],
                np.tile(expected, (workers, 1, 1)),
                rtol=0,
                atol=1e-10,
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
