"""Both jump orders, competing endpoints and paired timing policies."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ordinary_integrals
import single_intermediate
import toehaz_future as future
import toehaz_risk as risk


def two_pending():
    """An offer changes upgrade, which changes ticket closure."""
    example = single_intermediate.SingleIntermediate()
    example.setUp()
    example.options.update(
        shift3="@2 @1 @4",
        shiftstops3="end_upgrade end_offer .",
        closed4="yes",
        shift4="@2",
        shiftcuts4=".5",
        closeon="2=4",
        horizons=".625 0 .25 .5 .5",
    )
    example.terms.extend(
        ["post4_1_1", "post4_1_2", "post3_3_1", "post3_3_2", "post3_3_3"]
    )
    example.b.extend([0.5, -0.5, 0.2, 0.6, 0.55])
    example.variables.extend(["."] * 5)
    return example


def parameters(beta, batch, model):
    lp, w = risk.forecast_parameters(beta, batch, model.layout, model.baseline)
    return np.asarray(lp), np.asarray(w)


def reference(model, ids, lp):
    # Reuse the original conditional solver for each arm separately.
    if model.policy is None:
        return future.reference_batch(model, ids, lp, True)
    now = future.reference_batch(model, ids, lp, True, True)
    defer = future.reference_batch(model, ids, lp, True)

    def combine(a, b):
        arms = np.stack((a, b, a - b), axis=3)
        return arms.reshape(*arms.shape[:2], -1, *arms.shape[4:])

    return tuple(combine(a, b) for a, b in zip(now, defer))


class ExtendedPaths(unittest.TestCase):
    def compare_paths(self, model, beta, ids):
        batch = model.batch(ids)
        lp, weights = parameters(beta, batch, model)
        expected = reference(model, ids, lp)
        with patch.object(
            future, "reference_batch", side_effect=AssertionError
        ):
            if model.policy is None:
                actual = future.future_batch(model, ids, lp, True)
            else:
                actual = future.paired_batch(model, ids, lp)
                parts = actual[0].reshape(len(ids), len(model.grid), -1, 3)
                for k, force in enumerate((True, False)):
                    plain, unused = future.future_batch(
                        model, ids, lp, False, force
                    )
                    self.assertIsNone(unused)
                    np.testing.assert_allclose(
                        plain, parts[..., k], atol=1e-14
                    )
                self.assertGreater(np.max(abs(parts[..., 2])), 1e-6)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, rtol=0, atol=2e-10)

        # The posterior and its derivative must be shared between arms.
        rng = np.random.default_rng(98)
        scores = rng.normal(size=(30, len(beta)))
        covariance = np.einsum("ni,nj->ij", scores, scores) / 400

        def summary(result):
            p, dp = result
            risk_mean = np.einsum("ic,ich->h", weights, p) / len(ids)
            jac = np.asarray(
                risk._derivatives(
                    beta, batch, p, dp, model.layout, model.baseline
                )
            ) / len(ids)
            cov = np.einsum("hi,ij,kj->hk", jac, covariance, jac)
            return risk_mean, jac, cov, np.sqrt(np.diag(cov))

        exact = summary(actual)
        for x, y in zip(summary(expected), exact):
            np.testing.assert_allclose(x, y, rtol=0, atol=2e-10)

        def means(b):
            predictors, posterior = parameters(b, batch, model)
            if model.policy is None:
                curves = future.future_batch(model, ids, predictors, False)[0]
            else:
                curves = future.paired_batch(model, ids, predictors)[0]
            return np.einsum("ic,ich->h", posterior, curves) / len(ids)

        direction = rng.normal(size=len(beta))
        step = 1e-5
        fd = (
            means(beta + step * direction) - means(beta - step * direction)
        ) / (2 * step)
        analytical = np.einsum("ij,j->i", exact[1], direction)
        np.testing.assert_allclose(analytical, fd, rtol=0, atol=5e-9)

    def test_mutually_exclusive_events(self):
        model, beta = ordinary_integrals.fixture(3, closure=False)
        model.blockers = {0: {1}, 1: {0}}
        ids = model.keep[:1]
        self.compare_paths(model, beta, ids)

        # For this starting state the overlap coefficient is unreachable.
        lp, _ = parameters(beta, model.batch(ids), model)
        _, jac = future.future_batch(model, ids, lp, True)
        np.testing.assert_array_equal(jac[..., model.code["postjoint3"]], 0.0)

    def test_unrestricted_orders_when_the_second_clock_reaches_its_cut(self):
        model, beta = ordinary_integrals.fixture(3, closure=False)
        model.h = np.array([1.25, 0.0, 0.75])
        ids = model.keep[:1]
        self.compare_paths(model, beta, ids)

        # If both shifts vanish, neither clock can affect the outcome.
        # This checks that the direct target path is counted exactly once.
        lp, _ = parameters(beta, model.batch(ids), model)
        lp = lp.copy()
        lp[..., 4:] = 0.0
        total = np.exp(lp[..., 3, None]) * model.h
        with patch.object(
            future, "reference_batch", side_effect=AssertionError
        ):
            for rules in ({}, {0: {1}}, {1: {0}}, {0: {1}, 1: {0}}):
                model.blockers = rules
                p, dp = future.future_batch(model, ids, lp, True)
                np.testing.assert_allclose(p, -np.expm1(-total), atol=1e-14)
                np.testing.assert_allclose(dp[..., 1:3], 0, atol=1e-14)
                np.testing.assert_allclose(
                    dp[..., 3], total * np.exp(-total), rtol=0, atol=1e-14
                )

    def test_paired_competitor_responds_to_both_jumps(self):
        example = single_intermediate.SingleIntermediate()
        example.setUp()
        example.options.update(
            competing="4",
            shift4="@1 @2",
            shiftcuts4=".6",
            eventstop="end_offer=2",
            shiftstops3=". end_offer",
            horizons="2.8 0 .5 1.5 2.8",
        )
        example.terms.extend(
            ["post4_1_1", "post4_1_2", "post4_2_1", "post4_2_2"]
        )
        example.b.extend([0.2, -0.5, 0.6, 0.8])
        example.variables.extend(["."] * 4)
        for closure in ("1=2", "2=1"):
            with self.subTest(closure=closure):
                example.options.update(closeon=closure)
                model, beta = example.model(joint=True)
                self.compare_paths(model, beta, model.keep)

    def test_paired_orders_and_forced_closure(self):
        # The forced offer can close the upgrade process immediately.
        # Deferral leaves both intermediates at risk.
        for closure, joint in (
            ("2=4", True),
            ("4=2 2=1", False),
            ("4=2 2=4", True),
            ("", False),
        ):
            with self.subTest(closure=closure, joint=joint):
                example = two_pending()
                example.options.update(closeon=closure)
                model, beta = example.model(joint)
                self.compare_paths(model, beta, model.keep[:1])

    def test_general_solver_remains_available(self):
        for competing in ("", "1"):
            with self.subTest(competing=competing):
                example = two_pending()
                example.options.update(
                    intervene="", competing=competing, horizons="0 .25"
                )
                model, beta = example.model()
                ids = model.keep[:1]
                lp, _ = parameters(beta, model.batch(ids), model)
                expected = reference(model, ids, lp)
                with patch.object(
                    future, "reference_batch", wraps=future.reference_batch
                ) as general:
                    actual = future.future_batch(model, ids, lp, True)
                general.assert_called_once()
                for x, y in zip(expected, actual):
                    np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
