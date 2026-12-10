"""Independent clocks, type weighting, and eligibility under timing policies."""

import sys
import unittest
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toehaz_future import Projection, paired_batch
from toehaz_ll import _prepare_equation, overlap_error
from toehaz_risk import RiskDesign, forecast_parameters, forecast_sum


class TimingPolicies(unittest.TestCase):
    def test_constraints_on_states_without_failures(self):
        labels = [
            "hazard1:_cons",
            "post1_1_1:_cons",
            "post1_2_1:_cons",
            "postjoint1:_cons",
        ]
        checks = [(1, (1, 2), np.ones(4), np.array([3, 0, 0, 2]))]
        # If both single-shift states have exposure but no failures, fixing
        # their sum leaves only opposite movements, with a finite optimum.
        bounded = np.array([[2, 1, 1, 0]])
        self.assertEqual(overlap_error(checks, labels, bounded), "")
        # Fixing their difference allows both rates to approach zero.
        separating = np.array([[0, 1, -1, 0]])
        self.assertIn(
            "Insufficient", overlap_error(checks, labels, separating)
        )

    def setUp(self):
        self.opts = {
            "k": "3",
            "outcome": "2",
            "intervene": "3",
            "closeon": "3=1",
            "shift1": "@3",
            "shift2": "@1",
            "shift3": "none",
            "closed1": "yes",
            "closed3": "yes",
            "start": "land",
            "times": "x y a",
            "failures": "dx dy da",
            "horizons": "0 4",
            "frailty": "joint",
            "cells": "p000 p111",
        }
        self.data = {
            "x": [8],
            "y": [9],
            "a": [2],
            "dx": [1],
            "dy": [0],
            "da": [1],
            "land": [2],
        }
        self.terms = [
            "hazard1",
            "hazard2",
            "hazard3",
            "post1_1_1",
            "post2_1_1",
            "u1",
            "u2",
            "u3",
            "p000",
        ]
        self.b = np.array([-1.9, -3.1, -2.0, 0.7, 0.8, -0.4, -0.7, -1.1, 0.2])

    def model(self):
        self.opts.update(
            equations=" ".join(self.terms),
            design=" ".join(["."] * len(self.terms)),
        )
        return RiskDesign(
            lambda key: self.opts.get(key, ""),
            lambda key: np.asarray(self.data[key], float),
        )

    def test_paired_mixture_and_derivatives(self):
        # Natural invitation on the landmark contributes exposure, no density.
        def reference(b):
            x, d, a = np.exp(b[:3, None] + b[5:8, None] * np.array([0, 1]))
            weights = np.exp(np.array([b[8], 0]) - 2 * (x + d + a))
            weights /= weights.sum()
            after = d * np.exp(b[4])

            def first_event(exit_rate):
                g = d + exit_rate - after
                alive = np.exp(-4 * (d + exit_rate)) - (
                    exit_rate * np.exp(-4 * after) * np.expm1(-4 * g) / g
                )
                return weights @ (1 - alive)

            now, defer = first_event(x * np.exp(b[3])), first_event(x)
            return np.array([0, 0, 0, now, defer, now - defer])

        for invitation, exit_day in [(2, 8), (6, 9)]:
            self.data.update(a=[invitation], x=[exit_day])
            m = self.model()
            batch = m.batch(m.keep)
            lp, weights = forecast_parameters(
                self.b, batch, m.layout, m.baseline
            )
            p, slope = paired_batch(m, m.keep, np.asarray(lp))
            value = np.einsum("ic,ich->h", weights, p)
            jac = jax.jacrev(forecast_sum)(
                self.b, batch, p, slope, m.layout, m.baseline
            )
            np.testing.assert_allclose(value, reference(self.b), atol=1e-12)
            for i, step in enumerate(np.eye(len(self.b)) * 1e-20j):
                np.testing.assert_allclose(
                    jac[:, i],
                    reference(self.b + step).imag / 1e-20,
                    atol=1e-12,
                )

    def test_clocks_ties_and_stops(self):
        # Announcement at zero, exit at 300, announcement window ends at 500.
        # At day 366 the announcement's second band begins.
        self.opts.update(
            shift2="@3 @1",
            shiftcuts2="366",
            shiftinteract2="1 2",
            shiftstops2="stop .",
            scheduled="yes",
            horizons="730",
        )
        self.terms[4:5] = [
            "post2_1_1",
            "post2_1_2",
            "post2_2_1",
            "post2_2_2",
            "postjoint2",
        ]
        self.data.update(land=[0], stop=[500])
        m = self.model()
        path = Projection(m, 0, force=True)
        for t, expected in [
            (299, [1]),
            (300, [1, 3, 5]),
            (365, [1, 3, 5]),
            (366, [2, 3, 5]),
            (500, [3]),
            (666, [4]),
        ]:
            names = self.terms[4:9]
            expected = [m.code[names[k - 1]] for k in expected]
            np.testing.assert_array_equal(
                path.features(1, t, {0: 300}), [m.code["hazard2"], *expected]
            )

        data = {
            "stop2": [730, 300, 300],
            "fail2": [1, 1, 1],
            "lag2": [366],
            "trigger2_1": [0, 0, 0],
            "trigger2_2": [300, 300, 300],
            "until2_1": [500, 300, 500],
            "prior2_2": [1, 1, 0],
            "evaluate": 1,
            "pair2": [1, 2],
        }
        eq = _prepare_equation(data, 2)
        np.testing.assert_array_equal(
            eq["segment"][eq["owner"] == 0],
            [[1, 0, 0], [1, 3, 5], [2, 3, 5], [0, 3, 0], [0, 4, 0]],
        )
        np.testing.assert_array_equal(
            eq["endpoint"], [[0, 4, 0], [0, 3, 0], [1, 0, 0]]
        )

    def test_closure_and_competing_endpoints(self):
        self.opts.update(closeon="1=3", competing="1")
        with self.assertRaisesRegex(ValueError, "nonterminal"):
            self.model()
        self.opts.update(closeon="3=1")
        self.data.update(a=[1], da=[0], x=[1])
        with self.assertRaisesRegex(ValueError, "at risk"):
            self.model()
        self.data.update(a=[2], da=[0], x=[2])
        m = self.model()
        self.assertEqual(len(m.keep), 1)
        batch = m.batch(m.keep)
        lp, _ = forecast_parameters(self.b, batch, m.layout, m.baseline)
        p, _ = paired_batch(m, m.keep, np.asarray(lp))
        d, x = np.exp(self.b[1]), np.exp(self.b[0] + self.b[3])
        self.assertAlmostEqual(
            p[0, 0, 3], -d / (d + x) * np.expm1(-4 * (d + x))
        )

    def test_force_closes_another_transition(self):
        # If invitation closes dispatch, cancellation retains its baseline
        # rate in the force arm. The defer arm still integrates dispatch.
        self.opts.update(closeon="1=3")
        m = self.model()
        lp, _ = forecast_parameters(
            self.b, m.batch(m.keep), m.layout, m.baseline
        )
        p, _ = paired_batch(m, m.keep, np.asarray(lp))
        np.testing.assert_allclose(
            p[0, 0, 3], -np.expm1(-4 * np.exp(self.b[1]))
        )
        self.assertGreater(p[0, 0, 4], p[0, 0, 3])

    def test_banded_policy_integrates_exit_time(self):
        from scipy.integrate import quad

        self.opts.update(
            frailty="none",
            cells="",
            horizons="730",
            shift2="@3 @1",
            shiftcuts2="366",
            shiftinteract2="1 2",
        )
        self.data.update(land=[0])
        self.terms = [
            "hazard1",
            "hazard2",
            "hazard3",
            "post1_1_1",
            "post2_1_1",
            "post2_1_2",
            "post2_2_1",
            "post2_2_2",
            "postjoint2",
        ]
        b = np.log([0.002, 0.001, 0.003, 1.8, 1.5, 0.8, 1.7, 0.9, 1.2])
        m = self.model()
        lp, _ = forecast_parameters(b, m.batch(m.keep), m.layout, m.baseline)
        p, _ = paired_batch(m, m.keep, np.asarray(lp))

        # Integrate survival conditional on one latent exit time, then add
        # the probability of reaching 730 without an exit or death.
        for arm, forced in enumerate([True, False]):
            x = np.exp(b[0] + (b[3] if forced else 0))

            def survival(t):
                knots = sorted({0, 366, t, min(t + 366, 730), 730})
                exposure = 0.0
                for lo, hi in zip(knots, knots[1:]):
                    mid = (lo + hi) / 2
                    log_rate = b[1]
                    if forced:
                        log_rate += b[4 if mid < 366 else 5]
                    if mid >= t:
                        log_rate += b[6 if mid < t + 366 else 7]
                        if forced:
                            log_rate += b[8]
                    exposure += (hi - lo) * np.exp(log_rate)
                return np.exp(-exposure)

            integrated = quad(
                lambda t: x * np.exp(-x * t) * survival(t),
                0,
                730,
                points=[364, 366],
            )[0]
            reference = 1 - integrated - np.exp(-730 * x) * survival(730)
            self.assertAlmostEqual(p[0, 0, arm], reference, places=9)

    def test_historical_closure_order(self):
        # The tied dispatch and invitation both precede the landmark. Use an
        # intervention on another eligible event in a four-equation model.
        self.opts.update(
            k="4",
            intervene="4",
            shift4="none",
            times="x y a z",
            failures="dx dy da dz",
            frailty="none",
            cells="",
            ties="3 1 4 2",
        )
        self.terms = self.terms[:5] + ["hazard4"]
        self.data.update(x=[1], a=[1], z=[5], dz=[0])
        self.assertEqual(len(self.model().keep), 1)
        self.opts["ties"] = "1 3 4 2"
        with self.assertRaisesRegex(ValueError, "ordering"):
            self.model()
