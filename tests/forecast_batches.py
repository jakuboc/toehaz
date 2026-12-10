"""Cross-check conditional-curve reuse, multi-horizon AD and fixed survival."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_risk as risk
from toehaz_future import Projection, RiskBatches, future_batch


class ForecastBatches(unittest.TestCase):
    def setUp(self):
        self.opts = {
            "k": "4",
            "times": "d a x c",
            "failures": "dd da dx dc",
            "outcome": "1",
            "competing": "4",
            "intervene": "2",
            "closeon": "3=2",
            "closed2": "closed2",
            "closed3": "closed3",
            "shift1": "@2 @3",
            "shiftinteract1": "1 2",
            "shift2": "none",
            "shift3": "@2",
            "shift4": "none",
            "start": "land",
            "horizons": "0 1 1 2 4",
            "frailty": "joint",
            "cells": "p0000 p1111",
        }
        self.data = {
            name: np.full(5, 12.0) for name in self.opts["times"].split()
        }
        self.data.update(
            {name: np.zeros(5) for name in self.opts["failures"].split()}
        )
        self.data.update(land=[0, 3, 1, 0, 3], z=[1, 1, 1, -0.5, 1])
        # These spells have the same baseline rates but distinct exit states.
        self.data["x"][2] = 0.5
        self.data["x"][4] = 1.0
        self.data["dx"][4] = 1.0
        self.terms = (
            "hazard1 hazard2 hazard3 hazard4 hazard1 post1_1_1 post1_2_1 "
            "postjoint1 post3_1_1 u1 u2 u3 u4 p0000"
        ).split()
        self.design = ["."] * len(self.terms)
        self.design[4] = "z"
        self.b = np.array(
            [
                -1.4,
                -1.6,
                -1.8,
                -2.0,
                0.28,
                0.34,
                0.71,
                -0.2,
                0.45,
                -1.0,
                -0.85,
                -0.6,
                -0.4,
                0.35,
            ]
        )

    def model(self):
        self.opts.update(
            equations=" ".join(self.terms), design=" ".join(self.design)
        )
        return risk.RiskDesign(
            lambda k: self.opts.get(k, ""),
            lambda k: np.asarray(self.data[k], dtype=float),
        )

    def test_scoped_cache_rates_risk_sets_and_posterior(self):
        for intervention in ("", "2"):
            self.opts["intervene"] = intervention
            model = self.model()
            ids = model.keep
            np.testing.assert_array_equal(ids, np.arange(5))
            curves = RiskBatches(model, True)
            self.assertTrue(curves.stationary)
            batch = model.batch(ids)
            lp, weights = risk.forecast_parameters(
                self.b, batch, model.layout, model.baseline
            )
            lp = np.asarray(lp)
            values, slopes = curves.evaluate(ids, lp)
            with patch.object(curves, "evaluate", wraps=curves.evaluate) as fn:
                p0, j0 = curves(ids[:1], lp[:1])
                p1, j1 = curves(ids[1:2], lp[1:2])
                # Identical future transitions despite different landmarks.
                self.assertEqual(fn.call_count, 1)
                np.testing.assert_array_equal(p0, p1)
                np.testing.assert_array_equal(j0, j1)
                self.assertGreater(abs(weights[0, 0] - weights[1, 0]), 0.01)
                p2, j2 = curves(ids[2:], lp[2:])
                p = np.concatenate((p0, p1, p2))
                j = np.concatenate((j0, j1, j2))
                np.testing.assert_allclose(p, values, atol=1e-14)
                np.testing.assert_allclose(j, slopes, atol=1e-14)

            # A coefficient/profile change cannot reuse another set of rates.
            beta = self.b.copy()
            beta[4] += 0.43
            new_lp, _ = risk.forecast_parameters(
                beta, batch, model.layout, model.baseline
            )
            expected = curves.evaluate(ids, np.asarray(new_lp))
            actual = curves(ids, np.asarray(new_lp))
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, atol=1e-14)
            self.assertGreater(np.max(np.abs(actual[0] - p)), 0.001)

    def test_piecewise_curves_match_scalar_adjoint(self):
        # Distinct duration boundaries in two hazards cross requested times.
        # Multiple horizons before the first cutoff also exercise the bounded
        # state-basis adjoint, including when a forced event closes a hazard.
        self.opts.update(
            duration1="1 3",
            duration2="2",
            horizons="0 .125 .5 .75 1 1 1.5 2 3 4",
        )
        self.terms.extend(["dur1_2", "dur1_3", "dur2_2"])
        self.design.extend(["."] * 3)
        beta = np.r_[self.b, 0.5, -0.3, 0.28]
        for intervention in ("2", ""):
            self.opts["intervene"] = intervention
            model = self.model()
            curves = RiskBatches(model, True)
            self.assertFalse(curves.stationary)
            ids = model.keep[:1]
            lp, _ = risk.forecast_parameters(
                beta, model.batch(ids), model.layout, model.baseline
            )
            lp = np.asarray(lp)
            for forced in (True, False) if intervention else (False,):
                p, g = future_batch(model, ids, lp, True, force=forced)
                plain, _ = future_batch(model, ids, lp, False, force=forced)
                np.testing.assert_allclose(plain, p, atol=1e-13)
                path = Projection(model, ids[0], force=forced)
                for c, rates in enumerate(lp[0]):
                    for i, h in enumerate(model.h):
                        y, dy = path.markov_risks(rates, [h], True)
                        self.assertAlmostEqual(p[0, c, i], y[0], places=13)
                        np.testing.assert_allclose(
                            g[0, c, i], dy[0], atol=1e-12
                        )

    def test_small_tail_survival_and_competing_rates(self):
        self.opts.update(
            intervene="",
            closeon="",
            shift1="none",
            shift3="none",
            shiftinteract1="",
            frailty="none",
            cells="",
            horizons="0 20",
            statistic="survival",
        )
        self.terms = self.terms[:4]
        self.design = self.design[:4]
        beta = np.log([3, 1, 2, 1.2])
        for competing in ("", "4"):
            self.opts["competing"] = competing
            model = self.model()
            batch = model.batch(model.keep)
            jac, values = risk._gradient(
                beta, batch, model.layout, survival=True
            )
            p = risk._forward(beta, batch, model.layout, survival=True)
            rates = np.exp(beta)[model.causes]
            ref = np.exp(-model.h * rates.sum())
            np.testing.assert_allclose(p, np.tile(ref, (5, 1)), atol=0)
            np.testing.assert_allclose(values, 5 * ref, atol=0)
            expected = np.zeros_like(jac)
            expected[:, model.causes] = -5 * (model.h * ref)[:, None] * rates
            np.testing.assert_allclose(jac, expected, atol=0, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
