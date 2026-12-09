"""Cross-check closed endpoints, custom grids, and shared compiled functions."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_risk as risk
from toehaz_states import state_batch


class PredictionPaths(unittest.TestCase):
    def setUp(self):
        self.opts = {
            "k": "3",
            "outcome": "1",
            "competing": "3",
            "horizons": "1.5",
            "start": "land",
            "times": "a b c",
            "failures": "da db dc",
            "frailty": "none",
            "closed1": "closed1",
            "shift1": "none",
            "shift2": "none",
            "shift3": "@2",
        }
        self.data = {
            "a": [1.0],
            "b": [5.0],
            "c": [5.0],
            "da": [0],
            "db": [0],
            "dc": [0],
            "land": [1.0],
        }

    def model(self, terms):
        self.opts.update(
            equations=" ".join(terms), design=" ".join(["."] * len(terms))
        )
        return risk.RiskDesign(
            lambda k: self.opts.get(k, ""), lambda k: np.asarray(self.data[k])
        )

    def test_closed_target_in_dynamic_forecasts(self):
        for timed in (False, True):
            eq = ["hazard1", "hazard2", "hazard3", "post3_1_1"]
            beta = [-1.0, -0.5, -2.0, 0.4]
            if timed:
                self.opts["shiftcuts3"] = ".5"
                eq.append("post3_1_2")
                beta.append(-0.2)
            for stat in ("state", "time", "hazard"):
                self.opts["statistic"] = stat
                m = self.model(eq)
                batch = m.batch(m.keep)
                lp, _ = risk.forecast_parameters(
                    np.asarray(beta), batch, m.layout, m.baseline
                )
                p, g = state_batch(m, m.keep, np.asarray(lp), True)
                p = p[0, 0]
                g = g[0, 0]
                if stat == "hazard":
                    self.assertEqual(p[0], 0)
                    self.assertGreater(p[1], 0)
                    np.testing.assert_array_equal(g[0], 0)
                else:
                    self.assertAlmostEqual(
                        p.sum(), 1.5 if stat == "time" else 1
                    )
                    self.assertEqual(p[1], 0)
                    np.testing.assert_array_equal(g[1], 0)

    def test_custom_cut_trim_and_different_hazard_grids(self):
        self.opts.update(
            closed1="",
            shift3="none",
            origin="origin",
            calendar="custom",
            calendarcuts="-10 0 .5 2 4",
            calendarcuts1=".5 2",
            calendarcuts2="2",
            calendarcuts3="",
            calref3="3",
            competing="",
            horizons=".25",
        )
        self.data.update(land=[0.0], origin=[0.5])
        eq = [
            "hazard1",
            "hazard2",
            "hazard3",
            "calcut3_1",
            "calcut4_1",
            "calcut4_2",
        ]
        m = self.model(eq)
        np.testing.assert_array_equal(m.calendar[0][0], [0.5, 2])
        np.testing.assert_array_equal(m.calendar[1][0], [2])
        self.assertEqual(m.calrange, [(0, 4), (0.5, 4), (0.5, 2)])
        self.data["origin"] = [3.875]
        self.opts["calref3"] = "4"
        with self.assertRaisesRegex(ValueError, "Calendar coverage"):
            self.model(eq)
        self.opts["extendcalendar"] = "extendcalendar"
        self.model(eq)

    def test_risk_and_instantaneous_hazard_at_custom_cut(self):
        self.opts.update(
            closed1="",
            shift3="none",
            competing="",
            calendar="custom",
            origin="origin",
            calendarcuts="1",
            calendarcuts1="1",
            calref2="0",
            calref3="0",
            horizons=".5 1",
        )
        self.data.update(land=[0.0], origin=[0.5])
        eq = ["hazard1", "hazard2", "hazard3", "calcut1_1"]
        beta = np.log([0.25, 0.1, 0.1, 4.0])
        m = self.model(eq)
        p = risk._forward(beta, m.batch(m.keep), m.layout)
        np.testing.assert_allclose(p[0], -np.expm1([-0.125, -0.625]))

        self.opts["statistic"] = "hazard"
        m = self.model(eq)
        lp, _ = risk.forecast_parameters(
            beta, m.batch(m.keep), m.layout, m.baseline
        )
        p, _ = state_batch(m, m.keep, np.asarray(lp), False)
        density, survival = p[0, 0].reshape(-1, 2).T
        np.testing.assert_allclose(density / survival, [1.0, 1.0])

    def test_reuse_with_different_coefficient_and_cause_indices(self):
        self.opts.update(shift3="none", closed1="", horizons=".5 1")
        beta = np.array([-1.0, -0.5, -2.0])

        def reference(x, target, competing, horizons):
            rates = np.exp(x)
            total = rates[target] + rates[competing]
            return -rates[target] / total * np.expm1(-total * horizons)

        for eq, target in [
            (["hazard1", "hazard2", "hazard3"], "1"),
            (["hazard3", "hazard2", "hazard1"], "2"),
        ]:
            self.opts["outcome"] = target
            m = self.model(eq)
            inputs = m.batch(m.keep)
            jac, values = risk._gradient(beta, inputs, m.layout)
            # Direct two-cause exponential cumulative incidence.
            a = eq.index(f"hazard{target}")
            b = eq.index("hazard3")

            np.testing.assert_allclose(
                values, reference(beta, a, b, m.h), atol=1e-14
            )
            for k in range(len(beta)):
                step = np.eye(len(beta))[k] * 1e-20j
                np.testing.assert_allclose(
                    jac[:, k],
                    reference(beta + step, a, b, m.h).imag / 1e-20,
                    atol=1e-13,
                )


if __name__ == "__main__":
    unittest.main()
