"""Check state values and derivatives against competing-event integrals."""

import sys
import unittest
from pathlib import Path

import jax
import numpy as np
from scipy.integrate import quad_vec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_risk import RiskDesign, forecast_parameters, forecast_sum
from toehaz_states import state_batch, state_labels


class StateRisk(unittest.TestCase):
    def setUp(self):
        self.opts = dict(
            k="3",
            outcome="1",
            competing="3",
            track="2",
            horizons="2",
            start="land",
            times="t1 t2 t3",
            failures="d1 d2 d3",
            shift1="@2",
            frailty="joint",
            cells="p000 p111",
        )
        self.data = {"land": np.array([0.75])}
        for j in range(1, 4):
            self.data[f"t{j}"] = np.array([6.0])
            self.data[f"d{j}"] = np.array([0.0])

    def configure(self, lag):
        self.eq = ["hazard1", "hazard2", "hazard3", "post1_1_1"]
        self.b = np.array([-1.9, -0.9, -1.5, 0.8])
        if lag:
            self.eq.append("post1_1_2")
            self.b = np.r_[self.b, -0.6]
            self.opts["shiftcuts1"] = "1"
        self.eq += ["u1", "u2", "u3", "p000"]
        self.b = np.r_[self.b, 0.7, -0.5, 0.3, -0.8]
        self.opts.update(
            equations=" ".join(self.eq),
            names=" ".join(["_cons"] * len(self.eq)),
            design=" ".join(["."] * len(self.eq)),
        )

    def model(self):
        return RiskDesign(
            lambda key: self.opts.get(key, ""), self.data.__getitem__
        )

    def reference(self, b, mode, lag):
        wsum = 0.0
        total = 0.0
        for cell in (0, 1):
            d, x, c = np.exp(b[:3] + cell * b[-4:-1])
            early = d * np.exp(b[3])
            late = d * np.exp(b[4]) if lag else early
            r = d + x + c
            w = np.exp((1 - cell) * b[-1] - 0.75 * r)
            wsum += w

            def curve(h):
                def activated(u):
                    v = h - u
                    h1, h2 = min(v, 1.0), max(v - 1.0, 0.0)
                    s = np.exp(-(early + c) * h1)
                    t1 = -np.expm1(-(early + c) * h1) / (early + c)
                    t2 = s * (-np.expm1(-(late + c) * h2)) / (late + c)
                    active = s * np.exp(-(late + c) * h2)
                    return (
                        x
                        * np.exp(-r * u)
                        * np.array(
                            [
                                active,
                                early * t1 + late * t2,
                                c * (t1 + t2),
                                active * (early if v < 1 else late),
                            ]
                        )
                    )

                s1, d1, c1, f1 = quad_vec(
                    activated, 0.0, h, points=[max(h - 1, 0.0)]
                )[0]
                s0 = np.exp(-r * h)
                if mode == "hazard":
                    return np.array([s0 * d + f1, s0 + s1])
                t0 = -np.expm1(-r * h) / r
                return np.array([s0, s1, t0 * d, d1, t0 * c, c1])

            result = (
                quad_vec(curve, 0.0, 2.0, points=[1.0])[0]
                if mode == "time"
                else curve(2.0)
            )
            total += w * result
        return total / wsum

    def check_model(self, lag):
        self.configure(lag)
        for stat in ("state", "time", "hazard"):
            self.opts.update(
                statistic=stat, track="" if stat == "hazard" else "2"
            )
            model = self.model()
            batch = model.batch(model.keep)
            lp, weights = forecast_parameters(
                self.b, batch, model.layout, model.baseline
            )
            prob, slope = state_batch(model, model.keep, np.asarray(lp), True)
            result = np.einsum("ic,ich->h", weights, prob)
            jac = jax.jacrev(
                lambda b: forecast_sum(
                    b, batch, prob, slope, model.layout, model.baseline
                )
            )(self.b)
            np.testing.assert_allclose(
                result,
                self.reference(self.b, stat, lag),
                rtol=2e-10,
                atol=1e-12,
            )
            if stat != "hazard":
                self.assertAlmostEqual(
                    result.sum(), 2.0 if stat == "time" else 1.0
                )
                np.testing.assert_allclose(jac.sum(axis=0), 0.0, atol=1e-11)
            # Direction perturbs every baseline, lag, gap, and mixing logit.
            direction = np.linspace(-1.0, 1.3, len(self.b))
            truth = self.reference(self.b + 1e-20j * direction, stat, lag)
            np.testing.assert_allclose(
                jac @ direction, truth.imag / 1e-20, rtol=1e-8, atol=1e-10
            )

    def test_constant_effects(self):
        self.check_model(False)

    def test_elapsed_time_since_intermediate_event(self):
        self.check_model(True)

    def test_hazard_uses_right_limit_at_lag_boundary(self):
        self.configure(True)
        self.opts.update(statistic="hazard", track="", horizons="1 1 2")
        self.opts["shiftcuts1"] = "1.25"
        self.data["t2"][:] = 0.5
        self.data["d2"][:] = 1.0
        m = self.model()
        lp, _ = forecast_parameters(
            self.b, m.batch(m.keep), m.layout, m.baseline
        )
        probs, _ = state_batch(m, m.keep, np.asarray(lp), False)
        for c in (0, 1):
            density, survival = probs[0, c, ::2], probs[0, c, 1::2]
            expected = np.exp(self.b[0] + self.b[4] + c * self.b[-4])
            np.testing.assert_allclose(density / survival, expected)

    def test_multiple_tracked_events_and_history_order(self):
        self.configure(False)
        self.opts.update(
            statistic="state",
            competing="",
            track="3 2",
            horizons="0",
            shift1="none",
        )
        self.data["t2"][:] = 0.5
        self.data["d2"][:] = 1.0
        m = self.model()
        lp, _ = forecast_parameters(
            self.b, m.batch(m.keep), m.layout, m.baseline
        )
        probs, _ = state_batch(m, m.keep, np.asarray(lp), False)
        self.assertEqual(m.labels, state_labels([2, 1], [0]))
        i = m.labels.index("s_01")
        np.testing.assert_array_equal(probs[0, :, i], [1.0, 1.0])
        self.opts.update(horizons="2")
        self.data["d2"][:] = 0.0
        self.data["t2"][:] = 6.0
        m = self.model()
        lp, _ = forecast_parameters(
            self.b, m.batch(m.keep), m.layout, m.baseline
        )
        probs, _ = state_batch(m, m.keep, np.asarray(lp), False)
        d, x, c = np.exp(self.b[:3])
        self.assertAlmostEqual(
            probs[0, 0, m.labels.index("s_11")],
            np.exp(-2 * d) * (1 - np.exp(-2 * x)) * (1 - np.exp(-2 * c)),
        )


if __name__ == "__main__":
    unittest.main()
