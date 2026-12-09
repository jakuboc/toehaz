"""Validate event-time integration, forward equations, and derivatives."""

import sys
import unittest
from pathlib import Path

import jax
import numpy as np
from scipy.integrate import quad, solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_future import future_batch, stop_links
from toehaz_risk import RiskDesign, forecast_parameters, forecast_sum


class FutureRisk(unittest.TestCase):
    def setUp(self):
        self.data = {
            k: np.array([v], float)
            for k, v in dict(
                t1=9, t2=1.5, t3=4, d1=0, d2=1, d3=1, land=1.5, stop=4
            ).items()
        }
        self.opts = dict(
            k="3",
            outcome="1",
            horizons="0 4",
            start="land",
            times="t1 t2 t3",
            failures="d1 d2 d3",
            shift1="@2 @3",
            shiftstops1="stop .",
            eventstop="stop=3",
            frailty="joint",
            cells="p000 p111",
        )
        self.eq = [
            "hazard1",
            "hazard2",
            "hazard3",
            "post1_1_1",
            "post1_2_1",
            "u1",
            "u2",
            "u3",
            "p000",
        ]
        self.b = np.array(
            [-3.0, -1.6, -1.2, 0.7, 1.3, 1.25, -0.61, 0.94, -0.81]
        )

    def model(self):
        self.opts.update(
            equations=" ".join(self.eq),
            names=" ".join(["_cons"] * len(self.eq)),
            design=" ".join(["."] * len(self.eq)),
        )
        return RiskDesign(
            lambda key: self.opts.get(key, ""), self.data.__getitem__
        )

    def predict(self, b):
        m = self.model()
        batch = m.batch(m.keep)
        lp, weights = forecast_parameters(b, batch, m.layout, m.baseline)
        p, slope = future_batch(m, m.keep, np.asarray(lp), True)
        jac = jax.jacrev(
            lambda beta: forecast_sum(
                beta, batch, p, slope, m.layout, m.baseline
            )
        )(b)
        return np.einsum("ic,ich->h", weights, p), jac

    def reference(self, b, lagged=False):
        result = 0.0
        den = 0.0
        for cell in (0, 1):
            d, n, x = np.exp(b[:3] + cell * b[5:8])
            weight = np.exp((1 - cell) * b[8]) * n * np.exp(-1.5 * (d + n + x))
            # The known announcement remains active until the future exit.
            # Duration bands change the rate at time 1 after the landmark.
            a1 = d * np.exp(b[3])
            a2 = d * np.exp(b[9]) if lagged else a1
            q1 = d * np.exp(b[4])
            q2 = d * np.exp(b[10]) if lagged else q1

            def still_employed(t):
                return np.exp(-x * t - a1 * min(t, 1) - a2 * max(t - 1, 0))

            def after_exit(t):
                v = 4 - t
                return np.exp(-q1 * min(v, 1) - q2 * max(v - 1, 0))

            # Death by h = 1 - alive at work - alive after an exit.
            alive_after = quad(
                lambda t: still_employed(t) * x * after_exit(t),
                0,
                4,
                points=[1, 3],
                complex_func=True,
                epsabs=1e-13,
            )[0]
            result += weight * (1 - still_employed(4) - alive_after)
            den += weight
        return result / den

    def check_reference(self, lagged):
        p, j = self.predict(self.b)
        self.assertAlmostEqual(
            p[1], self.reference(self.b, lagged).real, places=11
        )
        self.assertEqual(p[0], 0.0)
        np.testing.assert_array_equal(j[0], np.zeros(len(self.b)))
        for i in range(len(self.b)):
            trial = self.b.astype(complex)
            trial[i] += 1.0e-20j
            self.assertAlmostEqual(
                float(j[1, i]),
                self.reference(trial, lagged).imag / 1.0e-20,
                places=9,
                msg=self.eq[i],
            )

    def test_selected_frailty_and_gradient(self):
        self.check_reference(False)

    def test_duration_since_future_exit_and_gradient(self):
        self.opts["shiftcuts1"] = "1"
        self.eq += ["post1_1_2", "post1_2_2"]
        self.b = np.r_[self.b, -0.65, 0.23]
        self.check_reference(True)

    def test_future_outcomes_are_ignored(self):
        before = self.predict(self.b)
        self.data["d3"][:] = 0
        self.data["t3"][:] = 8
        self.data["stop"][:] = np.nan
        for a, b in zip(before, self.predict(self.b)):
            np.testing.assert_array_equal(a, b)

    def test_closure_and_link_validation(self):
        self.data["d3"][:] = 0
        self.data["t3"][:] = 0.75
        self.data["stop"][:] = np.nan
        # Keeping time 1 open after the exit equation closes is explicit.
        self.opts["closed3"] = "closed3"
        self.assertFalse(self.model().pending.any())
        for s in ["stop=4", "stop=3 stop=2", "3=stop"]:
            with self.assertRaises(ValueError):
                stop_links(s, 3)
        self.opts["eventstop"] = "unknown=3"
        with self.assertRaisesRegex(ValueError, "fitted model"):
            self.model()

    def test_open_stop_source_with_unknown_history(self):
        # The exit only stops a shift. The target's own record remains open.
        self.opts["shift1"] = "@2"
        self.opts["shiftstops1"] = "stop"
        self.data["d3"][:] = 0
        self.data["t3"][:] = 1.0
        self.data["stop"][:] = np.nan
        with self.assertRaisesRegex(ValueError, "censored before"):
            self.model()

    def test_intermediate_exit_plus_a_separate_competing_cause(self):
        self.opts.update(
            k="4",
            times="t1 t2 t3 t4",
            failures="d1 d2 d3 d4",
            frailty="none",
            cells="",
            competing="4",
            shiftcuts1="1",
        )
        self.data.update(t4=np.array([9.0]), d4=np.array([0]))
        self.eq = self.eq[:5] + ["post1_1_2", "post1_2_2", "hazard4"]
        b = np.log([0.08, 0.12, 0.19, 1.4, 2.0, 0.7, 1.6, 0.11])
        p, _ = self.predict(b)
        d, n, x, a1, q1, a2, q2, c = np.exp(b)

        def employed(t):
            return np.exp(
                -(x + c) * t - d * (a1 * min(t, 1) + a2 * max(0, t - 1))
            )

        def following_exit(t):
            u, v = min(t, 1), max(t - 1, 0)
            r1, r2 = d * q1 + c, d * q2 + c
            return (
                -d * q1 * np.expm1(-r1 * u) / r1
                - np.exp(-r1 * u) * d * q2 * np.expm1(-r2 * v) / r2
            )

        ref = quad(
            lambda u: (
                employed(u)
                * (d * (a1 if u < 1 else a2) + x * following_exit(4 - u))
            ),
            0,
            4,
            points=[1, 3],
            epsabs=1e-13,
        )[0]
        self.assertAlmostEqual(p[1], ref, places=11)

    def test_two_future_events_and_feedback(self):
        self.opts.update(
            frailty="none",
            cells="",
            shift1="@3",
            shift2="@3",
            shift3="@2",
            shiftstops1="",
            eventstop="",
            duration3="2",
        )
        self.data["land"][:] = 0.0
        self.eq = [
            "hazard1",
            "hazard2",
            "hazard3",
            "post1_1_1",
            "post2_1_1",
            "post3_1_1",
            "dur3_2",
        ]
        b = np.log([0.06, 0.17, 0.12, 3, 0.6, 2.0, 1.4])
        p, j = self.predict(b)

        def reference(beta):
            d, n, x, dplus, nplus, xplus, dur = np.exp(beta)
            state = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=beta.dtype)
            for lo, hi, c in [(0.0, 2.0, x), (2.0, 4.0, x * dur)]:

                def ode(t, y):
                    u, a, e, ae, z = y
                    return [
                        -(d + n + c) * u,
                        n * u - (d + c * xplus) * a,
                        c * u - (d * dplus + n * nplus) * e,
                        c * xplus * a + n * nplus * e - d * dplus * ae,
                        d * (u + a) + d * dplus * (e + ae),
                    ]

                state = solve_ivp(
                    ode, [lo, hi], state, rtol=1e-12, atol=1e-14
                ).y[:, -1]
            return state[-1]

        self.assertAlmostEqual(p[1], reference(b), places=11)
        for i in range(len(b)):
            delta = np.zeros_like(b, dtype=complex)
            delta[i] = 1e-20j
            self.assertAlmostEqual(
                float(j[1, i]), reference(b + delta).imag / 1e-20, places=9
            )


if __name__ == "__main__":
    unittest.main()
