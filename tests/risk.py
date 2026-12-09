"""Check risks and gradients against independent scalar quadrature."""

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_risk import RiskDesign, cumulative_risk, day


class SyntheticRisk(unittest.TestCase):
    def setUp(self):
        # The landmark is an observed event in equation 2. A calendar cut
        # and a duration cut coincide at elapsed day 2. The external trigger
        # starts at day 1, enters a new lag band at day 3 and stops at day 4.
        self.eq = [
            "hazard1",
            "hazard1",
            "dur1_2",
            "dur1_2",
            "cal2020q2_1",
            "post1_1_1",
            "post1_1_2",
            "hazard2",
            "hazard3",
            "u1",
            "u2",
            "u3",
            "p1",
            "p2",
            "p3",
        ]
        self.b = np.array(
            [
                -3,
                0.4,
                0.3,
                -0.2,
                0.7,
                -0.5,
                0.15,
                -1.7,
                -2.0,
                -0.8,
                1.1,
                -0.4,
                -0.2,
                0.8,
                0.1,
            ]
        )
        self.data = dict(
            x=np.array([0.6]),
            t1=np.array([8.0]),
            t2=np.array([1.0]),
            t3=np.array([8.0]),
            d1=np.array([0]),
            d2=np.array([1]),
            d3=np.array([0]),
            land=np.array([1.0]),
            trigger=np.array([1.0]),
            stop=np.array([4.0]),
            origin=np.array([day(2020 * 12 + 3) - 2.0]),
        )
        self.opts = dict(
            k="3",
            outcome="1",
            competing="3",
            horizons="0 4",
            start="land",
            times="t1 t2 t3",
            failures="d1 d2 d3",
            calendar="quarter",
            origin="origin",
            frailty="independent",
            equations=" ".join(self.eq),
            names=" ".join(["_cons", "x", "_cons", "x"] + ["_cons"] * 11),
            design=" ".join([".", "x", ".", "x"] + ["."] * 11),
            shift1="trigger",
            shiftstops1="stop",
            shiftcuts1="2",
            duration1="2",
            shift2="none",
            shift3="none",
            scheduled="scheduled",
        )
        for h in range(1, 4):
            self.opts[f"first{h}"] = str(day(2020 * 12))
            self.opts[f"end{h}"] = str(day(2020 * 12 + 6))

    def model(self):
        return RiskDesign(
            lambda key: self.opts.get(key, ""), self.data.__getitem__
        )

    def reference(self, b):
        x = 0.6
        mix = 0.0
        den = 0.0
        for cell in range(8):
            m = (cell >> np.arange(3)) % 2
            shift = m * b[9:12]
            d0, a0, x0 = np.exp(
                [b[0] + x * b[1] + shift[0], b[7] + shift[1], b[8] + shift[2]]
            )
            w = np.exp(m.dot(b[12:])) * np.exp(-d0 - a0 - x0) * a0
            den += w
            S = 1.0
            risk = 0.0
            for lo, hi in [(1, 2), (2, 3), (3, 4), (4, 5)]:
                d = d0 * np.exp(
                    (lo >= 2) * (b[2] + x * b[3] + b[4])
                    + (b[5] if lo < 3 else b[6] if lo < 4 else 0)
                )
                # Integrate the defining density numerically in each interval.
                inc = quad(
                    lambda u: d * np.exp(-(d + x0) * u),
                    0,
                    hi - lo,
                    complex_func=True,
                )[0]
                risk += S * inc
                S *= np.exp(-(d + x0) * (hi - lo))
            mix += w * risk
        return mix / den

    def test_quadrature_and_all_parameter_derivatives(self):
        model = self.model()
        batch = model.batch(model.keep)

        def risk(b):
            return cumulative_risk(b, batch, model.layout)[0, 1]

        self.assertAlmostEqual(
            float(risk(self.b)), self.reference(self.b).real, places=12
        )
        grad = jax.grad(risk)(jnp.array(self.b))
        for i in range(len(self.b)):
            trial = self.b.astype(complex)
            trial[i] += 1.0e-20j
            self.assertAlmostEqual(
                float(grad[i]), self.reference(trial).imag / 1.0e-20, places=10
            )

    def test_future_information(self):
        self.opts.update(shift1="@2", shiftstops1="", shiftcuts1="2")
        model = self.model()
        original = np.asarray(
            cumulative_risk(self.b, model.batch(model.keep), model.layout)
        )
        self.data["d1"][:] = 1
        self.data["t1"][:] = 2.0
        other = self.model()
        np.testing.assert_array_equal(
            original,
            cumulative_risk(self.b, other.batch(other.keep), other.layout),
        )
        self.data["t2"][:] = 2.0
        pending = self.model()
        self.assertTrue(pending.pending[0, 1])

    def test_external_schedule_and_calendar_bounds(self):
        self.opts["scheduled"] = ""
        with self.assertRaisesRegex(ValueError, "future external stop"):
            self.model()
        self.opts["scheduled"] = "scheduled"
        self.opts["end1"] = str(day(2020 * 12 + 3))
        with self.assertRaisesRegex(ValueError, "Calendar coverage"):
            self.model()


if __name__ == "__main__":
    unittest.main()
