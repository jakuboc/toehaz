"""Natural-course forecasts with a permanently closing intermediate event."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_future import future_batch
from toehaz_risk import RiskDesign, attach_history, forecast_parameters
from toehaz_states import state_batch


class NaturalClosure(unittest.TestCase):
    def setUp(self):
        self.options = dict(
            k="3",
            outcome="2",
            closeon="3=1",
            shift2="@3",
            closed1="yes",
            closed3="yes",
            start="land",
            times="dispatch cancel invite",
            failures="dx dy da",
            horizons="2",
            frailty="joint",
            cells="p000 p111",
        )
        self.data = {
            "dispatch": [8, 1, 1],
            "cancel": [8, 8, 8],
            "invite": [8, 1, 1],
            "dx": [0, 1, 1],
            "dy": [0, 0, 0],
            "da": [0, 1, 1],
            "land": [0, 0, 0],
        }
        self.terms = ["hazard1", "hazard2", "hazard3", "post2_1_1"]
        self.b = np.array([-1.0, -2.0, -0.8, 0.6])

    def model(self):
        terms = self.terms + ["u1", "u2", "u3", "p000"]
        design = " ".join(["."] * len(terms))
        self.options.update(
            equations=" ".join(terms), design=design, historydesign=design
        )
        return RiskDesign(
            lambda key: self.options.get(key, ""),
            lambda name: np.asarray(self.data[name][:1], float),
        )

    @staticmethod
    def reference(b, bands):
        # Dispatch prevents a future invitation. Partition survivors by
        # the first event, integrating over the time of an invitation.
        h = 2.0
        x, d, a = np.exp(b[:3])
        first = x + d + a
        early = d * np.exp(b[3])
        late = d * np.exp(b[4]) if bands else early
        cut = 0.75 if bands else h
        no_jump = np.exp(-first * h)
        dispatched = x * (np.exp(-d * h) - no_jump) / (first - d)
        uninvited = no_jump + dispatched
        time_at_risk = -np.expm1(-first * h) / first
        time_without_invite = time_at_risk + x * (
            -np.expm1(-d * h) / d - time_at_risk
        ) / (first - d)

        recent = (
            a * no_jump * np.expm1((first - early) * cut) / (first - early)
        )
        past = (
            a
            * no_jump
            * np.exp((first - early) * cut)
            * np.expm1((first - late) * (h - cut))
            / (first - late)
        )
        survival = uninvited + recent + past
        return {
            "risk": [1 - survival],
            "survival": [survival],
            "state": [recent + past],
            "time": [time_without_invite],
            "hazard": [d * uninvited + early * recent + late * past, survival],
        }

    def check_curves(self, bands):
        if bands:
            # Mutually exclusive intermediate events give the same curves:
            # dispatch after invitation has no effect on cancellation.
            self.options["closeon"] = "3=1 1=3"
            self.options["shiftcuts2"] = ".75"
            self.terms.append("post2_1_2")
            self.b = np.append(self.b, -0.4)
        gaps = np.array([-0.8, -0.6, -0.5])
        b = np.r_[self.b, gaps, -0.1]
        for stat in ("risk", "survival", "state", "time", "hazard"):
            self.options.update(
                statistic=stat,
                track="3" if stat in ("state", "time") else "",
                component={"state": "s_1", "time": "s_0"}.get(stat, ""),
            )
            m = self.model()
            lp, _ = forecast_parameters(
                b, m.batch(m.keep), m.layout, m.baseline
            )
            function = future_batch if stat == "risk" else state_batch
            values, slopes = function(m, m.keep, np.asarray(lp), True)
            indices = [m.code[t] for t in self.terms]
            for cell in (0, 1):
                conditional = self.b.copy()
                conditional[:3] += cell * gaps
                reference = self.reference(conditional, bands)[stat]
                np.testing.assert_allclose(
                    values[0, cell], reference, atol=1e-10
                )
                for k, step in enumerate(np.eye(len(self.b)) * 1e-20j):
                    perturbed = self.reference(conditional + step, bands)
                    np.testing.assert_allclose(
                        slopes[0, cell, :, indices[k]],
                        np.imag(perturbed[stat]) / 1e-20,
                        atol=2e-9,
                    )

    def test_constant_effects(self):
        self.check_curves(False)

    def test_lagged_effects(self):
        self.check_curves(True)

    def test_loss_before_observed_blocker(self):
        self.options.update(
            statistic="state", track="3", shift2="none", closed3=""
        )
        self.terms.pop()
        self.data.update(land=[2], dispatch=[1], dx=[1], invite=[0.5], da=[0])
        with self.assertRaisesRegex(ValueError, "censored before"):
            self.model()
        self.data["invite"] = [1]
        m = self.model()
        self.assertTrue(m.closed[0, 2])
        self.assertFalse(m.pending[0, 2])

    def test_related_and_unrelated_tied_spells(self):
        self.options.update(intervene="3")
        self.data["land"][0] = 2
        rows = np.array([0])
        origins = np.zeros(3)

        def read(name, ids):
            return np.asarray(self.data[name], float)[ids]

        m = self.model()
        attach_history(m, rows, np.array([1, 2, 2]), origins, read)
        self.assertIsNone(m.other_spells)
        with self.assertRaisesRegex(ValueError, "require ties"):
            attach_history(m, rows, np.array([1, 1, 2]), origins, read)
        self.options.update(ties="3 1 2")
        m = self.model()
        attach_history(m, rows, np.array([1, 1, 2]), origins, read)
        np.testing.assert_array_equal(
            m.other_spells.history.events, [[1, 0, 1]]
        )


if __name__ == "__main__":
    unittest.main()
