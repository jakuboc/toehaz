"""Entry states in shared posteriors, linked stops, and historical closure."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_future import Projection
from toehaz_risk import RiskDesign, attach_history, forecast_parameters


class EntryHistory(unittest.TestCase):
    def setUp(self):
        self.options = dict(
            k="3",
            outcome="2",
            intervene="3",
            start="land",
            horizons="2",
            times="a b c",
            failures="da db dc",
            entryactive1="active",
            shift2="@1",
            closed1="yes",
            frailty="joint",
            cells="p000 p111",
            equations="hazard1 hazard2 hazard3 post2_1_1 u1 u2 u3 p000",
            design=". . . . . . . .",
            historydesign=". . . . . . . .",
        )
        self.data = {
            "a": [0, 0, 0],
            "da": [0, 1, 0],
            "active": [1, 0, 0],
            "b": [8, 8, 8],
            "c": [8, 8, 8],
            "db": [0, 0, 0],
            "dc": [0, 0, 0],
            "land": [0, 0, 0],
        }

    def read(self, name, rows):
        return np.asarray(self.data[name], float)[rows]

    def model(self, rows):
        return RiskDesign(
            lambda key: self.options.get(key, ""),
            lambda name: self.read(name, rows),
        )

    def test_related_spell_posterior(self):
        # Forecast the third spell. Both other spells have a downstream
        # shift, but only the second supplied an incident event density.
        rows = np.array([2])
        beta = np.array([-1.0, -2.0, -1.5, 0.7, -0.5, -0.8, -0.6, 0.3])
        for elapsed in (0, 3):
            m = self.model(rows)
            attach_history(
                m, rows, np.ones(3), np.array([0, 0, elapsed]), self.read
            )
            previous = m.other_spells.history
            np.testing.assert_array_equal(
                previous.observed[:, 0], [1, int(elapsed > 0)]
            )
            np.testing.assert_array_equal(
                previous.events[:, 0], [0, int(elapsed > 0)]
            )

            _, weights = forecast_parameters(
                beta, m.batch(m.keep), m.layout, m.baseline
            )
            cell = np.array([0, 1])
            downstream = np.exp(beta[1] + beta[3] + cell * beta[5])
            third_rate = np.exp(beta[2] + cell * beta[6])
            exposure = 2 * elapsed * (downstream + third_rate)
            logmass = [beta[7], 0]
            incident = beta[4] * cell * (elapsed > 0)
            expected = softmax(logmass + incident - exposure)
            np.testing.assert_allclose(weights[0], expected, atol=1e-13)

    def test_linked_stop_at_entry_before_policy(self):
        self.options.update(
            shift2="@3", shiftstops2="stop", eventstop="stop=1"
        )
        self.data["stop"] = [0, 0, np.nan]
        m = self.model(np.arange(3))
        base, shifted = m.code["hazard2"], m.code["post2_1_1"]
        features = ([base], [base, shifted], [base, shifted])
        for row, expected in enumerate(features):
            path = Projection(m, row, force=True)
            np.testing.assert_array_equal(path.features(1, 0, {}), expected)

    def test_preexisting_closure_precedes_an_incident_at_zero(self):
        self.options["closeon"] = "3=1"
        self.data["c"] = [0, 0, 8]
        self.data["dc"] = [1, 1, 0]
        # A known blocker excludes the first spell even from the left-limit
        # intervention cohort. Incident events at zero remain prospective.
        m = self.model(np.arange(3))
        np.testing.assert_array_equal(m.keep, [1, 2])

        self.options.update(intervene="", ties="3 1 2")
        with self.assertRaisesRegex(ValueError, "already active at entry"):
            self.model(np.array([0]))
        incident = self.model(np.array([1]))
        np.testing.assert_array_equal(incident.events[0], [1, 0, 1])


if __name__ == "__main__":
    unittest.main()
