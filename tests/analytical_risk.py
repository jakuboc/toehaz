"""Check forecast scores against AD at fixed coefficients."""

import sys
import unittest
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_risk as risk
from toehaz_future import RiskBatches
from toehaz_states import state_batch


def example(frailty, statistic, fixed=False, policy=False):
    """Two forecast recipients with three additional spells between them."""
    options = {
        "k": "3",
        "times": "a b c",
        "failures": "da db dc",
        "start": "land",
        "origin": "origin",
        "outcome": "2",
        "competing": "" if statistic == "posterior" else "1",
        "statistic": statistic,
        "horizons": "0" if statistic == "posterior" else "0 .6 1.5 1.5",
        "shift1": "none",
        "shift2": "@3 delay",
        "shift3": "none",
        "shiftcuts2": ".4",
        "shiftstops2": ". stop",
        "shiftinteract2": "1 2",
        "scheduled": "yes",
        "duration2": "1.5",
        "calendar": "custom",
        "calendarcuts": "7",
        "calendarcuts2": "7",
        "extendcalendar": "yes",
        "closed3": "yes",
        "entryactive3": "initial",
        "track": "3" if statistic in {"state", "time"} else "",
        "intervene": "3" if policy else "",
        "frailty": frailty,
    }
    terms = (
        "hazard3 hazard2 hazard2 hazard1 hazard2 dur2_2 dur2_2 "
        "post2_1_1 post2_1_2 post2_2_1 post2_2_2 postjoint2 calcut1_2"
    ).split()
    design = ". . x . .omit . x".split() + ["."] * 6
    beta = [-1.4, -2, 0.3, -1.7, 0, 0.5, 0.1, 0.5, -0.5, 0.3, 0.6, -0.2, 0.4]
    # The existing time-dependent state tests cover lag integration.
    # A single band gives this posterior check an exact Markov solution.
    if statistic in {"state", "time", "hazard"}:
        options["shiftcuts2"] = ""
        for term in ("post2_1_2", "post2_2_2"):
            index = terms.index(term)
            del terms[index], design[index], beta[index]
    if frailty != "none":
        terms.extend(["u1", "u2", "u3"])
        beta.extend([0.3, -0.7, -1.2])
        if frailty == "joint":
            options["cells"] = "p000 p101 p011"
            terms.extend(["p000", "p101"])
            beta.extend([0.3, -0.3])
        else:
            terms.extend(["p1", "p2", "p3"])
            beta.extend([0.5, 0.1, -0.2])
    options.update(
        design=" ".join(design + ["."] * (len(terms) - len(design))),
        equations=" ".join(terms),
    )
    options["historydesign"] = options["design"]
    data = {
        "land": [0, 0, 0, 1.75, 0.7],
        "origin": [0, 1, 2, 5, 6],
        "a": [2, 3, 2, 8, 9],
        "b": [2, 2, 2, 8, 9],
        "c": [0.6, 0.4, 0.2] + ([0, 0.5] if fixed else [4, 5]),
        "da": [1, 0, 0, 0, 0],
        "db": [0, 1, 0, 0, 0],
        "dc": [1, 1, 0, 0, int(fixed)],
        "initial": [0, 0, 0, int(fixed), 0],
        "x": [0.8, -0.3, 0.4, -0.6, 1.1],
        "delay": [0.1, 1, 0.5, 0.3, 0.1],
        "stop": [1.6, 1.2, 0.8, 2.8, 1.2],
    }
    rows = np.array([3, 4])
    person = np.array([11, 12, 11, 11, 12])

    def read(name, ids):
        return np.asarray(data[name], float)[ids]

    model = risk.RiskDesign(
        lambda name: options.get(name, ""), lambda name: read(name, rows)
    )
    if frailty != "none":
        risk.attach_history(
            model, rows, person, np.array(data["origin"]), read
        )
    return model, np.array(beta)


class AnalyticalRisk(unittest.TestCase):
    def test_incidence_and_survival(self):
        for frailty in ("none", "independent", "joint"):
            for survival in (True, False):
                stat = "survival" if survival else "risk"
                with self.subTest(frailty=frailty, statistic=stat):
                    model, beta = example(frailty, stat, fixed=True)
                    batch = model.batch(model.keep)
                    self.assertFalse(model.pending[model.keep].any())
                    jac, values = risk._gradient(
                        beta, batch, model.layout, survival=survival
                    )

                    def reference(
                        b, batch=batch, model=model, survival=survival
                    ):
                        return risk.cumulative_risk(
                            b, batch, model.layout, survival=survival
                        ).sum(axis=0)

                    np.testing.assert_allclose(
                        values, reference(beta), rtol=0, atol=1e-13
                    )
                    np.testing.assert_allclose(
                        jac, jax.jacrev(reference)(beta), rtol=0, atol=2e-12
                    )

    def test_future_forecasts_and_posterior(self):
        for stat in ("state", "time", "hazard", "posterior", "risk", "paired"):
            for frailty in ("none", "independent", "joint"):
                with self.subTest(statistic=stat, frailty=frailty):
                    m, beta = example(
                        frailty,
                        "risk" if stat == "paired" else stat,
                        policy=stat == "paired",
                    )
                    batch = m.batch(m.keep)
                    lp, _ = risk.forecast_parameters(
                        beta, batch, m.layout, m.baseline
                    )
                    if stat == "posterior":
                        cells = len(m.grid)
                        p = np.tile(np.eye(cells), (len(m.keep), 1, 1))
                        dp = np.zeros((*p.shape, m.layout.neq))
                    elif stat in {"risk", "paired"}:
                        p, dp = RiskBatches(m, True)(m.keep, np.asarray(lp))
                    else:
                        p, dp = state_batch(m, m.keep, np.asarray(lp), True)
                    args = (beta, batch, p, dp, m.layout, m.baseline)
                    jac = risk._derivatives(*args)
                    expected = jax.jacrev(risk.forecast_sum)(*args)
                    np.testing.assert_allclose(
                        jac, expected, rtol=0, atol=2e-12
                    )


if __name__ == "__main__":
    unittest.main()
