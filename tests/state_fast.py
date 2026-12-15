"""Analytical terminal paths and direct survival integration."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_states as states
from toehaz_risk import RiskDesign, forecast_parameters


def account_model(statistic, joint=False, **changes):
    """Update is pending, observed today, active at entry, or pending."""
    opts = dict(
        k="4",
        times="update finish withdraw cancel",
        failures="du df dw dc",
        entryactive1="known",
        outcome="2",
        competing="3 4",
        track="1" if statistic in {"state", "time"} else "",
        start="land",
        statistic=statistic,
        horizons="0 .5 1 1 1.25",
        shift1="none",
        shift2="@1 notice",
        shiftinteract2="1 2",
        shiftstops2="expires .",
        shift3="@1",
        shift4="notice",
        shiftstops4="update_end",
        eventstop="update_end=1",
        scheduled="yes",
        shiftcuts2=".5",
        shiftcuts3="1",
        duration3="1.75",
        closed1="yes",
        closed2="yes",
        closed4="yes",
        frailty="none",
    )
    data = dict(
        land=[1, 1, 1, 1],
        update=[2, 1, 0, 3],
        update_end=[2, 1, 0, 3],
        finish=[4, 4, 4, 1],
        withdraw=[4, 4, 4, 4],
        cancel=[1, 4, 4, 4],
        du=[1, 1, 0, 1],
        df=[0] * 4,
        dw=[0] * 4,
        dc=[0] * 4,
        known=[0, 0, 1, 0],
        notice=[1.25, 0.75, 0, 1.5],
        expires=[2.125, 2, 1.5, 3.5],
    )
    terms = (
        "hazard1 hazard2 hazard3 hazard4 post2_1_1 post2_1_2 "
        "post2_2_1 post2_2_2 postjoint2 post3_1_1 post3_1_2 "
        "post4_1_1 dur3_2"
    )
    beta = np.array(
        [-1.4, -1.6, -2, -1.8, 0.3, -0.5, 0.2, 0.4, 0.65, 0.7, -0.3, 0.1, 0.4]
    )
    if joint:
        opts.update(frailty="joint", cells="p0000 p1111")
        terms += " u1 u2 u3 u4 p0000"
        beta = np.r_[beta, 0.4, -0.9, 0.5, -0.8, 0.6]
    opts.update(equations=terms, design=" ".join(["."] * len(beta)))
    opts.update(changes)
    model = RiskDesign(
        lambda k: opts.get(k, ""), lambda name: np.asarray(data[name], float)
    )
    lp, _ = forecast_parameters(
        beta, model.batch(model.keep), model.layout, model.baseline
    )
    return model, np.array(lp)


class StatePaths(unittest.TestCase):
    def compare(self, model, ids, lp):
        reference = states.reference_state_batch(model, ids, lp, True)
        values, slopes = states.state_batch(model, ids, lp, True)
        plain, unused = states.state_batch(model, ids, lp, False)
        self.assertIsNone(unused)
        np.testing.assert_allclose(values, plain, atol=1e-14, rtol=0)
        np.testing.assert_allclose(values, reference[0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(slopes, reference[1], atol=1e-10, rtol=0)

    def test_direct_survival_mixed_closures_and_histories(self):
        for joint in (False, True):
            model, lp = account_model("survival", joint=joint)
            # Compare a shuffled request with the original solver's
            # sorted output, retaining the zero and duplicate horizons.
            v, d = states.reference_state_batch(model, model.keep, lp, True)
            permutation = [3, 0, 4, 1, 2]
            model.h = model.h[permutation]
            with patch.object(
                states.StateForecast,
                "timed_values",
                side_effect=AssertionError,
            ):
                p, g = states.state_batch(model, model.keep, lp, True)
            np.testing.assert_allclose(
                p, v[:, :, permutation], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                g, d[:, :, permutation], atol=1e-10, rtol=0
            )

    def test_all_log_rate_directions(self):
        for statistic in ("survival", "state", "time", "hazard"):
            model, lp = account_model(statistic, horizons="0 .5 .75")
            # Exercise an uncertain update and one observed at the landmark.
            ids = model.keep[:2]
            lp = lp[:2]
            values, jac = states.state_batch(model, ids, lp, True)
            direction = np.linspace(0, 1.5, lp.shape[2])

            def shifted(step):
                return states.state_batch(
                    model, ids, lp + step * direction, False
                )[0]

            step = 1e-5
            fd = (shifted(step) - shifted(-step)) / (2 * step)
            np.testing.assert_allclose(
                np.einsum("...k,k->...", jac, direction), fd, atol=1e-9, rtol=0
            )
            if statistic in {"state", "time"}:
                total = values.reshape(2, 1, 3, -1).sum(axis=-1)
                expected = model.h if statistic == "time" else 1.0
                np.testing.assert_allclose(
                    total, np.broadcast_to(expected, total.shape), atol=1e-12
                )

    def test_state_time_and_density_after_last_intermediate(self):
        for stat in ("state", "time", "hazard"):
            # First account can update. The other two already did, at
            # the landmark and at entry. Include an exact lag and a stop.
            model, lp = account_model(stat, horizons=".5 .75")
            self.compare(model, model.keep[:3], lp[:3])
            with patch.object(states, "expm", side_effect=AssertionError):
                with patch.object(
                    states, "quad_vec", side_effect=AssertionError
                ):
                    result, _ = states.state_batch(
                        model, model.keep[1:3], lp[1:3], True
                    )
            if stat != "hazard":
                mass = result.reshape(2, 2, -1).sum(axis=-1)
                expected = model.h if stat == "time" else np.ones(2)
                np.testing.assert_allclose(
                    mass, [expected, expected], atol=1e-14
                )

    def test_direct_small_survival_and_gradient(self):
        model, lp = account_model("survival", horizons="1")
        # No shift changes rates. Survival is far below the precision of
        # subtracting all cumulative incidences from one.
        lp[:] = 0
        lp[:, :, 1:5] = np.log([2, 14, 33, 1])
        values, g = states.state_batch(model, [0], lp[:1], True)
        expected = np.exp(-47)
        np.testing.assert_allclose(values, expected, rtol=2e-14, atol=0)
        np.testing.assert_allclose(
            g[0, 0, 0, 2:4],
            -expected * np.array([14, 33]),
            rtol=2e-14,
            atol=0,
        )
        self.assertLess(abs(g[0, 0, 0, 1]), expected * 1e-13)

    def test_terminal_saturation_rare_exposures_and_empty_risk_set(self):
        for stat in ("time", "state"):
            model, lp = account_model(stat, horizons="1", track="")
            lp[:] = 0
            lp[:, :, 2:5] = [900, 900, -np.inf]
            with np.errstate(over="raise", invalid="raise"):
                p, g = states.state_batch(model, [1], lp[1:2], True)
            np.testing.assert_allclose(p.ravel(), [0, 0.5, 0.5, 0], atol=1e-15)
            np.testing.assert_allclose(
                g[0, 0, 1, 2:5], [0.25, -0.25, 0.0], atol=1e-15
            )
            rate = 1e-19
            lp[:, :, 2:5] = np.log([rate, 3 * rate, rate])
            p, g = states.state_batch(model, [1], lp[1:2], True)
            expected = rate if stat == "state" else rate / 2
            cross = -(rate**2) * (1.5 if stat == "state" else 0.5)
            np.testing.assert_allclose(
                [p[0, 0, 1], g[0, 0, 1, 2], g[0, 0, 1, 3]],
                [expected, expected, cross],
                atol=0,
                rtol=5e-14,
            )
            model.closed[1, 1:] = True
            p, g = states.state_batch(model, [1], lp[1:2], True)
            np.testing.assert_array_equal(p.ravel(), [1, 0, 0, 0])
            np.testing.assert_array_equal(g, 0)


if __name__ == "__main__":
    unittest.main()
