"""Short state curves and fixed intervention schedules with shift modifiers."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_future as future
from toehaz_risk import RiskDesign, forecast_parameters
from toehaz_states import StateForecast


def example(statistic, **changes):
    settings = dict(
        k="2",
        outcome="2",
        start="land",
        times="t1 t2",
        failures="d1 d2",
        shift1="none",
        shift2="@1 scheduled",
        shiftstops2="expiry .",
        scheduled="yes",
        shiftinteract2="1 2",
        shiftcuts2=".3",
        duration2=".5",
        horizons="0 .175 .3 .3 .5",
        frailty="joint",
        cells="p00 p11",
        equations=(
            "hazard1 hazard2 dur2_2 post2_1_1 post2_1_1 post2_1_2 "
            "post2_1_2 post2_2_1 post2_2_2 postjoint2 u v p00"
        ),
        design=". . . z . z . . . . . . .",
        statistic=statistic,
        track="1" if statistic in {"state", "time"} else "",
    )
    settings.update(changes)
    data = dict(
        land=0.2,
        t1=0.6,
        t2=1.5,
        d1=1,
        d2=1,
        z=1.5,
        expiry=0.61,
        scheduled=0.3,
    )
    model = RiskDesign(
        lambda k: settings.get(k, ""),
        lambda name: np.array([data[name]], float),
    )
    b = np.array(
        [
            -1.0,
            -0.5,
            0.1,
            0.3,
            0.1,
            -0.4,
            -0.7,
            0.15,
            0.4,
            -0.2,
            -1.3,
            -0.7,
            0.2,
        ]
    )
    lp, _ = forecast_parameters(
        b, model.batch(model.keep), model.layout, model.baseline
    )
    return model, np.asarray(lp)


class ForecastCutoffs(unittest.TestCase):
    def test_short_and_long_states_against_timed_integrals(self):
        for statistic in ("state", "time", "survival", "hazard"):
            with self.subTest(statistic=statistic):
                model, lp = example(statistic)
                path = StateForecast(model, 0)
                rates = lp[0, 1]
                reference = [
                    path.timed_values(rates, h, True) for h in model.h
                ]
                with patch.object(
                    path, "timed_values", wraps=path.timed_values
                ) as timed:
                    actual = list(path.curve(rates, model.h, True))
                # The exact lag needs its true jump time for the endpoint
                # hazard. An integrated probability is continuous there.
                self.assertEqual(
                    timed.call_count, 3 if statistic == "hazard" else 1
                )
                for fast, slow in zip(actual, reference):
                    for x, y in zip(fast, slow):
                        np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)

    def test_single_target_policies_against_conditional_integrals(self):
        model, lp = example("risk", intervene="1")
        for force in (False, True):
            path = future.Projection(model, 0, force=force)
            self.assertEqual(path.hazards, [path.target])
            with patch.object(future, "expm", side_effect=AssertionError):
                y, dy = future.future_batch(model, [0], lp, True, force)
                plain, _ = future.future_batch(model, [0], lp, False, force)
            np.testing.assert_allclose(plain, y, rtol=0, atol=1e-14)
            for c, rates in enumerate(lp[0]):
                for i, h in enumerate(model.h):
                    expected, slopes = path.timed(rates, h, True)
                    self.assertAlmostEqual(y[0, c, i], expected, places=12)
                    np.testing.assert_allclose(dy[0, c, i], slopes, atol=1e-12)

    def test_fixed_boundaries_use_the_fitted_elapsed_clock(self):
        model, _ = example("hazard", duration2=".4")
        model.L[0] = 0.1
        # A known stop and the duration cutoff both fall at time .4.
        model.triggers[1][1][2][0] = 0.4
        path = StateForecast(model, 0)
        before = path.features(1, 0.29999, {})
        exact = path.features(1, 0.3, {})
        np.testing.assert_array_equal(
            before, [model.code["hazard2"], model.code["post2_2_1"]]
        )
        np.testing.assert_array_equal(
            exact, [model.code["hazard2"], model.code["dur2_2"]]
        )


if __name__ == "__main__":
    unittest.main()
