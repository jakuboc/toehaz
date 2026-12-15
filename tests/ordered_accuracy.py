"""Cancellation incidence from a second, independent order of integration."""

import sys
import unittest
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo), str(repo / "tests")]

import ordered_benchmark
import toehaz_risk as risk
from ordinary_integrals import fixture, nodes
from toehaz_future import future_batch


def paths(h, b, gap, blockers):
    """Average the cancellation probability over intermediate histories.

    Neither intermediate hazard depends on cancellation. Extend these two
    clocks through the horizon and integrate over both event orders. This
    avoids any subtraction of nearly equal probabilities.
    """
    rates = np.exp(b[:3] + gap)
    total = rates[0] + rates[1]
    d = rates[2]
    shift = np.exp(b[5:9]).reshape(2, 2)
    joint = np.exp(b[9])
    # r is time left at the first event. u is elapsed time until the next.
    r, weight = nodes(h, 0.5, 1, 1.5)
    elapsed = h[:, None] - r
    mass = weight * np.exp(-total * elapsed)
    result = np.exp(-total * h) * -np.expm1(-d * h)
    for first, last in ((0, 1), (1, 0)):
        early, late = shift[first]

        def exposure(t):
            return early * np.minimum(t, 1) + late * np.maximum(t - 1, 0)

        first_only = -np.expm1(-d * (elapsed + exposure(r)))
        if first in blockers.get(last, ()):
            result += rates[first] * (mass * first_only).sum(axis=1)
            continue

        # An invitation changes the dispatch hazard after half a unit.
        # Dispatch never changes the invitation hazard while it is open.
        low, high = rates[last] * (np.exp(b[3:5]) if last == 0 else np.ones(2))

        def waiting(t):
            return np.exp(
                -low * np.minimum(t, 0.5) - high * np.maximum(t - 0.5, 0)
            )

        u, w = nodes(r, 0.5, 1, r - 1)
        second = w * waiting(u) * np.where(u < 0.5, low, high)
        # Each lag clock changes at 1 after its own trigger. The first
        # clock can cross its cut before or after the second event.
        left = r[..., None] - u
        i = np.clip(1 - u, 0, left)
        j = np.minimum(1, left)
        a, z = shift[last]
        both = a * (early * i + late * (j - i)) + z * late * (left - j)
        target = elapsed[..., None] + exposure(u) + joint * both
        second_risk = (second * -np.expm1(-d * target)).sum(axis=-1)
        conditional = waiting(r) * first_only + second_risk
        result += rates[first] * (mass * conditional).sum(axis=1)
    return result


def average(h, b, grid, blockers):
    # This account has survived both units before the landmark in all
    # three equations. Neither invitation nor dispatch has occurred yet.
    gaps = grid * b[10:13]
    prior = np.array([b[-1], 0])
    w = np.exp(prior - 2 * np.exp(b[:3] + gaps).sum(axis=1))
    by_type = np.stack([paths(h, b, g, blockers) for g in gaps])
    return np.einsum("i,ih->h", w / w.sum(), by_type)


class OrderedAccuracy(unittest.TestCase):
    def test_orders_and_rare_cancellation(self):
        model, beta = fixture(3, joint=True, closure=False)
        model.h = np.array([0.5, 1.0, 1.5, 2.0])
        ids = model.keep[:1]
        batch = model.batch(ids)
        spec = model.layout, model.baseline
        for lograte in (np.log(0.13), -34.0):
            beta[2] = lograte
            lp, weights = risk._parameters(beta, batch, *spec)
            for rules in ({1: {0}}, {0: {1}}, {}):
                with self.subTest(lograte=lograte, rules=rules):
                    model.blockers = rules
                    p, dp = future_batch(model, ids, np.asarray(lp), True)
                    mean = np.einsum("ic,ich->h", np.asarray(weights), p)
                    jac = risk._derivatives(beta, batch, p, dp, *spec)

                    def oracle(b):
                        return average(model.h, b, model.grid, rules)

                    exact = oracle(beta)
                    np.testing.assert_allclose(mean, exact, rtol=2e-12, atol=0)
                    step = 2e-5
                    numeric = np.stack(
                        [
                            (oracle(beta + v) - oracle(beta - v)) / (2 * step)
                            for v in step * np.eye(len(beta))
                        ],
                        axis=1,
                    )
                    # Scale by risk so zeroing a rare-event score fails.
                    err = np.abs(np.asarray(jac) - numeric) / exact[:, None]
                    self.assertLess(err.max(), 1e-8)

    def test_coincident_calendar_duration_and_lag_boundaries(self):
        for invited in (False, True):
            model, beta = ordered_benchmark.example(risk, 2, 3, invited)
            model.h = np.array([31.0, 366.0, 730.0])
            self.assertEqual(model.L[0] + model.h[1], 426)
            self.assertEqual(model.O[0] + 426, risk.day(2021 * 12))
            self.assertEqual(model.observed[0, 1], invited)
            mean, jac = ordered_benchmark.forecast(risk, model, beta)
            # Perturb all effects, including gaps and posterior logits.
            direction = np.random.default_rng(42).normal(size=len(beta))
            step = 2e-5
            values = []
            for sign in (-1, 1):
                b = beta + sign * step * direction
                p, _ = ordered_benchmark.forecast(risk, model, b)
                values.append(p)
            fd = (values[1] - values[0]) / (2 * step)
            score = np.einsum("hi,i->h", jac, direction)
            self.assertLess(np.max(abs(score - fd) / mean), 5e-8)


if __name__ == "__main__":
    unittest.main()
