"""Counterfactual shifts with changing slopes and a shared frailty history."""

import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_risk as risk
from toehaz_future import RiskBatches

# Dispatch, payment, invitation. An invitation changes both dispatch and
# payment. A dispatch also changes payment, on a separate elapsed-time clock.
HORIZONS = (0.45, 2.2)
NODES, WEIGHTS = leggauss(16)


def forecast(frailty, later=False):
    opts = {
        "k": "3",
        "times": "x y a",
        "failures": "dx dy da",
        "origin": "origin",
        "start": "land",
        "outcome": "2",
        "intervene": "3",
        "closeon": "3=1",
        "horizons": " ".join(map(str, HORIZONS)),
        "shift1": "@3",
        "shift2": "@3 @1",
        "shift3": "none",
        "shiftstops2": "stop .",
        "shiftcuts2": ".6",
        "shiftinteract2": "1 2",
        "scheduled": "yes",
        "frailty": frailty,
    }
    # The reference group has an omitted column in each fitted band.
    equations, design, beta = [], [], []

    def add(name, columns, *values):
        equations.extend([name] * len(values))
        design.extend(columns.split())
        beta.extend(values)

    add("hazard1", ".", -1.4)
    add("hazard2", ".", -2)
    add("hazard3", ".", -1.1)
    add("post1_1_1", "score .omit grade .", 0.9, 0, -0.3, 0.4)
    add("post2_1_1", "score .omit grade .", 0.8, 0, -0.4, 0.2)
    add("post2_1_2", "score .omit grade .", -0.6, 0, 0.1, -0.3)
    add("post2_2_1", "score .", -0.8, 0.4)
    add("post2_2_2", "score .", 0.4, 0.8)
    add("postjoint2", ".", 0.3)
    if frailty != "none":
        for j, offset in enumerate((-0.6, -1.1, 0.4), 1):
            add(f"u{j}", ".", offset)
        if frailty == "joint":
            opts["cells"] = "p000 p111"
            add("p000", ".", 0.15)
        else:
            for j, logit in enumerate((0.2, -0.4, 0.3), 1):
                add(f"p{j}", ".", logit)
    opts.update(
        equations=" ".join(equations),
        design=" ".join(design),
        historydesign=" ".join(design),
    )
    data = {
        "origin": [0, 6],
        "land": [0, 1],
        "score": [-0.2, 0.6],
        "grade": [0, 1],
        "x": [2.1, 4 if later else 2],
        "y": [2.1, 6],
        "a": [0.4, 1.25 if later else 1],
        "dx": [0, 1],
        "dy": [0, 0],
        "da": [1, 1],
        "stop": [1.8, 2.5],
    }
    rows = np.array([1])

    def read(name, ids):
        return np.asarray(data[name], float)[ids]

    model = risk.RiskDesign(
        lambda key: opts.get(key, ""), lambda name: read(name, rows)
    )
    if frailty != "none":
        risk.attach_history(model, rows, np.ones(2), np.array([0, 6]), read)
    batch = model.batch(model.keep)
    beta = np.array(beta)
    lp, w = risk.forecast_parameters(beta, batch, model.layout, model.baseline)
    prob, slope = RiskBatches(model, True)(model.keep, np.asarray(lp))
    value = np.einsum("ic,ich->h", w, prob)
    jacobian = risk._derivatives(
        beta, batch, prob, slope, model.layout, model.baseline
    )
    return beta, value, np.asarray(jacobian)


def oracle(b, frailty):
    """Integrate survival conditional on dispatch using Gaussian quadrature."""
    if frailty == "none":
        offsets = np.zeros((1, 3))
        mass = np.ones(1)
    elif frailty == "joint":
        offsets = np.vstack((np.zeros(3), b[20:23]))
        mass = np.array([np.exp(b[23]), 1.0])
    else:
        bits = np.array(list(product([0, 1], repeat=3)))
        offsets = bits * b[20:23]
        mass = np.exp(bits @ b[23:])

    def effects(score, grade):
        z = np.array([score, 0, grade, 1])
        return (b[3:15].reshape(3, 4) @ z).tolist()

    x, y, a = np.exp(b[:3] + offsets).T
    # In the previous spell invitation occurred at .4, stopped at 1.8,
    # and both other processes were censored at 2.1. The present spell
    # survives to 1 without a jump. A forced invitation adds no density.
    dx, first, second = np.exp(effects(-0.2, 0))
    exposure = x * (1.4 + 1.7 * dx) + y * (1.7 + 0.6 * first + 0.8 * second)
    weight = mass * a * np.exp(-exposure - 1.4 * a)
    weight /= weight.sum()
    dx, first, second = effects(0.6, 1)
    early, late = b[15:19].reshape(2, 2) @ [0.6, 1]

    def arm(h, now):
        rate = x * np.exp(now * dx)
        # Split whenever the dispatch clock or its lag hits a fixed edge.
        cuts = {0, h, min(h, 0.6), min(h, 1.5)}
        knots = sorted(cuts | {c - 0.6 for c in cuts if c > 0.6})
        widths = np.diff(knots)[:, None] / 2
        times = np.array(knots[:-1])[:, None] + widths * (1 + NODES)
        s = np.append(times, h)[:, None]
        edges = np.sort(
            np.minimum(
                np.column_stack((s, s + 0.6, s * 0 + [0, 0.6, 1.5, h])), h
            )
        )
        t = (edges[:, 1:] + edges[:, :-1]) / 2
        invited = now & (t < 1.5)
        dispatched = t >= s
        shift = invited * np.where(t < 0.6, first, second)
        shift += dispatched * np.where(t < s + 0.6, early, late)
        shift += (invited & dispatched) * b[19]
        duration = (np.diff(edges) * np.exp(shift)).sum(axis=1, keepdims=True)
        alive = np.exp(-s * rate - duration * y)
        # The final row is the path with no dispatch through the horizon.
        integral = (widths * WEIGHTS).ravel() @ alive[:-1]
        return weight @ (1 - alive[-1] - rate * integral)

    result = []
    for h in HORIZONS:
        now, defer = arm(h, True), arm(h, False)
        result.extend((now, defer, now - defer))
    return np.array(result)


class ShiftCovPrediction(unittest.TestCase):
    def test_paired_risks_and_all_derivatives(self):
        for frailty in ("none", "independent", "joint"):
            with self.subTest(frailty=frailty):
                b, value, jac = forecast(frailty)
                np.testing.assert_allclose(
                    value, oracle(b, frailty), atol=1e-12, rtol=0
                )
                step = 1e-5
                fd = np.column_stack(
                    [
                        (oracle(b + d, frailty) - oracle(b - d, frailty))
                        / (2 * step)
                        for d in step * np.eye(len(b))
                    ]
                )
                np.testing.assert_allclose(jac, fd, atol=6e-10, rtol=0)
                _, changed, derivative = forecast(frailty, later=True)
                np.testing.assert_allclose(changed, value, atol=1e-14, rtol=0)
                np.testing.assert_allclose(derivative, jac, atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
