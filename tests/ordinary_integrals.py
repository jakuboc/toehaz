"""Natural dispatch and cancellation risks with a time-varying invitation."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_future as future
import toehaz_risk as risk


def fixture(endpoint, joint=True, scheduled=False, closure=True):
    """Two accounts differ only by an invitation recorded at the landmark."""
    opts = dict(
        k="3",
        times="dispatch invite cancel",
        failures="sent invited cancelled",
        start="land",
        outcome=str(endpoint),
        competing="3" if endpoint == 1 else "",
        closeon="2=1" if closure and endpoint == 3 else "",
        shift1="@2",
        shift2="none",
        shift3="@1 @2",
        shiftinteract3="1 2",
        shiftcuts1=".5",
        shiftcuts3="1",
        closed1="yes",
        closed2="yes",
        horizons="2.25 .5 0 1.5 1 .5 1.25",
        frailty="none",
    )
    data = dict(
        land=[2, 2],
        dispatch=[4, 5],
        invite=[3, 2],
        cancel=[8, 8],
        sent=[1, 1],
        invited=[1, 1],
        cancelled=[1, 1],
    )
    terms = (
        "hazard1 hazard2 hazard3 post1_1_1 post1_1_2 post3_1_1 post3_1_2 "
        "post3_2_1 post3_2_2 postjoint3"
    )
    beta = np.log([0.25, 0.35, 0.13, 1.34, 0.73, 2.7, 0.58, 0.71, 1.3, 1.8])
    if scheduled:
        opts.update(
            origin="start",
            calendar="custom",
            calendarcuts="3",
            calendarcuts1="3",
            calendarcuts2="3",
            calendarcuts3="3",
            duration3="2.75",
            shift3="@1 @2 promo",
            shiftstops3=". ended expiry",
            shiftinteract3="1 3",
            eventstop="ended=1",
            scheduled="yes",
            horizons=".5 1.25",
        )
        data.update(
            start=[0, 0.5], promo=[1.25, 2.5], ended=[4, 5], expiry=[3, 3.125]
        )
        terms += " calcut1_1 calcut1_2 calcut1_3 dur3_2 post3_3_1 post3_3_2"
        beta = np.r_[beta, 0.22, -0.43, 0.15, -0.4, 0.45, -0.25]
    if joint:
        opts.update(cells="p000 p111", frailty="joint")
        terms += " u1 u2 u3 p000"
        beta = np.r_[beta, -0.75, -0.58, -0.38, 0.19]
    opts.update(equations=terms, design=" ".join(["."] * len(beta)))
    model = risk.RiskDesign(
        lambda key: opts.get(key, ""),
        lambda name: np.asarray(data[name], float),
    )
    return model, beta


# Independent integration over event orders. Split each integral at rate
# changes and apply a high-order Gaussian rule on the resulting smooth pieces.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(12)


def nodes(limit, *cuts):
    edges = np.stack(np.broadcast_arrays(0, *cuts, limit), axis=-1)
    edges = np.sort(np.clip(edges, 0, limit[..., None]), axis=-1)
    half = np.diff(edges, axis=-1)[..., None] / 2
    points = edges[..., :-1, None] + half * (1 + NODES)
    shape = (*limit.shape, -1)
    return points.reshape(shape), (half * WEIGHTS).reshape(shape)


def conditional(h, b, gaps):
    """Censor invitations at dispatch, but count later cancellations."""
    x, a, d = np.exp(b[:3] + gaps)
    x1, x2 = x * np.exp(b[3:5])
    m1, m2 = np.exp(b[5:7])
    d1, d2 = d * np.exp(b[7:9])
    joint = np.exp(b[9])
    q = x + a + d

    def invited(r):
        # r is the time left after invitation. u is time from invitation
        # to dispatch. Neither event can happen again in this spell.
        def both_open(t):
            hx = x1 * np.minimum(t, 0.5) + x2 * np.maximum(t - 0.5, 0)
            hd = d1 * np.minimum(t, 1) + d2 * np.maximum(t - 1, 0)
            return np.exp(-hx - hd)

        u, w = nodes(r, 0.5, 1, r - 1)
        send = w * both_open(u) * np.where(u < 0.5, x1, x2)
        # Invitation reaches its second band no later than dispatch does.
        remaining = r[..., None] - u
        i = np.clip(1 - u, 0, remaining)
        j = np.minimum(1, remaining)
        cumulative = joint * (
            m1 * (d1 * i + d2 * (j - i)) + m2 * d2 * (remaining - j)
        )
        alive = both_open(r) + (send * np.exp(-cumulative)).sum(axis=-1)
        return send.sum(axis=-1), alive

    # Integrate over time remaining after the first jump. Include the
    # paths on which dispatch blocks invitation before it can happen.
    r, w = nodes(h, 0.5, 1, 1.5, 2)
    first = w * np.exp(-q * (h[:, None] - r))
    sent, alive = invited(r)
    uninvited = np.exp(
        -d * (m1 * np.minimum(r, 1) + m2 * np.maximum(r - 1, 0))
    )
    p = (first * (x + a * sent)).sum(axis=1)
    s = np.exp(-q * h) + (first * (x * uninvited + a * alive)).sum(axis=1)
    tied, survive = invited(h)
    return np.array([[p, tied], [1 - s, 1 - survive]])


def oracle(h, b, grid):
    # Both accounts were at risk for two units in every equation. Only the
    # second has a failure density at the landmark, in the invitation rate.
    gaps = grid * b[10:13] if len(grid) > 1 else np.zeros_like(grid)
    prior = np.array([b[-1], 0]) if len(grid) > 1 else np.zeros(1)
    rates = np.exp(b[:3] + gaps)
    raw = np.exp(prior - 2 * rates.sum(axis=1))
    w = np.stack((raw, raw * rates[:, 1]))
    w /= w.sum(axis=1, keepdims=True)
    by_type = np.stack([conditional(h, b, gap) for gap in gaps], axis=2)
    risks = np.einsum("ic,oich->oh", w, by_type) / 2
    return risks, w, by_type


class OrdinaryIntegrals(unittest.TestCase):
    def check_reference(self, model, beta, *, rtol=0, atol=1e-9):
        ids = model.keep
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        lp = np.asarray(lp)
        expected = future.reference_batch(model, ids, lp, True)
        with patch.object(
            future, "reference_batch", side_effect=AssertionError
        ):
            actual = future.future_batch(model, ids, lp, True)
        for x, y in zip(actual, expected):
            np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)

    def test_histories_event_orders_and_all_derivatives(self):
        for joint in (False, True):
            model, beta = fixture(1, joint)
            h = model.h
            expected, weights, conditional_risks = oracle(h, beta, model.grid)
            step = 1e-5
            fd = np.stack(
                [
                    (
                        oracle(h, beta + change, model.grid)[0]
                        - oracle(h, beta - change, model.grid)[0]
                    )
                    / (2 * step)
                    for change in step * np.eye(len(beta))
                ],
                axis=-1,
            )
            for k, endpoint in enumerate((1, 3)):
                with self.subTest(endpoint=endpoint, joint=joint):
                    model, b = fixture(endpoint, joint)
                    batch = model.batch(model.keep)
                    lp, w = risk.forecast_parameters(
                        b, batch, model.layout, model.baseline
                    )
                    np.testing.assert_allclose(w, weights, rtol=0, atol=1e-13)
                    with patch.object(
                        future, "reference_batch", side_effect=AssertionError
                    ):
                        out, slope = future.future_batch(
                            model, model.keep, np.asarray(lp), True
                        )
                        plain, unused = future.future_batch(
                            model, model.keep, np.asarray(lp), False
                        )
                    self.assertIsNone(unused)
                    for curve in (out, plain):
                        np.testing.assert_allclose(
                            curve, conditional_risks[k], rtol=0, atol=1e-10
                        )
                        avg = np.einsum("ic,ich->h", w, curve) / 2
                        np.testing.assert_allclose(
                            avg, expected[k], rtol=0, atol=1e-10
                        )
                    jac = risk._derivatives(
                        b, batch, out, slope, model.layout, model.baseline
                    )
                    np.testing.assert_allclose(
                        np.asarray(jac) / 2, fd[k], rtol=0, atol=5e-9
                    )

    def test_moving_cuts_and_linked_stop_against_reference(self):
        for endpoint in (1, 3):
            model, beta = fixture(endpoint, joint=False, scheduled=True)
            self.check_reference(model, beta)

    def test_fractional_coincidences_on_shared_grid(self):
        # A moving cut meets a fractional horizon. Rounding the shared
        # knot up by an ulp must not drop a full interval before it.
        model, beta = fixture(3, joint=False)
        model.h = np.array([0.811, 0.993, 1.3])
        model.triggers[0][0][3][1] = 0.11
        for trigger in model.triggers[2]:
            trigger[3][1] = 0.3
        ids = model.keep[:1]
        beta[:3] = np.log([0.9, 0.8, 0.6])
        beta[3:] = 0
        lp, _ = risk.forecast_parameters(
            beta, model.batch(ids), model.layout, model.baseline
        )
        values, slopes = future.future_batch(model, ids, np.asarray(lp), True)
        # With no shift effects only the cancellation clock matters.
        exposure = 0.6 * model.h
        np.testing.assert_allclose(
            values[0, 0], -np.expm1(-exposure), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(slopes[..., 1:3], 0, atol=1e-14)
        np.testing.assert_allclose(
            slopes[0, 0, :, 3],
            exposure * np.exp(-exposure),
            rtol=0,
            atol=1e-14,
        )

    def test_equal_totals_with_a_rare_frailty_type(self):
        # On the invitation-then-dispatch path the sum of rates stays
        # constant. Survival to each jump still depends on its time.
        # One type has nearly zero rates in all three equations.
        model, beta = fixture(3)
        model.h = np.array([0.25])
        beta[:3] = np.log(20 / 3)
        beta[3:10] = np.log([1.5, 1.5, 2, 2, 1.5, 1.5, 1])
        beta[10:13] = -18
        self.check_reference(model, beta, atol=1e-12)

    def test_steep_first_jump(self):
        # Nearly all invitations occur in a thin layer at the left edge.
        # Before the first lag cut, the general solver supplies an
        # independent matrix exponential and its Frechet derivative.
        model, beta = fixture(3, joint=False)
        model.h = np.array([0.25])
        beta[1] = 14
        self.check_reference(model, beta, atol=1e-10)

    def test_multiple_competitors_and_closed_endpoint(self):
        # Failure and cancellation compete with arrival. Only the second
        # delivery is still at risk of failure.
        terms = (
            "hazard1 hazard2 hazard3 hazard4 post1_1_1 post1_1_2 "
            "post2_1_1 post2_1_2 post3_1_1 post3_1_2 post3_1_3"
        )
        opts = dict(
            k="4",
            times="failure arrival cancel update",
            failures="failed arrived cancelled updated",
            start="land",
            outcome="2",
            competing="3 1",
            closed1="yes",
            shift1="@4",
            shift2="@4",
            shift3="@4",
            shift4="none",
            shiftcuts1=".5",
            shiftcuts2=".3",
            shiftcuts3=".4 .6",
            horizons=".5 1.25",
            frailty="none",
            equations=terms,
            design=" ".join(["."] * len(terms.split())),
        )
        data = dict(
            land=[2, 2],
            failure=[1.5, 6],
            arrival=[4, 5],
            cancel=[4, 5],
            update=[3, 3],
            failed=[0, 0],
            arrived=[1, 1],
            cancelled=[0, 0],
            updated=[1, 1],
        )
        model = risk.RiskDesign(
            lambda key: opts.get(key, ""),
            lambda name: np.asarray(data[name], float),
        )
        beta = np.array([-2.5, -1.3, -2, -1, 1, -1, 0.3, -0.5, 1, -0.2, 0.1])
        for offset in (0, -30):
            b = beta.copy()
            b[:3] += offset
            self.check_reference(model, b, rtol=1e-10, atol=1e-26)

    def test_unordered_intermediates_integrate_both_orders(self):
        model, beta = fixture(3, joint=False, closure=False)
        model.h = np.array([0.75, 0.25, 0.0, 0.75])
        self.check_reference(model, beta, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
