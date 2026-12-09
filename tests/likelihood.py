"""Check both event orders, censoring, coincident cuts, and JAX derivatives."""

import sys
import unittest
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as model


class LikelihoodTest(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[3, 3], [3, 3], [2, 6], [7, 4], [4, 8], [0, 3]])
        self.f = np.array([[1, 1], [1, 1], [1, 1], [1, 1], [0, 0], [1, 0]])
        self.order = np.array([1, 2, 1, 2, 1, 1])
        self.origin = np.array([100, 103, 105, 101, 100, 103])
        self.external = np.array([np.nan, 3, 0, 5, -1, 0])
        self.w = np.array([1, 1, 1, 2, 1, 1])
        self.b = np.array(
            [
                -1.9,
                -1.6,
                0.2,
                -0.2,
                0.5,
                -0.5,
                0.15,
                -0.4,
                -0.45,
                0.55,
                0.28,
                -0.1,
                0.9,
                -0.8,
                -0.3,
                0.7,
                0.2,
            ]
        )

        M = dict(origin=self.origin, order=self.order, evaluate=1)
        for j in (1, 2):
            k = 2 - j
            M[f"stop{j}"] = self.t[:, j - 1]
            M[f"fail{j}"] = self.f[:, j - 1]
            M[f"cross{j}"] = 1
            M[f"trigger{j}_1"] = np.where(self.f[:, k], self.t[:, k], np.nan)
            M[f"dur{j}"] = np.array([2])
            M[f"cal{j}"] = np.array([105])
            M[f"lag{j}"] = np.array([2])
        M["trigger1_2"] = self.external
        model.mlad_setup(M)
        self.M = M

    def reference(self, b):
        # All change points are integers. Integrate exactly at daily midpoints.
        L = []
        logp = np.r_[b[-3:], 0.0]
        logp -= logsumexp(logp)
        for i, (times, fail) in enumerate(zip(self.t, self.f)):

            def xb(j, at, endpoint):
                other = 1 - j
                base = 2 if j == 0 else 8
                eta = b[j] + (at >= 2) * b[base]
                eta += (self.origin[i] + at >= 105) * b[base + 1]
                known = fail[other] and at >= times[other]
                if (
                    endpoint
                    and times[j] == times[other]
                    and self.order[i] == j + 1
                ):
                    known = False
                if known:
                    eta += b[base + 2 + int(at - times[other] >= 2)]
                if j == 0 and at >= self.external[i]:
                    eta += b[6 + int(at - self.external[i] >= 2)]
                return eta

            H = [
                sum(np.exp(xb(j, day + 0.5, False)) for day in range(times[j]))
                for j in (0, 1)
            ]
            event = sum(fail[j] * xb(j, times[j], True) for j in (0, 1))
            contrib = []
            for p, (s, r) in zip(logp, [(0, 0), (1, 0), (0, 1), (1, 1)]):
                u, v = s * b[12], r * b[13]
                contrib.append(
                    p
                    + event
                    + fail[0] * u
                    + fail[1] * v
                    - H[0] * np.exp(u)
                    - H[1] * np.exp(v)
                )
            L.append(self.w[i] * logsumexp(contrib))
        return np.array(L)

    def test_sparse_calendar(self):
        # 409.6 million possible subject-by-calendar cells, three spans each.
        n = 4096
        grid = np.arange(100_000, dtype=float)
        origin = 10.0 + (np.arange(n) * 23) % 90_000
        end = np.full(n, 2.5)
        end[0] = 0
        # The duration cut at 1 coincides with a calendar boundary.
        groups = [(grid, -origin), (np.array([1.0, 1000.0]), np.zeros(n))]
        owner, left, width = model._risk_intervals(end, groups)
        self.assertEqual(len(width), 3 * (n - 1))
        self.assertTrue(np.all(width > 0))
        np.testing.assert_array_equal(np.bincount(owner, weights=width), end)
        np.testing.assert_array_equal(left[:3], [0, 1, 2])

    def test_fractional_clock(self):
        trigger = np.array([3.81])
        lag = np.array([0.0, 0.003])
        at = trigger + lag[-1]
        np.testing.assert_array_equal(
            model._rank(lag, trigger, at, "right"), [2]
        )
        np.testing.assert_array_equal(
            model._rank(lag, trigger, at, "left"), [1]
        )
        _, _, width = model._risk_intervals(np.array([5]), [(lag, trigger)])
        np.testing.assert_allclose(width, [3.81, 0.003, 1.187])

    def test_stop_dates(self):
        # Rows include an isolated stop, a handoff, tied failure priority,
        # a zero-length window, an absent trigger, and an open-ended stop.
        end = np.array([4, 4, 4, 6, 6, 4, 4, 4, 4])
        first = np.array([1, 1, 1, 1, 1, 4, np.nan, 1, 1])
        until = np.array([4, 4, 4, 4, 4, 4, np.nan, np.nan, 3])
        second = np.array([np.nan, 4, 4, 3, 5, np.nan, 3, 2, np.nan])
        second_end = np.array([np.nan, 5, 5, 5, 6, np.nan, 4, 7, np.nan])
        raw = dict(
            stop1=end,
            fail1=np.ones(len(end)),
            lag1=np.array([2]),
            trigger1_1=first,
            until1_1=until,
            trigger1_2=second,
            until1_2=second_end,
            cross1=2,
            evaluate=1,
            order=np.array([2, 2, 1, 2, 2, 2, 2, 2, 2]),
        )
        eq = model._prepare_equation(raw, 1)
        np.testing.assert_array_equal(
            eq["endpoint"],
            [
                [2, 0],
                [0, 3],
                [2, 0],
                [0, 0],
                [0, 3],
                [1, 0],
                [0, 3],
                [2, 4],
                [0, 0],
            ],
        )
        for i, stop in enumerate(end):
            # Compute exposure per pair of active bands on the integer grid.
            expected = np.zeros((3, 5))
            for t in np.arange(stop) + 0.5:

                def band(start, limit, base):
                    if start <= t and (np.isnan(limit) or t < limit):
                        return base + int(t >= start + 2)
                    return 0

                expected[
                    band(first[i], until[i], 1),
                    band(second[i], second_end[i], 3),
                ] += 1
            keep = np.asarray(eq["owner"]) == i
            a, b = np.asarray(eq["segment"])[keep].T
            actual = np.zeros_like(expected)
            np.add.at(actual, (a, b), np.asarray(eq["width"])[keep])
            np.testing.assert_array_equal(actual, expected)
        # A lag cut after a stop must not subdivide unexposed time.
        _, left, width = model._risk_intervals(
            np.array([8.0]),
            [(np.array([0, 3]), np.array([1]))],
            [np.array([2])],
        )
        np.testing.assert_array_equal(left, [0, 1, 2])
        np.testing.assert_array_equal(width, [1, 1, 6])

    def test_duration_slopes(self):
        # Independent three-band exponential calculation, including failures
        # on cutpoints and separate covariate slopes in both hazards.
        t = [jnp.array([0, 1, 2, 3, 5, 6]), jnp.array([6, 4, 3, 2, 1, 0])]
        d = [jnp.array([1, 0, 1, 1, 1, 0]), jnp.array([0, 1, 0, 1, 1, 1])]
        x = jnp.array([-2.0, 1.0, 0.0, 0.5, 2.0, -1.0])
        z = jnp.array([1.0, 0.0, 2.0, 1.0, -1.0, 3.0])
        ones = jnp.ones_like(x)
        X1 = jnp.column_stack((x, ones))
        X2 = jnp.column_stack((z, ones))
        design = [[], X1, X2, X1, X1, X2, X2]
        M = dict(order=np.ones(len(x)), evaluate=1)
        for j in (1, 2):
            M.update(
                {
                    f"stop{j}": t[j - 1],
                    f"fail{j}": d[j - 1],
                    f"dur{j}": np.array([2.0, 4.0]),
                    f"cross{j}": 0,
                }
            )
        model.mlad_setup(M)

        def difference(b):
            pairs = list(b.reshape(6, 2))
            actual = model.python_lli(pairs, design, ones, M)
            expected = jnp.zeros_like(x)
            for duration, failure, covar, base, mid, late in [
                (t[0], d[0], x, pairs[0], pairs[2], pairs[3]),
                (t[1], d[1], z, pairs[1], pairs[4], pairs[5]),
            ]:
                xb = covar * base[0] + base[1]
                a = covar * mid[0] + mid[1]
                c = covar * late[0] + late[1]
                event_shift = jnp.where(
                    duration < 2, 0, jnp.where(duration < 4, a, c)
                )
                H = (
                    jnp.minimum(duration, 2) * jnp.exp(xb)
                    + jnp.clip(duration - 2, 0, 2) * jnp.exp(xb + a)
                    + jnp.maximum(duration - 4, 0) * jnp.exp(xb + c)
                )
                expected += failure * (xb + event_shift) - H
            return actual - expected

        b = jnp.linspace(-0.65, 0.3, 12)
        np.testing.assert_allclose(difference(b), 0, atol=1e-12)
        total = lambda b: difference(b).sum()
        np.testing.assert_allclose(jax.grad(total)(b), 0, atol=1e-12)
        np.testing.assert_allclose(jax.hessian(total)(b), 0, atol=1e-12)

    def test_derivatives(self):
        n = len(self.w)
        X = [[], jnp.ones((n, 1)), jnp.ones((n, 1))]
        rows = lambda b: model.python_lli(list(b[:, None]), X, self.w, self.M)
        objective = lambda b: rows(b).sum()
        b = self.b
        np.testing.assert_allclose(rows(b), self.reference(b), atol=1e-12)

        scalar = lambda x: self.reference(x).sum()
        step = 2e-4
        basis = np.eye(len(b)) * step
        gradient = [
            (scalar(b + d) - scalar(b - d)) / (2 * step) for d in basis
        ]
        hessian = [
            [
                (
                    scalar(b + d + e)
                    - scalar(b + d - e)
                    - scalar(b - d + e)
                    + scalar(b - d - e)
                )
                / (4 * step**2)
                for d in basis
            ]
            for e in basis
        ]
        np.testing.assert_allclose(jax.grad(objective)(b), gradient, atol=1e-7)
        np.testing.assert_allclose(
            jax.hessian(objective)(b), hessian, atol=5e-7
        )

    def test_independent_margins(self):
        # When cell odds factor, the free joint logits reproduce independence.
        a, c = 0.4, -0.8
        joint = np.r_[self.b[:-3], -a - c, -c, -a]
        independent = np.r_[self.b[:-3], a, c]
        X = [[], jnp.ones((len(self.w), 1)), jnp.ones((len(self.w), 1))]
        actual = model.python_lli(
            list(independent[:, None]), X, self.w, self.M
        )
        np.testing.assert_allclose(actual, self.reference(joint), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
