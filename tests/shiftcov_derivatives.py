"""Compare modified shift likelihoods to an independent discrete ledger."""

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as ll

jax.config.update("jax_enable_x64", True)


def fixture(cached):
    row = np.arange(144)
    i = row % 36
    score = ((i % 5) - 2) / 3 if cached else row / 109 - 0.6
    group = i % 3
    flag = i % 2
    end = (i * 3 + 1) % 8
    other = np.where((i == 1) | (i == 17), 4, i % 6)
    entered = i % 12 == 0
    observed = (i % 4 != 2) & ~entered
    trigger = np.where(entered | observed, other, np.inf)
    external = np.where(i % 5 == 3, np.inf, i % 3)
    prior = (i % 4 != 1) | (i == 17)
    origin = 100 + i % 2
    data = {
        "subject": (row * 13) % 79,
        "stop1": end,
        "fail1": (i % 7 != 2).astype(float),
        "dur1": [3],
        "cal1": [102],
        "origin": origin,
        "trigger1_1": trigger,
        "prior1_1": prior,
        "trigger1_2": external,
        "until1_2": np.full(len(i), 4),
        "lag1": [2],
        "pair1": [1, 2],
        "stop2": other,
        "fail2": observed.astype(float),
        "trigger2_1": external,
        "evaluate": 1,
    }

    one = np.ones((len(i), 1))
    baseline = np.column_stack((score, one))
    duration = np.column_stack((flag, one))
    first = np.column_stack((score, group == 1, group == 2, one))
    second = np.column_stack((flag, one))
    single = np.column_stack((score * (group == 1), score * (group == 2), one))
    X = [
        baseline,
        one,
        duration,
        one,
        first,
        first,
        second,
        second,
        one,
        single,
    ]

    # One row per day at risk, plus a separate endpoint. Use each clock's
    # own onset and stop, without consulting the fitted band indices.
    days = np.arange(8)
    daily = []
    for day in days:
        tied = end == day
        arrived = (day == trigger) & (~tied | prior)
        active = (trigger < day) | arrived
        left = (day < 4) | ((day == 4) & tied & ~arrived)
        active2 = (external <= day) & left
        daily.append(
            np.column_stack(
                (
                    baseline,
                    duration * (day >= 3),
                    origin + day >= 102,
                    first * (active & (day < trigger + 2))[:, None],
                    first * (active & (day >= trigger + 2))[:, None],
                    second * (active2 & (day < external + 2))[:, None],
                    second * (active2 & (day >= external + 2))[:, None],
                    active & active2,
                )
            )
        )
    d1 = np.stack(daily, axis=1)
    d2 = np.stack(
        [
            np.column_stack((one, single * (t >= external)[:, None]))
            for t in days
        ],
        axis=1,
    )
    failure = np.column_stack((data["fail1"], data["fail2"]))
    owner = data["subject"]
    subject, starts = np.unique(owner, return_index=True)

    def totals(rows):
        pooled = np.zeros((len(subject), *rows.shape[1:]))
        np.add.at(pooled, owner, rows)
        return pooled

    counts = totals(failure)
    weights = 0.5 + row % 3 / 5

    def oracle(b, mode):
        # Parameter 2 is the second baseline. The unbanded shift in its
        # equation follows the joint effect in the first equation.
        l1 = np.einsum("ijk,k->ij", d1, np.r_[b[:2], b[3:19]])
        l2 = np.einsum("ijk,k->ij", d2, np.r_[b[2], b[19:22]])
        rates = np.column_stack((l1[row, end], l2[row, other]))
        events = totals((rates * failure).sum(axis=1))
        exposure = totals(
            np.column_stack(
                (
                    (np.exp(l1) * (days < end[:, None])).sum(axis=1),
                    (np.exp(l2) * (days < other[:, None])).sum(axis=1),
                )
            )
        )
        if mode == "none":
            logp = events - exposure.sum(axis=1)
        else:
            bits = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            if mode == "selected":
                bits = bits[[0, 2, 3]]
            if mode == "independent":
                mass = np.einsum("ij,j->i", bits, b[24:])
            else:
                mass = np.r_[b[24:], 0.0]
            gaps = bits * b[22:24]
            kernel = np.einsum("ij,kj->ik", counts, gaps)
            kernel -= np.einsum("ij,kj->ik", exposure, np.exp(gaps))
            logp = events + np.logaddexp.reduce(kernel + mass, axis=1)
            logp -= np.logaddexp.reduce(mass)
        rows = np.zeros(len(row))
        rows[starts] = logp * weights[starts]
        return rows

    return data, [[], *map(jnp.asarray, X)], jnp.asarray(weights), oracle


def numerical_derivatives(rows, b):
    """Extrapolate centered finite differences at two step sizes."""
    basis = np.eye(len(b))

    def centered(step):
        axes = basis * step
        scores = np.column_stack(
            [(rows(b + h) - rows(b - h)) / (2 * step) for h in axes]
        )
        hessian = np.empty_like(basis)
        for i, u in enumerate(axes):
            for j, v in enumerate(axes[: i + 1]):
                plus = rows(b + u + v) - rows(b + u - v)
                minus = rows(b - u + v) - rows(b - u - v)
                value = (plus - minus).sum() / (4 * step**2)
                hessian[i, j] = hessian[j, i] = value
        return scores, hessian

    coarse, fine = centered(0.002), centered(0.001)
    return tuple((4 * f - c) / 3 for f, c in zip(fine, coarse))


class ModifiedLikelihood(unittest.TestCase):
    def test_one_spell_in_last_batch(self):
        i = np.arange(4097)
        t1 = i % 5 + 1
        t2 = i % 7 + 1
        d1 = (i % 3 != 0).astype(float)
        d2 = (i % 5 != 0).astype(float)
        z = i / len(i)
        w = jnp.asarray(1.0 + i % 2 / 4)
        one = jnp.ones((len(i), 1))
        X = [[], one, one, jnp.column_stack((z, one))]
        for joint in (False, True):
            data = {
                "stop1": t1,
                "stop2": t2,
                "fail1": d1,
                "fail2": d2,
                "trigger1_1": np.full(len(i), 2),
                "shiftcov1": [1],
            }
            if joint:
                data["supportbits"] = [[0, 0], [1, 1]]
            ll.mlad_setup(data)
            ll.mlad_setup_design(data, X)

            def rows(b, joint=joint):
                shift = z * b[2] + b[3]
                events = d1 * (b[0] + (t1 >= 2) * shift) + d2 * b[1]
                h1 = jnp.exp(b[0]) * np.minimum(t1, 2) + jnp.exp(
                    b[0] + shift
                ) * np.maximum(t1 - 2, 0)
                h2 = jnp.exp(b[1]) * t2
                if not joint:
                    return w * (events - h1 - h2)
                shifted = (
                    d1 * b[4]
                    + d2 * b[5]
                    - h1 * jnp.exp(b[4])
                    - h2 * jnp.exp(b[5])
                )
                mixture = jnp.logaddexp(b[6] - h1 - h2, shifted)
                return w * (events + mixture - jnp.logaddexp(b[6], 0))

            def total(b, rows=rows):
                return rows(b).sum()

            point = jnp.linspace(-1.5, 0.3, 7 if joint else 4)
            beta = [point[:1], point[1:2], point[2:4], *point[4:, None]]
            evaluator = ll.mlad_evaluator(beta, X, w, data)
            value, g, h = evaluator.evaluate(beta, 2)
            scores = np.vstack([v for _, v in evaluator.score_blocks(beta)])
            for result, reference in [
                (value, total),
                (g, jax.grad(total)),
                (h, jax.hessian(total)),
                (scores, jax.jacfwd(rows)),
            ]:
                expected = jax.jit(reference)(point)
                np.testing.assert_allclose(
                    result, expected, rtol=1e-11, atol=1e-10
                )

    def test_design_sharing(self):
        i = np.arange(180)
        raw = {
            "stop1": 1 + i % 9,
            "fail1": np.ones(len(i)),
            "dur1": [4],
            "cal1": [101],
            "origin": 99 + i % 3,
            "trigger1_1": np.where(i % 7, 1, np.inf),
            "trigger1_2": np.where(i % 5, 2, np.inf),
            "lag1": [2],
            "shiftcov1": [2],
            "stop2": 1 + i % 4,
            "fail2": np.ones(len(i)),
        }
        one = jnp.ones((len(i), 1))
        z = jnp.column_stack((i / len(i), i % 2, one))
        X = [[], *([one] * 6), z, z.copy()]
        fitted = raw.copy()
        ll.mlad_setup(fitted)
        ll.mlad_setup_design(fitted, X)
        self.assertIs(X[-1], z)
        X[-1] = z.at[0, 0].set(-1)
        ll.mlad_setup(raw)
        with self.assertRaisesRegex(ValueError, "inconsistent modifier"):
            ll.mlad_setup_design(raw, X)

    def test_slope_restriction_cannot_identify_missing_state(self):
        names = [
            "hazard1:_cons",
            "post1_1_1:score",
            "post1_1_1:_cons",
            "post1_2_1:_cons",
            "postjoint1:_cons",
        ]
        counts = np.array([3, 0, 2, 1])
        states = [(1, (1, 2), counts, counts)]
        slope = np.array([[0, 1, 0, 0, 0]])
        intercept = np.array([[0, 0, 1, 0, 0]])
        self.assertIn("Insufficient", ll.overlap_error(states, names, slope))
        self.assertEqual(ll.overlap_error(states, names, intercept), "")

    def test_derivatives(self):
        for mode, cached, extra in [
            ("none", False, 0),
            ("joint", True, 5),
            ("selected", False, 4),
            ("independent", True, 4),
        ]:
            with self.subTest(mode=mode):
                self.compare(mode, cached, extra)

    def compare(self, mode, cached, extra):
        data, X, weights, oracle = fixture(cached)
        if mode == "selected":
            data["supportbits"] = [[0, 0], [0, 1], [1, 1]]
        ll.mlad_setup(data)
        ll.mlad_setup_design(data, X)
        for eq in ll._equations(data):
            self.assertEqual("cell_bands" in eq, cached)
        sizes = [block.shape[1] for block in X[1:]] + [1] * extra
        b = np.linspace(-0.2, 0.35, sum(sizes))
        b[[1, 2]] = [-1.6, -1.0]
        if extra:
            b[22:24] = [-1.4, 0.9]
        split = np.cumsum(sizes)[:-1].tolist()
        beta = np.split(b, split)
        expected = oracle(b, mode)
        scores, hessian = numerical_derivatives(lambda p: oracle(p, mode), b)
        evaluated = ll.mlad_evaluator(beta, X, weights, data)
        value, g, h = evaluated.evaluate(beta, 2)
        blocks = np.vstack([v for _, v in evaluated.score_blocks(beta)])
        rows = ll.python_lli(beta, X, weights, data)
        np.testing.assert_allclose(rows, expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(value, expected.sum(), places=10)
        np.testing.assert_allclose(blocks, scores, atol=2e-10, rtol=1e-10)
        np.testing.assert_allclose(
            g, scores.sum(axis=0), atol=1e-9, rtol=1e-10
        )
        np.testing.assert_allclose(h, hessian, atol=2e-7, rtol=1e-8)

        def objective(point):
            return ll.python_ll(jnp.split(point, split), X, weights, data)

        ad = jax.jit(jax.hessian(objective))(b)
        np.testing.assert_allclose(ad, h, atol=1e-10, rtol=1e-11)
        if not extra:
            block = jax.jit(ll.python_hessian)(beta, X, weights, data)
            np.testing.assert_allclose(block, h, atol=1e-10, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
