"""Check support selection independently of Stata's optimizer."""

import sys
import unittest
from itertools import combinations, groupby
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as model
from toehaz_search import Profile, _forward_pairs, fit_weights, grid, search
from toehaz_select_setup import (
    _independent_hazards,
    _search_operators,
    _structural_functions,
)


class SelectionTest(unittest.TestCase):
    def test_two_weights(self):
        for d in (
            [2] * 300 + [-5000] * 100,
            [5000] * 99 + [-5000],
            [2, 1, 0],
            [-4, -1, 0],
            [0] * 5,
            [3, -1, 0.02],
        ):
            delta = np.asarray(d, dtype=float)
            log_L = np.column_stack((delta, np.zeros(len(d)))) - 5200
            ll, p, posterior = fit_weights(log_L)
            np.testing.assert_allclose(p.sum(), 1)
            np.testing.assert_allclose(posterior.sum(axis=1), 1)
            with np.errstate(divide="ignore"):
                normalizer = logsumexp(log_L + np.log(p), axis=1)
            np.testing.assert_allclose(ll, normalizer.sum(), atol=1e-8, rtol=0)
            score = np.exp(log_L - normalizer[:, None]).mean(axis=0)
            self.assertLessEqual(score.max(), 1 + 1e-10)
            np.testing.assert_allclose(score[p > 0], 1, atol=1e-10, rtol=0)
            ll2, p2, _ = fit_weights(log_L[:, ::-1])
            np.testing.assert_allclose(p, p2[::-1], atol=1e-12)
            np.testing.assert_allclose(ll, ll2, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(
            fit_weights(np.array([[0.0, -np.inf]]))[1], [1, 0]
        )

    def test_distinct_forward_starts(self):
        for allowed in [list(range(8)), [1, 2, 3, 5, 6, 7], list(range(32))]:
            representatives = list(_forward_pairs(allowed))

            def signature(pair):
                bits = grid(5)[list(pair)]
                bits[:, np.ptp(bits, axis=0) == 0] = 0
                return bits.tobytes(), allowed[0] in pair

            keys = {signature(pair) for pair in representatives}
            self.assertEqual(len(keys), len(representatives))
            self.assertEqual(
                keys, {signature(p) for p in combinations(allowed, 2)}
            )
        self.assertEqual(len(list(_forward_pairs(list(range(8))))), 19)

    def test_singleton_cache_keeps_original_cell_labels(self):
        d = np.ones((8, 2))
        calls = []

        def summary(b):
            calls.append(1)
            return 8 * b.sum(), d * np.exp(b)

        def gradient(b, w):
            return (d - w * d * np.exp(b)).sum(axis=0)

        model = Profile(
            np.zeros(2),
            np.eye(2) / 8,
            np.empty((0, 2)),
            d,
            np.arange(2),
            summary,
            gradient,
            floor=-30,
            iterate=100,
            floortol=1e-6,
        )
        first = model.fit((2,), None, 1.6)
        n = len(calls)
        other = model.fit((3,), None, 1.6)
        self.assertEqual(len(calls), n)
        self.assertEqual(other.support, (3,))
        self.assertEqual(first.ll, other.ll)
        np.testing.assert_array_equal(first.beta, other.beta)

    def test_independent_hazard_subproblem(self):
        n = 80
        row = np.arange(n)
        times = np.column_stack(
            (np.where(row % 3, 1.0, 14.0), (row % 9) + 1.0, (row % 7) + 0.5)
        )
        d = np.column_stack((row % 3 != 0, row % 5 != 0, row % 4 != 0))
        data = {
            f"{kind}{j + 1}": col[:, j].astype(float)
            for j in range(3)
            for kind, col in [("stop", times), ("fail", d)]
        }
        import toehaz_ll as ll

        ll.mlad_setup(data)
        design = [[], *[jnp.ones((n, 1)) for _ in range(3)]]
        base = np.log(d.sum(axis=0) / times.sum(axis=0))
        cov = np.diag(1 / d.sum(axis=0))
        option = dict(floor=-30.0, iterate=200, floortol=1e-6)
        summary, gradient, _ = _structural_functions(data, design)
        event, H = summary(base)
        sub = _independent_hazards(
            data, design, base, cov, event - H.sum(), option
        )
        plain = Profile(
            base,
            cov,
            np.empty((0, 3)),
            d,
            np.arange(3),
            summary,
            gradient,
            **option,
        )
        reduced = Profile(
            base,
            cov,
            np.empty((0, 3)),
            d,
            np.arange(3),
            summary,
            gradient,
            submodel=sub,
            **option,
        )
        for cells in [(2, 3), (2, 5), (3, 7), (0, 1, 4)]:
            full = plain.fit(cells, None, 1.6)
            small = reduced.fit(cells, None, 1.6)
            np.testing.assert_allclose(full.ll, small.ll, atol=1e-6, rtol=0)
            gaps = grid(3)[list(cells)]
            same = np.ptp(gaps, axis=0) == 0
            np.testing.assert_allclose(small.beta[same], base[same], atol=1e-8)
            event, H = summary(small.beta)
            bits = grid(3)[list(small.support)]
            component = (
                d * small.gaps - H * np.exp(small.gaps)
            ) @ bits.T - H @ (1 - bits).T
            value = (
                event
                + logsumexp(
                    component + np.log(small.weights[list(small.support)]),
                    axis=1,
                ).sum()
            )
            np.testing.assert_allclose(value, small.ll, atol=1e-8, rtol=0)

    def test_sparse_search_scores(self):
        import toehaz_ll as ll

        n = 5500
        row = np.arange(n)
        t = row % 11
        data = dict(
            stop1=t,
            fail1=row % 5 == 0,
            dur1=[2.0, 4.0],
            cal1=[13.0, 15.0],
            origin=10 + row % 4,
            trigger1_1=np.where(row % 3, 3.0, np.inf),
            until1_1=np.ones(n) * 7,
            lag1=[1.0],
            stop2=t + 1.0,
            fail2=row % 7 == 0,
            evaluate=1,
        )
        ll.mlad_setup(data)
        ones = jnp.ones((n, 1))
        x = jnp.asarray(
            np.column_stack((row[:, None] % 19 == np.arange(19), np.ones(n)))
        )
        age = jnp.column_stack((row % 4, ones))
        design = [[], x, ones, age, age, ones, ones, ones, ones]
        ll.mlad_setup_design(data, design)
        ops = _search_operators(data, design)
        if jax.default_backend() == "cpu" and hasattr(jax, "pure_callback"):
            products = (
                ops
                if ops is not None
                else [
                    (eq.get("baseline_product"), eq.get("exposure_product"))
                    for eq in ll._equations(data)
                ]
            )
            self.assertTrue(all(f is not None for f in products[0]))
            self.assertEqual(products[1], (None, None))
        direct, gradient, _ = _structural_functions(
            data, design, [(None, None)] * 2
        )
        _, _, linearize = _structural_functions(data, design, ops)
        b = np.linspace(-0.04, 0.02, sum(x.shape[1] for x in design[1:]))
        w = np.linspace(0.05, 2.0, 2 * n).reshape(n, 2)
        for baseline in (0.05, -250.0):
            # -250 exercises the combined log-rate branch.
            b[19] = baseline
            event, H, back = linearize(b)
            expected, exposure = direct(b)
            np.testing.assert_allclose(event, expected, rtol=2e-13)
            np.testing.assert_allclose(H, exposure, rtol=2e-13, atol=0)
            np.testing.assert_allclose(
                back(w), gradient(b, w), rtol=1e-10, atol=2e-8
            )
            np.testing.assert_allclose(
                back(2 * w), gradient(b, 2 * w), rtol=1e-10, atol=2e-8
            )

    def test_probability_warm_start_and_admission(self):
        L = np.full((120, 4), 0.05)
        L[np.arange(120), np.arange(120) % 4] = 1.0
        old = L.copy()
        old[:, -1] = 0.01
        start = fit_weights(np.log(old))[1]
        self.assertEqual(start[-1], 0.0)
        cold = fit_weights(np.log(L))
        for seed in [start, np.array([1.0, 0, 0, 0])]:
            warm = fit_weights(np.log(L), start=seed)
            np.testing.assert_allclose(warm[0], cold[0], rtol=0, atol=1e-9)
            np.testing.assert_allclose(warm[1], 0.25, rtol=0, atol=1e-8)
            np.testing.assert_allclose(warm[2].sum(axis=1), 1)
        # Some subjects have zero density under the previous support.
        hard = np.where(L == 1, 0.0, -np.inf)
        np.testing.assert_allclose(
            fit_weights(hard, start=start)[1], 0.25, atol=1e-8
        )

    def test_exact_five_and_exhaustive_reference(self):
        # A likelihood matrix with five observable categories, one identifying
        # component per category, and three strictly dominated components.
        rows = np.repeat(np.arange(5), [10, 15, 20, 25, 30])
        L = np.full((len(rows), 8), 0.007)
        active = np.array([0, 1, 2, 4, 7])
        L[np.arange(len(rows)), active[rows]] = 1.0
        L[:, [3, 5, 6]] = 0.003
        shift = -1500 - np.arange(len(rows))
        log_L = np.log(L) + shift[:, None]
        ll, p, posterior = fit_weights(log_L)
        observed = np.bincount(rows) / len(rows)
        expected = ((1 + 4 * 0.007) * observed - 0.007) / (1 - 0.007)
        np.testing.assert_allclose(p[active], expected, atol=1e-8)
        np.testing.assert_array_equal(p[[3, 5, 6]], 0)
        np.testing.assert_allclose(posterior.sum(axis=1), 1)
        full = []
        for m in range(1, 9):
            full.append(
                max(
                    fit_weights(log_L[:, cells])[0]
                    for cells in combinations(range(8), m)
                )
            )
        self.assertGreater(ll - full[3], 1)
        np.testing.assert_allclose(full[4:], ll, rtol=0, atol=1e-7)

    def test_mlad_face_values_scores_and_hessian(self):
        rng = np.random.default_rng(42)
        k, n = 3, 90
        cells = [1, 2, 5]
        bits = grid(k)[cells]
        M = {}
        for j in range(k):
            M[f"stop{j + 1}"] = rng.uniform(0.1, 5, n)
            M[f"fail{j + 1}"] = rng.integers(0, 2, n)
        times = jnp.array(
            np.column_stack([M[f"stop{j + 1}"] for j in range(k)])
        )
        failures = jnp.array(
            np.column_stack([M[f"fail{j + 1}"] for j in range(k)])
        )
        M.update(supportbits=bits)
        model.mlad_setup(M)
        X = [[], *[jnp.ones((n, 1)) for _ in range(k)]]
        weights = jnp.asarray(rng.uniform(0.5, 2, n))
        b = jnp.array([0.3, -0.8, -0.5, -1.7, -2.6, 0.3, -0.7])

        def actual(b):
            parameters = jnp.insert(b, 3, -30.0)
            return model.python_ll(
                [v.reshape(1) for v in parameters], X, weights, M
            )

        def direct(b):
            lograte = b[:3] + bits * jnp.r_[-30.0, b[3:5]]
            lprob = jax.nn.log_softmax(jnp.r_[b[5:], 0.0])
            byclass = failures @ lograte.T - times @ jnp.exp(lograte).T
            return weights @ jax.scipy.special.logsumexp(
                byclass + lprob, axis=1
            )

        for derivative in (lambda f: f, jax.grad, jax.hessian):
            np.testing.assert_allclose(
                derivative(actual)(b),
                derivative(direct)(b),
                atol=1e-9,
                rtol=1e-10,
            )

    def test_large_finite_gap_and_floor(self):
        # The slow group has observed failures in hazard 1 after long exposure.
        # Its finite optimum is below -10. Forcing it to -30 loses likelihood.
        n = 90
        slow = np.arange(n) % 3 == 0
        times = np.column_stack(
            (np.where(slow, np.exp(12.0), 1.0), np.where(slow, 100.0, 1.0))
        )
        d = np.column_stack((np.ones(n), ~slow))
        base = np.log(d.sum(axis=0) / times.sum(axis=0))

        def summary(b):
            return d.sum(axis=0).dot(b), times * np.exp(b)

        def gradient(b, w):
            return (d - w * times * np.exp(b)).sum(axis=0)

        model = Profile(
            base,
            np.diag(1 / d.sum(axis=0)),
            np.empty((0, 2)),
            d,
            np.arange(2),
            summary,
            gradient,
            floor=-30,
            iterate=250,
            floortol=1e-6,
        )
        updates = []
        fitted, path, checked = search(
            model,
            range(4),
            3,
            4,
            "ll",
            1e-6,
            progress=lambda *event: updates.append(event),
        )
        total_attempts = 1  # The one-point pooled reference has no search bar.
        for stage, group in groupby(updates, key=lambda event: event[0]):
            rows = list(group)
            total = rows[0][2]
            self.assertEqual(
                rows, [(stage, i, total) for i in range(total + 1)]
            )
            total_attempts += total
        self.assertEqual(updates[0], ("Forward search (2 cells)", 0, 6))
        self.assertEqual(total_attempts, path[:, 5].sum())
        self.assertTrue(checked)
        np.testing.assert_array_equal(fitted.fixed, [False, True])
        np.testing.assert_allclose(fitted.gaps, [-12.0, -30.0], atol=0.001)
        self.assertGreater(path[0, 1], 100)


if __name__ == "__main__":
    unittest.main()
