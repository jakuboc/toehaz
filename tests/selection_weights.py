"""Regression cases for incremental probability fits and optimizer restarts."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_search as search


class ProbabilitySolverTest(unittest.TestCase):
    def test_interior_and_boundary_weights(self):
        rng = np.random.default_rng(692403)
        for k in (3, 5, 8, 16, 32):
            n = k * 40
            groups = np.repeat(np.arange(k), 40)
            base = rng.uniform(-5, -1, (n, k))
            base[np.arange(n), groups] = 0.0
            p = None
            for change in (0.0, -0.4, -15.0, 0.35, 0.0):
                density = base.copy()
                density[:, -1] += change
                density += rng.uniform(-0.02, 0.02, (n, 1))
                ll, p, posterior = search.fit_weights(density, start=p)
                refll, refp, _ = search.fit_weights(density)
                self.assertLess(abs(ll - refll), 1e-8)
                np.testing.assert_allclose(p, refp, rtol=0, atol=2e-8)
                d = np.exp(density)
                scores = (d / d.dot(p)[:, None]).mean(axis=0)
                self.assertLessEqual(max(scores), 1 + 2.01e-8)
                np.testing.assert_allclose(
                    scores[p > 0], 1, rtol=0, atol=2.01e-8
                )
                np.testing.assert_allclose(posterior.sum(axis=1), 1)
                if change == -15.0:
                    self.assertEqual(p[-1], 0.0)
                if change == 0.35:
                    self.assertGreater(p[-1], 0.0)

    def test_invalid_cached_weights(self):
        y = np.zeros((15, 3))
        for bad in (
            [-0.2, 0.6, 0.6],
            [1.0, 1.0, 0.0],
            [1.0],
            [np.nan, 0.0, 0.0],
        ):
            ll, p, posterior = search.fit_weights(y, start=bad)
            self.assertAlmostEqual(ll, 0.0)
            self.assertAlmostEqual(p.sum(), 1.0)
            self.assertTrue(np.all(p >= 0.0) and np.all(posterior >= 0.0))

    def test_rare_and_duplicate_cells(self):
        x = np.array(
            [
                [-900.0, 0.0, 0.0],
                [0.0, -900.0, -900.0],
                [-1200.0, -950.0, -80.0],
            ]
        )
        x = np.repeat(x, [600, 1, 1], axis=0)
        refll, _, _ = search.fit_weights(x)
        for start in ([0.0, 1.0, 0.0], [0.99, 0.005, 0.005], None):
            ll, p, post = search.fit_weights(
                x, start=None if start is None else np.array(start)
            )
            np.testing.assert_allclose(ll, refll, rtol=0, atol=1e-8)
            with np.errstate(divide="ignore"):
                np.testing.assert_allclose(
                    logsumexp(x + np.log(p), axis=1).sum(), ll, atol=1e-8
                )
            np.testing.assert_allclose(post.sum(axis=1), 1)

    def test_warm_optimum_does_not_repeat_general_solver(self):
        x = np.log(
            np.array([[1.0, 0.04, 0.02], [0.03, 1.0, 0.04], [0.04, 0.04, 1.0]])
        )
        ll, p, _ = search.fit_weights(x)
        with patch.object(
            search, "_simplex_weights", side_effect=AssertionError
        ):
            again, _, _ = search.fit_weights(x, start=p)
        self.assertAlmostEqual(ll, again, places=11)

    def test_original_optimizer_history_retried(self):
        rng = np.random.default_rng(716)
        x = np.c_[np.ones(120), rng.normal(size=(120, 13))]
        d = np.ones((len(x), 1))

        def summary(b):
            return x.sum(axis=0).dot(b), np.exp(x.dot(b))[:, None]

        def grad(b, w):
            return x.T.dot(1.0 - w.ravel() * np.exp(x.dot(b)))

        p = search.Profile(
            np.zeros(x.shape[1]),
            np.eye(x.shape[1]) / len(x),
            np.empty((0, x.shape[1])),
            d,
            np.array([0]),
            summary,
            grad,
            floor=-30.0,
            iterate=100,
            floortol=1e-6,
        )
        original = search.minimize
        modes = []

        def optimizer(*a, **kw):
            modes.append(kw["options"]["maxcor"])
            if len(modes) == 1:
                raise ArithmeticError
            return original(*a, **kw)

        with patch.object(search, "minimize", side_effect=optimizer):
            ans = p.fit((0,), None, 1.0)
        self.assertEqual(modes, [14, 10])
        self.assertAlmostEqual(ans.ll, -120.0)


if __name__ == "__main__":
    unittest.main()
