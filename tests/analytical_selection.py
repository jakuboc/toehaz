"""Compare the hand-written support-search scores with autodifferentiation."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_ll as model
from toehaz_search import Profile, search
from toehaz_select_setup import _search_operators, _structural_functions

jax.config.update("jax_enable_x64", True)


def reference_score(data, design):
    """Use the ordinary uncached likelihood as an independent score oracle."""
    ends = np.cumsum([v.shape[1] for v in design[1:]])[:-1].tolist()

    def objective(b, weights, X, M):
        blocks = jnp.split(b, ends)
        event, H, _ = model._hazard_components(blocks, X, M)
        total = model.subject_totals(jnp.stack(H, axis=1), M)
        return event.sum() - (weights * total).sum()

    auto = jax.jit(jax.grad(objective))

    def score(b, weights):
        return np.asarray(auto(b, weights, design, data))

    return score


class SelectionScores(unittest.TestCase):
    def test_intervals_and_subject_weights(self):
        n = 192
        row = np.arange(n)
        times = row % 8
        raw = {
            "subject": (row * 17) % 97,
            "stop1": times,
            "fail1": row % 3 != 0,
            "dur1": [2.0, 4.0],
            "cal1": [102.0, 104.0],
            "origin": 100 + row % 3,
            "trigger1_1": np.where(row % 5, 0.0, np.inf),
            "trigger1_2": np.where(row % 7, 2.0, np.inf),
            "prior1_2": row % 3 == 1,
            "until1_1": np.where(row % 4, 6.0, np.inf),
            "pair1": [1, 2],
            "lag1": [1.0],
            "stop2": times + 1.0,
            "fail2": row % 5 != 0,
            "evaluate": 1,
        }
        model.mlad_setup(raw)
        ones = jnp.ones((n, 1))
        weights = np.linspace(0.1, 1.0, 194).reshape(97, 2)
        for cached in (True, False):
            with self.subTest(cached=cached):
                x = row % 2 if cached else row / n
                slope = jnp.column_stack((x, row % 3, ones))
                design = [[], slope, ones, slope, slope, *([ones] * 7)]
                oracle = reference_score(raw, design)
                data = deepcopy(raw)
                model.mlad_setup_design(data, design)
                self.assertEqual("cell_bands" in data["first"], cached)
                _, _, linearize = _structural_functions(data, design)
                size = sum(v.shape[1] for v in design[1:])
                b = np.linspace(-0.2, 0.1, size)
                for baseline in (-0.5, -250.0):
                    b[2] = baseline
                    _, _, backward = linearize(b)
                    for w in (weights, 1 - weights):
                        np.testing.assert_allclose(
                            backward(w), oracle(b, w), atol=1e-11, rtol=1e-12
                        )

    @unittest.skipUnless(
        jax.default_backend() == "cpu" and hasattr(jax, "pure_callback"),
        "CPU sparse products need JAX callbacks.",
    )
    def test_sparse_score_with_and_without_extension_api(self):
        n = 5500
        row = np.arange(n)
        data = {
            "stop1": row % 8,
            "fail1": row % 5 == 0,
            "dur1": [1.0, 2.0],
            "stop2": row % 7 + 1.0,
            "fail2": row % 4 == 1,
        }
        model.mlad_setup(data)
        ones = jnp.ones((n, 1))
        x = jnp.column_stack((row[:, None] % 19 == np.arange(19), ones))
        design = [[], x, ones, ones, ones]
        b = np.linspace(-0.5, 0.4, 23)
        w = np.linspace(0.1, 1, n * 2).reshape(n, 2)
        expected = reference_score(data, design)(b, w)
        model.mlad_setup_design(data, design)
        with patch("toehaz_sparse.FULL_AD", False):
            fallback = _search_operators(data, design)
        self.assertTrue(all(f is not None for f in fallback[0]))
        for ops in (fallback, _search_operators(data, design)):
            _, gradient, _ = _structural_functions(data, design, ops)
            np.testing.assert_allclose(
                gradient(b, w), expected, atol=1e-9, rtol=1e-12
            )

    def test_constrained_search(self):
        rng = np.random.default_rng(42)
        n = 180
        x = rng.normal(size=n)
        log_rate = -1 + 0.2 * x - 1.6 * (np.arange(n) % 2)
        times = rng.exponential(np.exp(-log_rate[:, None]), size=(n, 2))
        failures = (times < 10).astype(float)
        observed = np.minimum(times, 10)
        data = {
            f"{kind}{j + 1}": col[:, j]
            for j in range(2)
            for kind, col in [("stop", observed), ("fail", failures)]
        }
        model.mlad_setup(data)
        X = jnp.column_stack((x, np.ones(n)))
        design = [[], X, X]
        summary, gradient, linearize = _structural_functions(data, design)

        def fit(score, forward):
            profile = Profile(
                np.array([0.0, -1.0, 0.0, -1.0]),
                np.eye(4) / n,
                np.array([[1.0, 0.0, -1.0, 0.0]]),
                failures,
                np.array([1, 3]),
                summary,
                score,
                linearize=forward,
                floor=-30.0,
                iterate=150,
                floortol=1e-6,
            )
            return search(profile, range(4), 1, 2, "ll", 1e-6)

        expected, _, _ = fit(reference_score(data, design), None)
        result, _, _ = fit(gradient, linearize)
        self.assertEqual(result.support, (0, 3))
        self.assertEqual(result.support, expected.support)
        self.assertAlmostEqual(result.beta[0], result.beta[2], places=12)
        self.assertAlmostEqual(result.ll, expected.ll, places=8)
        for name in ("beta", "gaps", "weights"):
            np.testing.assert_allclose(
                getattr(result, name), getattr(expected, name), atol=1e-6
            )


if __name__ == "__main__":
    unittest.main()
