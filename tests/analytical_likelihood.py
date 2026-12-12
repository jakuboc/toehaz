"""Check every coefficient and subject score against the AD model."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_ll as model

jax.config.update("jax_enable_x64", True)


def compare(raw, k, modes, cached=False):
    """Use the original, uncached row likelihood as the reference."""
    for j in range(1, k + 1):
        raw[f"fail{j}"] = np.asarray(raw[f"fail{j}"], dtype=float)
    model.mlad_setup(raw)
    n = len(raw["first"]["fail"])
    row = np.arange(n)
    ones = jnp.ones((n, 1))
    w = jnp.asarray((0.3 + row % 3 / 5)[:, None])
    x = jnp.column_stack((row / n, row % 3, ones))
    slope = jnp.column_stack((row % 2, row % 3, ones)) if cached else x
    design = [[], x] + [ones] * (k - 1)
    for eq in model._equations(raw):
        ndur = eq.get("duration_terms", np.empty(0)).size
        design.extend([slope] * ndur + [ones] * (eq["terms"].size - ndur))
    sizes = [block.shape[1] for block in design[1:]]
    bits = (np.arange(2**k)[:, None] >> np.arange(k)) % 2
    for mode in modes:
        original = deepcopy(raw)
        extra = 0
        if mode == "selected":
            # As many logits as in independent mode, with correlated types.
            original["supportbits"] = jnp.asarray(bits[: k + 1], dtype=bool)
            extra = 2 * k
        elif mode == "joint":
            extra = k + len(bits) - 1
        elif mode == "independent":
            extra = 2 * k
        data = deepcopy(original)
        model.mlad_setup_design(data, design)
        if cached:
            assert "cell_bands" in data["first"]
        widths = sizes + [1] * extra
        split = np.cumsum(widths)[:-1].tolist()

        def rows(point, split=split, original=original):
            return model.python_lli(
                jnp.split(point, split), design, w, original
            )

        def objective(point, rows=rows):
            return rows(point).sum()

        ad_hessian = jax.jit(jax.hessian(objective))
        ad_score = jax.jit(jax.jacfwd(rows))
        ad_value = jax.jit(jax.value_and_grad(objective))
        first = np.linspace(-1.6, 0.3, sum(widths))
        evaluator = model.mlad_evaluator(
            np.split(first, split), design, w, data
        )
        for point in (first, first[::-1] * 0.35):
            point = point.copy()
            if extra and point[0] == first[0]:
                point[-extra] = -30.0
                point[-1] = -5.0
            beta = np.split(point, split)
            ll, gradient = ad_value(point)
            hessian = ad_hessian(point)
            scores = ad_score(point)
            match = {"atol": 2e-10, "rtol": 2e-11}
            # Repeated value requests must match the value at a Newton
            # step exactly, even after evaluating another trial point.
            value = evaluator.evaluate(beta, 0)[0]
            evaluator.evaluate(np.split(point + 0.02, split), 0)
            for todo in (2, 1, 0):
                result, g, h = evaluator.evaluate(beta, todo)
                assert result == value
                np.testing.assert_allclose(result, ll, **match)
                if todo:
                    np.testing.assert_allclose(g, gradient, **match)
                if todo == 2:
                    np.testing.assert_allclose(h, hessian, **match)
                    np.testing.assert_allclose(h, h.T, **match)
            start = 0
            for index, block in evaluator.score_blocks(beta):
                assert start == index.start and len(block) <= 4096
                np.testing.assert_allclose(block, scores[index], **match)
                start = index.stop
            assert start == n


class Derivatives(unittest.TestCase):
    def test_interleaved_spells_and_clock_boundaries(self):
        row = np.arange(192)
        for cached in (False, True):
            raw = {
                "subject": (row * 17) % 97,
                "stop1": row % 8,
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
                "stop2": row % 5,
                "fail2": row % 2 == 1,
                "stop3": row % 10,
                "fail3": row % 5 != 0,
                "dur3": [2.0],
                "evaluate": 1,
            }
            modes = ("none", "independent", "joint", "selected")
            with self.subTest(cached=cached):
                compare(raw, 3, modes, cached)

    def test_every_equation_count(self):
        for k in (2, 4, 5):
            row = np.arange(18)
            data = {}
            for j in range(1, k + 1):
                data[f"stop{j}"] = row % (j + 1)
                data[f"fail{j}"] = (row + j) % 3 == 0
            with self.subTest(k=k):
                compare(data, k, ("joint", "independent"))

    def test_batch_boundaries(self):
        row = np.arange(8201)
        raw = {
            "subject": np.where(row < 4098, 0, row),
            "stop1": row % 7,
            "fail1": row % 8 == 3,
            "stop2": row % 4,
            "fail2": row % 2 == 0,
            "dur2": [1.5],
            "evaluate": 1,
        }
        compare(raw, 2, ("joint",))
        raw = {
            "stop1": row % 4,
            "fail1": row % 3 == 0,
            "stop2": row % 5,
            "fail2": row % 2 == 0,
        }
        compare(raw, 2, ("none", "selected"))

    def test_no_intervals_and_extreme_gaps(self):
        zero = np.zeros(3)
        data = {
            "stop1": zero,
            "fail1": [0, 1, 0],
            "dur1": [1.0],
            "stop2": zero,
            "fail2": zero,
            "evaluate": 1,
        }
        compare(data, 2, ("joint", "none"))
        data = {
            "stop1": [0, 1, 2],
            "fail1": zero,
            "stop2": [1, 2, 3],
            "fail2": [0, 1, 1],
        }
        model.mlad_setup(data)
        design = [[], np.ones((3, 1)), np.ones((3, 1))]
        w = jnp.ones(3)
        point = jnp.array([-2.0, -0.5, 800.0, -30.0, -0.2, 0.5, -0.1])
        beta = list(point[:, None])
        evaluator = model.mlad_evaluator(beta, design, w, data)

        def reference(p):
            return model.python_ll(list(p[:, None]), design, w, data)

        for result, transform in zip(
            evaluator.evaluate(beta, 2), (lambda f: f, jax.grad, jax.hessian)
        ):
            self.assertTrue(np.all(np.isfinite(result)))
            np.testing.assert_allclose(
                result, transform(reference)(point), atol=1e-12
            )

    def test_underflow_before_frailty_scaling(self):
        # The scalar objective first integrates the baseline hazard. A
        # vanishing exposure must stay zero for either frailty level.
        data = {
            "stop1": [1.0, 1.0, 1.0],
            "fail1": [1.0, 0.0, 1.0],
            "stop2": [1.0, 2.0, 3.0],
            "fail2": [0.0, 1.0, 1.0],
        }
        model.mlad_setup(data)
        design = [[], np.ones((3, 1)), np.ones((3, 1))]
        w = jnp.ones(3)
        point = jnp.array([-800.0, -0.5, 800.0, -30.0, -0.2, 0.5, -0.1])
        beta = list(point[:, None])
        evaluator = model.mlad_evaluator(beta, design, w, data)

        def rows(p):
            return model.python_lli(list(p[:, None]), design, w, data)

        def reference(p):
            return rows(p).sum()

        _, g, h = evaluator.evaluate(beta, 2)
        scores = np.vstack([v for _, v in evaluator.score_blocks(beta)])
        for actual, expected in (
            (g, jax.grad(reference)(point)),
            (h, jax.hessian(reference)(point)),
            (scores, jax.jacfwd(rows)(point)),
        ):
            self.assertTrue(np.all(np.isfinite(actual)))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
