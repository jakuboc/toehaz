"""Numerical regressions for cached hazard rates and the no-frailty Hessian."""

import gc
import sys
import unittest
import weakref
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as model
import toehaz_sparse


def geometries(raw, X):
    model.mlad_setup(raw)
    cached = {name: dict(eq) for name, eq in raw.items()}
    model.mlad_setup_design(cached, X)
    return raw, cached


def verify_derivatives(beta, X, wt, raw, cached, no_frailty):
    edges = np.cumsum([b.size for b in beta])[:-1].tolist()
    point = jnp.concatenate(beta)

    def rows(p, geometry):
        return model.python_lli(jnp.split(p, edges), X, wt, geometry)

    def total(p, geometry):
        return rows(p, geometry).sum()

    # Each row of the Jacobian enters the sandwich. The scalar Hessian also
    # covers cross-hazard derivatives when the frailty distribution is joint.
    def compare(fn):
        evaluate = jax.jit(fn)
        expected = np.asarray(evaluate(point, raw))
        actual = np.asarray(evaluate(point, cached))
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-10)
        return expected

    compare(rows)
    compare(jax.jacfwd(rows))
    compare(jax.grad(total))
    reference_hessian = compare(jax.hessian(total))
    if no_frailty:
        for geometry in (raw, cached):
            separate = jax.jit(model.python_hessian)(beta, X, wt, geometry)
            assert np.isfinite(separate).all()
            np.testing.assert_allclose(
                separate, reference_hessian, rtol=2e-12, atol=2e-10
            )


def interaction_fixture(continuous=False):
    i = np.arange(96)
    # Different baseline predictors within a shared time/interaction cell.
    group = (i // 3) % 3
    age = i / 7 if continuous else (i % 3) - 1
    ones = np.ones(i.size)
    slope1 = jnp.asarray(np.column_stack((age, group == 1, group == 2, ones)))
    slope2 = jnp.asarray(np.column_stack((group == 2, ones)))
    baseline1 = jnp.asarray(
        np.column_stack((i / 50, group == 1, group == 2, ones))
    )
    baseline2 = jnp.asarray(np.column_stack((i % 5, ones)))
    intercept = jnp.asarray(ones[:, None])
    wt = jnp.asarray((1 + i % 4)[:, None], dtype=float)
    raw = dict(order=1 + i % 2, evaluate=1, origin=100 + i % 3)
    X = [[], baseline1, baseline2]
    for j, slope in ((1, slope1), (2, slope2)):
        end = np.array([3, 5, 6, 0, 3, 7])[i % 6]
        # Some failures tie with the modeled trigger or fall on a stop date.
        other = np.where(i % 3, 3, np.nan)
        raw.update(
            {
                f"stop{j}": end,
                f"fail{j}": (i + j) % 4 != 0,
                f"dur{j}": [2, 4],
                f"cal{j}": [104],
                f"cross{j}": 1,
                f"trigger{j}_1": other,
                f"until{j}_1": other + 2,
                f"lag{j}": [1],
            }
        )
        X.extend([slope, slope, intercept, intercept, intercept])
    beta = [
        jnp.linspace(-0.15, 0.1, x.shape[1]) + 0.02 * k
        for k, x in enumerate(X[1:])
    ]
    return raw, X, wt, beta


class PerformancePathsTest(unittest.TestCase):
    def test_constant_hazard_exposure_and_derivatives(self):
        time = np.array([4.0, 0.0, 1e-300, 1e300, 2.0])
        fail = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
        b = jnp.array([-2.0, 1200.0, 750.0, -750.0, 0.3])
        data = {"stop1": time, "fail1": fail}
        model.mlad_setup(data)
        self.assertEqual(model.segment_counts, (4,))
        self.assertNotIn("owner", data["first"])

        def contributions(x):
            events, exposure = model._hazard(x, [], [], data["first"])
            return events - exposure

        positive = time > 0
        exposure = np.zeros_like(time)
        exposure[positive] = np.exp(
            np.asarray(b)[positive] + np.log(time[positive])
        )

        def total(x):
            return contributions(x).sum()

        np.testing.assert_allclose(contributions(b), fail * b - exposure)
        np.testing.assert_allclose(jax.grad(total)(b), fail - exposure)
        np.testing.assert_allclose(jax.hessian(total)(b), -np.diag(exposure))

    def test_cells_in_both_hazards(self):
        raw, X, wt, common = interaction_fixture()
        raw, cells = geometries(raw, X)
        self.assertIn("cell_bands", cells["first"])
        self.assertIn("cell_bands", cells["second"])
        for extra in (
            [],
            [-0.8, 0.7, -0.3, 0.4],
            [-0.8, 0.7, -0.2, 0.4, -0.5],
        ):
            with self.subTest(frailty_parameters=len(extra)):
                mixture = [jnp.array([x]) for x in extra]
                verify_derivatives(
                    common + mixture, X, wt, raw, cells, not extra
                )

    @unittest.skipUnless(
        toehaz_sparse.FULL_AD and jax.default_backend() == "cpu",
        "requires CPU sparse differentiation",
    )
    def test_mlad_sparse_derivatives(self):
        raw, X, wt, common = interaction_fixture()
        raw, cached = geometries(raw, X)
        # Force both products on a small fixture so every derivative can be
        # compared with the uncompressed interval-by-interval calculation.
        for j, eq in enumerate(model._equations(cached), 1):
            eq["baseline_product"] = toehaz_sparse.SparseMap(csr_matrix(X[j]))
            exposure = csr_matrix(
                (
                    np.asarray(eq["width"]),
                    (np.asarray(eq["owner"]), np.asarray(eq["segment"])),
                ),
                shape=(wt.size, len(eq["cell_bands"])),
            )
            eq["exposure_product"] = toehaz_sparse.SparseMap(exposure)
        for extra in (
            [],
            [-0.8, 0.7, -0.3, 0.4],
            [-0.8, 0.7, -0.2, 0.4, -0.5],
        ):
            with self.subTest(frailty_parameters=len(extra)):
                params = common + [jnp.asarray([v]) for v in extra]
                verify_derivatives(params, X, wt, raw, cached, not extra)

    @unittest.skipUnless(
        toehaz_sparse.FULL_AD and jax.default_backend() == "cpu",
        "requires CPU sparse differentiation",
    )
    def test_automatic_sparse_products(self):
        i = np.arange(12000)
        ones = jnp.ones((i.size, 1))
        indicator = jnp.asarray(i[:, None] % 12 == np.arange(12), dtype=float)
        X = [[], indicator, ones, ones]
        raw = dict(
            stop1=i % 5,
            fail1=i % 3 == 0,
            dur1=[2.0],
            stop2=i % 6,
            fail2=i % 4 == 0,
        )
        direct, cached = geometries(raw, X)
        self.assertIn("baseline_product", cached["first"])
        self.assertIn("exposure_product", cached["first"])
        self.assertNotIn("baseline_product", cached["second"])
        self.assertNotIn("exposure_product", cached["second"])
        beta = [
            jnp.linspace(-1.0, 1.0, 12),
            jnp.array([0.3]),
            jnp.array([0.7]),
        ]
        np.testing.assert_allclose(
            model.python_lli(beta, X, ones, cached),
            model.python_lli(beta, X, ones, direct),
            rtol=2e-12,
            atol=2e-12,
        )

    @unittest.skipUnless(
        toehaz_sparse.FULL_AD and jax.default_backend() == "cpu",
        "requires CPU sparse differentiation",
    )
    def test_new_sample_same_dimensions(self):
        x = jnp.array([-0.25, 0.75])
        score = jax.jit(jax.grad(lambda b, op: jnp.exp(op(b)).sum()))
        for matrix in (np.eye(2), np.array([[0.0, 2.0], [3.0, 0.0]])):
            op = toehaz_sparse.SparseMap(csr_matrix(matrix))
            buffers = [weakref.ref(v) for v in op.buffers]
            actual = score(x, op)
            np.testing.assert_allclose(actual, matrix.T @ np.exp(matrix @ x))
            del op
            gc.collect()
            self.assertTrue(all(ref() is None for ref in buffers))

    def test_continuous_interaction_in_one_hazard(self):
        raw, X, wt, beta = interaction_fixture(continuous=True)
        raw, cells = geometries(raw, X)
        self.assertNotIn("cell_bands", cells["first"])
        self.assertIn("cell_bands", cells["second"])
        verify_derivatives(beta, X, wt, raw, cells, True)

    def test_numeric_row_keys(self):
        # A noncontiguous view of modifier columns can have signed zeros.
        original = np.array(
            [[0, 3, 0], [-0.0, 5, 0], [1, 4, 2], [1, 6, 2]], dtype=float
        )
        for sample in (original, original.astype(np.int32)):
            values = sample[:, ::2]
            snapshot = sample.tobytes()
            rows, codes = model._unique_rows(values)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows.dtype, values.dtype)
            np.testing.assert_array_equal(rows[codes], values)
            self.assertEqual(sample.tobytes(), snapshot)

    def test_extreme_exposure_length(self):
        # Both separate rate factors are finite, but multiplying the time
        # factor by this interval width first would overflow.
        n = 64
        constant = jnp.ones((n, 1))
        X = [[], constant, constant, constant]
        data = dict(
            order=np.ones(n),
            stop1=np.full(n, 1e285),
            stop2=np.ones(n),
            fail1=np.ones(n),
            fail2=np.zeros(n),
            cross1=0,
            cross2=0,
            evaluate=1,
            trigger1_1=np.zeros(n),
        )
        raw, cells = geometries(data, X)
        self.assertIn("cell_bands", cells["first"])
        beta = [jnp.array([-80.0]), jnp.array([0.0]), jnp.array([80.0])]
        verify_derivatives(beta, X, constant, raw, cells, True)

    def test_exponents_cancel_and_zero_duration(self):
        # Opposing baseline and trigger coefficients cancel. The duration
        # interaction must survive the cancellation, even at 1e16. A
        # zero-day event may still have a very large finite log hazard.
        sign = np.tile([1, -1, 2, 1, -1, -1], 12)
        t = np.tile([1.0, 2.0, 0.0, 0.0, 0.0, 4.0], 12)
        n = len(t)
        age = 1 + np.arange(n) % 2
        constant = jnp.ones((n, 1))
        X = [
            [],
            jnp.column_stack((sign, np.ones(n))),
            constant,
            jnp.column_stack((age, np.ones(n))),
            constant,
            constant,
        ]
        d = np.arange(n) % 4 != 0
        data = dict(
            order=np.ones(n),
            stop1=t,
            stop2=t + 1,
            cross1=0,
            cross2=0,
            fail1=d,
            fail2=np.zeros(n),
            evaluate=1,
            dur1=[1.0],
            trigger1_1=np.where(sign == 1, 0.0, np.nan),
            trigger1_2=np.where(sign == -1, 0.0, np.nan),
        )
        raw, cells = geometries(data, X)
        self.assertIn("cell_bands", cells["first"])
        exposure1 = np.minimum(t, 1.0) + np.maximum(t - 1.0, 0.0) * np.exp(
            0.125 * age
        )
        for size in (800.0, 1e16):
            with self.subTest(magnitude=size):
                beta = [
                    jnp.array([size, 0.0]),
                    jnp.array([-0.5]),
                    jnp.array([0.125, 0.0]),
                    jnp.array([-size]),
                    jnp.array([size]),
                ]
                log_event = (
                    np.where(sign == 2, 2 * size, 0.0)
                    + (t >= 1.0) * 0.125 * age
                )
                expected = d * log_event - exposure1 - (t + 1.0) * np.exp(-0.5)
                np.testing.assert_allclose(
                    model.python_lli(beta, X, constant, cells),
                    expected,
                    rtol=1e-14,
                )
                verify_derivatives(beta, X, constant, raw, cells, True)


if __name__ == "__main__":
    unittest.main()
