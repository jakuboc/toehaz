"""Numerical checks of multivariate mixtures, event ordering, and AD."""

import sys
import unittest
from itertools import permutations
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as model


def compare_derivatives(actual, expected, point):
    for transform in (
        lambda f: f,
        jax.jacfwd,
        lambda f: jax.hessian(lambda p: f(p).sum()),
    ):
        np.testing.assert_allclose(
            jax.jit(transform(actual))(point),
            jax.jit(transform(expected))(point),
            rtol=2e-12,
            atol=2e-11,
        )


class MultivariateTest(unittest.TestCase):
    def test_mixing(self):
        for k in (3, 5):
            # One zero-duration failure and multiple censoring patterns.
            i = np.arange(9)[:, None]
            j = np.arange(k)[None, :]
            t = (i + 2 * j) % 8
            f = ((i + j) % 3 != 1).astype(float)
            raw = {}
            for h in range(k):
                raw[f"stop{h + 1}"] = t[:, h]
                raw[f"fail{h + 1}"] = f[:, h]
            model.mlad_setup(raw)
            wt = jnp.arange(1, len(i) + 1.0) / len(i)
            X = [[], *[jnp.ones((len(i), 1)) for _ in range(k)]]

            def fitted(b):
                return model.python_lli(list(b[:, None]), X, wt, raw)

            cells = (np.arange(2**k)[:, None] >> np.arange(k)) % 2

            def reference(b):
                logits = b[2 * k :]
                if logits.size == k:
                    logp = cells @ logits
                else:
                    logp = jnp.append(logits, 0.0)
                logp -= logsumexp(logp)
                eta = b[:k] + cells * b[k : 2 * k]
                # Evaluate each joint density at the conditional rates.
                log_density = (
                    f[:, None, :] * eta - t[:, None, :] * jnp.exp(eta)
                ).sum(axis=2)
                return wt * logsumexp(log_density + logp, axis=1)

            for nlogits in (k, 2**k - 1):
                with self.subTest(hazards=k, logits=nlogits):
                    b = jnp.linspace(-1.6, 0.9, 2 * k + nlogits)
                    compare_derivatives(fitted, reference, b)

    def test_large_fixed_support(self):
        i = np.arange(8192)[:, None]
        t = 1 + (i + np.arange(3)) % 7
        f = ((i + np.arange(3)) % 3 != 1).astype(float)
        wt = jnp.asarray(1.0 + i[:, 0] % 2)
        X = [[], *[jnp.ones((len(i), 1)) for _ in range(3)]]
        for indices in ([0, 1, 2, 4, 5], [0, 1, 2, 3, 4, 5, 6]):
            bits = (np.array(indices)[:, None] >> np.arange(3)) % 2
            data = {"supportbits": bits}
            for h in range(3):
                data[f"stop{h + 1}"] = t[:, h]
                data[f"fail{h + 1}"] = f[:, h]
            model.mlad_setup(data)
            point = jnp.linspace(-2.0, 0.45, 6 + len(indices) - 1)

            def fitted(b):
                return model.python_ll(list(b[:, None]), X, wt, data)

            def direct(b):
                rates = b[:3] + bits * b[3:6]
                contributions = f @ rates.T - t @ jnp.exp(rates).T
                weights = jax.nn.log_softmax(jnp.append(b[6:], 0.0))
                return wt @ logsumexp(contributions + weights, axis=1)

            with self.subTest(cells=len(indices)):
                for transform in (lambda f: f, jax.grad, jax.hessian):
                    np.testing.assert_allclose(
                        jax.jit(transform(fitted))(point),
                        jax.jit(transform(direct))(point),
                        rtol=2e-11,
                        atol=2e-8,
                    )

    def test_order_and_exposure(self):
        # Each same-day permutation is observed once, then two subjects have
        # staggered events and one has a censored first process.
        t = np.array([[3, 3, 3]] * 6 + [[1, 4, 6], [4, 5, 2], [3, 1, 4]])
        f = np.ones_like(t)
        f[-1, 0] = 0
        order = np.array([*permutations(range(3)), *[[0, 1, 2]] * 3])
        rank = np.argsort(order)
        score = jnp.linspace(-1.0, 1.0, len(t))
        ones = jnp.ones((len(t), 1))
        slopes = jnp.column_stack((score, ones))
        X = [[], ones, slopes, ones, slopes, ones, ones, ones, ones]
        raw = dict(evaluate=1, dur2=[2.0], lag3=[2.0])
        for h in range(3):
            raw[f"stop{h + 1}"] = t[:, h]
            raw[f"fail{h + 1}"] = f[:, h]
        for h in (0, 1):
            raw[f"trigger3_{h + 1}"] = np.where(f[:, h], t[:, h], np.nan)
            raw[f"prior3_{h + 1}"] = rank[:, h] < rank[:, 2]
        model.mlad_setup(raw)
        model.mlad_setup_design(raw, X)
        wt = jnp.ravel(ones)
        sizes = np.cumsum([v.shape[1] for v in X[1:]])[:-1].tolist()
        parameters = lambda b: jnp.split(b, sizes)

        def fitted(b):
            return model.python_lli(parameters(b), X, wt, raw)

        def reference(b):
            a, slope, baseline, c, delta, duration, *post = b
            log2 = baseline + score * slope
            elapsed = np.maximum(0, t[:, 1] - 2)
            effect = duration + score * delta
            total = a * f[:, 0] - t[:, 0] * jnp.exp(a)
            total += (log2 + (t[:, 1] >= 2) * effect) * f[:, 1]
            total -= np.minimum(t[:, 1], 2) * jnp.exp(
                log2
            ) + elapsed * jnp.exp(log2 + effect)

            def lograte(at, endpoint):
                rate = c
                for h in (0, 1):
                    since = at - t[:, h]
                    active = (f[:, h] == 1) & (since >= 0)
                    if endpoint:
                        active &= (since > 0) | (rank[:, h] < rank[:, 2])
                    rate += active * jnp.where(
                        since < 2, post[2 * h], post[2 * h + 1]
                    )
                return rate

            total += f[:, 2] * lograte(t[:, 2], True)
            for day in range(t[:, 2].max()):
                total -= (day < t[:, 2]) * jnp.exp(lograte(day + 0.5, False))
            return total

        b = jnp.linspace(-1.4, 0.45, 10)
        compare_derivatives(fitted, reference, b)
        actual = model.python_hessian(parameters(b), X, wt, raw)
        np.testing.assert_allclose(
            actual,
            jax.hessian(lambda p: reference(p).sum())(b),
            rtol=2e-12,
            atol=2e-11,
        )

    def test_overflowing_support(self):
        raw = {}
        for h in (1, 2, 3):
            raw[f"stop{h}"] = [0.0, 1.0, 2.0]
            raw[f"fail{h}"] = [1.0, 1.0, 0.0]
        model.mlad_setup(raw)
        X = [[], *[jnp.ones((3, 1)) for _ in range(3)]]
        for nlogits in (3, 7):
            b = jnp.zeros(6 + nlogits).at[3].set(800.0)
            rows = lambda p: model.python_lli(
                list(p[:, None]), X, jnp.ones(3), raw
            )
            # At zero follow-up, the enormous event rate remains possible. At
            # survival is zero after entry, leaving half the classes.
            np.testing.assert_allclose(
                rows(b), np.array([800.0, -3.0, -6.0]) - np.log(2.0)
            )
            self.assertTrue(np.isfinite(jax.jit(jax.jacfwd(rows))(b)).all())
            self.assertTrue(
                np.isfinite(
                    jax.jit(jax.hessian(lambda p: rows(p).sum()))(b)
                ).all()
            )


if __name__ == "__main__":
    unittest.main()
