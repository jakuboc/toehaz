"""Differentiate an explicit product of spell densities for each person."""

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_ll as model

jax.config.update("jax_enable_x64", True)


class SubjectLikelihood(unittest.TestCase):
    def test_derivatives_and_scores(self):
        who = np.array([3, 5, 3, 3, 2, 5, 1])
        ids, first = np.unique(who, return_index=True)
        k = 3
        t = 1.0 + np.arange(21).reshape(-1, k) % 4
        d = (t != 3).astype(float)
        design = [[], *[np.ones((len(who), 1)) for _ in range(k)]]
        for mode in ("none", "independent", "full", "selected"):
            grid = (np.arange(2**k)[:, None] >> np.arange(k)) % 2
            data = {"subject": who}
            for j in range(k):
                data[f"stop{j + 1}"] = t[:, j]
                data[f"fail{j + 1}"] = d[:, j]
            if mode == "selected":
                grid = grid[[1, 3, 6]]
                data["supportbits"] = grid
            elif mode == "none":
                grid = grid[:1]
            model.mlad_setup(data)
            nlogits = k if mode == "independent" else len(grid) - 1
            size = k if mode == "none" else 2 * k + nlogits
            b = jnp.linspace(-2, 0.4, size)

            def fitted(b):
                return model.python_lli(
                    list(b[:, None]), design, jnp.ones(len(who)), data
                )

            def reference(b):
                eta = b[:k] + jnp.zeros_like(grid)
                if mode != "none":
                    eta = eta + grid * b[k : 2 * k]
                logits = b[2 * k :]
                scores = (
                    grid @ logits
                    if mode == "independent"
                    else jnp.r_[logits, 0.0]
                )
                logp = jax.nn.log_softmax(scores)
                by_cell = d @ eta.T - t @ jnp.exp(eta).T
                ll = jnp.stack(
                    [
                        logsumexp(logp + by_cell[who == i].sum(axis=0))
                        for i in ids
                    ]
                )
                return jnp.zeros(len(who)).at[first].set(ll)

            with self.subTest(mode=mode):
                for transform in (
                    lambda f: f,
                    jax.jacfwd,
                    lambda f: jax.hessian(lambda p: f(p).sum()),
                ):
                    np.testing.assert_allclose(
                        transform(fitted)(b),
                        transform(reference)(b),
                        rtol=2e-12,
                        atol=2e-12,
                    )


if __name__ == "__main__":
    unittest.main()
