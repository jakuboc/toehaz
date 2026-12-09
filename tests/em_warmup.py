"""Check constrained EM starts against the production joint likelihood."""

import sys
import unittest
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toehaz_em as em
import toehaz_em_setup as setup
import toehaz_ll as model


def sample(k, n=421):
    rng = np.random.default_rng(42)
    times = rng.exponential(size=(n, k))
    times[0] = 0.0
    failures = rng.binomial(1, 0.6, size=times.shape)
    intercepts = np.linspace(-1.0, 0.3, k)
    return times, failures, intercepts


class WarmupTest(unittest.TestCase):
    def test_production_likelihood(self):
        for k in (2, 3, 5):
            times, failures, intercepts = sample(k)
            H = times * np.exp(intercepts)
            M = {
                f"{name}{j + 1}": data[:, j]
                for j in range(k)
                for name, data in (("stop", times), ("fail", failures))
            }
            model.mlad_setup(M)
            X = [[], *[jnp.ones((len(times), 1)) for _ in range(k)]]
            for frailty in ("joint", "independent"):
                m = (1 << k) - 1 if frailty == "joint" else k
                initial = em.centered_start(
                    np.linspace(-0.9, 1.1, k),
                    np.linspace(-0.2, 0.5, m),
                    frailty,
                )
                with self.subTest(k=k, frailty=frailty):
                    result, history = em.em_warmup(
                        H, failures, initial, frailty=frailty, steps=4
                    )
                    self.assertEqual(len(history), 5)
                    self.assertTrue(np.all(np.diff(history) >= 0))
                    for theta, ll in (
                        (initial, history[0]),
                        (result, history[-1]),
                    ):
                        actual = theta.copy()
                        actual[:k] += intercepts
                        expected = model.python_lli(
                            list(jnp.asarray(actual[:, None])),
                            X,
                            jnp.ones(len(times)),
                            M,
                        ).sum()
                        event = np.einsum("ij,j->", failures, intercepts)
                        self.assertAlmostEqual(
                            float(expected), ll + event, places=8
                        )

    def test_fixed_logits_pool_reference_mass(self):
        t, d, b = sample(2)
        H = t * np.exp(b)
        theta = em.centered_start([-0.7, -0.9], [-0.3, -30, -30])
        R = np.eye(7)[[5, 6]]
        fit, history = em.em_warmup(
            H, d, theta, constraints=(R, [-30, -30]), steps=1
        )
        states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        rate = theta[:2] + states * theta[2:4]
        logp = np.log(softmax(np.r_[theta[4:], 0.0]))
        joint = np.einsum("ij,cj->ic", d, rate) - np.einsum(
            "ij,cj->ic", H, np.exp(rate)
        )
        counts = softmax(logp + joint, axis=1).sum(axis=0)
        expected = np.log(counts[0] / counts[1:].sum()) + np.log1p(
            2 * np.exp(-30)
        )
        np.testing.assert_allclose(fit[4], expected, atol=1e-14)
        np.testing.assert_array_equal(fit[-2:], [-30, -30])
        self.assertGreater(history[-1], history[0])

    def test_affine_restrictions_and_infeasibility(self):
        H, d, _ = sample(3)
        for frailty, m in (("joint", 7), ("independent", 3)):
            theta = em.centered_start([0.7, -0.8, -1.0], np.zeros(m), frailty)
            # A common intercept and a restriction coupling a gap and a logit.
            R = np.zeros((3, len(theta)))
            R[0, :2] = [1.0, -1.0]
            R[1, [4, -1]] = [1.0, 1.0]
            R[2] = 2 * R[0]
            rhs = np.array([-0.2, 0.3, -0.4])
            with self.subTest(frailty=frailty):
                initial, _ = em.em_warmup(
                    H, d, theta, frailty=frailty, constraints=(R, rhs), steps=0
                )
                final, ll = em.em_warmup(
                    H, d, theta, frailty=frailty, constraints=(R, rhs), steps=5
                )
                for x in (initial, final):
                    np.testing.assert_allclose(R @ x, rhs, atol=1e-12)
                self.assertGreater(ll[-1], ll[0])
                self.assertTrue(np.all(np.diff(ll) >= 0))
                with self.assertRaisesRegex(ValueError, "No feasible"):
                    em.em_warmup(
                        H, d, theta, frailty=frailty, constraints=(R, rhs + 1)
                    )

    def test_screening_with_a_fixed_intercept(self):
        # A fixed low-support intercept breaks label symmetry by itself.
        H = np.full((100, 2), 5.0)
        d = np.ones_like(H)
        R = np.eye(7)[[0]]
        cns = (R, np.zeros(1))
        seed = setup._initial_values(H, d, "joint", cns, 1)
        self.assertAlmostEqual(seed[0], 0.0)
        self.assertLess(seed[2], 0.0)
        _, best = em.em_warmup(H, d, seed, constraints=cns, steps=0)
        positive = em.centered_start([1.4, 1.4], np.zeros(3))
        _, alternative = em.em_warmup(H, d, positive, constraints=cns, steps=0)
        self.assertGreater(best[0], alternative[0])

    def test_centered_rate_and_overflowing_class(self):
        for frailty, logits in (
            ("joint", [5.0, -20.0, 2.0]),
            ("independent", [0.4, -0.8]),
        ):
            theta = em.centered_start([-2.0, 1.5], logits, frailty)
            states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            if frailty == "joint":
                p = softmax(np.r_[logits, 0.0])
            else:
                p = softmax(states @ logits)
            marginal = np.sum(
                p[:, None] * np.exp(theta[:2] + states * theta[2:4]), axis=0
            )
            np.testing.assert_allclose(marginal, 1.0)
            theta[:] = 0.0
            theta[2] = 800.0
            H = np.array([[0, 0], [1, 1], [2, 2.0]])
            d = np.array([[1, 1], [1, 1], [0, 0.0]])
            _, ll = em.em_warmup(H, d, theta, frailty=frailty, steps=0)
            self.assertAlmostEqual(ll[0], 800.0 - 2.0 - 4.0 - 3 * np.log(2.0))


if __name__ == "__main__":
    unittest.main()
