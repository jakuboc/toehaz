"""Check the profile score and EM inputs against a daily exposure ledger."""

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_ll as ll
from toehaz_em_setup import _summaries
from toehaz_select_setup import _independent_hazards, _structural_functions

jax.config.update("jax_enable_x64", True)


class ShiftCovSearch(unittest.TestCase):
    def test_profile_and_em(self):
        for cached in (True, False):
            with self.subTest(cached=cached):
                self.compare(cached)

    def compare(self, cached):
        n = 900
        row = np.arange(n)
        owner = row % (n // 2)
        stop = np.column_stack((row % 9 + 1, row % 10 + 1))
        fail = np.column_stack((row % 4 != 0, row % 3 != 1))
        first = np.where(row % 3, 0, 2)
        second = np.where(row % 4, 3, np.inf)
        data = {
            "subject": owner,
            "stop1": stop[:, 0],
            "fail1": fail[:, 0].astype(float),
            "trigger1_1": first,
            "stop2": stop[:, 1],
            "fail2": fail[:, 1].astype(float),
            "dur2": [2, 4],
            "cal2": [105],
            "origin": np.full(n, 100),
            "trigger2_1": first,
            "trigger2_2": second,
            "until2_1": np.full(n, 6),
            "lag2": [2],
            "pair2": [1, 2],
            "evaluate": 1,
        }
        ll.mlad_setup(data)
        ones = np.ones((n, 1))
        plan = np.column_stack((row % 3 == 1, row % 3 == 2, ones))
        score = row % 4 if cached else row / n
        slope = np.column_stack((score, ones))
        combo = np.column_stack((score, plan))
        matrices = [
            ones,
            plan,
            slope,
            plan,
            plan,
            ones,
            combo,
            combo,
            slope,
            slope,
            ones,
        ]
        design = [[], *map(jnp.asarray, matrices)]
        ll.mlad_setup_design(data, design)
        for eq in ll._equations(data):
            self.assertEqual("cell_bands" in eq, cached)

        # Both event and hazard designs are computed independently at each
        # whole day. A failure at the stop of the first shift retains it.
        beta = np.linspace(-0.2, 0.1, sum(x.shape[1] for x in matrices))
        split = np.cumsum([x.shape[1] for x in matrices])[:-1]
        blocks = np.split(np.arange(beta.size), split)
        columns = [np.r_[blocks[0], blocks[2]], np.r_[blocks[1], *blocks[3:]]]
        w = np.linspace(0.1, 1.2, n).reshape(n // 2, 2)
        summary, gradient, _ = _structural_functions(data, design)
        sub = _independent_hazards(
            data,
            design,
            beta,
            np.eye(beta.size),
            0.0,
            dict(floor=-30.0, iterate=20, floortol=1e-6),
        )
        expected_event = 0.0
        expected_gradient = np.zeros_like(beta)
        expected_h = np.zeros_like(w)
        expected_fail = np.zeros_like(w)
        np.add.at(expected_fail, owner, fail)
        for day in range(stop.max() + 1):
            active = (day >= first) & (
                (day < 6) | ((day == 6) & (stop[:, 1] == day))
            )
            later = day >= first + 2
            both = active & (day >= second)
            daily = [
                np.column_stack((ones, slope * (day >= first)[:, None])),
                np.column_stack(
                    (
                        plan,
                        plan * (2 <= day < 4),
                        plan * (day >= 4),
                        ones * (day >= 5),
                        combo * (active & ~later)[:, None],
                        combo * (active & later)[:, None],
                        slope
                        * ((day >= second) & (day < second + 2))[:, None],
                        slope * (day >= second + 2)[:, None],
                        both,
                    )
                ),
            ]
            for j, (X, idx) in enumerate(zip(daily, columns)):
                eta = np.einsum("ij,j->i", X, beta[idx])
                d = fail[:, j] & (day == stop[:, j])
                H = (day < stop[:, j]) * np.exp(eta)
                np.add.at(expected_h[:, j], owner, H)
                expected_event += eta[d].sum()
                residual = d - H * w[owner, j]
                expected_gradient[idx] += np.einsum("ij,i->j", X, residual)

        event, H = summary(beta)
        np.testing.assert_allclose(H, expected_h, rtol=1e-12)
        self.assertAlmostEqual(event, expected_event, places=10)
        np.testing.assert_allclose(
            gradient(beta, w), expected_gradient, atol=1e-9, rtol=1e-12
        )
        for j, idx in enumerate(columns):
            profile, position, _ = sub((j,))
            np.testing.assert_array_equal(position, idx)
            np.testing.assert_allclose(
                profile.gradient(beta[idx], w[:, [j]]),
                expected_gradient[idx],
                atol=1e-9,
                rtol=1e-12,
            )
        H, failures, event = _summaries(data, design, beta)
        np.testing.assert_allclose(H, expected_h, rtol=1e-12)
        np.testing.assert_array_equal(failures, expected_fail)
        self.assertAlmostEqual(event, expected_event, places=10)


if __name__ == "__main__":
    unittest.main()
