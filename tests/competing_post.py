"""Competing risk after a jump on panels with unequal and tied boundaries."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toehaz_competing import _post_jump
from toehaz_policy import _jump_grid, _Rate, _score_maps


def integrate(edges, jumps, lags, rows, rates, cumulative, mass, horizons):
    """Integrate both dates independently of the endpoint-weight formulas."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    nodes = (nodes + 1) / 2
    weights = weights / 2
    result = np.zeros((*mass.shape, len(horizons)), dtype=rates.dtype)
    right = np.zeros_like(result)
    for i, row in enumerate(rows):
        fixed = edges[row]
        for j, (a, b) in enumerate(zip(jumps[row], jumps[row, 1:])):
            if a == b:
                continue
            for u, w in zip(nodes, weights):
                jump = a + u * (b - a)
                cuts = np.unique(np.r_[fixed, jump + lags])
                cuts = cuts[(cuts >= jump) & (cuts <= fixed[-1])]
                mid = (cuts[:-1] + cuts[1:]) / 2
                band = np.searchsorted(fixed, mid) - 1
                lag = np.searchsorted(lags, mid - jump) - 1
                exposure = rates[:, i][:, :, band * len(lags) + lag]
                exposure = exposure * np.diff(cuts)
                total = exposure.sum(axis=0)
                prior = (1 - u) * cumulative[i, :, j]
                prior += u * cumulative[i, :, j + 1]
                before = np.zeros_like(total)
                before[:, 1:] = total[:, :-1].cumsum(axis=1)
                before += prior[:, None]
                # Integrate the target density directly, even for a
                # vanishing competitor. No differences of survivals.
                density = np.exp(-before[..., None] - total[..., None] * nodes)
                hit = w * mass[i, :, j, None] * exposure[0]
                hit *= (density * weights).sum(axis=2)
                for k, h in enumerate(horizons):
                    value = hit[:, cuts[1:] <= h].sum(axis=1)
                    result[i, :, j, k] += value
                    right[i, :, j, k] += u * value
    return result, right


class CompetingPost(unittest.TestCase):
    def test_calendar_lag_ties_padded_grids_and_rare_scores(self):
        # The first and last spells share a schedule, but differ in rates.
        # Several moving cuts coincide with fixed cuts and horizons.
        edges = np.array([[0, 0.25, 0.75, 1, 1.5], [0, 0.25, 1, 1.5, 1.5]])
        lags = np.array([0, 0.25, 0.5])
        horizons = np.array([0, 0.25, 1, 1.5])
        rows = np.array([1, 0, 1])
        jumps, _, width = _jump_grid(edges, lags, rows, horizons[-1])
        rng = np.random.default_rng(413)
        shape = len(rows), 2, width.shape[-1]
        mass = width * rng.uniform(0.1, 0.3, shape)
        cumulative = np.zeros((*shape[:-1], len(jumps[0])))
        cumulative[..., 1:] = (width * rng.uniform(0.5, 2, shape)).cumsum(-1)
        rates = rng.uniform(0.1, 0.8, (3, len(rows), 2, 12))
        rates[:, :, 1] *= 1e-12
        rates[1, 0] = 0
        total = rates.sum(axis=0)
        share = rates / total
        scores = np.zeros((2, len(horizons), *total.shape))
        inputs = edges, jumps, lags, rows
        history = cumulative, mass, horizons
        values, own = _post_jump(*inputs, total, share, *history, scores)
        plain, unused = _post_jump(*inputs, total, share, *history, None)
        self.assertIsNone(unused)
        np.testing.assert_array_equal(values, plain)

        # Complex-step derivatives of the independent density integral
        # retain the very small effect of a second rare endpoint.
        for cause in range(len(rates)):
            direction = rng.uniform(0.1, 1, total.shape)
            trial = rates.astype(complex)
            trial[cause] *= np.exp(1j * 1e-20 * direction)
            prob, first_moment = integrate(*inputs, trial, *history)
            for predicted, expected in ((values, prob), (own, first_moment)):
                np.testing.assert_allclose(
                    predicted, expected.real, atol=1e-30, rtol=2e-12
                )
            slope = scores[0] if not cause else scores[1] * share[cause]
            analytic = (slope * direction).sum(axis=-1).transpose(1, 2, 0)
            numeric = prob.imag.sum(axis=2) / 1e-20
            np.testing.assert_allclose(
                analytic, numeric, atol=1e-35, rtol=2e-11
            )

    def test_cached_scores_skip_zero_and_keep_repeated_terms(self):
        features = np.array([[[0, 1, 3], [3, 0, 3], [1, 1, 0]]])
        rate = _Rate(np.zeros((2, 4, 5)), features, np.array([0, 0]))
        rng = np.random.default_rng(312)
        for count in (1, 5):
            (pull,) = _score_maps([rate], 4, count)
            for _ in range(count):
                score = rng.normal(size=rate.log.shape)
                np.testing.assert_array_equal(pull(score), rate.pull(score))

    def test_empty_tile_returns_zero_without_touching_scores(self):
        scores = np.ones((2, 2, 1, 2, 1))
        rates = np.ones((1, 2, 1))
        after, own = _post_jump(
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 1.0]]),
            np.array([0.0]),
            np.array([0]),
            rates,
            [rates / 2, rates / 2],
            np.ones((1, 2, 2)),
            np.zeros_like(rates),
            np.array([0.0, 1.0]),
            scores,
        )
        np.testing.assert_array_equal(after, 0)
        np.testing.assert_array_equal(own, 0)
        np.testing.assert_array_equal(scores, 1)


if __name__ == "__main__":
    unittest.main()
