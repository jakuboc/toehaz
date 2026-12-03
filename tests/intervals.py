"""Check the interval builder against direct enumeration on synthetic accounts."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toehaz_ll import _risk_intervals


def check_intervals():
    rng = np.random.default_rng(42)
    n = 4096
    signup = rng.integers(0, 730, n)
    followup = rng.integers(0, 271, n).astype(float)
    training_day = rng.integers(0, 271, n).astype(float)
    training_day[::4] = np.inf
    groups = [
        (np.array([60, 150]), np.zeros(n)),
        (np.array([365, 730]), -signup),
        (np.array([0, 30]), training_day),
    ]

    owners, left, width = _risk_intervals(followup, groups)

    # Build the reference directly from every candidate boundary for each account.
    expected_owner, expected_left, expected_width = [], [], []
    for i, stop in enumerate(followup):
        boundaries = {0, stop}
        for grid, offset in groups:
            boundaries.update(t for t in grid + offset[i] if 0 < t < stop)
        points = sorted(boundaries)
        expected_owner.extend([i] * (len(points) - 1))
        expected_left.extend(points[:-1])
        expected_width.extend(np.diff(points))

    np.testing.assert_array_equal(owners, expected_owner)
    np.testing.assert_array_equal(left, expected_left)
    np.testing.assert_array_equal(width, expected_width)
    print(f"Verified {width.size:,} positive intervals across {n:,} synthetic accounts.")


if __name__ == "__main__":
    check_intervals()
