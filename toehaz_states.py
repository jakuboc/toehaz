"""State occupancy, restricted mean time, and marginal event hazards."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm, expm_frechet

from toehaz_future import Projection


class StateForecast(Projection):
    """Stop the path at the first declared endpoint and retain its history."""

    def __init__(self, model, row):
        super().__init__(model, row)
        self.causes = model.causes
        self.track = model.track
        self.prior = set(np.flatnonzero(model.observed[row]))
        self.width = 2 ** len(self.track)
        self.dimension = self.width * (1 + len(self.causes))
        self.stat = model.stat

    def label(self, history, cause=None):
        mask = sum(
            1 << i
            for i, j in enumerate(self.track)
            if j in self.prior or j in history
        )
        if cause is not None:
            mask += self.width * (1 + self.causes.index(cause))
        return mask

    def curve(self, lp, horizons, gradient):
        """Use jump times once a pending trigger can reach another band."""
        # A Markov state records occurrence as if at zero. At an exact lag
        # this would advance an endpoint hazard too soon. Occupancy and
        # cumulative time are unaffected by the rate at that single instant.
        side = "left" if self.stat == "hazard" else "right"
        nshort = np.searchsorted(horizons, self.first_lag, side=side)
        if nshort:
            yield from self.markov_curve(lp, horizons[:nshort], gradient)
        for horizon in horizons[nshort:]:
            yield self.timed_values(lp, horizon, gradient)

    def markov_curve(self, lp, horizons, gradient):
        """Propagate state probabilities and their rate sensitivities."""
        n = 2 ** len(self.pending)
        # Absorbing states only need the reported history bits.
        d = n + self.dimension - self.width
        size = len(lp) if gradient else 0
        integral = self.stat == "time"
        m = 2 * d if integral else d
        p = np.zeros(m)
        p[0] = 1.0
        dp = np.zeros((size, m))
        histories = [
            {j: 0.0 for k, j in enumerate(self.pending) if s & (1 << k)}
            for s in range(n)
        ]

        def measure(horizon, p, dp):
            if self.stat == "hazard":
                # Mix event density and risk-set probability separately.
                values = np.array([0.0, p[:n].sum()])
                slopes = np.zeros((2, size))
                slopes[1] = dp[:, :n].sum(axis=1)
                if self.target not in self.hazards:
                    return values, slopes
                for s, history in enumerate(histories):
                    codes = self.features(self.target, horizon, history)
                    rate = np.exp(lp[codes].sum())
                    values[0] += rate * p[s]
                    slopes[0] += rate * dp[:, s]
                    if gradient:
                        slopes[0, codes] += rate * p[s]
                return values, slopes
            if integral:
                p, dp = p[d:], dp[:, d:]
            values = np.zeros(self.dimension)
            slopes = np.zeros((self.dimension, size))
            values[self.width :] = p[n:]
            slopes[self.width :] = dp[:, n:].T
            for s, history in enumerate(histories):
                k = self.label(history)
                values[k] += p[s]
                slopes[k] += dp[:, s]
            return values, slopes

        requested = set(horizons)
        snapshots = {}
        if 0.0 in requested:
            snapshots[0.0] = measure(0.0, p, dp)
        boundaries = sorted(
            requested.union(self.edges(0.0, max(horizons), {}))
        )
        for lo, hi in zip(boundaries, boundaries[1:]):
            if hi <= lo:
                continue
            matrix = np.zeros((m, m))
            directions = {}
            if integral:
                matrix[:d, d:] = np.eye(d)
            for s, history in enumerate(histories):
                for j in self.hazards:
                    if not self.eligible(j, history):
                        continue
                    dest = (
                        n + self.label(history, j) - self.width
                        if j in self.causes
                        else s | (1 << self.pending.index(j))
                    )
                    codes = self.features(j, (lo + hi) / 2, history)
                    rate = np.exp(lp[codes].sum())
                    matrix[s, s] -= rate
                    matrix[s, dest] += rate
                    if gradient:
                        for code in codes:
                            if code not in directions:
                                directions[code] = np.zeros_like(matrix)
                            directions[code][s, s] -= rate
                            directions[code][s, dest] += rate
            dt = hi - lo
            matrix *= dt
            transition = expm(matrix)
            dp = dp.dot(transition)
            for k, direction in directions.items():
                dp[k] += p.dot(
                    expm_frechet(matrix, dt * direction, compute_expm=False)
                )
            p = p.dot(transition)
            if hi in requested:
                snapshots[hi] = measure(hi, p, dp)
        return [snapshots[h] for h in horizons]

    def timed_values(self, lp, horizon, gradient):
        """Integrate over ordered jumps, retaining each trigger's lag clock."""
        size = len(lp) if gradient else 0
        hazard = self.stat == "hazard"
        integral = self.stat == "time"
        dimension = 2 if hazard else self.dimension

        def visit(begin, history):
            state = self.label(history)
            result = np.zeros((dimension, 1 + size))
            survival = 1.0
            integrated = np.zeros(size)
            eligible = [j for j in self.hazards if self.eligible(j, history)]
            edges = self.edges(begin, horizon, history)
            for lo, hi in zip(edges, edges[1:]):
                if hi <= lo:
                    continue
                features = [
                    self.features(j, (lo + hi) / 2, history) for j in eligible
                ]
                rates = np.exp([lp[codes].sum() for codes in features])
                total = rates.sum()
                if total == 0:
                    continue
                scores = np.zeros((len(eligible), size))
                if gradient:
                    for i, codes in enumerate(features):
                        scores[i, codes] = 1.0
                derivative = rates.dot(scores)
                jump = -np.expm1(-total * (hi - lo))
                if jump == 0:
                    continue

                def conditional(u):
                    elapsed = -np.log1p(-u * jump) / total
                    t = lo + elapsed
                    weighted = np.zeros_like(result)
                    for i, j in enumerate(eligible):
                        if j in self.pending:
                            child = visit(t, {**history, j: t})
                        else:
                            child = np.zeros_like(result)
                            if not hazard:
                                child[self.label(history, j), 0] = (
                                    horizon - t if integral else 1.0
                                )
                        if integral:
                            child[state, 0] += t - begin
                        # Differentiate at fixed jump time before applying
                        # the exponential change of integration variable.
                        child[:, 1:] += child[:, :1] * (
                            scores[i] - integrated - elapsed * derivative
                        )
                        weighted += (rates[i] / total) * child
                    return weighted

                knots = {
                    edge - lag
                    for j in eligible
                    for edge in edges
                    for lag in self.lags.get(j, ())
                }
                points = [
                    -np.expm1(-total * (t - lo)) / jump
                    for t in knots
                    if lo < t < hi
                ]
                values, _, info = quad_vec(
                    conditional,
                    0.0,
                    1.0,
                    points=points,
                    epsabs=2e-10,
                    epsrel=2e-9,
                    full_output=True,
                )
                if not info.success:
                    raise ValueError("State integration failed to converge.")
                result += survival * jump * values
                integrated += (hi - lo) * derivative
                survival *= np.exp(-total * (hi - lo))
                if survival == 0:
                    return result

            # Paths with no further jump retain their current state.
            tail = np.zeros_like(result)
            if hazard:
                tail[1, 0] = 1.0
                if self.target in self.hazards:
                    codes = self.features(self.target, horizon, history)
                    tail[0, 0] = np.exp(lp[codes].sum())
                    if gradient:
                        tail[0, 1 + codes] = tail[0, 0]
            else:
                tail[state, 0] = horizon - begin if integral else 1.0
            tail[:, 1:] -= tail[:, :1] * integrated
            return result + survival * tail

        result = visit(0.0, {})
        return result[:, 0], result[:, 1:]


def state_labels(track, causes):
    suffix = [
        "".join(str((s >> i) & 1) for i in range(len(track)))
        for s in range(2 ** len(track))
    ]
    return [
        prefix + ("_" + bits if bits else "")
        for prefix in ["s"] + [f"e{j + 1}" for j in causes]
        for bits in suffix
    ]


def state_batch(model, ids, lp, gradient):
    results = []
    jacobians = []
    for row, predictors in zip(ids, lp):
        projection = StateForecast(model, row)
        values = []
        slopes = []
        for beta in predictors:
            by_horizon = []
            d_horizon = []
            for value, slope in projection.curve(beta, model.h, gradient):
                if model.stat == "survival":
                    value = value[: projection.width].sum(keepdims=True)
                    slope = slope[: projection.width].sum(
                        axis=0, keepdims=True
                    )
                elif model.stat != "hazard":
                    value = value[model.components]
                    slope = slope[model.components]
                by_horizon.extend(value)
                if gradient:
                    d_horizon.extend(slope)
            values.append(by_horizon)
            if gradient:
                slopes.append(d_horizon)
        results.append(values)
        if gradient:
            jacobians.append(slopes)
    return np.asarray(results), np.asarray(jacobians) if gradient else None
