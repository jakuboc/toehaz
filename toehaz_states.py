"""State occupancy, restricted mean time, and marginal event hazards."""

from math import exp, expm1, log

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm, expm_frechet

from toehaz_future import Projection


_MAX_LOG = log(np.finfo(float).max)


def _time_moments(z, mass, end):
    """Mean alive fraction, exit fraction and stable rate sensitivities."""
    if z < 1e-3:
        # Keep the O(z) expected time after an exit and its O(z^2)
        # competing-rate derivative when the alive fraction rounds to 1.
        gone = z * (
            0.5 + z * (-1 / 6 + z * (1 / 24 + z * (-1 / 120 + z / 720)))
        )
        cross = z**2 * (-1 / 6 + z * (1 / 12 + z * (-1 / 40 + z / 180)))
        return 1 - gone, gone, gone + cross, cross
    alive = mass / z
    gone = 1 - alive
    derivative = alive - end
    return alive, gone, derivative, derivative - gone


class StateForecast(Projection):
    """Stop the path at the first declared endpoint and retain its history."""

    def __init__(self, model, row, reference=False):
        self.reference = reference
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
        if not self.reference and not self.pending:
            output = self._terminal_curve(lp, 0.0, {}, horizons, gradient)
            for h in horizons:
                yield output[h][:, 0], output[h][:, 1:]
            return
        # A Markov state records occurrence as if at zero. At an exact lag
        # this would advance an endpoint hazard too soon. Occupancy and
        # cumulative time are unaffected by the rate at that single instant.
        side = "left" if self.stat == "hazard" else "right"
        nshort = np.searchsorted(horizons, self.first_lag, side=side)
        if nshort:
            yield from self.markov_curve(lp, horizons[:nshort], gradient)
        for horizon in horizons[nshort:]:
            yield self.timed_values(lp, horizon, gradient)

    def _terminal_curve(self, lp, begin, history, horizons, gradient):
        """Integrate all remaining endpoints with the history held fixed."""
        size = len(lp) if gradient else 0
        hazard = self.stat == "hazard"
        integral = self.stat == "time"
        causes = [j for j in self.causes if j in self.hazards]
        labels = [self.label(history)]
        labels.extend(self.label(history, j) for j in causes)
        # Keep the open state first, then just the reachable absorbing
        # states. Column zero holds probabilities, followed by derivatives.
        p = np.zeros((len(labels), 1 + size))
        p[0, 0] = 1.0
        if integral:
            time = np.zeros_like(p)

        def measure(h):
            if not hazard:
                value = np.zeros((self.dimension, 1 + size))
                value[labels] = time if integral else p
                return value
            # Average endpoint density and risk set separately. The hazard
            # uses the entering rate even at a cut exactly at the horizon.
            value = np.zeros((2, 1 + size))
            value[1] = p[0]
            if self.target in causes and p[0, 0] > 0:
                codes = self.features(self.target, h, history)
                value[0] = np.exp(lp[codes].sum()) * p[0]
                if gradient:
                    value[0, 1 + codes] += value[0, 0]
            return value

        requested = set(horizons)
        result = {}
        if begin in requested:
            result[begin] = measure(begin)
        cuts = sorted(
            requested.union(self.edges(begin, max(horizons), history))
        )
        scores = np.zeros((len(causes), size))
        for lo, hi in zip(cuts, cuts[1:]):
            dt = hi - lo
            if integral:
                # Earlier exits retain their full interval in that state.
                time[1:] += dt * p[1:]
            if not causes or p[0, 0] == 0:
                if integral:
                    time[0] += dt * p[0]
            else:
                features = [
                    self.features(j, (lo + hi) / 2, history) for j in causes
                ]
                logs = np.array([lp[codes].sum() for codes in features])
                # Work on a common scale even when raw rates overflow.
                peak = logs.max()
                if peak == -np.inf:
                    weights = np.zeros_like(logs)
                    z = 0.0
                else:
                    weights = np.exp(logs - peak)
                    total = weights.sum()
                    weights /= total
                    log_z = peak + log(total) + log(dt)
                    z = exp(log_z) if log_z < _MAX_LOG else np.inf
                end = exp(-z)
                change = z * end if end else 0.0
                if gradient:
                    scores.fill(0)
                    for i, codes in enumerate(features):
                        scores[i, codes] = 1.0
                relative = (weights[:, None] * scores).sum(axis=0)
                if not hazard:
                    mass = -expm1(-z)
                    # p(open) times each endpoint's share of the total rate.
                    flow = weights[:, None] * p[0]
                    own = flow[:, :1] * scores
                    shared = flow[:, :1] * relative
                    if integral:
                        alive, gone, slope, cross = _time_moments(z, mass, end)
                        time[0] += dt * alive * p[0]
                        time[0, 1:] -= dt * slope * p[0, 0] * relative
                        time[1:] += dt * gone * flow
                        time[1:, 1:] += dt * (gone * own + cross * shared)
                    p[1:] += mass * flow
                    if z < 1e-3:
                        cross = z**2 * (
                            -0.5 + z * (1 / 3 + z * (-1 / 8 + z / 30))
                        )
                        p[1:, 1:] += mass * own + cross * shared
                    else:
                        p[1:, 1:] += mass * (own - shared) + change * shared
                survivor = p[0, 0]
                p[0] *= end
                p[0, 1:] -= change * survivor * relative
            if hi in requested:
                result[hi] = measure(hi)
        return result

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
            if not self.reference and not any(
                j in self.pending for j in eligible
            ):
                return self._terminal_curve(
                    lp, begin, history, (horizon,), gradient
                )[horizon]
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


def _survival(model, ids, lp, gradient, event, horizons):
    """Exact endpoint-free probability with a single possible intermediate."""
    from toehaz_competing import _fold
    from toehaz_future import _exp_weights
    from toehaz_policy import (
        _jump_grid,
        _lags,
        _later,
        _overlaps,
        _Rate,
        _schedule,
    )

    n, cells, p = lp.shape
    causes = model.causes
    lags = _lags(model, causes, event, horizons[-1])
    templates = [(j, {event: lag}) for lag in lags for j in causes]
    edges, pre, post, _, rows = _schedule(
        model, ids, (*causes, event), horizons, False, None, templates
    )
    knots, index, width = _jump_grid(edges, lags, rows, horizons[-1])
    before = [_Rate(lp, group, rows) for group in pre]
    after = [_Rate(lp, group, rows) for group in post]
    for i, j in enumerate(causes):
        closed = model.closed[ids, j]
        before[i].log[closed] = -np.inf
        for rate in after[i :: len(causes)]:
            rate.log[closed] = -np.inf
    exposure = [
        width * np.exp(np.take_along_axis(rate.log, index[:, None], axis=2))
        for rate in before
    ]
    jumps = exposure[-1]
    total = sum(exposure)
    initial = np.zeros((n, cells, knots.shape[1]))
    initial[..., 1:] = np.cumsum(total, axis=2)
    rates = [np.exp(rate.log) for rate in after]
    totals = [
        sum(rates[i : i + len(causes)])
        for i in range(0, len(rates), len(causes))
    ]
    f = edges.shape[1] - 1
    cache = knots.size * f * len(lags) <= 2 * 1024**2
    pieces = list(_overlaps(edges, knots, lags, n)) if cache else None

    def overlaps():
        return pieces if cache else _overlaps(edges, knots, lags, n)

    values = np.empty((n, cells, len(horizons)))
    jac = np.empty((*values.shape, p)) if gradient else None
    if gradient:
        fold = _fold(index, f, cells)
    for k, horizon in enumerate(horizons):
        # Survive without a jump, or jump at s and survive from s to h.
        # Integrate the latter directly to retain very small probabilities.
        include = knots[rows, None, 1:] <= horizon
        use = edges[rows, None, 1:] <= horizon
        no_jump = np.exp(-(total * include).sum(axis=2))
        cumulative = initial.copy()
        for b, span, length in overlaps():
            cumulative[..., span] += np.einsum(
                "bkf,bcf->bck", length[rows], totals[b] * use
            )
        left, right = _exp_weights(cumulative)
        left *= jumps * include
        right *= jumps * include
        hit = left + right
        values[..., k] = no_jump + hit.sum(axis=2)
        if not gradient:
            continue

        # A pre-jump rate affects the no-jump path and later jumps.
        # Within its own interval only the right basis enters the exposure.
        loss = (_later(hit) + right + no_jump[..., None]) * include
        slope = before[-1].pull(fold(hit - jumps * loss))
        for rate, amount in zip(before[:-1], exposure[:-1]):
            slope += rate.pull(fold(-amount * loss))
        nodes = np.zeros_like(initial)
        nodes[..., :-1] = left
        nodes[..., 1:] += right
        for b, span, length in overlaps():
            duration = np.einsum(
                "bck,bkf->bcf", nodes[..., span], length[rows]
            )
            for i in range(b * len(causes), (b + 1) * len(causes)):
                slope -= after[i].pull(rates[i] * use * duration)
        jac[..., k, :] = slope
    return values, jac


def state_batch(model, ids, lp, gradient):
    """Integrate survival directly whenever the pending structure permits."""
    ids = np.asarray(ids)
    if model.stat != "survival" or model.h.max() == 0:
        return _curves(model, ids, lp, gradient, False)
    pending = model.pending[ids]
    count = pending.sum(axis=1)
    open_endpoint = ~model.closed[np.ix_(ids, model.causes)].all(axis=1)
    direct = open_endpoint & (
        (count == 1) | ((count == 2) & (len(model.causes) == 1))
    )
    h, inverse = np.unique(model.h, return_inverse=True)
    # With all endpoints closed the risk set remains intact by definition.
    values = np.ones((*lp.shape[:2], len(model.h)))
    jac = np.zeros((*values.shape, lp.shape[2])) if gradient else None
    for pattern in np.unique(pending[direct], axis=0):
        rows = np.flatnonzero(direct & (pending == pattern).all(axis=1))
        events = np.flatnonzero(pattern)
        if len(events) == 1:
            v, g = _survival(
                model, ids[rows], lp[rows], gradient, events[0], h
            )
        else:
            from toehaz_ordered import ordered_events

            v, g = ordered_events(
                model,
                ids[rows],
                lp[rows],
                h,
                gradient,
                events,
                False,
                survival=True,
            )
        values[rows] = v[:, :, inverse]
        if gradient:
            jac[rows] = g[:, :, inverse]
    rows = np.flatnonzero(open_endpoint & ~direct)
    if len(rows):
        v, g = _curves(model, ids[rows], lp[rows], gradient, False)
        values[rows] = v
        if gradient:
            jac[rows] = g
    return values, jac


def reference_state_batch(model, ids, lp, gradient):
    """General scalar solver retained for numerical checks."""
    return _curves(model, ids, lp, gradient, True)


def _curves(model, ids, lp, gradient, reference):
    results = []
    jacobians = []
    for row, predictors in zip(ids, lp):
        projection = StateForecast(model, row, reference)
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
