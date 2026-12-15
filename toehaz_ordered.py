"""Cumulative risk and survival with two potential intermediate events."""

from functools import lru_cache
from math import factorial

import numpy as np

from toehaz_future import _exp_weights, _rare_weights
from toehaz_policy import (
    _competing,
    _edges,
    _lags,
    _later,
    _one_event,
    _Rate,
    _schedule,
)


@lru_cache(maxsize=None)
def _gauss(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def _error_bound(order, z):
    """Relative Gauss error for a positive quadratic times an exponential.

    On a unit panel at fixed fractional position in the inner interval,
    each endpoint weight multiplies two nonnegative affine functions.
    With Bernstein coefficients scaled to maximum one, their product has
    derivatives bounded by 2 and 4. The integral is at least
    exp(-1)/(3*(1+z)**3) after removing the smaller endpoint exponent.
    Apply the Gauss-Legendre remainder to the product with exp(-z*t).
    """
    k = 2 * order
    factor = factorial(order) ** 4 / ((k + 1) * factorial(k) ** 3)
    derivative = z ** (k - 2) * (z * z + 2 * k * z + 2 * k * (k - 1))
    return 3 * np.e * (1 + z) ** 3 * factor * derivative


def _rule(slope):
    # The slope bound controls each positive term separately, including
    # the endpoint weights needed for the score, before taking differences.
    if slope <= 24:
        for order in range(3, 24):
            if _error_bound(order, slope) <= 2e-13:
                break
        nodes, weights = _gauss(order)
        for t, w in zip(nodes, weights):
            yield 1 - t, t, w
        return

    # Refine from both ends for steep slopes, keeping the smaller
    # barycentric coordinate accurate even at sub-ulp distances. A panel
    # of width <= 0.4 times its distance from the nearer endpoint either
    # has exponent change <= 24 or lies past 60 e-folds of decay. The
    # latter tail is negligible even for a quadratic vanishing at that end.
    nodes, weights = _gauss(22)
    lo = 0.0
    while lo < 0.5:
        hi = min(0.5, lo + max(24 / slope, 0.4 * lo))
        for t, w in zip(lo + (hi - lo) * nodes, (hi - lo) * weights):
            yield 1 - t, t, w
            yield t, 1 - t, w
        lo = hi


def _moments(exponent, widths):
    """Integrate both endpoint bases for the first and second jump times.

    Arrays have axes (panel, type, first-time endpoint, second-time knot).
    The inner exponential integral is exact. Only the outer time uses
    quadrature. Its maximum exponent slope occurs at an inner endpoint.
    """
    low, high = exponent[:, :, 0], exponent[:, :, 1]
    slope = np.max(np.abs(high - low))
    if not np.isfinite(slope):
        raise ValueError("Nonfinite cumulative hazard in ordered forecast.")
    left = np.zeros_like(low[..., :-1])
    right = np.zeros_like(left)
    later_left = np.zeros_like(left)
    later_right = np.zeros_like(left)
    for start, t, weight in _rule(slope):
        w = weight * (start * widths[:, 0] + t * widths[:, 1])
        weight_l, weight_r = _exp_weights(start * low + t * high)
        weight_l *= w[:, None]
        weight_r *= w[:, None]
        left += start * weight_l
        right += start * weight_r
        later_left += t * weight_l
        later_right += t * weight_r
    return (
        np.stack((left, later_left), axis=2),
        np.stack((right, later_right), axis=2),
    )


def _rare_incidence(a, post, widths, hit, final):
    # A rare target needs its own incidence integral. Keep the survivor
    # weights for the post-jump rate scores. Restrict the series calculation
    # to the affected intervals and types, using the pre-jump slope bound
    # even if it is cancelled by an opposite post-jump slope.
    peak = np.maximum(post[..., 1:], post[..., :-1]).max(axis=2)
    i, c, k = np.nonzero((peak > 0) & (peak < 1e-5))
    if not len(i):
        return
    knots = k[:, None] + np.arange(2)
    row, cell = i[:, None], c[:, None]
    lo = a[row, cell, 0, knots]
    hi = a[row, cell, 1, knots]
    h0 = post[row, cell, 0, knots]
    h1 = post[row, cell, 1, knots]
    w0, w1 = widths[i, :, k].T
    mass = np.zeros((2, len(i)))
    right = np.zeros_like(mass)
    for start, t, w in _rule(np.max(np.abs(hi - lo))):
        pre = start * lo + t * hi
        post_at_node = start * h0 + t * h1
        weight_l, weight_r = _rare_weights(
            pre[:, 0], pre[:, 1], post_at_node[:, 0], post_at_node[:, 1]
        )
        weight = w * (start * w0 + t * w1)
        basis = np.stack((start * weight, t * weight))
        mass += basis * (weight_l + weight_r)
        right += basis * weight_r
    hit[i, c, :, k] = mass.T
    final[i, c, :, k] = right.T


def _bands(times, cuts):
    """Find the fixed band of each time, independently for each row."""
    out = np.zeros(times.shape, dtype=np.intp)
    for boundary in cuts[:, 1:-1].T:
        out += times >= boundary[:, None]
    return out


def _inner_grid(fixed, moving, s):
    """Inner jump knots evaluated at both ends of a first-time panel."""
    # The first-time splits guarantee a common ordering inside the
    # panel. Clipping and sorting at either end also handles coincidences.
    grid = np.concatenate(
        (
            np.maximum(fixed[:, None], s[..., None]),
            np.minimum(s[..., None] + moving, fixed[:, None, -1:]),
        ),
        axis=2,
    )
    grid.sort(axis=2)
    positive = (np.diff(grid, axis=2) > 0).any(axis=1)
    sizes = positive.sum(axis=1)
    time = np.broadcast_to(
        fixed[:, None, -1:], (len(fixed), 2, 1 + sizes.max())
    ).copy()
    keep = np.arange(time.shape[-1]) < sizes[:, None]
    time.transpose(0, 2, 1)[keep] = grid[..., :-1].transpose(0, 2, 1)[positive]
    return time


def _lengths(grid, lags):
    """Time at each post-second-jump rate, conditional on its jump knot."""
    jump = grid[..., :, None]
    for k, lag in enumerate(lags):
        start = np.maximum(grid[..., None, :-1], jump + lag)
        stop = grid[..., None, 1:]
        if k + 1 < len(lags):
            stop = np.minimum(stop, jump + lags[k + 1])
        yield np.maximum(0, stop - start)


def _product(left, right):
    """Apply a batch of exposure matrices or their transposes."""
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            result = left @ right
    except FloatingPointError:
        # Some BLAS implementations flag finite products. Verify by
        # recomputing the contraction without BLAS.
        result = np.einsum("...ik,...kj->...ij", left, right, optimize=False)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite exposure product in ordered forecast.")
    return result


def _collect(values, index, size):
    return np.bincount(index.ravel(), values.ravel(), minlength=size)


class _Ordered:
    """Integrate a first jump that leaves the second event possible."""

    def __init__(self, schedule, lp, horizons, first_lags, last_lags):
        edges, pre, post, _, rows = schedule
        self.n, self.cells, self.p = lp.shape
        self.horizons = horizons
        self.edges = edges[rows]
        self.f = self.edges.shape[1] - 1
        self.initial = [_Rate(lp, group, rows) for group in pre]
        self.rates = [np.exp(r.log) for r in self.initial]
        self.total = sum(self.rates)
        time = np.diff(self.edges, axis=1)
        self.prefix = np.zeros_like(self.total)
        self.prefix[..., 1:] = np.cumsum(
            self.total[..., :-1] * time[:, None, :-1], axis=2
        )

        # A first jump at s moves cuts to s+c. A jump at u moves its
        # own cuts to u+e. The inner knots are f-e and s+c-e for fixed
        # boundaries f (including every horizon), with u >= s.
        self.first_lags = first_lags
        self.last_lags = last_lags
        self.fixed = _edges([edges - e for e in last_lags], horizons[-1])
        offsets = first_lags[:, None] - last_lags
        self.moving = np.unique(offsets[offsets >= 0])
        panels = _edges(
            [self.fixed - offset for offset in self.moving], horizons[-1]
        )
        self.fixed = self.fixed[rows]
        self.panels = panels[rows]

        # Each bank is indexed by the first jump's lag and the original
        # fixed interval. It is shared by all outer quadrature nodes.
        m = len(first_lags)
        self.bank = [
            _Rate(lp, np.concatenate(post[k : k + m], axis=1), rows)
            for k in range(0, len(post), m)
        ]
        self.lookup = [np.exp(bank.log) for bank in self.bank]

    def _chunks(self):
        row, k = np.nonzero(np.diff(self.panels, axis=1) > 0)
        # Keep panels with similar start times together. Each horizon
        # then needs only a prefix of the panels and of their inner knots.
        order = np.argsort(self.panels[row, k] + self.panels[row, k + 1])
        row, k = row[order], k[order]
        # Bound the inner exposure and derivative workspaces.
        knots = self.fixed.shape[1] + len(self.moving)
        per_panel = knots * (knots * len(self.last_lags) + self.cells * 16)
        chunk = max(1, 2**20 // per_panel)
        for start in range(0, len(row), chunk):
            sl = slice(start, start + chunk)
            ids = row[sl]
            j = k[sl]
            yield ids, self.panels[ids[:, None], j[:, None] + np.arange(2)]

    def integrate(self, gradient, survival=False):
        n, c, f = self.n, self.cells, self.f
        count = len(self.horizons)
        result = np.zeros((n, c, count))
        if gradient:
            density = np.zeros((count, n, c, f))
            partial = np.zeros_like(density)
            bank_score = [
                np.zeros((count, *rates.shape)) for rates in self.lookup
            ]

        for rows, s in self._chunks():
            edges = self.edges[rows]
            mid = s.mean(axis=1)
            column = _bands(mid[:, None], edges)
            start = edges[np.arange(len(rows)), column[:, 0]]
            r = rows[:, None]
            cell = np.arange(c)[None, :]
            ix = (r, cell, column)
            at = (
                self.prefix[ix][..., None]
                + self.total[ix][..., None] * (s - start[:, None])[:, None]
            )
            factor = self.rates[2][ix] * (s[:, 1] - s[:, 0])[:, None]

            # Resolve the feature indices once at a point in the interior
            # of each interval. Widths and cumulative hazards are affine
            # in s and are needed only at its two panel endpoints.
            grid = _inner_grid(self.fixed[rows], self.moving, s)
            widths = np.diff(grid, axis=2)
            center = grid.mean(axis=1)
            t = (center[:, :-1] + center[:, 1:]) / 2
            fixed_band = _bands(t, edges)
            lag_band = np.searchsorted(
                self.first_lags[1:], t - mid[:, None], side="right"
            )
            state = fixed_band + f * lag_band
            y = [
                rate[r[:, :, None], cell[:, :, None], state[:, None]]
                for rate in self.lookup
            ]
            pre = np.empty((len(rows), c, 2, grid.shape[-1]))
            pre[..., 0] = at
            pre[..., 1:] = at[..., None] + np.cumsum(
                (y[0] + y[1])[:, :, None] * widths[:, None], axis=3
            )
            if not survival:
                left, right = _moments(pre, widths)
                mass = left + right
            exposure = list(_lengths(grid, self.last_lags))
            unit = r * c + cell
            if gradient:
                pre_bins = unit * f + column
                bins = (
                    unit[..., None] * self.lookup[0].shape[-1] + state[:, None]
                )

            for j, horizon in enumerate(self.horizons):
                m = np.searchsorted(mid, horizon)
                if m == 0:
                    continue
                # Every horizon is a fixed knot. At a coincidence,
                # (h - lag) + lag can exceed h by an ulp. Classify the
                # interior to avoid losing the entire preceding interval.
                included = t[:m] < horizon
                end_index = included.sum(axis=1)
                k = end_index.max()
                if not k:
                    continue
                use = included[:, None, :k]
                w = widths[:m, :, :k]
                a = pre[:m, :, :, : k + 1]
                lengths = [x[:m, :, : k + 1, :k] for x in exposure]
                rates = [x[:m, :, :k] * use for x in y[2:]]
                post = np.zeros_like(a)
                for rate, length in zip(rates, lengths):
                    combined = _product(rate[:, None], length.swapaxes(2, 3))
                    post += combined.swapaxes(1, 2)
                alive_l, alive_r = _moments(a + post, w)
                d, x = (z[:m, :, :k] for z in y[:2])
                active = factor[:m, :, None] * use
                if survival:
                    # After the first jump, either the second occurs
                    # and the target stays absent, or neither occurs
                    # through h. The latter exponent is affine in the
                    # first jump time and needs no quadrature.
                    endpoint = np.take_along_axis(
                        a, end_index[:, None, None, None], axis=3
                    )[..., 0]
                    stay = factor[:m, :, None] * np.concatenate(
                        _exp_weights(endpoint), axis=2
                    )
                    hit = alive_l + alive_r
                    final = alive_r
                    direct = 0.0
                else:
                    base = mass[:m, :, :, :k]
                    end = right[:m, :, :, :k]
                    hit, final = base - (alive_l + alive_r), end - alive_r
                    _rare_incidence(a, post, w, hit, final)
                    direct = (active * d)[:, :, None] * base
                indirect = (active * x)[:, :, None] * hit
                pieces = direct + indirect
                totals = pieces.sum(axis=3)
                if survival:
                    totals += stay
                current = totals.sum(axis=2)
                result[..., j] += _collect(current, unit[:m], n * c).reshape(
                    n, c
                )
                if not gradient:
                    continue

                # Pull the first jump density and survival back to the
                # fixed grid. Earlier intervals are handled after summing
                # all the panels in the same fixed interval.
                density[j].ravel()[:] += _collect(
                    current, pre_bins[:m], n * c * f
                )
                own = (totals * (s[:m] - start[:m, None])[:, None]).sum(axis=2)
                partial[j].ravel()[:] += _collect(own, pre_bins[:m], n * c * f)

                def add(idx, score):
                    target = bank_score[idx][j]
                    target.ravel()[:] += _collect(
                        score, bins[:m, :, :k], target.size
                    )

                # Inside an interval only its right basis weight enters
                # second-jump survival. Later intervals use its full width.
                within = (active * x)[:, :, None] * final
                if survival:
                    within += stay[..., None] * use[:, :, None]
                    target_score = 0.0
                else:
                    within += (active * d)[:, :, None] * end
                    target_score = direct.sum(axis=2)
                loss = (w[:, None] * (_later(pieces) + within)).sum(axis=2)
                add(0, target_score - d * loss)
                add(1, indirect.sum(axis=2) - x * loss)
                if survival:
                    active = -active
                nodes = np.zeros_like(a)
                nodes[..., :-1] = (active * x)[:, :, None] * alive_l
                nodes[..., 1:] += (active * x)[:, :, None] * alive_r
                for idx, (rate, length) in enumerate(zip(rates, lengths), 2):
                    score = _product(nodes.swapaxes(1, 2), length).sum(axis=1)
                    add(idx, rate * score)

        if not gradient:
            return result, None
        jac = np.zeros((*result.shape, self.p))
        for j in range(count):
            loss = partial[j] + np.diff(self.edges)[:, None] * _later(
                density[j]
            )
            for k, rate in enumerate(self.initial):
                slope = -loss * self.rates[k]
                if k == 2:
                    slope += density[j]
                jac[..., j, :] += rate.pull(slope)
            for rate, score in zip(self.bank, bank_score):
                jac[..., j, :] += rate.pull(score[j])
        return result, jac


def _no_jump(schedule, lp, horizons, gradient):
    """Probability and score of reaching each horizon without any jump."""
    edges, pre, _, _, rows = schedule
    rates = [_Rate(lp, group, rows) for group in pre]
    widths = np.diff(edges)[rows, None]
    exposure = [np.exp(rate.log) * widths for rate in rates]
    total = sum(exposure)
    n, cells, p = lp.shape
    value = np.empty((n, cells, len(horizons)))
    jac = np.zeros((*value.shape, p)) if gradient else None
    for j, horizon in enumerate(horizons):
        use = edges[rows, None, 1:] <= horizon
        value[..., j] = np.exp(-(total * use).sum(axis=2))
        if gradient:
            scale = -value[..., j, None] * use
            for rate, amount in zip(rates, exposure):
                jac[..., j, :] += rate.pull(scale * amount)
    return value, jac


def ordered_events(
    model, ids, lp, horizons, gradient, events, force, *, survival=False
):
    """Integrate both event orders and the direct target exactly once."""
    target = model.causes[0]
    a, b = events
    hazards = (target, a, b)
    templates = []
    single = []
    double = []
    # One shared fixed grid for both orders. If the first jump closes the
    # second event, only the target can occur after that first jump.
    for first, last in ((a, b), (b, a)):
        start = len(templates)
        if first in model.blockers.get(last, ()):
            lags = _lags(model, (target,), first, horizons[-1])
            templates.extend((target, {first: lag}) for lag in lags)
            single.append((first, last, lags, slice(start, len(templates))))
        else:
            u = _lags(model, (target, last), first, horizons[-1])
            v = _lags(model, (target,), last, horizons[-1])
            templates.extend(
                (j, {first: lag}) for j in (target, last) for lag in u
            )
            templates.extend(
                (target, {first: x, last: y}) for y in v for x in u
            )
            double.append((first, last, u, v, slice(start, len(templates))))

    schedule = _schedule(model, ids, hazards, horizons, force, None, templates)
    pre = dict(zip(hazards, schedule.pre))
    # A single-jump integral can include the direct path for free. When
    # both jumps remain possible in either order, use a separate race
    # among the target and both intermediates up to the first occurrence.
    results = []
    if survival:
        results.append(_no_jump(schedule, lp, horizons, gradient))
    elif not single:
        closed = model.closed[np.ix_(ids, hazards)]
        results.append(_competing(schedule, lp, closed, horizons, gradient))
    for first, last, lags, span in single:
        path = schedule._replace(
            pre=(pre[target], pre[first], pre[last]),
            post=schedule.post[span],
            lags=lags,
        )
        result, _ = _one_event(
            path,
            lp,
            horizons,
            gradient,
            False,
            direct=not results,
            survival=survival,
        )
        results.append(result)
    for first, last, u, v, span in double:
        path = schedule._replace(
            pre=(pre[target], pre[last], pre[first]), post=schedule.post[span]
        )
        branch = _Ordered(path, lp, horizons, u, v)
        results.append(branch.integrate(gradient, survival))

    risk, slope = results[0]
    for extra, derivative in results[1:]:
        risk += extra
        if gradient:
            slope += derivative
    return risk, slope
