"""Shared event schedules and batched integration for cumulative risks."""

from typing import NamedTuple

import numpy as np


# Beyond this exposure both survival and exposure times survival are
# smaller than the smallest representable subnormal double.
_LOG_EXTINCTION = np.log(-2 * np.log(np.finfo(float).tiny))


class Schedule(NamedTuple):
    edges: np.ndarray
    pre: tuple
    post: tuple
    lags: np.ndarray
    rows: np.ndarray


def _edges(boundaries, limit):
    """Sort and compact each schedule, padding only at the last horizon."""
    times = np.clip(np.column_stack(boundaries), 0.0, limit)
    times.sort(axis=1)
    change = np.diff(times, axis=1) > 0
    size = change.sum(axis=1)
    result = np.full((len(times), 1 + size.max()), float(limit))
    result[np.arange(result.shape[1]) < size[:, None]] = times[:, :-1][change]
    return result


def _schedule(model, ids, hazards, horizons, force, event, templates=None):
    """Resolve the fixed clocks once, independently of rates and latent type."""
    land = model.L[ids]
    origin = model.O[ids]
    # None denotes an external trigger or a fixed stop, so absence of a
    # policy must not match that source on an ordinary forecast.
    policy = -1 if model.policy is None else model.policy
    clocks = []
    anchors = [land, origin]
    for j in hazards:
        triggers = []
        for r, (source, starts, stops, cuts, codes) in enumerate(
            model.triggers[j]
        ):
            stopper = model.stop_sources[j][r]
            start = starts[ids]
            if source is not None:
                # A future modeled date is never a scheduled covariate.
                start = np.where(model.observed[ids, source], start, np.inf)
            stop = stops[ids]
            if stopper is not None:
                stop = np.where(model.observed[ids, stopper], stop, np.inf)
            if source == policy:
                start = np.full_like(land, 0.0 if force else np.inf)
            if stopper == policy and force:
                stop = land
            anchors.extend((start, stop))
            triggers.append((source, stopper, cuts, codes, start, stop))
        clocks.append(triggers)

    # Deduplicate geometry only. Keep the posterior and linear predictors
    # at their original spell indices, even on identical calendar schedules.
    keys = np.column_stack(anchors)
    key = np.dtype((np.void, keys.shape[1] * keys.itemsize))
    _, first, rows = np.unique(
        keys.view(key).ravel(), return_index=True, return_inverse=True
    )
    land = land[first, None]
    origin = origin[first, None]
    bounds = [
        np.zeros_like(land),
        np.broadcast_to(horizons, (len(first), len(horizons))),
    ]
    blocks = []
    lags = np.array([0.0])
    for j, triggers in zip(hazards, clocks):
        fixed = []
        for (cuts, codes), offset in (
            (model.duration[j], 0.0),
            (model.calendar[j], origin),
        ):
            if len(cuts):
                dates = (cuts - offset) - land
                bounds.append(dates)
                fixed.append((dates, codes))
        shifts = []
        for source, stopper, cuts, codes, start, stop in triggers:
            until = stop[first, None] - land
            dates = start[first, None] + cuts
            if source != policy:
                dates = dates - land
            if j == hazards[0] and event is not None and source == event:
                lags = cuts[cuts < horizons[-1]]
            bounds.extend((dates, until))
            shifts.append((source, stopper, dates, until, codes))
        blocks.append((fixed, shifts))

    edges = _edges(bounds, horizons[-1])
    at = edges[:, :-1]

    def band(dates, codes):
        index = np.zeros(at.shape, dtype=np.int32)
        for date in dates.T:
            index += at >= date[:, None]
        return np.asarray(codes, dtype=np.int32)[index]

    def features(j, fixed, shifts, after):
        # A template names the jumps that have occurred and the elapsed
        # time on each jump's own clock. Stops precede overlap checks.
        columns = list(fixed)
        active = []
        for source, stopper, current, on, codes, cuts in shifts:
            if stopper in after:
                current = np.zeros_like(current)
            elif source in after:
                k = np.searchsorted(cuts, after[source], side="right")
                current = np.where(on, codes[k], 0)
            active.append(current)
            columns.append(current)
        if model.pairs[j]:
            a, b = model.pairs[j]
            joint = model.code[f"postjoint{j + 1}"]
            columns.append(
                np.where((active[a] != 0) & (active[b] != 0), joint, 0)
            )
        return np.stack(columns, axis=-1)

    if templates is None:
        templates = []
        if event is not None:
            templates = [(hazards[0], {event: lag}) for lag in lags]
    pre = []
    post = [None] * len(templates)
    for j, (fixed, triggers) in zip(hazards, blocks):
        columns = [np.full(at.shape, model.baseline[j], dtype=np.int32)]
        columns.extend(band(dates, codes) for dates, codes in fixed)
        shifts = []
        for r, (source, stopper, dates, stop, codes) in enumerate(triggers):
            on = at < stop
            current = np.where(on, band(dates, codes), 0)
            cuts = model.triggers[j][r][3]
            shifts.append((source, stopper, current, on, codes, cuts))
        pre.append(features(j, columns, shifts, {}))
        for k, (hazard, after) in enumerate(templates):
            if j == hazard:
                post[k] = features(j, columns, shifts, after)
    return Schedule(edges, tuple(pre), tuple(post), lags, rows.ravel())


class _Rate:
    """Gather log rates and scatter their adjoints through the same codes."""

    def __init__(self, lp, features, rows):
        self.features = features[rows]
        self.shape = n, cells, p = lp.shape
        self.log = np.zeros((n, cells, features.shape[1]))
        offset = np.arange(n * cells).reshape(n, cells, 1) * p
        for code in self.features.transpose(2, 0, 1):
            # Code zero is the constant zero column in forecast_parameters.
            self.log += np.take(lp, offset + code[:, None])

    def pull(self, score, bins=None, count=1):
        n, cells, p = self.shape
        shape = self.shape
        if bins is None:
            bins = np.arange(n * cells).reshape(n, cells, 1)
        else:
            shape = (n, cells, count, p)
        index = bins[..., None] * p + self.features[:, None]
        weights = np.broadcast_to(score[..., None], index.shape)
        result = np.bincount(
            index.ravel(), weights.ravel(), minlength=n * cells * count * p
        ).reshape(shape)
        result[..., 0] = 0.0
        return result


def _score_map(rate):
    """Reuse the active log-rate coefficients across forecast horizons."""
    n, cells, p = rate.shape
    offset = np.arange(n * cells).reshape(n, cells, 1, 1) * p
    labels = offset + rate.features[:, None]
    # Code zero is a constant. Each nonzero term takes the score of its
    # own rate segment, including repeated uses of the same coefficient.
    active = np.broadcast_to(rate.features[:, None] != 0, labels.shape)
    term = np.flatnonzero(active)
    bins = labels.ravel()[term]
    source = term // labels.shape[-1]

    def pull(score):
        return np.bincount(
            bins, score.ravel()[source], minlength=n * cells * p
        ).reshape(rate.shape)

    return pull


def _score_maps(rates, cells, count):
    # Bound stored indices on unusually dense calendars or many types.
    if count == 1 or cells * sum(r.features.size for r in rates) > 2**20:
        return [r.pull for r in rates]
    return [_score_map(r) for r in rates]


def _later(values):
    """Sum strictly later interval contributions without subtracting tails."""
    result = np.zeros_like(values)
    result[..., -2::-1] = np.cumsum(values[..., :0:-1], axis=-1)
    return result


def _competing(schedule, lp, closed, horizons, gradient):
    """Accumulate incidence with one open state and any number of causes."""
    edges, codes, _, _, rows = schedule
    target, *others = [_Rate(lp, group, rows) for group in codes]
    end = edges[rows, 1:]
    width = np.diff(edges, axis=1)[rows, None]
    # Assign each interval to the first requested horizon that includes it.
    # This permits a single pass even for a long list of horizons.
    n, cells, p = lp.shape
    count = len(horizons)
    group = np.searchsorted(horizons, end)
    offset = np.arange(n * cells).reshape(n, cells, 1) * count
    bins = offset + group[:, None]

    def by_horizon(values):
        return np.bincount(
            bins.ravel(), values.ravel(), minlength=n * cells * count
        ).reshape(n, cells, count)

    # A sole endpoint needs only its integrated hazard.
    if not others:
        with np.errstate(divide="ignore", under="ignore"):
            z = np.exp(np.minimum(target.log + np.log(width), _LOG_EXTINCTION))
        total = np.cumsum(by_horizon(z), axis=2)
        jac = None
        if gradient:
            jac = target.pull(z, bins, count).cumsum(axis=2)
            jac *= np.exp(-total[..., None])
        return -np.expm1(-total), jac

    # Softmax shares avoid forming unbounded rates. Beyond the range of
    # double survival, both exp(-z) and z exp(-z) round to zero.
    for j, competitor in enumerate(others, 1):
        competitor.log[closed[:, j]] = -np.inf
    rates = [target, *others]
    peak = np.maximum.reduce([r.log for r in rates])
    peak = np.where(np.isneginf(peak), 0.0, peak)
    with np.errstate(divide="ignore", under="ignore"):
        shares = [np.exp(r.log - peak) for r in rates]
        total = sum(shares)
        z = np.exp(
            np.minimum(peak + np.log(width) + np.log(total), _LOG_EXTINCTION)
        )
        for share in shares:
            np.divide(share, total, out=share, where=total > 0)

    # mass = z phi(z), curvature = z^2 phi'(z). The series retains the
    # small competing-rate derivative when mass rounds to z.
    mass = -np.expm1(-z)
    survival = np.ones_like(z)
    survival[..., 1:] = np.exp(-np.cumsum(z[..., :-1], axis=2))
    base = survival * shares[0]
    incidence = base * mass
    increments = by_horizon(incidence)
    risk = np.cumsum(increments, axis=2)
    if not gradient:
        return risk, None

    endpoint = z * np.exp(-z)
    curvature = endpoint - mass
    small = z < 1e-3
    x = z[small]
    curvature[small] = x**2 * (-0.5 + x * (1 / 3 + x * (-1 / 8 + x / 30)))
    direct = base * (mass * sum(shares[1:]) + endpoint * shares[0])
    cross = base * curvature

    # A log rate reduces all later contributions through survival. Within
    # a horizon block, accumulate its tail without subtracting nearly equal
    # cumulative risks. Across blocks, carry the log survival derivative.
    tail = np.zeros_like(incidence)
    for i in range(end.shape[1] - 2, -1, -1):
        same = group[:, i] == group[:, i + 1]
        tail[..., i] = same[:, None] * (
            incidence[..., i + 1] + tail[..., i + 1]
        )
    loss = z * tail
    jac = target.pull(direct - loss * shares[0], bins, count)
    for rate, share in zip(others, shares[1:]):
        jac += rate.pull(share * (cross - loss), bins, count)
    if count > 1:
        exposure = sum(
            rate.pull(z * share, bins, count)
            for rate, share in zip(rates, shares)
        )
        jac[..., 1:, :] -= (
            exposure[..., :-1, :].cumsum(axis=2) * increments[..., 1:, None]
        )
        np.cumsum(jac, axis=2, out=jac)
    return risk, jac


def _lags(model, hazards, event, horizon):
    """Collect all reachable shifts on the same modeled clock."""
    clocks = [
        cuts[cuts < horizon]
        for j in hazards
        for source, _, _, cuts, _ in model.triggers[j]
        if source == event
    ]
    return np.unique(np.concatenate([np.zeros(1), *clocks]))


def _jump_grid(edges, lags, rows, limit):
    """Split jump times at all crossings with a fixed cut or horizon."""
    knots = _edges([edges - lag for lag in lags], limit)
    index = np.zeros_like(knots[:, :-1], dtype=np.intp)
    for cut in edges[:, 1:-1].T:
        index += knots[:, :-1] >= cut[:, None]
    return knots, index[rows], np.diff(knots, axis=1)[rows, None]


def _overlaps(edges, knots, lags, n):
    """Band exposures by jump knot and fixed interval, in bounded tiles."""
    # A knot can move a lag boundary through a fixed interval. Between
    # successive knots every exposure is affine in the jump time.
    size = max(1, (1024**2) // (n * edges.shape[1]))
    for k, lag in enumerate(lags):
        for start in range(0, knots.shape[1], size):
            span = slice(start, start + size)
            jump = knots[:, span, None]
            left = np.maximum(edges[:, None, :-1], jump + lag)
            right = edges[:, None, 1:]
            if k + 1 < len(lags):
                right = np.minimum(right, jump + lags[k + 1])
            yield k, span, np.maximum(right - left, 0.0)


def _one_event(
    schedule, lp, horizons, gradient, split, *, direct=True, survival=False
):
    """Integrate a first jump and subsequent incidence or survival."""
    from toehaz_future import _exp_weights, _small_target_weights

    edges, pre, post, lags, rows = schedule
    n, cells, p = lp.shape
    f = edges.shape[1] - 1
    knots, index, width = _jump_grid(edges, lags, rows, horizons[-1])
    index = index[:, None]
    # Additional pre-jump rates remove probability from this branch.
    # Their own first-jump paths are integrated separately.
    initial = [_Rate(lp, group, rows) for group in pre]
    target, jump = initial[:2]
    d, x, *other = [
        np.exp(np.take_along_axis(rate.log, index, axis=2)) for rate in initial
    ]
    after = [_Rate(lp, group, rows) for group in post]
    rates = [np.exp(rate.log) for rate in after]
    a = np.zeros((n, cells, knots.shape[1]))
    total_rate = d + x
    for extra in other:
        total_rate += extra
    a[..., 1:] = np.cumsum(total_rate * width, axis=2)
    if not survival:
        left, right = _exp_weights(a)
        # In a race between mutually exclusive intermediates only one
        # branch counts a direct target. Its hazard affects both branches.
        target_mass = width * d if direct else 0.0
        before = target_mass * (left + right)

    # Reuse the same geometry for both the integral and its adjoint.
    # Limit temporary storage even for dense custom calendar grids.
    cache = knots.size * f * len(lags) <= 2 * 1024**2
    pieces = list(_overlaps(edges, knots, lags, n)) if cache else None

    def overlaps():
        return pieces if cache else _overlaps(edges, knots, lags, n)

    if gradient:
        bins = (np.arange(n * cells).reshape(n, cells, 1) * f + index).ravel()

        def fold(score):
            return np.bincount(
                bins, score.ravel(), minlength=n * cells * f
            ).reshape(n, cells, f)

    risk = np.empty((n, cells, len(horizons)))
    jac = np.empty((*risk.shape, p)) if gradient else None
    if split:
        early = np.empty_like(risk)
        dearly = np.empty_like(jac) if gradient else None
    for k, horizon in enumerate(horizons):
        use = edges[rows, None, 1:] <= horizon
        include = knots[rows, None, 1:] <= horizon
        active = [r * use for r in rates]
        # H(s,h) is the post-jump cumulative hazard through h. Truncation
        # at a horizon selects whole fixed intervals by construction.
        h = np.zeros_like(a)
        for b, span, lengths in overlaps():
            h[..., span] += np.einsum("bkf,bcf->bck", lengths[rows], active[b])
        alive_l, alive_r = _exp_weights(a + h)
        if survival:
            # Paths with no first jump are accounted for separately.
            hit_l, hit_r = alive_l, alive_r
            first = 0.0
        else:
            hit_l = left - alive_l
            hit_r = right - alive_r
            _small_target_weights(a, h, hit_l, hit_r)
            first = before * include
        jump_mass = x * width * include
        second = jump_mass * (hit_l + hit_r)
        total = first + second
        risk[..., k] = total.sum(axis=2)
        if split:
            early[..., k] = first.sum(axis=2)
        if not gradient:
            continue

        # A pre-jump rate affects all later survival, and only the
        # right-endpoint basis within its own interval.
        own = 0.0 if survival else target_mass * right * include
        loss = width * (_later(total) + own + jump_mass * hit_r)
        slope = target.pull(fold(first - d * loss))
        slope += jump.pull(fold(second - x * loss))
        for rate, intensity in zip(initial[2:], other):
            slope += rate.pull(fold(-intensity * loss))
        if survival:
            jump_mass = -jump_mass
        node = np.zeros_like(a)
        node[..., :-1] = jump_mass * alive_l
        node[..., 1:] += jump_mass * alive_r
        for b, span, lengths in overlaps():
            exposure = np.einsum(
                "bck,bkf->bcf", node[..., span], lengths[rows]
            )
            slope += after[b].pull(active[b] * exposure)
        jac[..., k, :] = slope
        if split:
            loss = width * (_later(first) + own)
            dearly[..., k, :] = target.pull(fold(first - d * loss))
            dearly[..., k, :] += jump.pull(fold(-x * loss))
    return (risk, jac), (early, dearly) if split else None


def policy_batch(model, ids, lp, gradient, force, split=False):
    """Dispatch by open events for an ordinary forecast or a policy arm."""
    from toehaz_future import reference_batch

    ids = np.asarray(ids)
    horizons, inverse = np.unique(model.h, return_inverse=True)
    shape = (len(ids), lp.shape[1], len(model.h))
    risk = np.zeros(shape)
    jac = np.zeros((*shape, lp.shape[2])) if gradient else None
    if split:
        before = np.zeros_like(risk)
        dbefore = np.zeros_like(jac) if gradient else None
    pending = model.pending[ids].copy()
    if force:
        for j, blockers in model.blockers.items():
            if model.policy in blockers:
                pending[:, j] = False
    count = pending.sum(axis=1)
    target = model.causes[0]
    open_target = ~model.closed[ids, target] & (horizons[-1] > 0)

    def store(index, result, values=risk, slopes=jac):
        estimates, derivatives = result
        values[index] = estimates[:, :, inverse]
        if gradient:
            slopes[index] = derivatives[:, :, inverse]

    fixed = np.flatnonzero(open_target & (count == 0))
    if len(fixed):
        roster = ids[fixed]
        schedule = _schedule(
            model, roster, model.causes, horizons, force, None
        )
        closed = model.closed[np.ix_(roster, model.causes)]
        result = _competing(schedule, lp[fixed], closed, horizons, gradient)
        store(fixed, result)
        if split:
            # Previously observed events include known entry states.
            early = fixed[~model.observed[roster, model.decompose]]
            before[early] = risk[early]
            if gradient:
                dbefore[early] = jac[early]

    single = open_target & (count == 1) & (len(model.causes) == 1)
    if single.any():
        for event in np.flatnonzero(pending[single].any(axis=0)):
            index = np.flatnonzero(single & pending[:, event])
            schedule = _schedule(
                model, ids[index], (target, event), horizons, force, event
            )
            result, early = _one_event(
                schedule, lp[index], horizons, gradient, split
            )
            store(index, result)
            if split:
                store(index, early, before, dbefore)

    remaining = open_target & (count > 0) & ~single
    if not split and remaining.any():
        # Keep distinct risk sets separate, even when spells share a batch.
        for pattern in np.unique(pending[remaining], axis=0):
            events = np.flatnonzero(pattern)
            index = np.flatnonzero(
                remaining & (pending == pattern).all(axis=1)
            )
            if len(events) == 1:
                from toehaz_competing import competing_event

                result = competing_event(
                    model,
                    ids[index],
                    lp[index],
                    horizons,
                    gradient,
                    events[0],
                    force,
                )
            elif len(events) == 2 and len(model.causes) == 1:
                from toehaz_ordered import ordered_events

                result = ordered_events(
                    model,
                    ids[index],
                    lp[index],
                    horizons,
                    gradient,
                    events,
                    force,
                )
            else:
                continue
            store(index, result)
            remaining[index] = False

    other = np.flatnonzero(remaining)
    if len(other):
        # The reference implementation already preserves caller order.
        values, slopes = reference_batch(
            model, ids[other], lp[other], gradient, force
        )
        risk[other] = values
        if gradient:
            jac[other] = slopes
    if split:
        risk = np.stack((risk, before, risk - before), axis=3)
        if gradient:
            jac = np.stack((jac, dbefore, jac - dbefore), axis=3)
    return risk, jac
