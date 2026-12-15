"""Exact incidence with one pending jump and competing endpoints."""

import numpy as np

from toehaz_future import _exp_moments, _exp_weights
from toehaz_policy import (
    _jump_grid,
    _lags,
    _later,
    _Rate,
    _schedule,
    _score_maps,
)


def _segments(edges, jumps, lags):
    """Match post-jump rate segments at the two ends of each jump panel."""
    # The panels are split at every fixed boundary minus every reachable
    # lag. On a panel's interior the ordering is fixed and widths are affine
    # in jump time. Sort at the midpoint so an endpoint tie is immaterial.
    fixed = np.broadcast_to(
        edges[:, None, 1:], (*jumps.shape, edges.shape[1] - 1)
    )
    moving = jumps[..., None] + lags[1:]
    changes = np.concatenate((fixed, moving), axis=-1)
    midpoint = (changes[:, 1:] + changes[:, :-1]) / 2
    order = np.argsort(midpoint, axis=-1)
    count = fixed.shape[-1]
    index = np.zeros_like(order)
    index[..., 1:] = np.cumsum(order[..., :-1] < count, axis=-1)
    band = np.arange(order.shape[-1]) - index
    # Ignore all cuts earlier than the jump or beyond the last horizon.
    # Their padded segments have zero width at both panel endpoints.
    index = np.minimum(index, count - 1)
    changes.sort(axis=-1)
    changes = np.clip(changes, jumps[..., None], edges[:, None, -1:])
    widths = np.diff(changes, prepend=jumps[..., None], axis=-1)
    return index * len(lags) + band, widths


def _small_mass(start, exposure, left, right, curvature):
    """Stable integrals of 1-exp(-z) and z exp(-z)-(1-exp(-z))."""
    peak = np.maximum(exposure[..., 0], exposure[..., 1])
    small = (peak > 0) & (peak < 1e-5)
    if not small.any():
        return
    a, b = start[small].T
    zl, zr = exposure[small].T
    # Cumulative exposure at a post-jump boundary can decrease with jump
    # time. Work from its smaller endpoint to keep the exponential bounded.
    flip = b < a
    z = np.where(flip, zr, zl)
    dz = np.where(flip, zl, zr) - z
    moments = np.stack(_exp_moments(np.abs(b - a)))
    moments *= np.exp(-np.minimum(a, b))
    near, far, cross = 0.0, 0.0, 0.0
    # Multiply the endpoint moments by the affine exposure at each order
    # of the cubic expansion. Relative mass error is below 5e-17 here.
    for k, coef in enumerate((1.0, -0.5, 1 / 6)):
        moments = z * moments[:-1] + dz * moments[1:]
        near += coef * (moments[0] - moments[1])
        far += coef * moments[1]
        cross += k * coef * moments[0]
    left[small] = np.where(flip, far, near)
    right[small] = np.where(flip, near, far)
    curvature[small] = cross


def _fold(index, size, cells):
    """Scatter contributions on repeated segments to their rate templates."""
    offset = np.arange(len(index) * cells).reshape(len(index), cells, -1)
    indices = index.reshape(len(index), 1, -1)
    bins = (offset * size + indices).ravel()
    shape = (len(index), cells, size)

    def collect(values):
        return np.bincount(
            bins, values.ravel(), minlength=len(index) * cells * size
        ).reshape(shape)

    return collect


def _active_segments(edges, jumps, lags, schedule, panel):
    """Align the nonempty post-jump segments on each active panel."""
    index, widths = _segments(edges, jumps, lags)
    # Pack the remaining segments before expanding over frailty types.
    # An affine width is zero on the whole panel only if both ends vanish.
    w0 = widths[schedule, panel]
    w1 = widths[schedule, panel + 1]
    positive = (w0 > 0) | (w1 > 0)
    count = positive.sum(axis=1)
    keep = np.arange(count.max()) < count[:, None]
    span = np.zeros((*keep.shape, 2))
    span[..., 0][keep] = w0[positive]
    span[..., 1][keep] = w1[positive]
    segment = np.zeros(keep.shape, dtype=np.intp)
    segment[keep] = index[schedule, panel][positive]
    end = edges[schedule[:, None], segment // len(lags) + 1]
    return segment, span, np.where(keep, end, np.inf)


def _post_jump(
    edges, jumps, lags, rows, total, share, cumulative, mass, horizons, scores
):
    """Accumulate each post-jump competing-risk recursion over jump time."""
    n, cells, panels = mass.shape
    after = np.zeros((n, cells, panels, len(horizons)))
    own = np.zeros_like(after) if scores is not None else None
    spell, panel = np.nonzero(np.diff(jumps[rows], axis=1) > 0)
    if not len(spell):
        return after, own

    # Every horizon is a jump knot. Sort once so only the prefix of
    # panels ending by a given horizon can contribute to that forecast.
    order = np.argsort(jumps[rows[spell], panel + 1])
    spell, panel = spell[order], panel[order]
    schedule = rows[spell]
    jump_end = jumps[schedule, panel + 1]

    segment, span, end = _active_segments(edges, jumps, lags, schedule, panel)
    cell = spell[:, None] * cells + np.arange(cells)
    bins = cell[..., None] * total.shape[-1] + segment[:, None]

    def gather(values):
        return values.ravel()[bins]

    exposure = gather(total)[..., None] * span[:, None]
    z = np.empty((len(spell), cells, segment.shape[1] + 1, 2))
    np.cumsum(exposure, axis=-2, out=z[..., 1:, :])
    for side in range(2):
        initial = cumulative[spell, :, panel + side]
        z[..., 0, side] = initial
        z[..., 1:, side] += initial[..., None]
    mass = mass[spell, :, panel]

    # After an intermediate at s, let B_m(s) be cumulative exposure to
    # all endpoints by the end of segment m. Add the pre-jump exposure
    # A(s). Both functions are affine on this panel. The probability of
    # reaching the target in m is its rate share times the difference of
    # the two survivals exp(-A-B_{m-1}) and exp(-A-B_m).
    w_left, w_right = _exp_weights(z)
    w_left = w_left[..., 0]
    w_right = w_right[..., 0]
    left = w_left[..., :-1] - w_left[..., 1:]
    right = w_right[..., :-1] - w_right[..., 1:]
    endpoint = (
        exposure[..., 0] * w_left[..., 1:]
        + exposure[..., 1] * w_right[..., 1:]
    )
    curvature = endpoint - (left + right)
    _small_mass(z[..., :-1, :], exposure, left, right, curvature)
    fraction = gather(share[0])
    factor = mass[..., None] * fraction
    left *= factor
    right *= factor
    if scores is not None:
        direct = (left + right) * gather(sum(share[1:]))
        direct += factor * endpoint * fraction
        cross = curvature * factor

    for k, horizon in enumerate(horizons):
        m = np.searchsorted(jump_end, horizon, side="right")
        if not m:
            continue
        included = end[:m] <= horizon
        stop = included.sum(axis=1).max()
        use = included[:, None, :stop]
        active = np.s_[:m, :, :stop]
        hit_l, hit_r = left[active] * use, right[active] * use
        after[spell[:m], :, panel[:m], k] = (hit_l + hit_r).sum(axis=-1)
        if scores is None:
            continue
        own[spell[:m], :, panel[:m], k] = hit_r.sum(axis=-1)
        # Each post-jump rate affects the current segment's incidence
        # and lowers survival into every strictly later segment.
        loss = exposure[active][..., 0] * _later(hit_l)
        loss += exposure[active][..., 1] * _later(hit_r)
        where = bins[active].ravel()
        target = direct[active] * use - fraction[active] * loss
        other = cross[active] * use - loss
        for j, score in enumerate((target, other)):
            scores[j, k] += np.bincount(
                where, score.ravel(), minlength=total.size
            ).reshape(total.shape)
    return after, own


def competing_event(model, ids, lp, horizons, gradient, event, force=False):
    """Integrate one future intermediate and all absorbing first events."""
    ids = np.asarray(ids)
    causes = model.causes
    limit = horizons[-1]
    lags = _lags(model, causes, event, limit)
    templates = [(j, {event: lag}) for lag in lags for j in causes]
    schedule = _schedule(
        model, ids, (*causes, event), horizons, force, None, templates
    )
    edges, pre, post, _, rows = schedule
    n, cells, p = lp.shape
    f = edges.shape[1] - 1
    jumps, index, width = _jump_grid(edges, lags, rows, limit)

    before = [_Rate(lp, group, rows) for group in pre]
    after = []
    for i, j in enumerate(causes):
        tables = np.stack(post[i :: len(causes)], axis=2)
        features = tables.reshape(len(edges), f * len(lags), -1)
        rate = _Rate(lp, features, rows)
        closed = model.closed[ids, j]
        before[i].log[closed] = -np.inf
        rate.log[closed] = -np.inf
        after.append(rate)

    share = [np.exp(rate.log) for rate in after]
    total = sum(share)
    for fraction in share:
        np.divide(fraction, total, out=fraction, where=total > 0)
    exposures = [
        width * np.exp(np.take_along_axis(r.log, index[:, None], axis=2))
        for r in before
    ]
    cumulative = np.zeros((n, cells, jumps.shape[1]))
    cumulative[..., 1:] = np.cumsum(sum(exposures), axis=-1)
    left, right = _exp_weights(cumulative)
    direct = exposures[0] * (left + right)
    risk = np.empty((n, cells, len(horizons)))
    jac = np.zeros((*risk.shape, p)) if gradient else None

    # Short tiles group nearby jump times so fewer post-jump segments
    # need padding. Both endpoint weights are shared across horizons.
    panel_count = width.shape[-1]
    tile = max(1, (48 * 1024) // (n * cells * (f + len(lags))))
    via = np.empty((n, cells, panel_count, len(horizons)))
    at_right = np.empty_like(via) if gradient else None
    # All competing causes have the same derivative with respect to the
    # total rate. Accumulate it once, then apply their rate shares below.
    scores = np.zeros((2, len(horizons), *total.shape)) if gradient else None
    for start in range(0, panel_count, tile):
        stop = min(start + tile, panel_count)
        knots = slice(start, stop + 1)
        span = slice(start, stop)
        values, slopes = _post_jump(
            edges,
            jumps[:, knots],
            lags,
            rows,
            total,
            share,
            cumulative[..., knots],
            exposures[-1][..., span],
            horizons,
            scores,
        )
        via[..., span, :] = values
        if gradient:
            at_right[..., span, :] = slopes

    if gradient:
        pre_pull = _score_maps(before, cells, len(horizons))
        post_pull = _score_maps(after, cells, len(horizons))
        collect = _fold(index, f, cells)
    for k, horizon in enumerate(horizons):
        use = jumps[rows, None, 1:] <= horizon
        first = direct * use
        parts = first + via[..., k]
        risk[..., k] = parts.sum(axis=-1)
        if gradient:
            jac[..., k, :] = post_pull[0](scores[0, k])
            for pull, fraction in zip(post_pull[1:], share[1:]):
                jac[..., k, :] += pull(fraction * scores[1, k])
            loss = (
                _later(parts) + exposures[0] * right * use + at_right[..., k]
            )
            for i, pull in enumerate(pre_pull):
                effect = -exposures[i] * loss
                if i == 0:
                    effect += first
                elif i == len(causes):
                    effect += via[..., k]
                jac[..., k, :] += pull(collect(effect))
    return risk, jac
