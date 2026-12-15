"""Exact incidence with one pending jump and competing endpoints."""

import numpy as np

from toehaz_future import _exp_moments, _exp_weights
from toehaz_policy import _jump_grid, _lags, _later, _Rate, _schedule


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


def _post_jump(
    edges, jumps, lags, rows, total, share, cumulative, mass, horizons, scores
):
    """Accumulate each post-jump competing-risk recursion over jump time."""
    n, cells, panels = mass.shape
    index, widths = _segments(edges, jumps, lags)
    index = index[rows]
    size = total.shape[-1]
    row, cell = np.ogrid[:n, :cells]

    def gather(values):
        return values[
            row[..., None, None], cell[..., None, None], index[:, None]
        ]

    # After an intermediate at s, let B_m(s) be cumulative exposure to
    # all endpoints by the end of segment m. Add the pre-jump exposure
    # A(s). Both functions are affine on this panel. The probability of
    # reaching the target in m is its rate share times the difference of
    # the two survivals exp(-A-B_{m-1}) and exp(-A-B_m).
    exposure = gather(total)[..., None] * np.stack(
        (widths[rows, None, :-1], widths[rows, None, 1:]), axis=-1
    )
    a = np.stack((cumulative[..., :-1], cumulative[..., 1:]), axis=-1)
    z = np.empty((*exposure.shape[:-2], exposure.shape[-2] + 1, 2))
    z[..., 0, :] = a
    np.cumsum(exposure, axis=-2, out=z[..., 1:, :])
    z[..., 1:, :] += a[..., None, :]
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
        collect = _fold(index, size, cells)

    end = edges[rows[:, None, None], index // len(lags) + 1]
    after = np.empty((n, cells, panels, len(horizons)))
    own = np.empty_like(after) if scores is not None else None
    for k, horizon in enumerate(horizons):
        use = end[:, None] <= horizon
        hit_l, hit_r = left * use, right * use
        after[..., k] = (hit_l + hit_r).sum(axis=-1)
        if scores is None:
            continue
        own[..., k] = hit_r.sum(axis=-1)
        # Each post-jump rate affects the current segment's incidence
        # and lowers survival into every strictly later segment.
        loss = exposure[..., 0] * _later(hit_l)
        loss += exposure[..., 1] * _later(hit_r)
        scores[0, k] += collect(direct * use - fraction * loss)
        scores[1, k] += collect(cross * use - loss)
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

    # Bound temporary storage even for dense custom calendars. The post
    # recursion shares both endpoint weights across all requested horizons.
    panel_count = width.shape[-1]
    tile = max(1, (128 * 1024) // (n * cells * (f + len(lags))))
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
        collect = _fold(index, f, cells)
    for k, horizon in enumerate(horizons):
        use = jumps[rows, None, 1:] <= horizon
        first = direct * use
        parts = first + via[..., k]
        risk[..., k] = parts.sum(axis=-1)
        if gradient:
            jac[..., k, :] = after[0].pull(scores[0, k])
            for rate, fraction in zip(after[1:], share[1:]):
                jac[..., k, :] += rate.pull(fraction * scores[1, k])
            loss = (
                _later(parts) + exposures[0] * right * use + at_right[..., k]
            )
            for i, rate in enumerate(before):
                effect = -exposures[i] * loss
                if i == 0:
                    effect += first
                elif i == len(causes):
                    effect += via[..., k]
                jac[..., k, :] += rate.pull(collect(effect))
    return risk, jac
