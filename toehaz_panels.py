"""Compiled CPU integration on batches of ordered event-time panels.

A task is one first-jump panel and one horizon. Its inner knots describe
possible second jump times at both ends of that panel. Rows with similar
numbers of reachable knots share one compiled block. Only numerical arrays
cross the worker boundary. Stata access and score reduction stay serial.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np

from toehaz_future import _midpoint, _rare_polynomial


def endpoint_weights(a, b):
    """Both affine endpoint weights, including the equal-exponent limit."""
    half = 0.5 * (b - a)
    wide = jnp.abs(half) > 0.25
    even, odd = _midpoint(jnp.where(wide, 0.0, half))
    scale = 0.5 * jnp.exp(-0.5 * a - 0.5 * b)
    z = jnp.where(wide, 2 * jnp.abs(half), 1.0)
    tail = jnp.exp(-z)
    mass = (1 - tail) / z
    far = (mass - tail) / z
    level = jnp.exp(-jnp.minimum(a, b))
    left = jnp.where(half > 0, mass - far, far)
    right = jnp.where(half > 0, far, mass - far)
    left = jnp.where(wide, level * left, scale * (even + odd))
    right = jnp.where(wide, level * right, scale * (even - odd))
    return left, right


def _moments(z):
    """Integrals of u^k exp(-zu) on [0,1] for the direct rare-event sum."""
    tail = jnp.exp(-z)
    # For z > 2 the integration-by-parts recurrence is well conditioned.
    # Near zero start at M4 using the positive expansion about u = 1.
    # At z = 2 its omitted tail before multiplying by exp(-z) is below
    # 24 * 2^19 / 24! / (1 - 2/25) < 2.3e-17.
    large = z > 2
    inverse = 1 / jnp.where(large, z, 1.0)
    m = (1 - tail) * inverse
    for k in range(1, 5):
        m = (k * m - tail) * inverse
    series = 0.0
    for k in range(18, -1, -1):
        series = 24 / factorial(k + 5) + z * series
    m4 = jnp.where(large, m, series * tail)
    m3 = (tail + z * m4) / 4
    m2 = (tail + z * m3) / 3
    m1 = (tail + z * m2) / 2
    return tail + z * m1, m1, m2, m3, m4


def _integrals(pre, post, widths, rule):
    """Integrate the second time exactly and the first by Gauss nodes."""
    s, t, q = rule.T[:, :, None, None, None]
    weight = q * (s * widths[:, None, 0] + t * widths[:, None, 1])

    def interpolate(values):
        return s * values[:, :, 0] + t * values[:, :, 1]

    def project(values):
        return jnp.stack(
            [jnp.sum(u * (weight * values), axis=0) for u in (s, t)],
            axis=2,
        )

    def pair(values):
        return endpoint_weights(values[..., :-1], values[..., 1:])

    a = interpolate(pre)
    left, right = pair(a)
    base = project(left + right)
    end = project(right)
    left, right = pair(interpolate(pre + post))
    alive_left, alive_right = project(left), project(right)

    # Integrate incidence directly wherever the subtraction of survivals
    # loses relative precision. A zero increment includes padded intervals.
    peak = jnp.max(post, axis=2)
    small = jnp.maximum(peak[..., :-1], peak[..., 1:]) < 1e-5
    h = interpolate(post)
    moments = _moments(jnp.diff(a, axis=-1))
    first, last = _rare_polynomial(h[..., :-1], jnp.diff(h, axis=-1), moments)
    scale = jnp.exp(-a[..., :-1])
    hit = jnp.where(
        small[:, :, None],
        project(scale * (first + last)),
        base - (alive_left + alive_right),
    )
    final = jnp.where(
        small[:, :, None], project(scale * last), end - alive_right
    )
    return base, end, hit, final, alive_left, alive_right


def _extend(values, before):
    pad = (1, 0) if before else (0, 1)
    return jnp.pad(values, ((0, 0),) * 3 + (pad,))


@partial(jax.jit, static_argnames=("gradient",))
def _panel_sums(rates, grid, at, factor, lags, rule, *, gradient):
    """Integrate a block and pull its scores back to interval log rates."""
    d, x = rates[:2]
    widths = jnp.diff(grid, axis=2)
    amount = (d + x)[:, :, None] * widths[:, None]
    pre = _extend(jnp.cumsum(amount, axis=-1), True) + at[..., None]

    # Each candidate second jump starts its own clock. Post-jump rates
    # still use the fixed calendar and the first jump's elapsed time.
    jump = grid[..., :, None]
    post = 0.0
    lengths = []
    for k, lag in enumerate(lags):
        start = jnp.maximum(grid[..., None, :-1], jump + lag)
        stop = grid[..., None, 1:]
        if k + 1 < len(lags):
            stop = jnp.minimum(stop, jump + lags[k + 1])
        span = jnp.maximum(0.0, stop - start)
        lengths.append(span)
        post += jnp.einsum("ncj,nskj->ncsk", rates[k + 2], span)

    # Bound both integrals separately. Their slopes can cancel.
    exponent = pre + post
    slope = jnp.maximum(
        jnp.max(jnp.abs(exponent[:, :, 1] - exponent[:, :, 0])),
        jnp.max(jnp.abs(pre[:, :, 1] - pre[:, :, 0])),
    )
    bounds = jnp.stack((slope, jnp.max(exponent)))
    base, end, hit, final, left, right = _integrals(pre, post, widths, rule)
    direct = (factor * d)[:, :, None] * base
    second = (factor * x)[:, :, None]
    indirect = second * hit
    pieces = direct + indirect
    totals = pieces.sum(axis=3)
    if not gradient:
        return totals, None, bounds

    within = second * final + (factor * d)[:, :, None] * end
    later = jnp.cumsum(pieces[..., :0:-1], axis=3)[..., ::-1]
    loss = (widths[:, None] * (_extend(later, False) + within)).sum(axis=2)
    scores = [direct.sum(axis=2) - d * loss, indirect.sum(axis=2) - x * loss]
    nodes = _extend(second * left, False) + _extend(second * right, True)
    for k, span in enumerate(lengths):
        score = jnp.einsum("ncsk,nskj->ncj", nodes, span)
        scores.append(rates[k + 2] * score)
    return totals, jnp.stack(scores), bounds


def _evaluate(rates, grid, at, factor, lags, rule, *, gradient):
    def apply(nodes):
        values, scores, bounds = _panel_sums(
            rates, grid, at, factor, lags, nodes, gradient=gradient
        )
        return (
            np.asarray(values),
            np.asarray(scores) if gradient else None,
            np.asarray(bounds),
        )

    values, scores, bounds = apply(rule)
    slope, peak = bounds
    if not (3 < slope <= 12 and peak < 650):
        return values, scores, bounds

    # Refine only this block. On a fraction 1/m of the panel the
    # exponent slope is divided by m. Keep the original basis functions
    # so the interval scores add directly. The caller checks the bound
    # again, including after refinement. A slope of 3 has a nine-node
    # bound below 6e-14. Reuse the compiled shape for every subpanel.
    parts = int(np.ceil(slope / 3))
    left, right, weight = rule.T
    total = np.zeros_like(values)
    derivative = np.zeros_like(scores) if gradient else None
    for k in range(parts):
        nodes = np.column_stack((left + (parts - k - 1), right + k, weight))
        mass, score, _ = apply(nodes / parts)
        total += mass
        if gradient:
            derivative += score
    return total, derivative, np.array([slope / parts, peak])


def blocks(horizons, centers, grid, rates, at, factor, lags, rule, gradient):
    """Pack only reachable panel/horizon pairs and yield in reduction order."""
    ends = np.stack([(centers < h).sum(axis=1) for h in horizons])
    horizon, row = np.nonzero(ends)
    lengths = ends[horizon, row]
    order = np.argsort(lengths, kind="stable")
    cells = at.shape[1]
    size = min(512, 2048 // cells)
    bank = np.stack(rates)
    pending = deque()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(order), size):
            take = order[start : start + size]
            idx = row[take]
            end = lengths[take]
            m, k = len(idx), end[-1]
            # Pad only to one of four shapes. Clipping to the last
            # included knot preserves ties and gives padding zero width.
            width = 8 * ((k + 7) // 8)
            values = np.zeros((len(bank), size, cells, width))
            values[:, :m, :, :k] = bank[:, idx, :, :k]
            knots = np.zeros((size, 2, width + 1))
            knots[:m, :, : k + 1] = grid[idx, :, : k + 1]
            np.minimum(knots[:m], grid[idx, :, end, None], out=knots[:m])
            knots[:m, :, k + 1 :] = knots[:m, :, k, None]
            initial = np.zeros((size, cells, 2))
            initial[:m] = at[idx]
            scale = np.zeros((size, cells, 1))
            scale[:m, :, 0] = factor[idx]
            job = pool.submit(
                _evaluate,
                values,
                knots,
                initial,
                scale,
                lags,
                rule,
                gradient=gradient,
            )
            pending.append((horizon[take], idx, k, job))
            if len(pending) >= 4:
                yield pending.popleft()
        yield from pending
