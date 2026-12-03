"""Piecewise-exponential first-event likelihood for Stata's toehaz and mlad."""

import numpy as np
import jax.numpy as jnp
from jax import hessian, lax
from jax.flatten_util import ravel_pytree
from jax.nn import log_softmax
from jax.ops import segment_sum
from jax.scipy.linalg import block_diag
from jax.scipy.special import logsumexp


def _vector(data, key):
    return np.asarray(data[key]).reshape(-1)


def _rank(grid, offset, at, side):
    """Count shifted boundaries before (left) or through (right) each time."""
    idx = np.searchsorted(grid, at - offset, side=side)
    includes = np.less_equal if side == "right" else np.less

    # Compare on the follow-up clock too. Adding and then subtracting a
    # fractional trigger can round to opposite sides of its lag cutpoint.
    while True:
        below = (idx > 0) & ~includes(grid[np.maximum(idx - 1, 0)] + offset, at)
        if not below.any():
            break
        idx[below] -= 1
    while True:
        above = (idx < grid.size) & includes(
            grid[np.minimum(idx, grid.size - 1)] + offset, at)
        if not above.any():
            break
        idx[above] += 1
    return idx


def _risk_intervals(end, groups, stops=None):
    """Return unique left endpoints and positive exposure, in subject order."""
    at_risk = np.flatnonzero(end > 0)
    owners = [at_risk]
    starts = [np.zeros(at_risk.size)]
    for g, (grid, offset) in enumerate(groups):
        # A stopped trigger has no further lag cuts. Its stop is itself a
        # boundary only if positive exposure precedes and follows it.
        limit = None if stops is None else stops[g]
        horizon = end if limit is None else np.minimum(end, limit)
        if limit is not None:
            inside = np.flatnonzero((offset < limit) & (limit > 0) & (limit < end))
            owners.append(inside)
            starts.append(limit[inside])
        first = _rank(grid, offset, np.zeros_like(end), "right")
        stop = _rank(grid, offset, horizon, "left")
        count = np.maximum(stop - first, 0)
        owner = np.repeat(np.arange(end.size), count)
        if not owner.size:
            continue
        begin = np.cumsum(count) - count
        index = np.arange(owner.size) + (first - begin)[owner]
        owners.append(owner)
        starts.append(grid[index] + offset[owner])

    owner = np.concatenate(owners)
    left = np.concatenate(starts)
    if not owner.size:
        return owner, left, left
    order = np.lexsort((left, owner))
    left, owner = left[order], owner[order]
    unique = np.r_[True, (owner[1:] != owner[:-1]) | (left[1:] != left[:-1])]
    left, owner = left[unique], owner[unique]
    right = end[owner].astype(float, copy=True)
    next_same = np.flatnonzero(owner[1:] == owner[:-1])
    right[next_same] = left[next_same + 1]
    return owner, left, right - left


def _prepare_equation(data, j):
    """Prepare a ragged list of contributing intervals and one endpoint per row."""
    times = _vector(data, f"stop{j}")
    failure = _vector(data, f"fail{j}")
    order = _vector(data, "order")
    zeros = np.zeros_like(times)
    groups = []
    if f"dur{j}" in data:
        groups.append(("duration", _vector(data, f"dur{j}"), zeros))
    if f"cal{j}" in data:
        groups.append(("calendar", _vector(data, f"cal{j}"), -_vector(data, "origin")))

    lag = _vector(data, f"lag{j}") if f"lag{j}" in data else np.empty(0)
    post = np.r_[0.0, lag]
    cross = int(data[f"cross{j}"])
    limits = {}
    k = 1
    while f"trigger{j}_{k}" in data:
        raw = _vector(data, f"trigger{j}_{k}")
        trigger = np.where(np.isnan(raw), np.inf, raw)
        label = f"trigger {k}"
        groups.append((label, post, trigger))
        if f"until{j}_{k}" in data:
            until = _vector(data, f"until{j}_{k}")
            if np.any((trigger < np.inf) & (until < trigger)):
                raise ValueError(f"Hazard {j}, {label} stops before it starts.")
            limits[label] = np.where(np.isnan(until), np.inf, until)
        k += 1

    nterms = sum(grid.size for _, grid, _ in groups)
    widths, owners, interval_bands, endpoint_bands = [], [], [], []
    for start in range(0, times.size, 8192):
        batch = slice(start, start + 8192)
        end = times[batch]
        grids = [(grid, offset[batch]) for _, grid, offset in groups]
        stops = [limits[label][batch] if label in limits else None
                 for label, _, _ in groups]
        owner, left, width = _risk_intervals(end, grids, stops)
        # At a handoff, the arriving trigger takes the endpoint. Respect
        # the caller's order when the arriving trigger is the other event.
        arriving = np.zeros(end.size, dtype=bool)
        if limits:
            for label, _, offset in groups:
                if label.startswith("trigger"):
                    starts_now = end == offset[batch]
                    if label == f"trigger {cross}":
                        starts_now &= order[batch] != j
                    arriving |= starts_now
        seg = np.empty((width.size, len(groups)), dtype=np.int32)
        evt = np.empty((end.size, len(groups)), dtype=np.int32)

        base = 0
        for g, (grid, offset) in enumerate(grids):
            s = _rank(grid, offset[owner], left, "right")
            e = _rank(grid, offset, end, "right")
            until = stops[g]
            if until is not None:
                s[left >= until[owner]] = 0
                handoff = (end == until) & (offset < end) & arriving
                e[(end > until) | handoff] = 0
            if groups[g][0] == f"trigger {cross}":
                e[(order[batch] == j) & (end == offset)] = 0
            seg[:, g] = np.where(s, base + s, 0)
            evt[:, g] = np.where(e, base + e, 0)
            base += grid.size

        widths.append(width)
        owners.append((start + owner).astype(np.int32))
        interval_bands.append(seg)
        endpoint_bands.append(evt)

    width = np.concatenate(widths)
    index = np.concatenate(interval_bands)
    endpoint = np.concatenate(endpoint_bands)
    if not int(data.get("evaluate", 0)):
        base = 0
        for g, (label, grid, _) in enumerate(groups):
            exposure = np.bincount(index[:, g], weights=width, minlength=nterms + 1)
            failures = np.bincount(endpoint[:, g], weights=failure, minlength=nterms + 1)
            for band in range(grid.size + 1):
                k = base + band if band else 0
                if exposure[k] == 0 or failures[k] == 0:
                    raise ValueError(f"Hazard {j}, {label} band {band} has "
                                     "no failures or no exposure; combine bands.")
            base += grid.size

    return {
        "width": jnp.asarray(width),
        "owner": jnp.asarray(np.concatenate(owners)),
        "segment": jnp.asarray(index),
        "endpoint": jnp.asarray(endpoint),
        "fail": jnp.asarray(failure),
        # Only the shape is used during JIT tracing.
        "terms": jnp.empty(nterms),
        "duration_terms": jnp.empty(_vector(data, f"dur{j}").size
                                    if f"dur{j}" in data else 0),
    }


def mlad_setup(data):
    """Called by mlad before tracing the likelihood, gradient and Hessian."""
    first = _prepare_equation(data, 1)
    second = _prepare_equation(data, 2)
    data.clear()
    data.update(first=first, second=second)
    # The ado reports these two counts after mlad releases the fitted arrays.
    global segment_counts
    segment_counts = first["width"].size, second["width"].size


def mlad_setup_design(data, X):
    """Cache time effects shared by intervals with the same expanded design."""
    first_time_design = 3
    for name in ("first", "second"):
        eq = data[name]
        if eq["terms"].size and eq["width"].size:
            _cache_cells(eq, X[first_time_design])
        first_time_design += eq["terms"].size


def _cache_cells(eq, design):
    segment = np.asarray(eq["segment"])
    endpoint = np.asarray(eq["endpoint"])
    has_slopes = eq["duration_terms"].size and design.shape[1] > 1
    if has_slopes:
        covars, profile = np.unique(np.asarray(design)[:, :-1], axis=0,
                                    return_inverse=True)
        if len(covars) > 1 and 2 * len(covars) > len(endpoint):
            return
        profile = profile.ravel().astype(np.int32)

    bands = np.concatenate((segment, endpoint))
    if has_slopes:
        ids = np.concatenate((profile[np.asarray(eq["owner"])], profile))
        bands = np.column_stack((bands, ids))

    # Sorting fixed-width integer keys avoids building a dense product of
    # duration bands, calendar periods, trigger bands and covariate levels.
    row_bytes = np.dtype((np.void, bands.shape[1] * bands.itemsize))
    keys = bands.view(row_bytes).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if 2 * len(first) > len(keys):
        return
    cells = bands[first]
    if has_slopes:
        eq["cell_covars"] = jnp.asarray(covars[cells[:, -1]])
        cells = cells[:, :-1]

    inverse = inverse.ravel().astype(np.int32)
    eq["cell_bands"] = jnp.asarray(cells)
    eq["segment"] = jnp.asarray(inverse[:len(segment)])
    eq["endpoint"] = jnp.asarray(inverse[len(segment):])

    # Bound the individual exponentials and the sum of weighted exposures
    # away from both floating-point limits before factoring out exp(xb).
    width = np.asarray(eq["width"])
    info = np.finfo(width.dtype)
    headroom = min(-np.log(info.tiny), np.log(width.min()) - np.log(info.tiny),
                   np.log(info.max) - np.log(width.max()) - np.log(len(width)))
    eq["factor_limit"] = jnp.asarray(headroom / 4)


def _cell_hazard(xb, eq, multipliers, slopes):
    bands = eq["cell_bands"]
    intercept = multipliers[bands].sum(axis=1)
    segment, endpoint, owner = eq["segment"], eq["endpoint"], eq["owner"]
    effects = intercept
    log_end = xb + intercept[endpoint]
    if slopes is not None:
        interaction = (eq["cell_covars"] * slopes[bands[:, 0]]).sum(axis=1)
        effects = intercept + interaction
        log_end += interaction[endpoint]

    def integrate(rate):
        return segment_sum(eq["width"] * rate, owner, num_segments=xb.size,
                           indices_are_sorted=True)

    def factored():
        return jnp.exp(xb) * integrate(jnp.exp(effects)[segment])

    def combined():
        log_rate = xb[owner] + intercept[segment]
        if slopes is not None:
            log_rate += interaction[segment]
        return integrate(jnp.exp(log_rate))

    limit = eq["factor_limit"]
    safe = jnp.all(jnp.abs(xb) < limit) & jnp.all(jnp.abs(effects) < limit)
    if slopes is not None:
        safe &= jnp.all(jnp.abs(intercept) < limit)
    return eq["fail"] * log_end, lax.cond(safe, factored, combined)


def _hazard(xb, beta, design, eq):
    # Each time equation ends with its intercept. Duration equations may
    # also carry slopes, with exactly the same design in each later band.
    multipliers = jnp.stack([jnp.zeros((), dtype=xb.dtype)] + [b[-1] for b in beta])
    ndur = eq["duration_terms"].size
    slopes = None
    if ndur and beta[0].size > 1:
        slopes = jnp.stack([jnp.zeros_like(beta[0][:-1])] +
                           [b[:-1] for b in beta[:ndur]])
    if "cell_bands" in eq:
        return _cell_hazard(xb, eq, multipliers, slopes)
    log_end = xb + multipliers[eq["endpoint"]].sum(axis=1)
    owner = eq["owner"]
    log_rate = xb[owner] + multipliers[eq["segment"]].sum(axis=1)
    if slopes is not None:
        covars = design[0][:, :-1]
        # Duration is the first band column. Only select the active slopes.
        log_end += (covars * slopes[eq["endpoint"][:, 0]]).sum(axis=1)
        log_rate += (covars[owner] * slopes[eq["segment"][:, 0]]).sum(axis=1)
    total = segment_sum(eq["width"] * jnp.exp(log_rate), owner,
                        num_segments=xb.size, indices_are_sorted=True)
    return eq["fail"] * log_end, total


def python_lli(beta, X, wt, M):
    """One weighted joint log-likelihood per subject, in Stata sample order."""
    a, b = M["first"], M["second"]
    k1, k2 = a["terms"].size, b["terms"].size
    fixed = 2 + k1 + k2
    y1, H1 = _hazard(X[1] @ beta[0], beta[2:2+k1], X[3:3+k1], a)
    y2, H2 = _hazard(X[2] @ beta[1], beta[2+k1:fixed], X[3+k1:fixed+1], b)
    if len(beta) == fixed:
        return wt.ravel() * (y1 + y2 - H1 - H2)

    u, v, *logits = beta[fixed:]
    if len(logits) == 3:
        # Cells (00, 10, 01, 11); p11 is the multinomial-logit reference.
        logp = log_softmax(jnp.array([logits[0][0], logits[1][0], logits[2][0], 0.0]))
    else:
        p, q = logits[0][0], logits[1][0]
        logp = log_softmax(jnp.array([0.0, p, q, p + q]))

    a0, b0 = -H1, -H2
    a1 = a["fail"] * u[0] - jnp.exp(u[0]) * H1
    b1 = b["fail"] * v[0] - jnp.exp(v[0]) * H2
    joint = jnp.stack((a0 + b0, a1 + b0, a0 + b1, a1 + b1), axis=1)
    return wt.ravel() * (y1 + y2 + logsumexp(joint + logp, axis=1))


def python_ll(beta, X, wt, M):
    return jnp.sum(python_lli(beta, X, wt, M))


def _hazard_hessian(beta, design, wt, eq):
    flat, unpack = ravel_pytree(beta)

    def objective(parameters):
        baseline, *terms = unpack(parameters)
        event, exposure = _hazard(design[0] @ baseline, terms, design[1:], eq)
        return jnp.sum(wt.ravel() * (event - exposure))

    return hessian(objective)(flat)


def python_hessian(beta, X, wt, M):
    """Blockwise AD Hessian in Stata's active coefficient order for frailty(none)."""
    first, second = M["first"], M["second"]
    split = 2 + first["terms"].size
    if len(beta) != split + second["terms"].size:
        raise ValueError("Blockwise Hessian requires frailty(none).")

    h1 = _hazard_hessian([beta[0], *beta[2:split]], [X[1], *X[3:split+1]], wt, first)
    h2 = _hazard_hessian([beta[1], *beta[split:]], [X[2], *X[split+1:]], wt, second)

    # Stata puts both baseline equations before either hazard's time terms.
    base1, time1 = np.split(np.arange(h1.shape[0]), [beta[0].size])
    base2, time2 = np.split(h1.shape[0] + np.arange(h2.shape[0]), [beta[1].size])
    order = np.concatenate((base1, base2, time1, time2))
    return block_diag(h1, h2)[np.ix_(order, order)]
