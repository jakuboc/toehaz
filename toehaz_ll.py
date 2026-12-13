"""Piecewise-exponential first-event likelihood for Stata's toehaz and mlad."""

import jax.numpy as jnp
import numpy as np
from jax import default_backend, hessian, lax
from jax.flatten_util import ravel_pytree
from jax.nn import log_softmax
from jax.ops import segment_sum
from jax.scipy.linalg import block_diag
from jax.scipy.special import logsumexp

import toehaz_sparse


def _vector(data, key):
    return np.asarray(data[key]).reshape(-1)


def _rank(grid, offset, at, side):
    """Count shifted boundaries before (left) or through (right) each time."""
    idx = np.searchsorted(grid, at - offset, side=side)
    includes = np.less_equal if side == "right" else np.less

    # Compare on the follow-up clock too. Adding and then subtracting a
    # fractional trigger can round to opposite sides of its lag cutpoint.
    while True:
        below = (idx > 0) & ~includes(
            grid[np.maximum(idx - 1, 0)] + offset, at
        )
        if not below.any():
            break
        idx[below] -= 1
    while True:
        above = (idx < grid.size) & includes(
            grid[np.minimum(idx, grid.size - 1)] + offset, at
        )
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
            inside = np.flatnonzero(
                (offset < limit) & (limit > 0) & (limit < end)
            )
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


def _prepare_equation(data, j, overlap=None):
    """Prepare contributing intervals and one endpoint per row."""
    times = _vector(data, f"stop{j}")
    failure = _vector(data, f"fail{j}")
    zeros = np.zeros_like(times)
    groups = []
    if f"dur{j}" in data:
        groups.append(("duration", _vector(data, f"dur{j}"), zeros))
    if f"cal{j}" in data:
        groups.append(
            ("calendar", _vector(data, f"cal{j}"), -_vector(data, "origin"))
        )

    lag = _vector(data, f"lag{j}") if f"lag{j}" in data else np.empty(0)
    post = np.r_[0.0, lag]
    # Older bivariate data use a single cross-trigger index and event order.
    cross = int(data.get(f"cross{j}", 0))
    prior = {}
    limits = {}
    k = 1
    while f"trigger{j}_{k}" in data:
        raw = _vector(data, f"trigger{j}_{k}")
        trigger = np.where(np.isnan(raw), np.inf, raw)
        label = f"trigger {k}"
        groups.append((label, post, trigger))
        if f"prior{j}_{k}" in data:
            prior[label] = _vector(data, f"prior{j}_{k}") == 1
        elif k == cross:
            prior[label] = _vector(data, "order") != j
        if f"until{j}_{k}" in data:
            until = _vector(data, f"until{j}_{k}")
            if np.any((trigger < np.inf) & (until < trigger)):
                raise ValueError(
                    f"Hazard {j}, {label} stops before it starts."
                )
            limits[label] = np.where(np.isnan(until), np.inf, until)
        k += 1

    if not groups:
        # A constant hazard has one exposure per spell. The log scale also
        # preserves finite exposures when a tiny duration offsets a high rate.
        log_time = np.full(times.shape, -np.inf)
        np.log(times, out=log_time, where=times > 0)
        return {
            "log_time": jnp.asarray(log_time),
            "fail": jnp.asarray(failure),
            "terms": jnp.empty(0),
        }

    nterms = sum(grid.size for _, grid, _ in groups)
    widths, owners, interval_bands, endpoint_bands = [], [], [], []
    for start in range(0, times.size, 8192):
        batch = slice(start, start + 8192)
        end = times[batch]
        grids = [(grid, offset[batch]) for _, grid, offset in groups]
        stops = [
            limits[label][batch] if label in limits else None
            for label, _, _ in groups
        ]
        owner, left, width = _risk_intervals(end, grids, stops)
        # At a handoff, the arriving trigger takes the endpoint. Respect
        # the caller's order when the arriving trigger is the other event.
        arriving = np.zeros(end.size, dtype=bool)
        if limits:
            for label, _, offset in groups:
                if label.startswith("trigger"):
                    starts_now = end == offset[batch]
                    if label in prior:
                        starts_now &= prior[label][batch]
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
            label = groups[g][0]
            if label in prior:
                e[(~prior[label][batch]) & (end == offset)] = 0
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
    if f"pair{j}" in data:
        # The existing band indices already encode stops and endpoint order.
        pair = _vector(data, f"pair{j}").astype(int)
        labels = [label for label, _, _ in groups]
        a, b = (labels.index(f"trigger {position}") for position in pair)
        nterms += 1

        if overlap is not None:

            def states(bands):
                return (bands[:, a] != 0) + 2 * (bands[:, b] != 0)

            exposure = np.bincount(states(index), minlength=4)
            events = np.bincount(states(endpoint), failure, minlength=4)
            if np.any((exposure == 0) | (events == 0)):
                overlap.append((j, pair, exposure, events))

        def add_overlap(bands):
            active = (bands[:, a] != 0) & (bands[:, b] != 0)
            return np.column_stack((bands, active.astype(np.int32) * nterms))

        index = add_overlap(index)
        endpoint = add_overlap(endpoint)

    if not int(data.get("evaluate", 0)):
        base = 0
        for g, (label, grid, _) in enumerate(groups):
            exposure = np.bincount(
                index[:, g], weights=width, minlength=nterms + 1
            )
            failures = np.bincount(
                endpoint[:, g], weights=failure, minlength=nterms + 1
            )
            for band in range(grid.size + 1):
                k = base + band if band else 0
                if exposure[k] == 0 or failures[k] == 0:
                    raise ValueError(
                        f"Hazard {j}, {label} band {band} has "
                        "no failures or no exposure; combine bands."
                    )
            base += grid.size

    return {
        "width": jnp.asarray(width),
        "owner": jnp.asarray(np.concatenate(owners)),
        "segment": jnp.asarray(index),
        "endpoint": jnp.asarray(endpoint),
        "fail": jnp.asarray(failure),
        # Only the shape is used during JIT tracing.
        "terms": jnp.empty(nterms),
        "duration_terms": jnp.empty(
            _vector(data, f"dur{j}").size if f"dur{j}" in data else 0
        ),
        # A group's column in segment/endpoint selects one of its bands.
        # Encode counts in static shapes without storing another data array.
        "band_groups": tuple(jnp.empty((len(g), 0)) for _, g, _ in groups),
    }


# Retain the names of the original two entries in exported model data.
_EQUATIONS = ("first", "second", "third", "fourth", "fifth")


def mlad_setup(data, progress=None):
    """Build intervals before tracing the likelihood and derivatives."""
    hazards = [
        (j, name) for j, name in enumerate(_EQUATIONS, 1) if f"stop{j}" in data
    ]
    equations = {}
    counts = []
    overlap = []
    pairs = []
    modifiers = {}
    validate = not int(data.get("evaluate", 0))
    restricted = "overlaprestricted" in data
    if progress:
        progress(0, len(hazards))
    for completed, (j, name) in enumerate(hazards, 1):
        eq = _prepare_equation(data, j, overlap if validate else None)
        if validate and f"pair{j}" in data:
            pairs.append(completed - 1)
        if validate and f"shiftcov{j}" in data:
            bands = 1 + np.size(data.get(f"lag{j}", []))
            offset = sum(
                np.size(data.get(f"{key}{j}", [])) for key in ("dur", "cal")
            )
            modifiers[completed - 1] = [
                (k, 1 + offset + (k - 1) * bands, bands)
                for k in _vector(data, f"shiftcov{j}").astype(int)
            ]
        equations[name] = eq
        counts.append(
            np.count_nonzero(data[f"stop{j}"])
            if "log_time" in eq
            else eq["width"].size
        )
        if progress:
            progress(completed, len(hazards))
    if overlap and not restricted:
        raise ValueError(overlap_error(overlap))
    support = data.get("supportbits")
    subject = data.get("subject")
    data.clear()
    data.update(equations)
    if pairs or modifiers:
        data["check_interactions"] = pairs, restricted, modifiers
    if subject is not None:
        _, first, owner = np.unique(
            np.asarray(subject).ravel(), return_index=True, return_inverse=True
        )
        data["spell_owner"] = jnp.asarray(owner.ravel(), dtype=jnp.int32)
        data["first_spell"] = jnp.asarray(first, dtype=jnp.int32)
    if support is not None and len(support) < 2 ** len(equations):
        data["supportbits"] = jnp.asarray(support, dtype=bool)
    global segment_counts, overlap_checks, overlap_aliases
    segment_counts = tuple(counts)
    overlap_checks = overlap
    overlap_aliases = None


def _equations(data):
    return [data[name] for name in _EQUATIONS if name in data]


def _state_recession(rows, exposed, failures):
    """Can a state rate diverge along a flat or improving likelihood?"""
    from scipy.optimize import linprog

    # An increasing exposed rate has an exponential penalty. Failures
    # exactly at cutpoints still contribute their endpoint log rates.
    bounds = [(-1, 0 if observed else 1) for observed in exposed]
    failures = np.asarray(failures)
    direction = -failures[None, :] / max(1, max(failures))
    for axis in np.eye(len(bounds)):
        for sign in (-1, 1):
            fit = linprog(
                sign * axis,
                A_ub=direction,
                b_ub=[0],
                A_eq=rows,
                b_eq=np.zeros(len(rows)),
                bounds=bounds,
            )
            if not fit.success:
                raise ValueError("Could not check shift-state support.")
            if fit.fun < -1e-8:
                return True
    return False


def overlap_error(checks, stripes=(), restrictions=None):
    """Check unidentified or separating directions in the four state rates."""
    if not checks:
        return ""
    columns, exposed, failures, labels = [], [], [], []
    for j, pair, counts, events in checks:
        if restrictions is not None:
            eq = np.array(stripes)
            c = restrictions
            base = c[:, eq == f"hazard{j}:_cons"].sum(axis=1)
            joint = c[:, eq == f"postjoint{j}:_cons"].sum(axis=1)
            intercept = np.char.endswith(eq, ":_cons")
            a, b = (
                c[:, intercept & np.char.startswith(eq, f"post{j}_{p}_")].sum(
                    axis=1
                )
                for p in pair
            )
            # The intercept changes all four states; each main effect
            # changes its own two states equally across all duration bands.
            directions = (base - a - b + joint, a - joint, b - joint, joint)
        for state in np.flatnonzero((counts == 0) | (events == 0)):
            labels.append(f"hazard {j} ({state % 2},{state // 2})")
            exposed.append(counts[state] > 0)
            failures.append(events[state])
            if restrictions is not None:
                columns.append(directions[state])
    if columns:
        rows = np.column_stack(columns)
        scale = np.max(np.abs(rows), axis=1)
        rows = rows[scale > 0] / scale[scale > 0, None]
        if len(rows) and np.linalg.matrix_rank(rows) == len(columns):
            return ""
        if len(rows) and (any(exposed) or any(failures)):
            if not _state_recession(rows, exposed, failures):
                return ""
    return (
        "Insufficient exposure or failures to estimate the interacting "
        "shift states: " + ", ".join(labels) + ". Remove the interaction "
        "or supply identifying constraints."
    )


def check_stata_interactions():
    """Apply the fitted Stata constraints to the original rate design."""
    from sfi import Macro, Matrix

    from toehaz_design import unresolved_interaction

    global overlap_aliases
    stripes = Macro.getLocal("stripe").split()[:-1]
    c = np.asarray(Matrix.get(Macro.getLocal("restrictions")))[:, :-1]
    error = overlap_error(overlap_checks, stripes, c)
    if not error and overlap_aliases is not None:
        omit = np.asarray(Matrix.get(Macro.getLocal("omitted")), dtype=bool)[0]
        try:
            error = unresolved_interaction(overlap_aliases, c[:, ~omit])
        finally:
            # A restricted separation check can retain the design arrays.
            overlap_aliases = None
    Macro.setLocal("support_error", error)


def _share_modifiers(equations, design, modifiers):
    """Keep only one spell-level design per modified trigger in mlad."""
    offset = len(equations)
    for j, eq in enumerate(equations):
        for trigger, first, count in modifiers.get(j, ()):
            base = offset + first
            z = design[base]
            for i in range(base + 1, base + count):
                if design[i] is z:
                    continue
                if not np.array_equal(design[i], z):
                    raise ValueError(
                        f"Hazard {j + 1}, trigger {trigger} has inconsistent "
                        "modifier columns across elapsed-time bands."
                    )
                if isinstance(design, list):
                    design[i] = z
        offset += eq["terms"].size


def mlad_setup_design(data, X):
    """Cache time effects shared by intervals with the same expanded design."""
    equations = _equations(data)
    if "check_interactions" in data:
        from toehaz_design import interaction_aliases

        global overlap_aliases
        pairs, restricted, modifiers = data.pop("check_interactions")
        if modifiers:
            _share_modifiers(equations, X, modifiers)
        overlap_aliases = interaction_aliases(
            equations, X, pairs, restricted, modifiers=modifiers
        )
    first_time_design = len(equations) + 1
    for j, eq in enumerate(equations, 1):
        if eq["terms"].size and eq["width"].size:
            end = first_time_design + eq["terms"].size
            _cache_cells(eq, X[first_time_design:end])
        toehaz_sparse.attach(eq, X[j])
        first_time_design += eq["terms"].size


def _slope_groups(eq, design):
    """Band column and local equation slice for each modified clock."""
    # Intercept-only Python evaluations may omit all time design blocks.
    if not design:
        return ()
    clocks = eq.get("band_groups", ())
    # Older exported designs allowed slopes only on the duration clock.
    if not clocks and "duration_terms" in eq and eq["duration_terms"].size:
        clocks = (eq["duration_terms"],)
    groups = []
    start = 0
    for column, bands in enumerate(clocks):
        stop = start + len(bands)
        if design[start].shape[1] > 1:
            groups.append((column, start, stop))
        start = stop
    return tuple(groups)


def _unique_rows(values):
    """Group numeric rows by fixed-width keys without sorting row indices."""
    if np.issubdtype(values.dtype, np.floating):
        # A signed zero must not create another profile. Adding zero also
        # packs strided slope columns without modifying the original design.
        values = np.add(values, 0, order="C")
    else:
        values = np.ascontiguousarray(values)
    width = values.shape[1]
    key = np.dtype((np.void, width * values.itemsize))
    rows, inverse = np.unique(values.view(key).ravel(), return_inverse=True)
    return rows.view(values.dtype).reshape(-1, width), inverse.ravel()


def _cache_cells(eq, design):
    segment = np.asarray(eq["segment"])
    endpoint = np.asarray(eq["endpoint"])
    groups = _slope_groups(eq, design)
    if groups:
        # One design per modified clock suffices, even for many lag bands.
        columns = [np.asarray(design[start])[:, :-1] for _, start, _ in groups]
        profile_design = (
            columns[0] if len(columns) == 1 else np.column_stack(columns)
        )
        covars, profile = _unique_rows(profile_design)
        if len(covars) > 1 and 2 * len(covars) > len(endpoint):
            return
        profile = profile.astype(np.int32)

    bands = np.concatenate((segment, endpoint))
    if groups:
        ids = np.concatenate((profile[np.asarray(eq["owner"])], profile))
        bands = np.column_stack((bands, ids))

    # Keep only combinations seen at an endpoint or on a positive interval.
    cells, inverse = _unique_rows(bands)
    if 2 * len(cells) > len(bands):
        return
    if groups:
        eq["cell_covars"] = jnp.asarray(covars[cells[:, -1]])
        cells = cells[:, :-1]

    inverse = inverse.astype(np.int32)
    eq["cell_bands"] = jnp.asarray(cells)
    eq["segment"] = jnp.asarray(inverse[: len(segment)])
    eq["endpoint"] = jnp.asarray(inverse[len(segment) :])

    # Bound the individual exponentials and the sum of weighted exposures
    # away from both floating-point limits before factoring out exp(xb).
    width = np.asarray(eq["width"])
    info = np.finfo(width.dtype)
    headroom = min(
        -np.log(info.tiny),
        np.log(width.min()) - np.log(info.tiny),
        np.log(info.max) - np.log(width.max()) - np.log(len(width)),
    )
    eq["factor_limit"] = jnp.asarray(headroom / 4)


def _combined_exposure(xb, eq, intercept, interaction):
    """Include log interval length before exponentiating extreme rates."""
    segment = eq["segment"]
    log_rate = xb[eq["owner"]] + intercept[segment]
    if interaction is not None:
        log_rate += interaction[segment]
    return jnp.exp(log_rate + jnp.log(eq["width"]))


def _band_effect(bands, column, start, slopes, covars):
    """Select the active local band, leaving zero for an inactive clock."""
    index = bands[:, column]
    if start:
        index = jnp.maximum(index - start, 0)
    return (covars * slopes[index]).sum(axis=1)


def _cell_hazard(
    xb, eq, multipliers, slopes, cell_integral=None, *, return_parts=False
):
    bands = eq["cell_bands"]
    intercept = multipliers[bands].sum(axis=1)
    segment, endpoint, owner = eq["segment"], eq["endpoint"], eq["owner"]
    effects = intercept
    interaction = None
    log_end = xb + intercept[endpoint]
    if slopes:
        offset = 0
        interaction = 0
        for column, start, coefficients in slopes:
            end = offset + coefficients.shape[1]
            covars = eq["cell_covars"][:, offset:end]
            interaction += _band_effect(
                bands, column, start, coefficients, covars
            )
            offset = end
        effects = intercept + interaction
        log_end += interaction[endpoint]

    def integrate(exposure):
        return segment_sum(
            exposure,
            owner,
            num_segments=xb.size,
            indices_are_sorted=True,
        )

    def factored():
        rates = jnp.exp(effects)
        total = (
            integrate(eq["width"] * rates[segment])
            if cell_integral is None
            else cell_integral(rates)
        )
        return jnp.exp(xb) * total

    def combined():
        return integrate(_combined_exposure(xb, eq, intercept, interaction))

    limit = eq["factor_limit"]
    safe = jnp.all(jnp.abs(xb) < limit) & jnp.all(jnp.abs(effects) < limit)
    if slopes:
        safe &= jnp.all(jnp.abs(intercept) < limit)
    result = eq["fail"] * log_end, lax.cond(safe, factored, combined)
    if return_parts:
        return (*result, (safe, xb, intercept, interaction))
    return result


def _hazard(xb, beta, design, eq, cell_integral=None, *, return_parts=False):
    if "log_time" in eq:
        result = eq["fail"] * xb, jnp.exp(xb + eq["log_time"])
        return (*result, ()) if return_parts else result

    # Each time equation ends with its intercept. Duration and trigger
    # equations can carry slopes, with one common design per clock.
    multipliers = jnp.stack(
        [jnp.zeros((), dtype=xb.dtype)] + [b[-1] for b in beta]
    )
    slopes = []
    for column, start, stop in _slope_groups(eq, design):
        coefficients = jnp.stack(
            [jnp.zeros_like(beta[start][:-1])]
            + [b[:-1] for b in beta[start:stop]]
        )
        slopes.append((column, start, coefficients))
    if "cell_bands" in eq:
        return _cell_hazard(
            xb,
            eq,
            multipliers,
            slopes,
            cell_integral,
            return_parts=return_parts,
        )
    log_end = xb + multipliers[eq["endpoint"]].sum(axis=1)
    owner = eq["owner"]
    log_rate = xb[owner] + multipliers[eq["segment"]].sum(axis=1)
    for column, start, coefficients in slopes:
        covars = design[start][:, :-1]
        log_end += _band_effect(
            eq["endpoint"], column, start, coefficients, covars
        )
        log_rate += _band_effect(
            eq["segment"], column, start, coefficients, covars[owner]
        )
    contributions = jnp.exp(log_rate + jnp.log(eq["width"]))
    total = segment_sum(
        contributions,
        owner,
        num_segments=xb.size,
        indices_are_sorted=True,
    )
    result = eq["fail"] * log_end, total
    return (*result, (contributions,)) if return_parts else result


def _scaled_exposure(exposure, shift):
    """Evaluate H exp(u), including zero exposure and an overflowing class."""
    positive = exposure > 0
    log_rate = jnp.log(jnp.where(positive, exposure, 1)) + shift
    finite = log_rate < jnp.log(jnp.finfo(exposure.dtype).max)
    # A class with infinite cumulative hazard has zero likelihood. Mask the
    # exponential's argument too, to keep its zero posterior weight out of AD.
    value = jnp.exp(jnp.where(positive & finite, log_rate, 0))
    return jnp.where(positive, jnp.where(finite, value, jnp.inf), 0.0)


def _fitted_hazard(
    baseline,
    design,
    terms,
    time_design,
    eq,
    operators=None,
    *,
    return_parts=False,
):
    if operators is None:
        operators = (eq.get("baseline_product"), eq.get("exposure_product"))
    product, integral = operators
    xb = design @ baseline if product is None else product(baseline)
    return _hazard(
        xb, terms, time_design, eq, integral, return_parts=return_parts
    )


def _hazard_components(beta, X, M, operators=None, *, return_parts=False):
    """Return each spell's event log rates, exposures and next block index.

    With return_parts, replace the index by the rate components needed for
    the selector score once its fitted posterior weights become available.
    """
    equations = _equations(M)
    start = len(equations)
    events, exposures, parts = [], [], []
    for j, eq in enumerate(equations):
        stop = start + eq["terms"].size
        ops = None if operators is None else operators[j]
        result = _fitted_hazard(
            beta[j],
            X[j + 1],
            beta[start:stop],
            X[start + 1 : stop + 1],
            eq,
            ops,
            return_parts=return_parts,
        )
        events.append(result[0])
        exposures.append(result[1])
        if return_parts:
            parts.append(result[2])
        start = stop
    if return_parts:
        return sum(events), exposures, parts
    return sum(events), exposures, start


def subject_totals(values, data):
    """Sum spell contributions before integrating over the common type."""
    if "spell_owner" not in data:
        return values
    return segment_sum(values, data["spell_owner"], data["first_spell"].size)


def _row_contributions(values, wt, data):
    if "first_spell" in data:
        # mlad's score API expects a contribution for each estimation row.
        rows = jnp.zeros_like(wt.ravel()).at[data["first_spell"]].set(values)
        return wt.ravel() * rows
    return wt.ravel() * values


def python_lli(beta, X, wt, M):
    """One weighted joint log-likelihood per subject, in Stata sample order."""
    equations = _equations(M)
    count = len(equations)
    event_sum, exposures, start = _hazard_components(beta, X, M)
    if len(beta) == start:
        values = subject_totals(event_sum - sum(exposures), M)
        return _row_contributions(values, wt, M)

    event_sum = subject_totals(event_sum, M)
    exposures = [subject_totals(H, M) for H in exposures]
    shifts = beta[start : start + count]
    logits = jnp.stack([b[0] for b in beta[start + count :]])
    high = [
        subject_totals(eq["fail"], M) * u[0] - _scaled_exposure(H, u[0])
        for eq, u, H in zip(equations, shifts, exposures)
    ]
    bits = M.get("supportbits")
    if bits is None and logits.size == count:
        # Independent Bernoulli mixing permits K two-point marginal sums.
        logp = log_softmax(jnp.stack((jnp.zeros_like(logits), logits)), axis=0)
        marginal = [
            jnp.logaddexp(-H + logp[0, j], h + logp[1, j])
            for j, (H, h) in enumerate(zip(exposures, high))
        ]
        return _row_contributions(event_sum + sum(marginal), wt, M)

    logp = log_softmax(jnp.append(logits, 0.0))
    if bits is None:
        # On the full grid the first hazard's bit varies fastest.
        joint = jnp.zeros((event_sum.size, 1), dtype=event_sum.dtype)
        for H, h in zip(exposures, high):
            joint = jnp.concatenate(
                (joint - H[:, None], joint + h[:, None]), axis=1
            )
        joint = joint + logp
    else:
        # Eight contiguous lanes speed CPU derivatives for large five- to
        # seven-cell mixtures. Padded lanes have exactly zero weight.
        padded = (
            5 <= bits.shape[0] < 8
            and event_sum.size >= 8192
            and default_backend() == "cpu"
        )
        if padded:
            pad = 8 - bits.shape[0]
            bits = jnp.pad(bits, ((0, pad), (0, 0)), constant_values=False)
            logp = jnp.pad(logp, (0, pad), constant_values=-jnp.inf)
        joint = (
            logp[None, :]
            if padded
            else jnp.zeros((event_sum.size, 1), dtype=event_sum.dtype)
        )
        for j, (H, h) in enumerate(zip(exposures, high)):
            joint = joint + jnp.where(bits[:, j], h[:, None], -H[:, None])
        if not padded:
            joint = joint + logp
    return _row_contributions(event_sum + logsumexp(joint, axis=1), wt, M)


def python_ll(beta, X, wt, M):
    return jnp.sum(python_lli(beta, X, wt, M))


def _hazard_hessian(beta, design, wt, eq):
    flat, unpack = ravel_pytree(beta)

    def objective(parameters):
        baseline, *terms = unpack(parameters)
        event, exposure = _fitted_hazard(
            baseline, design[0], terms, design[1:], eq
        )
        return jnp.sum(wt.ravel() * (event - exposure))

    return hessian(objective)(flat)


def python_hessian(beta, X, wt, M):
    """Return the pooled Hessian in Stata's active coefficient order."""
    equations = _equations(M)
    start = len(equations)
    if len(beta) != start + sum(eq["terms"].size for eq in equations):
        raise ValueError("Blockwise Hessian requires frailty(none).")

    if "first_spell" in M:
        # Match the subject weights in _row_contributions for every spell.
        wt = wt.ravel()[M["first_spell"]][M["spell_owner"]]

    # Stata places all baseline coefficients before the time effects.
    blocks, baseline_order, time_order = [], [], []
    offset = 0
    for j, eq in enumerate(equations):
        stop = start + eq["terms"].size
        block = _hazard_hessian(
            [beta[j], *beta[start:stop]],
            [X[j + 1], *X[start + 1 : stop + 1]],
            wt,
            eq,
        )
        blocks.append(block)
        indices = offset + np.arange(block.shape[0])
        baseline_order.append(indices[: beta[j].size])
        time_order.append(indices[beta[j].size :])
        offset += block.shape[0]
        start = stop
    order = np.concatenate(baseline_order + time_order)
    return block_diag(*blocks)[np.ix_(order, order)]


def mlad_evaluator(beta, X, wt, M):
    """Compile the analytical evaluator against the prepared risk intervals."""
    from toehaz_derivatives import Evaluator

    return Evaluator(beta, X, wt, M, _equations(M), python_ll)
