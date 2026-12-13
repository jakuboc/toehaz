"""Covariate and shift-interaction support for fitted Stata equations."""

import json
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np


def _parts(term):
    """Read Stata's expanded coefficient stripe, including omitted terms."""
    for part in term.split("#"):
        prefix, dot, name = part.partition(".")
        if not dot:
            yield part, None
        else:
            level = re.match(r"[0-9]+", prefix)
            yield name, int(level[0]) if level else None


def _matrix(terms, column, n):
    values = np.ones((n, len(terms)))
    for i, term in enumerate(terms):
        if term == "_cons":
            continue
        for var, level in _parts(term):
            data = column(var)
            values[:, i] *= data if level is None else (data == level)
    return values


def _rounded_dependencies(x, triangular, terms, omitted):
    """Recover dependencies that Stata dropped at the data's precision."""
    retained = np.flatnonzero(~omitted)
    candidates = [
        i
        for i in np.flatnonzero(omitted)
        if not re.search(r"(?:^|#)[0-9]+b\.", terms[i])
    ]
    if not candidates or not len(retained):
        return [], []
    slopes = np.linalg.lstsq(
        triangular[:, retained], triangular[:, candidates], rcond=None
    )[0]
    vectors = np.eye(len(terms))[candidates]
    vectors[:, retained] = -slopes.T
    # Allow the rounding error actually observed in each fitted relation.
    # An explicitly omitted, independent column imposes no such relation.
    residuals = np.einsum("ij,kj->ik", x, vectors)
    error = np.max(np.abs(residuals), axis=0)
    rounded = (error > 1e-12) & (error < 1e-5)
    return vectors[rounded].tolist(), error[rounded].tolist()


def fitted_design(equations, names, omitted, column):
    """Save observed factor levels and dependencies among design rows."""
    factors = set()
    variables = set()
    groups = defaultdict(list)
    check = set()
    for eq, term, omit in zip(equations, names, omitted):
        if not eq.startswith(("hazard", "dur", "post")):
            continue
        groups[eq].append((term, bool(omit)))
        if term == "_cons":
            continue
        for var, level in _parts(term):
            variables.add(var)
            if level is not None:
                factors.add(var)
        # A plain base indicator only sets the factor's reference level.
        if (
            omit and not re.fullmatch(r"[0-9]+b\.[^.#]+", term)
        ) or "#" in term:
            check.add(eq)

    read = lru_cache(maxsize=None)(column)
    levels = {v: np.unique(read(v)).tolist() for v in sorted(factors)}
    aliases = []
    unique = dict.fromkeys(tuple(groups[eq]) for eq in sorted(check))
    for group in unique:
        terms, omitted = zip(*group)
        first = next(
            var for t in terms if t != "_cons" for var, _ in _parts(t)
        )
        x = _matrix(terms, read, len(read(first)))
        scale = np.max(np.abs(x), axis=0)
        scale[scale == 0] = 1
        # QR keeps the SVD small even when the estimation sample is large.
        x /= scale
        triangular = np.linalg.qr(x, mode="r")
        _, singular, right = np.linalg.svd(triangular, full_matrices=True)
        cutoff = np.finfo(float).eps * max(x.shape) * singular[0]
        null = right[np.count_nonzero(singular > cutoff) :]
        rounded, errors = _rounded_dependencies(
            x, triangular, terms, np.asarray(omitted)
        )
        if len(null) or rounded:
            aliases.append(
                (
                    terms,
                    scale.tolist(),
                    null.tolist() + rounded,
                    [0.0] * len(null) + errors,
                )
            )
    return {
        "levels": levels,
        "aliases": aliases,
        "variables": sorted(variables),
    }


def validate_design(spec, column, n):
    """Every requested predictor row must lie in its fitted row space."""
    if not n:
        return
    read = lru_cache(maxsize=None)(column)
    for var, levels in spec["levels"].items():
        if not np.isin(read(var), levels).all():
            raise ValueError(
                f"Unfitted factor level of {var} in prediction data."
            )
    for terms, scale, null, *slack in spec["aliases"]:
        x = _matrix(terms, read, n) / scale
        basis = np.asarray(null).T
        residual = np.abs(x.dot(basis))
        bound = 1e-10 * (1 + np.abs(x).dot(np.abs(basis)))
        if slack:
            bound += np.asarray(slack[0])
        if not np.isfinite(residual).all() or np.any(residual > bound):
            raise ValueError(
                "Prediction is not estimable: the requested covariate values "
                "violate a linear dependency in the fitted design."
            )


def from_stata():
    from sfi import Data, Macro, Matrix

    select = Macro.getLocal("sample")

    def read(name):
        values = Data.get(name, selectvar=select, missingval=np.nan)
        if not values:
            raise ValueError(
                "The saved fit lacks covariate support information. Restore "
                "its estimation sample or refit before forecasting."
            )
        return np.asarray(values, dtype=float).ravel()

    spec = fitted_design(
        Macro.getLocal("equations").split(),
        Macro.getLocal("names").split(),
        Matrix.get(Macro.getLocal("omit"))[0],
        read,
    )
    Macro.setLocal("metadata", json.dumps(spec, separators=(",", ":")))
    Macro.setLocal("variables", " ".join(spec["variables"]))


def _rate_design(blocks):
    """Expand only the active columns of a bounded set of log rates."""
    blocks = [np.asarray(v) for v in blocks]
    offsets = np.r_[0, np.cumsum([v.shape[1] for v in blocks])]

    def rows(spells, terms):
        x = np.zeros((len(spells), offsets[-1]))
        x[:, : offsets[1]] = blocks[0][spells]
        for band in terms.T:
            for k in np.unique(band):
                if k:
                    active = band == k
                    x[active, offsets[k] : offsets[k + 1]] = blocks[k][
                        spells[active]
                    ]
        return x

    return rows


def _rate_nullspace(eq, blocks, watched=None):
    """Null directions of the interval log rates, using bounded-size QR."""
    from scipy.linalg import null_space

    p = sum(v.shape[1] for v in blocks)
    rows = _rate_design(blocks)
    if "log_time" in eq:
        owner = np.flatnonzero(np.isfinite(np.asarray(eq["log_time"])))
        bands = np.empty((len(owner), 0), dtype=int)
    else:
        owner = np.asarray(eq["owner"])
        bands = np.asarray(eq["segment"])

    def design(ids):
        return rows(owner[ids], bands[ids])

    def basis(r):
        scale = np.linalg.norm(r, axis=0)
        scale[scale == 0] = 1
        null = null_space(r / scale, rcond=1e-11)
        null[np.abs(null) < 1e-12] = 0
        if watched is not None and not np.any(np.abs(null[watched]) > 1e-9):
            return np.empty((p, 0))
        return null / scale[:, None]

    # Independence on a subset proves independence in the complete design.
    # Most requests only need this short, spread-out sample of intervals.
    batch = max(512, 2 * p)
    n = len(owner)
    if n > batch:
        probe = np.linspace(0, n - 1, num=batch, dtype=int)
        r = np.linalg.qr(design(probe), mode="r")
        if not basis(r).shape[1]:
            return np.empty((p, 0))
    r = np.empty((0, p))
    batch = max(4096, batch)
    for first in range(0, n, batch):
        x = design(slice(first, first + batch))
        r = np.linalg.qr(np.vstack((r, x)), mode="r")
    return basis(r)


def _interior_probe(probe, average):
    """Certify that the failure mean lies inside the exposure cone."""
    from scipy.optimize import linprog

    n, p = probe.shape
    scale = np.linalg.norm(probe, axis=0)
    if n < p or not np.all(scale):
        return False
    x = probe / scale
    smallest = np.linalg.svd(x, compute_uv=False)[-1]
    if smallest < 1e-9:
        return False

    # A full-rank subset suffices if its rows with strictly positive
    # weights reproduce the mean of ALL failure rows. Every nonzero
    # direction that lowers exposed rates must then lower that mean.
    event = average / scale
    fit = linprog(
        x.mean(axis=0) - event,
        A_ub=np.vstack((x, -event)),
        b_ub=np.zeros(n + 1),
        bounds=(-1, 1),
        options={"primal_feasibility_tolerance": 1e-9},
    )
    dual = getattr(getattr(fit, "ineqlin", None), "marginals", None)
    if not fit.success or fit.fun < -1e-9 or dual is None:
        return False

    # Recover the positive weights from stationarity. Bound the smallest
    # correction needed to make the representation exact by ||r||/s_min.
    # An ambiguous result always goes to the full interval check.
    weights = (1 / n - dual[:-1]) / (1 - dual[-1])
    residual = np.einsum("ij,i->j", x, weights) - event
    return np.linalg.norm(residual) < 0.1 * weights.min() * smallest


def _support_problem(eq, blocks, *, full=False):
    """Return all sufficient information for a possible separating direction.

    Full mode preserves even well-identified hazards in a joint check.
    A restriction can tie a direction in one hazard to a direction with
    a different effect on endpoint densities in another.
    """
    failures = np.flatnonzero(np.asarray(eq["fail"]))
    if "log_time" in eq:
        owner = np.flatnonzero(np.isfinite(np.asarray(eq["log_time"])))
        segment = np.empty((len(owner), 0), dtype=int)
        endpoint = np.empty((len(eq["fail"]), 0), dtype=int)
    else:
        owner = np.asarray(eq["owner"])
        segment = np.asarray(eq["segment"])
        endpoint = np.asarray(eq["endpoint"])
    rows = _rate_design(blocks)
    p = sum(v.shape[1] for v in blocks)
    step = max(512, 2 * p)

    # If each failure contributes positive exposure at its endpoint rate,
    # full rank on even a subset of failures rules out separation. Ties
    # and failures exactly at cuts may require the more general test.
    def exposed(at):
        keys = at.astype(owner.dtype, copy=False)
        last = np.searchsorted(owner, keys, side="right") - 1
        return np.array_equal(owner[last], at) and np.array_equal(
            segment[last], endpoint[at]
        )

    if not full and len(owner) and len(failures) >= p:
        size = min(step, len(failures))
        probe = failures[
            np.linspace(0, len(failures) - 1, num=size, dtype=int)
        ]
        if exposed(probe):
            sample = rows(probe, endpoint[probe])
            scale = np.linalg.norm(sample, axis=0)
            if (
                np.all(scale)
                and np.linalg.matrix_rank(sample / scale, tol=1e-10) == p
                and (size == len(failures) or exposed(failures))
            ):
                return None

    def intervals():
        for i in range(0, len(owner), 4096):
            sl = slice(i, i + 4096)
            yield rows(owner[sl], segment[sl])

    events = np.zeros(p)
    for i in range(0, len(failures), 4096):
        active = failures[i : i + 4096]
        events += rows(active, endpoint[active]).sum(axis=0)
    average = events / max(1, len(failures))
    sample = np.linspace(
        0, len(owner) - 1, num=min(step, len(owner)), dtype=int
    )
    probe = rows(owner[sample], segment[sample])
    if not full and len(owner) > step and _interior_probe(probe, average):
        return None

    exposure = np.zeros(p)
    scale = np.zeros(p)
    for x in intervals():
        scale = np.maximum(scale, np.max(np.abs(x), axis=0))
        exposure += x.sum(axis=0)
    scale = np.maximum(scale, np.abs(average))
    scale[scale == 0] = 1
    return exposure / max(1, len(owner)), events, scale, probe, intervals


def _separates(problems, restriction=None):
    """Look for a direction increasing the log likelihood without bound
    or strictly improving it towards a limit. All exposed rates must be
    nonincreasing and the sum of endpoint log rates nondecreasing. Maximize
    the slack, adding violated exposure rows only as needed.
    """
    from scipy.optimize import linprog

    means, events, scales, probes, intervals = zip(*problems)
    scale = np.concatenate(scales)
    mean = np.concatenate(means) / scale
    event = np.concatenate(events) / scale
    event /= max(1, np.max(np.abs(event)))
    edges = np.cumsum([0] + [len(s) for s in scales])
    blocks = [slice(a, b) for a, b in zip(edges, edges[1:])]
    rows = [-event[None, :], mean[None, :]]
    for block, probe in zip(blocks, probes):
        sample = np.zeros((len(probe), len(scale)))
        sample[:, block] = probe / scale[block]
        rows.append(sample)
    target = None
    if restriction is not None:
        restriction = restriction / scale
        norm = np.max(np.abs(restriction), axis=1)
        restriction = restriction[norm > 0] / norm[norm > 0, None]
        target = np.zeros(len(restriction))
    while True:
        inequalities = np.vstack(rows)
        solution = linprog(
            mean - event,
            A_ub=inequalities,
            b_ub=np.zeros(len(inequalities)),
            A_eq=restriction,
            b_eq=target,
            bounds=(-1, 1),
            options={"primal_feasibility_tolerance": 1e-9},
        )
        if not solution.success:
            raise ValueError("Could not check shift modifier support.")
        if solution.fun >= -1e-9:
            return False
        added = False
        direction = solution.x / scale
        for block, batches in zip(blocks, intervals):
            largest = 1e-8
            row = None
            for x in batches():
                change = np.einsum("ij,j->i", x, direction[block])
                worst = np.argmax(change)
                if change[worst] > largest:
                    largest = change[worst]
                    row = np.zeros((1, len(scale)))
                    row[0, block] = x[worst] / scale[block]
            if row is not None:
                rows.append(row)
                added = True
        if not added:
            return True


def _joint_check(equations, design, layouts, slots, pending):
    """Retain the original rate designs until Stata supplies restrictions."""
    # The likelihood cache replaces segment and endpoint by cell keys.
    # Keep references to the original arrays, without copying their data.
    original = [eq.copy() for eq in equations]
    columns = [
        np.concatenate([slots[i] for i in blocks]) for blocks in layouts
    ]

    def check(constraints):
        # Include every connected hazard. In particular, a slope with no
        # exposure in a second hazard can move freely with a separated one.
        linked = set(pending)
        used = [np.any(constraints[:, col] != 0, axis=1) for col in columns]
        while True:
            active = np.logical_or.reduce([used[j] for j in linked])
            others = {
                j for j, mask in enumerate(used) if (mask & active).any()
            }
            if others <= linked:
                break
            linked.update(others)

        problems, indices = [], []
        for j in sorted(linked):
            problem = pending.get(j)
            if problem is None:
                blocks = [design[i + 1] for i in layouts[j]]
                problem = _support_problem(original[j], blocks, full=True)
            problems.append(problem)
            indices.append(columns[j])
        return _separates(problems, constraints[:, np.concatenate(indices)])

    return check


def interaction_aliases(equations, design, pairs, restricted, modifiers=None):
    """Find structural aliases involving a fitted interaction coefficient."""
    k = len(equations)
    start = k
    layouts = []
    for j, eq in enumerate(equations):
        end = start + eq["terms"].size
        layouts.append([j, *range(start, end)])
        start = end
    widths = [v.shape[1] for v in design[1 : start + 1]]
    slots = np.split(np.arange(sum(widths)), np.cumsum(widths)[:-1])
    modifiers = modifiers or {}
    bases, affected, pending = {}, [], {}
    for j in sorted(set(pairs).union(modifiers)):
        blocks = layouts[j]
        watch = [-1] if j in pairs else []
        offsets = np.cumsum([0] + [widths[i] for i in blocks])
        for trigger, first, count in modifiers.get(j, ()):
            for band, term in enumerate(range(first, first + count), 1):
                block = blocks[term]
                label = f"Hazard {j + 1}, trigger {trigger}, band {band}"
                if widths[block] < 2:
                    raise ValueError(
                        f"{label} has no estimable shift modifiers after "
                        "factor expansion and omissions."
                    )
                watch.extend(range(offsets[term], offsets[term + 1]))
        rate_blocks = [design[i + 1] for i in blocks]
        if j in modifiers:
            problem = _support_problem(equations[j], rate_blocks)
            if problem is None:
                # Both shortcuts also establish full exposure rank.
                continue
            if _separates([problem]):
                if not restricted:
                    raise ValueError(
                        f"The rate design in hazard {j + 1} with shift "
                        "modifiers exhibits separation. Combine bands or "
                        "categories, or impose identifying constraints."
                    )
                pending[j] = problem
        basis = _rate_nullspace(equations[j], rate_blocks, watch)
        if basis.shape[1]:
            if not restricted:
                raise ValueError(
                    f"The shift interaction in hazard {j + 1} is collinear "
                    "with other fitted log-rate terms. Check the active "
                    "bands or supply identifying constraints."
                )
            bases[j] = basis
            if j in modifiers:
                # A restriction could connect this flat direction to a
                # separated slope in a hazard without any modifiers.
                pending[j] = problem
            indices = np.concatenate([slots[i] for i in blocks])
            affected.extend(indices[watch])
    separation = None
    if pending:
        separation = _joint_check(equations, design, layouts, slots, pending)
    if not affected:
        return ([], None, separation) if separation else None

    # Restrictions can link otherwise unidentified directions across hazards.
    # Only a deficient, constrained fit needs the other hazards' null spaces.
    columns = []
    for j, blocks in enumerate(layouts):
        basis = bases.get(j)
        if basis is None:
            basis = _rate_nullspace(
                equations[j], [design[i + 1] for i in blocks]
            )
        if basis.shape[1]:
            indices = np.concatenate([slots[i] for i in blocks])
            span = np.zeros((sum(widths), basis.shape[1]))
            span[indices] = basis
            columns.append(span)
    return affected, np.column_stack(columns), separation


def unresolved_interaction(aliases, constraints):
    """Recheck unsupported interactions using the actual Stata restrictions."""
    from scipy.linalg import null_space

    affected, basis, separation = aliases
    if separation is not None and separation(constraints):
        return (
            "The constraints still allow separation in the modified "
            "shift bands. Combine bands or categories, or restrict "
            "the affected coefficients."
        )
    if basis is None:
        return ""
    c = constraints[:, : len(basis)]
    dot = c @ basis
    # Ignore machine-roundoff violations of a restriction already satisfied
    # identically along all null directions.
    error = 1e-10 * np.abs(c) @ np.abs(basis)
    dot[np.abs(dot) <= error] = 0
    scale = np.linalg.norm(dot, axis=1)
    surviving = null_space(
        dot[scale > 0] / scale[scale > 0, None], rcond=1e-10
    )
    effects = basis[affected]
    tolerance = 1e-9 * np.linalg.norm(effects, axis=1, keepdims=True)
    if np.any(np.abs(effects @ surviving) > tolerance):
        return (
            "The constraints leave an interaction coefficient collinear "
            "with other fitted log-rate terms."
        )
    return ""
