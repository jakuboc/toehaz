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
    error = np.max(np.abs(x @ vectors.T), axis=0)
    rounded = (error > 1e-12) & (error < 1e-5)
    return vectors[rounded].tolist(), error[rounded].tolist()


def fitted_design(equations, names, omitted, column):
    """Save observed factor levels and linear dependencies among design rows."""
    factors = set()
    variables = set()
    groups = defaultdict(list)
    check = set()
    for eq, term, omit in zip(equations, names, omitted):
        if not (eq.startswith(("hazard", "dur"))):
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


def _rate_nullspace(eq, blocks, joint_only):
    """Null directions of the interval log rates, using bounded-size QR."""
    from scipy.linalg import null_space

    offsets = np.r_[0, np.cumsum([v.shape[1] for v in blocks])]
    p = int(offsets[-1])
    if "log_time" in eq:
        owner = np.flatnonzero(np.isfinite(np.asarray(eq["log_time"])))
        bands = np.empty((len(owner), 0), dtype=int)
    else:
        owner = np.asarray(eq["owner"])
        bands = np.asarray(eq["segment"])
    blocks = [np.asarray(v) for v in blocks]

    def design(ids):
        spells, terms = owner[ids], bands[ids]
        x = np.zeros((len(spells), p))
        x[:, : offsets[1]] = blocks[0][spells]
        for band in terms.T:
            for k in np.unique(band):
                if k:
                    active = band == k
                    x[active, offsets[k] : offsets[k + 1]] = blocks[k][
                        spells[active]
                    ]
        return x

    def basis(r):
        scale = np.linalg.norm(r, axis=0)
        scale[scale == 0] = 1
        null = null_space(r / scale, rcond=1e-11)
        null[np.abs(null) < 1e-12] = 0
        if joint_only and not np.any(np.abs(null[-1]) > 1e-9):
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


def interaction_aliases(equations, design, pairs, restricted):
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
    bases, joint = {}, []
    for j in pairs:
        blocks = layouts[j]
        basis = _rate_nullspace(
            equations[j], [design[i + 1] for i in blocks], True
        )
        if basis.shape[1]:
            if not restricted:
                raise ValueError(
                    f"The shift interaction in hazard {j + 1} is collinear "
                    "with other fitted log-rate terms. Remove the interaction "
                    "or supply identifying constraints."
                )
            bases[j] = basis
            joint.append(slots[blocks[-1]][-1])
    if not joint:
        return None

    # Restrictions can link otherwise unidentified directions across hazards.
    # Only a deficient, constrained fit needs the other hazards' null spaces.
    columns = []
    for j, blocks in enumerate(layouts):
        basis = bases.get(j)
        if basis is None:
            basis = _rate_nullspace(
                equations[j], [design[i + 1] for i in blocks], False
            )
        if basis.shape[1]:
            indices = np.concatenate([slots[i] for i in blocks])
            span = np.zeros((sum(widths), basis.shape[1]))
            span[indices] = basis
            columns.append(span)
    return joint, np.column_stack(columns)


def unresolved_interaction(aliases, constraints):
    """Does an allowed null direction change an interaction coefficient?"""
    from scipy.linalg import null_space

    joint, basis = aliases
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
    effects = basis[joint]
    tolerance = 1e-9 * np.linalg.norm(effects, axis=1, keepdims=True)
    return np.any(np.abs(effects @ surviving) > tolerance)
