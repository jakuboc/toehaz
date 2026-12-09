"""Covariate support for predictions from fitted Stata equations."""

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
