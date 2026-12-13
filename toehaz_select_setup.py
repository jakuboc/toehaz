"""Search over joint frailty cells using the pooled toehaz design."""

import importlib
from functools import lru_cache
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum

import toehaz_em_setup as setup
import toehaz_ll as ll
import toehaz_search
import toehaz_sparse

# Refresh the search module when mlad reloads this setup.
search_engine = importlib.reload(toehaz_search)


def _show(message):
    from sfi import SFIToolkit

    SFIToolkit.displayln(message)
    SFIToolkit.pollnow()


def _progress_bar(write):
    last_update = 0.0

    def report(stage, done, total):
        nonlocal last_update
        now = monotonic()
        # Always show a stage starting, its first result, and its completion.
        if total > 5 and 1 < done < total and now - last_update < 5:
            return
        last_update = now
        filled = 16 * done // total
        bar = "#" * filled + "." * (16 - filled)
        write(f"{stage}  [{bar}]  {done}/{total}")

    return report


def mlad_setup(data):
    """Set up the selector's pooled fit with progress output."""
    setup.clear()
    report = _progress_bar(_show)
    ll.mlad_setup(
        data,
        lambda done, total: report(
            "Pooled risk intervals (hazards)", done, total
        ),
    )


def mlad_setup_design(data, design):
    _show("Preparing the time effects for the pooled model")
    setup.mlad_setup_design(data, design)
    _show("Evaluating the initial pooled likelihood and derivatives")


class _SearchMap:
    """Sparse products for older JAX releases without the extension API."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.transposed = matrix.T.tocsr()

    @staticmethod
    def _multiply(a, x):
        out = jax.ShapeDtypeStruct((a.shape[0],), x.dtype)

        def multiply(v):
            return a.dot(np.asarray(v)).astype(v.dtype, copy=False)

        return jax.pure_callback(multiply, out, x)

    def __call__(self, x):
        return self._multiply(self.matrix, x)

    def transpose(self, x):
        return self._multiply(self.transposed, x)


def _search_operators(data, design):
    equations = ll._equations(data)
    if jax.default_backend() != "cpu" or not hasattr(jax, "pure_callback"):
        return [(None, None)] * len(equations)
    if toehaz_sparse.FULL_AD:
        # The matrices are already part of M, passed to JIT as sample data.
        return None
    return [
        toehaz_sparse.operators(eq, X, _SearchMap)
        for eq, X in zip(equations, design[1:])
    ]


def _time_score(eq, design, bands, weight, owner=None):
    """Sum each residual into the active bands in Stata coefficient order."""
    count = eq["terms"].size
    intercepts = sum(segment_sum(weight, band, count + 1) for band in bands.T)[
        1:
    ]
    blocks = []
    offset = column = 0
    for group, start, stop in ll._slope_groups(eq, design):
        if start > offset:
            blocks.append(intercepts[offset:start])

        # All bands of a trigger use the same covariates. Work with only
        # that group's columns, whether per cell, endpoint or interval.
        if "cell_covars" in eq:
            end = column + design[start].shape[1] - 1
            covars = eq["cell_covars"][:, column:end]
            column = end
        else:
            covars = design[start][:, :-1]
            if owner is not None:
                covars = covars[owner]

        # Zero is the inactive band. Other codes are global term indices.
        active = bands[:, group]
        if start:
            active = jnp.maximum(active - start, 0)
        slopes = segment_sum(
            weight[:, None] * covars, active, stop - start + 1
        )
        block = jnp.column_stack((slopes[1:], intercepts[start:stop]))
        blocks.append(block.ravel())
        offset = stop
    if not blocks:
        return intercepts
    if offset < count:
        blocks.append(intercepts[offset:])
    return jnp.concatenate(blocks)


def _cell_exposure(eq, parts, weights, integral):
    """Apply the transpose of the cached exposure map at fitted rates."""
    safe, xb, intercept, interaction = parts
    count = len(eq["cell_bands"])
    segment, owner = eq["segment"], eq["owner"]

    def factored():
        effects = intercept if interaction is None else intercept + interaction
        by_spell = weights * jnp.exp(xb)
        if integral is None:
            total = segment_sum(eq["width"] * by_spell[owner], segment, count)
        else:
            total = integral.transpose(by_spell)
        return total * jnp.exp(effects)

    def combined():
        exposure = ll._combined_exposure(xb, eq, intercept, interaction)
        used = exposure * weights[owner]
        return segment_sum(used, segment, count)

    return jax.lax.cond(safe, factored, combined)


@jax.jit
def _failure_score(eq, terms):
    """Keep the endpoint band even for failures exactly on a cut."""
    failures = eq["fail"].astype(eq["width"].dtype)
    if "cell_bands" in eq:
        return segment_sum(failures, eq["endpoint"], len(eq["cell_bands"]))
    return _time_score(eq, terms, eq["endpoint"], failures)


def _failure_scores(data, design):
    """Compute fixed time effects once per search, shared by all subsets."""
    equations = ll._equations(data)
    start = len(equations) + 1
    scores = []
    for eq in equations:
        stop = start + eq["terms"].size
        scores.append(
            None
            if "log_time" in eq
            else _failure_score(eq, design[start:stop])
        )
        start = stop
    return tuple(scores)


def _weighted_score(weights, exposure, parts, design, data, operators, events):
    """Evaluate the profile score after optimizing the cell probabilities."""
    if "spell_owner" in data:
        weights = weights[data["spell_owner"]]
    equations = ll._equations(data)
    baseline, timing = [], []
    start = len(equations) + 1
    for j, eq in enumerate(equations):
        product, integral = (
            (eq.get("baseline_product"), eq.get("exposure_product"))
            if operators is None
            else operators[j]
        )
        w = weights[:, j]
        d = eq["fail"].astype(w.dtype)
        residual = d - w * exposure[j]
        baseline.append(
            design[j + 1].T @ residual
            if product is None
            else product.transpose(residual)
        )
        if "log_time" in eq:
            continue

        terms = design[start : start + eq["terms"].size]
        if "cell_bands" in eq:
            bands = eq["cell_bands"]
            used = _cell_exposure(eq, parts[j], w, integral)
            timing.append(_time_score(eq, terms, bands, events[j] - used))
        else:
            used = parts[j][0] * w[eq["owner"]]
            timing.append(
                events[j]
                - _time_score(eq, terms, eq["segment"], used, eq["owner"])
            )
        start += eq["terms"].size
    return jnp.concatenate(baseline + timing)


def _structural_functions(data, design, operators=None, events=None):
    if events is None:
        events = _failure_scores(data, design)
    ends = np.cumsum([v.shape[1] for v in design[1:]])[:-1].tolist()

    def components(b, X, M):
        blocks = jnp.split(b, ends)
        event, H, parts = ll._hazard_components(
            blocks, X, M, operators, return_parts=True
        )
        total = ll.subject_totals(jnp.stack(H, axis=1), M)
        return event.sum(), total, H, parts

    forward = jax.jit(components)
    values = jax.jit(lambda b, X, M: components(b, X, M)[:2])

    @jax.jit
    def weighted(w, H, parts, X, M, fixed):
        return _weighted_score(w, H, parts, X, M, operators, fixed)

    def summary(b):
        event, H = values(b, design, data)
        return float(event), np.asarray(H)

    def linearize(b):
        # Reuse the forward rates across trial mixtures at this same beta.
        event, total, H, parts = forward(b, design, data)

        def score_at_b(w):
            return np.asarray(weighted(w, H, parts, design, data, events))

        return float(event), np.asarray(total), score_at_b

    def gradient(b, w):
        return linearize(b)[2](w)

    return summary, gradient, linearize


def _independent_hazards(
    data,
    design,
    base,
    covariance,
    pooled_ll,
    options,
    operators=None,
    events=None,
):
    """Build and compile each required subset once during this search."""
    if events is None:
        events = _failure_scores(data, design)
    equations = ll._equations(data)
    k = len(equations)
    widths = [v.shape[1] for v in design[1:]]
    columns = np.split(np.arange(len(base)), np.cumsum(widths)[:-1])
    first = np.r_[k, k + np.cumsum([eq["terms"].size for eq in equations])]

    @lru_cache(maxsize=None)
    def submodel(which):
        blocks = list(which)
        for j in which:
            blocks.extend(range(first[j], first[j + 1]))
        indices = np.concatenate([columns[b] for b in blocks])
        X = [design[0], *[design[b + 1] for b in blocks]]
        M = {ll._EQUATIONS[j]: equations[j] for j in which}
        for key in ("first_spell", "spell_owner"):
            if key in data:
                M[key] = data[key]
        subset = None if operators is None else [operators[j] for j in which]
        fixed = tuple(events[j] for j in which)
        summary, gradient, linearize = _structural_functions(
            M, X, subset, fixed
        )
        start = base[indices]
        event, exposure = summary(start)
        constant_ll = pooled_ll - (event - exposure.sum())
        failures = np.column_stack([equations[j]["fail"] for j in which])
        failures = np.asarray(ll.subject_totals(failures, M))
        model = search_engine.Profile(
            start,
            covariance[np.ix_(indices, indices)],
            np.empty((0, len(start))),
            failures,
            np.cumsum([widths[j] for j in which]) - 1,
            summary,
            gradient,
            linearize=linearize,
            **options,
        )
        return model, indices, constant_ll

    return submodel


def run():
    from sfi import Macro, Matrix, Missing

    def local(key):
        return Macro.getLocal(key)

    def put(key, value):
        Macro.setLocal(key, str(value))

    def matrix(key):
        return np.asarray(Matrix.get(local(key)), dtype=float)

    data, design = setup._design
    setup.clear()
    base = matrix("pooled")[0]
    active = ~matrix("omit")[0].astype(bool)
    V = matrix("cov")[np.ix_(active, active)]
    R = (
        matrix("cns")[:, :-1][:, active]
        if local("cns")
        else np.empty((0, active.sum()))
    )
    widths = [v.shape[1] for v in design[1:]]
    k = int(local("hazards"))
    if sum(widths) != active.sum():
        raise ValueError(
            "Pooled coefficients do not match the estimation sample."
        )

    operators = _search_operators(data, design)
    events = _failure_scores(data, design)
    summary, gradient, linearize = _structural_functions(
        data, design, operators, events
    )

    failures = np.column_stack(
        [np.asarray(e["fail"]) for e in ll._equations(data)]
    )
    failures = np.asarray(ll.subject_totals(failures, data))
    beta = base[active]
    event, H = summary(beta)
    if abs(event - H.sum() - float(local("poolll"))) > 1e-6 + 1e-11 * abs(
        event
    ):
        raise ValueError("Search and pooled likelihood do not agree.")
    labels = [
        "p" + "".join(str((c >> j) & 1) for j in range(k)) for c in range(2**k)
    ]
    exclude = local("exclude").split()
    if not set(exclude).issubset(labels):
        raise ValueError("Unknown joint cell in exclude().")
    allowed = [i for i, label in enumerate(labels) if label not in exclude]
    cap = min(len(allowed), int(local("cap")))
    if not cap:
        raise ValueError("At least one joint cell must remain.")
    options = dict(
        floor=float(local("floor")),
        iterate=int(local("iterate")),
        floortol=float(local("floortol")),
    )
    # A structural constraint may link different hazards. Keep the full
    # constrained optimization whenever the caller supplied restrictions.
    submodel = (
        None
        if R.size
        else _independent_hazards(
            data, design, beta, V, event - H.sum(), options, operators, events
        )
    )
    model = search_engine.Profile(
        beta,
        V,
        R,
        failures,
        np.cumsum(widths[:k]) - 1,
        summary,
        gradient,
        submodel=submodel,
        linearize=linearize,
        **options,
    )

    def report(size, ll_value, counts):
        _show(
            f"{size:2} cells allowed   log likelihood "
            f"{ll_value:15.6f}    {counts[1]}/{counts[0]} converged"
        )

    warm = None
    if local("seedb"):
        seed = matrix("seedb")[0, active]
        seed = beta + model.project(seed - beta)
        warm = search_engine.Fit(
            np.nan,
            seed,
            np.clip(matrix("seedg")[0], model.floor, 0),
            matrix("seedp")[0],
            np.zeros(k, bool),
            np.full((k, 2), np.nan),
        )
    visible = local("progress") == "1"
    fit, path, verified = search_engine.search(
        model,
        allowed,
        int(local("multistarts")),
        cap,
        local("criterion"),
        float(local("lltol")),
        report if visible else None,
        warm,
        progress=_progress_bar(_show) if visible else None,
    )
    Matrix.store(local("path"), path.tolist())
    cells = list(fit.support)
    bits = model.bits[cells]
    varying = np.ptp(bits, axis=0).astype(bool)
    fixed = fit.fixed & varying
    Matrix.store(local("atfloor"), [fixed.astype(int).tolist()])
    checks = np.where(
        np.isnan(fit.floor_checks), Missing.getValue(), fit.floor_checks
    )
    Matrix.store(local("floorchecks"), checks.tolist())
    put("cells", " ".join(labels[i] for i in cells))
    put("selectedll", repr(float(fit.ll)))
    put("fullchecked", int(verified))
    put("searchconverged", int(np.all(path[:, 7] > 0)))
    put("ntried", int(path[:, 5].sum()))
    put("nfailed", int((path[:, 5] - path[:, 6]).sum()))
    base[active] = fit.beta
    w = fit.weights[cells]
    initial = (
        np.r_[base, fit.gaps, np.log(w[:-1]) - np.log(w[-1])]
        if len(cells) > 1
        else base
    )
    Matrix.store(local("initial"), [initial.tolist()])
