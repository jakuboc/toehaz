"""Search over joint frailty cells using the pooled toehaz design."""

import importlib
from functools import lru_cache
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np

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


def _sparse_operator(matrix):
    """Sparse linear map with its exact transpose for JAX reverse-mode AD."""
    transpose = matrix.T.tocsr()

    def matvec(a, x):
        out = jax.ShapeDtypeStruct((a.shape[0],), x.dtype)

        def multiply(v):
            return a.dot(np.asarray(v)).astype(v.dtype, copy=False)

        return jax.pure_callback(multiply, out, x)

    @jax.custom_vjp
    def apply(x):
        return matvec(matrix, x)

    def forward(x):
        return matvec(matrix, x), None

    def backward(_, cotangent):
        return (matvec(transpose, cotangent),)

    apply.defvjp(forward, backward)
    return apply


def _search_operators(data, design):
    equations = ll._equations(data)
    if jax.default_backend() != "cpu" or not hasattr(jax, "pure_callback"):
        return [(None, None)] * len(equations)
    if toehaz_sparse.FULL_AD:
        # The matrices are already part of M, passed to JIT as sample data.
        return None
    # Older JAX releases can still use reverse-only products during the search.
    return [
        toehaz_sparse.operators(eq, X, _sparse_operator)
        for eq, X in zip(equations, design[1:])
    ]


def _structural_functions(data, design, operators=None):
    ends = np.cumsum([v.shape[1] for v in design[1:]])[:-1].tolist()

    def components(b, X, M):
        blocks = jnp.split(b, ends)
        event, H, _ = ll._hazard_components(blocks, X, M, operators)
        return event.sum(), ll.subject_totals(jnp.stack(H, axis=1), M)

    values = jax.jit(components)

    def weighted(b, w, X, M):
        event, H = components(b, X, M)
        return event - (w * H).sum()

    score = jax.jit(jax.grad(weighted))

    # Pass sample arrays as run-time arguments to JIT on production-sized data.
    # Use the exact time, calendar and trigger design from mlad.
    def summary(b):
        event, H = values(b, design, data)
        return float(event), np.asarray(H)

    def gradient(b, w):
        return np.asarray(score(b, w, design, data))

    # Compile the forward and reverse passes once for this design. The
    # reverse pass consumes the posterior weights found by the simplex fit.
    @jax.jit
    def forward(b, X, M):
        return jax.vjp(lambda v: components(v, X, M), b)

    @jax.jit
    def backward(pullback, w):
        return pullback((jnp.ones((), dtype=w.dtype), -w))[0]

    def linearize(b):
        (event, H), pullback = forward(b, design, data)

        def score_at_b(w):
            return np.asarray(backward(pullback, w))

        return float(event), np.asarray(H), score_at_b

    return summary, gradient, linearize


def _independent_hazards(
    data, design, base, covariance, pooled_ll, options, operators=None
):
    """Build and compile each required subset once during this search."""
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
        summary, gradient, linearize = _structural_functions(M, X, subset)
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
    summary, gradient, linearize = _structural_functions(
        data, design, operators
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
            data, design, beta, V, event - H.sum(), options, operators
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
        seed = matrix("seedb")[0, : len(base)][active]
        step = model.transform
        seed = beta + step.dot(
            np.linalg.lstsq(step, seed - beta, rcond=None)[0]
        )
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
