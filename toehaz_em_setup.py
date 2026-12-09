"""Set up EM using the pooled mlad sample and integrated hazards."""

import importlib
import itertools

import numpy as np

import toehaz_em
import toehaz_ll as ll

# mlad reloads its setup on each pooled fit. Follow the active ado path when
# a Stata session switches installations or picks up an updated EM helper.
em = importlib.reload(toehaz_em)

# The Stata wrapper chooses this setup module only for the preliminary fit.
# Keep the designs until e(b) is available, then retain only N by K summaries.
_design = None
_prepared = None


def clear():
    global _design, _prepared
    _design = _prepared = None


def mlad_setup(data):
    clear()
    ll.mlad_setup(data)


def mlad_setup_design(data, design):
    global _design
    ll.mlad_setup_design(data, design)
    _design = (data, design)


def _summaries(data, design, coefficients):
    from jax import jit

    widths = [x.shape[1] for x in design[1:]]
    if sum(widths) != coefficients.size:
        raise ValueError(
            "The pooled design and active Stata coefficients disagree."
        )
    beta = np.split(coefficients, np.cumsum(widths)[:-1])
    equations = ll._equations(data)
    event_sum = 0.0
    exposure, failures = [], []
    start = len(equations)
    hazard = jit(ll._hazard)
    for j, eq in enumerate(equations):
        stop = start + eq["terms"].size
        xb = design[j + 1] @ beta[j]
        event, total = hazard(
            xb, beta[start:stop], design[start + 1 : stop + 1], eq
        )
        event_sum += np.asarray(event).sum()
        exposure.append(np.asarray(total))
        failures.append(np.asarray(eq["fail"]))
        start = stop
    if start != len(beta):
        raise ValueError(
            "EM requires the fitted no-frailty coefficient layout."
        )
    return (
        np.asarray(ll.subject_totals(np.column_stack(exposure), data)),
        np.asarray(ll.subject_totals(np.column_stack(failures), data)),
        event_sum,
    )


def prepare(template, omit, cns, hazards, frailty, pooled_ll, supportbits=""):
    """Align the pooled design with Stata's restrictions once per fit."""
    from sfi import Matrix

    global _design, _prepared
    data, design = _design
    _design = None
    base = np.asarray(Matrix.get(template, rows=0), dtype=float)
    omitted = np.asarray(Matrix.get(omit, rows=0), dtype=bool)
    nlogits = (2**hazards - 1) if frailty == "joint" else hazards
    support = (
        np.asarray(Matrix.get(supportbits), dtype=int) if supportbits else None
    )
    if support is not None:
        nlogits = len(support) - 1
    nstruct = len(base) - hazards - nlogits
    if omitted.size != nstruct or len(ll._equations(data)) != hazards:
        raise ValueError(
            "EM and the pooled Stata equations have different layouts."
        )
    active = np.flatnonzero(~omitted)
    ends = np.cumsum([x.shape[1] for x in design[1 : hazards + 1]]) - 1
    intercepts = active[ends]
    base[nstruct:] = 0.0
    warm = np.r_[intercepts, np.arange(nstruct, base.size)]
    restrictions = None
    if cns:
        C = np.asarray(Matrix.get(cns), dtype=float)
        if C.shape[1] != len(base) + 1:
            raise ValueError(
                "Stata constraint matrix does not match the joint model."
            )
        R, rhs = C[:, :-1], C[:, -1]
        conditional = rhs - np.einsum("ij,j->i", R, base)
        # Entirely structural restrictions were imposed in the pooled fit.
        moving = np.any(R[:, warm] != 0, axis=1)
        if not np.allclose(conditional[~moving], 0, rtol=0, atol=1e-8):
            raise ValueError(
                "Pooled estimates violate a structural constraint."
            )
        if moving.any():
            restrictions = R[moving][:, warm], conditional[moving]

    exposure, failures, event_sum = _summaries(data, design, base[active])
    if not np.isclose(
        event_sum - exposure.sum(), pooled_ll, rtol=1e-10, atol=1e-8
    ):
        raise ValueError(
            "EM cumulative hazards do not reproduce the pooled log likelihood."
        )
    _prepared = (
        base,
        warm,
        exposure,
        failures,
        event_sum,
        frailty,
        restrictions,
        support,
    )


def _initial_values(
    exposure, failures, frailty, constraints, trial, support=None
):
    k = failures.shape[1]
    nlogits = 2**k - 1 if frailty == "joint" else k
    if support is not None:
        nlogits = len(support) - 1
    logits = np.zeros(nlogits)
    size = (1.4, 0.8, 2.0)[(trial - 1) % 3] * (1 + 0.1 * ((trial - 1) // 3))
    if frailty == "joint" and trial > 1:
        bits = (np.arange(nlogits)[:, None] >> np.arange(k)) & 1
        if support is not None:
            bits = support[:-1]
        counts = bits.sum(axis=1)
        tilt = 1 if trial % 2 == 0 else -1
        logits = tilt * counts * (k - counts) / (k - 1)
        if support is not None:
            ref = support[-1].sum()
            logits -= tilt * ref * (k - ref) / (k - 1)

    if constraints is None:
        return em.centered_start(
            np.full(k, size if support is None else -size),
            logits,
            frailty=frailty,
            support=support,
        )

    R, rhs = constraints
    # Center at the feasible mixing weights for pure logit restrictions.
    pure = ~np.any(R[:, : 2 * k], axis=1)
    if pure.any():
        A = R[pure, 2 * k :]
        logits += np.linalg.lstsq(A, rhs[pure] - A @ logits, rcond=None)[0]

    # Bound the cost of choosing labels in a 16- or 32-cell model. Each
    # EM updates and the fitted likelihood use the full estimation sample.
    limit = min(len(exposure), max(2048, 131072 // (2**k)))
    rows = np.linspace(0, len(exposure) - 1, limit, dtype=int)
    h, d = exposure[rows], failures[rows]
    best, best_ll = None, -np.inf
    # Swapping support labels also shifts the reference intercept.
    for sign in itertools.product((1, -1), repeat=k):
        seed = em.centered_start(
            size * np.asarray(sign), logits, frailty=frailty, support=support
        )
        try:
            feasible, history = em.em_warmup(
                h,
                d,
                seed,
                frailty=frailty,
                constraints=constraints,
                steps=0,
                support=support,
            )
        except FloatingPointError:
            continue
        if best is None or history[0] > best_ll:
            best, best_ll = feasible, history[0]
    if best is None:
        raise ValueError(
            "No feasible sign combination has finite starting likelihood."
        )
    return best


def candidate(destination, trial, steps):
    """Write starting values with stripes and the two likelihood values."""
    from sfi import Macro, Matrix

    (
        base,
        warm,
        exposure,
        failures,
        event_sum,
        frailty,
        restrictions,
        support,
    ) = _prepared
    seed = _initial_values(
        exposure, failures, frailty, restrictions, trial, support
    )
    theta, history = em.em_warmup(
        exposure,
        failures,
        seed,
        frailty=frailty,
        constraints=restrictions,
        steps=steps,
        support=support,
    )
    result = base.copy()
    result[warm] += theta
    Matrix.store(destination, result[None, :].tolist())
    Macro.setLocal("em_before", str(float(event_sum + history[0])))
    Macro.setLocal("em_after", str(float(event_sum + history[-1])))
    Macro.setLocal("em_used", str(len(history) - 1))
