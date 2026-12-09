"""Initialize the toehaz mixture with EM at the pooled slopes."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _log_prob(logits, frailty):
    if frailty == "independent":
        return np.stack(
            (-np.logaddexp(0.0, logits), -np.logaddexp(0.0, -logits))
        )
    raw = np.append(logits, 0.0)  # The all-high cell is the reference.
    return raw - logsumexp(raw)


def centered_start(gaps, logits, frailty="joint", support=None):
    """Match the pooled entry hazard under the initial mixture."""
    gaps, logits = (
        np.asarray(gaps, dtype=float),
        np.asarray(logits, dtype=float),
    )
    logp = _log_prob(logits, frailty)
    if frailty == "joint":
        cells = np.arange(len(logp))
        bits = (
            ((cells[:, None] >> np.arange(len(gaps))) & 1)
            if support is None
            else support
        )
        logp = np.array(
            [
                [logsumexp(logp[bits[:, j] == b]) for j in range(len(gaps))]
                for b in (0, 1)
            ]
        )
    adjustment = -np.logaddexp(logp[0], logp[1] + gaps)
    return np.concatenate((adjustment, gaps, logits))


def _affine_start(theta, constraints):
    """Project onto R theta = r and construct a feasible orthonormal basis."""
    p = theta.size
    if constraints is None:
        return theta, np.eye(p), np.empty(0, dtype=int)
    R, r = (np.asarray(a, dtype=float) for a in constraints)
    r = r.ravel()
    if (
        R.shape != (r.size, p)
        or not np.isfinite(R).all()
        or not np.isfinite(r).all()
    ):
        raise ValueError("Invalid warm-up constraint matrix.")
    nonzero = np.any(R != 0, axis=1)
    if np.any(np.abs(r[~nonzero]) > 1e-8):
        raise ValueError(
            "Fixed pooled coefficients are inconsistent with the constraints."
        )
    if not nonzero.any():
        return theta, np.eye(p), np.empty(0, dtype=int)
    R, r = R[nonzero], r[nonzero]
    scale = np.linalg.norm(R, axis=1)
    R, r = R / scale[:, None], r / scale
    U, s, Vh = np.linalg.svd(R, full_matrices=True)
    rank = np.sum(s > max(R.shape) * np.finfo(float).eps * s[0])
    rows = Vh[:rank]
    theta = theta + rows.T @ ((U[:, :rank].T @ r) / s[:rank] - rows @ theta)
    if not np.allclose(R @ theta, r, rtol=1e-10, atol=1e-8):
        raise ValueError("No feasible warm-up under the supplied constraints.")
    fixed = None
    if np.all(np.count_nonzero(R, axis=1) == 1):
        fixed = np.unique(np.nonzero(R)[1])
    return theta, Vh[rank:].T, fixed


def _scaled(exposure, shift):
    """Scale integrated hazards safely at zero and at extreme shifts."""
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        if np.max(np.abs(shift)) < 700:
            return exposure * np.exp(shift)
        return np.exp(np.log(exposure) + shift)


def _expectation(theta, H, d, frailty, support=None):
    k, n = H.shape
    alpha, gap, logits = theta[:k], theta[k : 2 * k], theta[2 * k :]
    logp = _log_prob(logits, frailty)
    events = np.zeros((2, k))
    exposures = np.zeros((2, k))
    counts = np.zeros_like(logp)
    ll = 0.0
    # Bound peak working memory even with five hazards. The subject dimension
    # is contiguous so operations across cells can use vector loops.
    chunk = min(n, max(4096, 262144 // logp.size))
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        D, A = d[:, sl], H[:, sl]
        low = D * alpha[:, None] - _scaled(A, alpha[:, None])
        high = D * (alpha + gap)[:, None] - _scaled(A, (alpha + gap)[:, None])
        if frailty == "independent":
            low += logp[0, :, None]
            high += logp[1, :, None]
            normalizer = np.logaddexp(low, high)
            if not np.all(np.isfinite(normalizer)):
                return -np.inf, events, exposures, counts
            low, high = np.exp(low - normalizer), np.exp(high - normalizer)
            ll += normalizer.sum()
            for b, q in enumerate((low, high)):
                counts[b] += q.sum(axis=1)
                events[b] += np.einsum("ij,ij->i", q, D)
                exposures[b] += np.einsum("ij,ij->i", q, A)
        else:
            width = A.shape[1]
            scores = np.broadcast_to(logp[:, None], (logp.size, width)).copy()
            for j in range(k):
                # The first hazard's bit varies fastest.
                if support is None:
                    view = scores.reshape(-1, 2, 1 << j, width)
                    view[:, 0] += low[j]
                    view[:, 1] += high[j]
                else:
                    scores += np.where(support[:, j, None], high[j], low[j])
            top = scores.max(axis=0)
            if not np.all(np.isfinite(top)):
                return -np.inf, events, exposures, counts
            scores -= top
            np.exp(scores, out=scores)
            total = scores.sum(axis=0)
            llrow = top + np.log(total)
            ll += llrow.sum()
            scores /= total
            counts += scores.sum(axis=1)
            for j in range(k):
                if support is None:
                    marginals = scores.reshape(-1, 2, 1 << j, width).sum(
                        axis=(0, 2)
                    )
                else:
                    marginals = np.stack(
                        [
                            scores[support[:, j] == b].sum(axis=0)
                            for b in (0, 1)
                        ]
                    )
                events[:, j] += np.einsum("bi,i->b", marginals, D[j])
                exposures[:, j] += np.einsum("bi,i->b", marginals, A[j])
    return ll, events, exposures, counts


def _closed_update(theta, events, exposures, counts, fixed_logits, frailty):
    k = events.shape[1]
    levels = np.stack((theta[:k], theta[:k] + theta[k : 2 * k]))
    active = (events > 0) & (exposures > 0)
    levels[active] = np.log(events[active]) - np.log(exposures[active])
    logits = theta[2 * k :].copy()
    free = np.ones(logits.size, dtype=bool)
    free[fixed_logits] = False
    if frailty == "independent":
        active = free & (counts[0] > 0) & (counts[1] > 0)
        logits[active] = np.log(counts[1, active]) - np.log(counts[0, active])
    elif free.any():
        # A fixed logit fixes odds against the reference cell. Pool the counts
        # of all linked cells, then allocate that mass according to those odds.
        linked = np.r_[~free, True]
        linked_count = counts[linked].sum()
        if linked_count > 0:
            log_reference = np.log(linked_count) - logsumexp(
                np.r_[logits[~free], 0.0]
            )
            active = free & (counts[:-1] > 0)
            logits[active] = np.log(counts[:-1][active]) - log_reference
    return np.concatenate((levels[0], levels[1] - levels[0], logits))


def _restricted_update(theta, basis, events, exposures, counts, frailty):
    """Maximize the complete-data likelihood in feasible coordinates."""
    k = events.shape[1]
    if basis.shape[1] == 0:
        return theta
    scale = counts.sum() if frailty == "joint" else counts[:, 0].sum()

    def objective(z):
        candidate = theta + basis @ z
        levels = np.stack(
            (candidate[:k], candidate[:k] + candidate[k : 2 * k])
        )
        integrated = _scaled(exposures, levels)
        if not np.isfinite(integrated).all():
            return np.inf, np.zeros_like(z)
        logp = _log_prob(candidate[2 * k :], frailty)
        q = np.sum(events * levels - integrated) + np.sum(counts * logp)
        score = events - integrated
        if frailty == "joint":
            score_prob = counts[:-1] - counts.sum() * np.exp(logp[:-1])
        else:
            score_prob = counts[1] - counts.sum(axis=0) * np.exp(logp[1])
        gradient = np.concatenate((score.sum(axis=0), score[1], score_prob))
        return -q / scale, -(basis.T @ gradient) / scale

    z0 = np.zeros(basis.shape[1])
    result = minimize(
        objective,
        z0,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 100},
    )
    if np.isfinite(result.fun) and result.fun < objective(z0)[0]:
        return theta + basis @ result.x
    return theta


def em_warmup(
    exposure,
    failures,
    initial,
    *,
    frailty="joint",
    constraints=None,
    steps=20,
    support=None,
):
    """Update intercept adjustments, two-point gaps and mixing logits.

    exposure contains each subject's cumulative hazard at the pooled slopes and
    intercepts. initial is ordered as K intercept adjustments, K gaps, logits.
    constraints=(R, r) applies R theta = r in those coordinates, conditional on
    all frozen slopes. The likelihood history excludes the pooled event log
    hazards. Its final value ranks starts on the same fit.
    """
    H = np.ascontiguousarray(np.asarray(exposure, dtype=float).T)
    d = np.ascontiguousarray(np.asarray(failures, dtype=float).T)
    if H.ndim != 2 or d.shape != H.shape or H.shape[1] < 1:
        raise ValueError(
            "Warm-up exposures and failures must have equal nonempty "
            "shape (N,K)."
        )
    k = H.shape[0]
    if not 2 <= k <= 5 or frailty not in ("joint", "independent"):
        raise ValueError(
            "EM warm-up requires two to five hazards with joint or "
            "independent frailty."
        )
    if (
        not np.isfinite(H).all()
        or np.any(H < 0)
        or not np.isfinite(d).all()
        or np.any((d < 0) | (d != np.floor(d)))
    ):
        raise ValueError(
            "Warm-up requires finite nonnegative exposures and "
            "nonnegative integer failure counts."
        )
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("Invalid number of EM steps.")
    theta = np.asarray(initial, dtype=float).copy()
    nlogits = k if frailty == "independent" else (1 << k) - 1
    if support is not None:
        support = np.asarray(support)
        if (
            frailty != "joint"
            or support.ndim != 2
            or support.shape[1] != k
            or len(support) < 2
            or not np.isin(support, [0, 1]).all()
            or len(np.unique(support, axis=0)) != len(support)
        ):
            raise ValueError("Invalid joint frailty support for EM.")
        nlogits = len(support) - 1
    if theta.shape != (2 * k + nlogits,) or not np.isfinite(theta).all():
        raise ValueError(
            "Invalid starting vector for the specified frailty distribution."
        )
    theta, basis, fixed = _affine_start(theta, constraints)
    ll, events, exposures, counts = _expectation(theta, H, d, frailty, support)
    if not np.isfinite(ll):
        raise FloatingPointError(
            "The feasible EM starting vector has nonfinite likelihood."
        )
    history = [ll]
    for _ in range(steps):
        if fixed is not None and np.all(fixed >= 2 * k):
            proposal = _closed_update(
                theta, events, exposures, counts, fixed - 2 * k, frailty
            )
        else:
            proposal = _restricted_update(
                theta, basis, events, exposures, counts, frailty
            )
        if np.array_equal(theta, proposal):
            break
        # Retain a feasible, nondecreasing start on flat or nearly empty cells.
        next_ll, events, exposures, counts = _expectation(
            proposal, H, d, frailty, support
        )
        if not np.isfinite(next_ll) or next_ll < ll:
            break
        theta, ll = proposal, next_ll
        history.append(ll)
    return theta, np.asarray(history)
