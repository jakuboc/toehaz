"""Profile the likelihood over subsets of the frailty support."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize


def grid(k):
    return (np.arange(2**k)[:, None] >> np.arange(k)) & 1


def _two_weights(L, offset):
    """Maximize the concave likelihood over one mixing share."""
    first, second = L.T
    delta = first - second
    if not delta.any():
        return offset.sum(), np.full(2, 0.5), np.full_like(L, 0.5)

    def score(p, a, b, difference):
        density = p * a + (1 - p) * b
        if np.any(density == 0):
            return np.inf if p == 0 else -np.inf
        with np.errstate(over="ignore"):
            return np.mean(difference / density)

    # Solve for the smaller share directly so a tiny tail probability is
    # representable even when its complement rounds to one.
    reverse = score(0.5, first, second, delta) > 0
    if reverse:
        first, second, delta = second, first, -delta
    if score(0.0, first, second, delta) <= 0:
        p = 0.0
    else:
        p = brentq(
            score,
            0.0,
            0.5,
            args=(first, second, delta),
            xtol=np.nextafter(0.0, 1.0),
            rtol=1e-15,
            maxiter=1100,
        )
        if abs(score(p, first, second, delta)) > 2e-8:
            raise ArithmeticError("Two-cell mixing scores did not converge")
    shares = np.array([p, 1 - p])
    if reverse:
        shares = shares[::-1]
    density = p * first + (1 - p) * second
    if not np.all(density > 0):
        raise ArithmeticError(
            "Zero fitted density in the two-cell probability solver"
        )
    posterior = (L * shares) / density[:, None]
    return np.log(density).sum() + offset.sum(), shares, posterior


def fit_weights(log_class, *, scalar=True, start=None):
    """Fit weights and check active scores and all admission directions."""
    n, m = log_class.shape
    if m == 1:
        return log_class.sum(), np.ones(1), np.ones((n, 1))
    offset = log_class.max(axis=1)
    if not np.all(np.isfinite(offset)):
        raise FloatingPointError(
            "A subject has no finite component likelihood"
        )
    L = np.exp(log_class - offset[:, None])

    if m == 2 and scalar:
        return _two_weights(L, offset)

    if start is not None:
        start = np.asarray(start, dtype=float)
        if (
            start.shape != (m,)
            or not np.all(start >= 0)
            or abs(start.sum() - 1.0) > 1e-12
        ):
            start = None

    if start is not None and np.all(L.dot(start) >= n * np.finfo(float).tiny):
        try:
            # Newton steps also test admission of every zero-share cell.
            return _polish_weights(L, offset, start, 5, 1e-10)
        except (ArithmeticError, np.linalg.LinAlgError):
            pass
        try:
            return _simplex_weights(L, offset, start)
        except (ArithmeticError, np.linalg.LinAlgError):
            pass
    return _simplex_weights(L, offset, np.full(m, 1 / m))


def _simplex_weights(L, offset, start):
    n, m = L.shape

    def objective(p):
        density = L.dot(p)
        if np.any(density < n * np.finfo(float).tiny):
            return 1e100, np.zeros(m)
        scores = L.T.dot(1 / density) / n
        return -np.log(density).mean(), -scores

    result = minimize(
        objective,
        start,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * m,
        constraints=[
            dict(
                type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones(m)
            )
        ],
        options=dict(ftol=1e-14, maxiter=150),
    )
    p = np.maximum(result.x, 0)
    p[p < 1e-13] = 0
    if not np.isfinite(p.sum()) or p.sum() == 0:
        raise ArithmeticError(
            "Invalid mixing shares from simplex optimization"
        )
    p /= p.sum()
    return _polish_weights(L, offset, p, 50, 2e-8)


def _polish_weights(L, offset, p, maxiter, tol):
    n, m = L.shape
    # Polish on the current face. The inactive-score check can admit a cell
    # removed by SLSQP rounding. No small-weight threshold selects the model.
    for _ in range(maxiter):
        density = L.dot(p)
        if np.any(density < n * np.finfo(float).tiny):
            raise ArithmeticError(
                "Zero fitted density in the probability solver"
            )
        ratio = L / density[:, None]
        scores = ratio.mean(axis=0)
        active = np.flatnonzero(p)
        if max(scores.max() - 1, np.max(np.abs(scores[active] - 1))) <= tol:
            return np.log(density).sum() + offset.sum(), p, ratio * p
        entering = np.argmax(scores)
        if p[entering] == 0:
            active = np.r_[active, entering]
        ref = active[np.argmax(p[active])]
        others = active[active != ref]
        tangent = ratio[:, others] - ratio[:, [ref]]
        step = np.linalg.lstsq(
            tangent.T.dot(tangent) / n, tangent.mean(axis=0), rcond=1e-13
        )[0]
        delta = np.zeros(m)
        delta[others] = step
        delta[ref] = -step.sum()
        if np.any((p == 0) & (delta < 0)) or scores.dot(delta) <= 0:
            delta = -p.copy()
            delta[entering] += 1
        negative = delta < 0
        if not negative.any():
            break
        alpha = min(1.0, np.min(-p[negative] / delta[negative]))
        for _ in range(35):
            q = np.maximum(p + alpha * delta, 0)
            q[q < 1e-14] = 0
            q /= q.sum()
            q_density = L.dot(q)
            if (
                np.all(q_density > 0)
                and (np.log(q_density) - np.log(density)).mean() >= -1e-15
            ):
                p = q
                break
            alpha *= 0.5
        else:
            break
    raise ArithmeticError(
        "Mixing-weight optimality conditions did not converge"
    )


@dataclass
class Fit:
    ll: float
    beta: np.ndarray
    gaps: np.ndarray
    weights: np.ndarray
    fixed: np.ndarray
    floor_checks: np.ndarray

    @property
    def support(self):
        return tuple(np.flatnonzero(self.weights))


class Profile:
    def __init__(
        self,
        base,
        covariance,
        restrictions,
        failures,
        intercepts,
        summary,
        gradient,
        *,
        floor,
        iterate,
        floortol,
        submodel=None,
        linearize=None,
    ):
        self.base, self.failures = base, failures
        self.n, self.k = failures.shape
        self.linearize = linearize
        self.submodel = submodel
        self._pooled = None
        self.bits = grid(self.k)
        self.intercepts = intercepts
        self.summary, self.gradient = summary, gradient
        self.floor, self.iterate, self.floortol = floor, iterate, floortol
        self.basis = null_space(restrictions) if restrictions.size else None
        v = covariance
        if self.basis is not None:
            v = self.basis.T.dot(v).dot(self.basis)
        v = v * self.n
        values, vectors = np.linalg.eigh((v + v.T) / 2)
        scaled = vectors * np.sqrt(np.clip(values, 1e-7, 1e8))
        self.transform = (
            scaled if self.basis is None else self.basis.dot(scaled)
        )
        self.nstruct = len(values)

    def project(self, adjustment):
        """Keep a starting-value adjustment in the feasible directions."""
        if self.basis is None:
            return adjustment
        return self.basis.dot(self.basis.T.dot(adjustment))

    def _solve(self, cells, beta0, gaps0, fixed):
        bits = self.bits[list(cells)]
        varying = np.ptp(bits, axis=0).astype(bool)
        if len(cells) == 1 and self._pooled is not None:
            # Every normalized singleton is the very same pooled model, even
            # with constraints. Only the occupied grid label changes.
            ll, beta = self._pooled
            weights = np.zeros(len(self.bits))
            weights[cells[0]] = 1.0
            return Fit(
                ll,
                beta.copy(),
                np.zeros(self.k),
                weights,
                np.zeros(self.k, bool),
                np.full((self.k, 2), np.nan),
            )

        subset = self.submodel is not None and 0 < varying.sum() < self.k
        try:
            if subset:
                return self._solve_subset(
                    cells, beta0, gaps0, fixed, bits, varying
                )
            fit = self._optimize(cells, beta0, gaps0, fixed, bits, varying)
        except (ArithmeticError, np.linalg.LinAlgError):
            if not subset and len(cells) != 2:
                raise
            # Retry a stalled fast path with the original joint optimization
            # and simplex solver, under the same convergence criteria.
            fit = self._optimize(
                cells, beta0, gaps0, fixed, bits, varying, scalar_weights=False
            )
        if len(cells) == 1:
            self._pooled = fit.ll, fit.beta.copy()
        return fit

    def _solve_subset(self, cells, beta0, gaps0, fixed, bits, varying):
        # At a constant margin the normalized gap is zero. Its whole
        # hazard factors out, including its event term and time effects.
        which = tuple(np.flatnonzero(varying))
        model, columns, constant_ll = self.submodel(which)
        codes = bits[:, varying] @ (1 << np.arange(len(which)))
        partial = model._optimize(
            codes,
            beta0[columns],
            gaps0[varying],
            fixed[varying],
            bits[:, varying],
            np.ones(len(which), dtype=bool),
        )
        beta = self.base.copy()
        beta[columns] = partial.beta
        gaps = np.zeros(self.k)
        gaps[varying] = partial.gaps
        weights = np.zeros(len(self.bits))
        weights[list(cells)] = partial.weights[codes]
        return Fit(
            constant_ll + partial.ll,
            beta,
            gaps,
            weights,
            fixed.copy(),
            np.full((self.k, 2), np.nan),
        )

    def _optimize(
        self, cells, beta0, gaps0, fixed, bits, varying, *, scalar_weights=True
    ):
        low_bits = (1 - bits).astype(float)
        high_bits = bits.astype(float)
        free = np.flatnonzero(varying & ~fixed)
        gaps = np.where(fixed, self.floor, 0.0)
        transform = self.transform
        z = np.zeros(transform.shape[1])
        x = np.r_[z, np.clip(gaps0[free], self.floor, 0)]
        bounds = [(None, None)] * len(z) + [(self.floor, 0)] * len(free)

        # Neighboring optimizer evaluations typically have similar optimal
        # probabilities. Each new face and independent restart starts fresh.
        last_shares = None

        def evaluate(x, report=False):
            nonlocal last_shares
            beta = beta0 + transform.dot(x[: len(z)])
            gaps[free] = x[len(z) :]
            transpose = None
            if self.linearize is None or report:
                event, H = self.summary(beta)
            else:
                event, H, transpose = self.linearize(beta)
            rate = np.exp(gaps)
            if not np.all(np.isfinite(H)) or not np.isfinite(event):
                raise FloatingPointError("Nonfinite integrated hazard")
            # Sum the low and high contributions separately to retain precision
            # when H is large and the high-bit hazard is close to zero.
            high = self.failures * gaps - H * rate
            # One contiguous column per type speeds reductions over subjects.
            log_class = (high_bits.dot(high.T) - low_bits.dot(H.T)).T
            ll, p, posterior = fit_weights(
                log_class, scalar=scalar_weights, start=last_shares
            )
            if len(cells) > 2 and scalar_weights:
                last_shares = p
            ll += event
            if report:
                weights = np.zeros(len(self.bits))
                weights[list(cells)] = p
                return Fit(
                    ll,
                    beta,
                    gaps.copy(),
                    weights,
                    fixed.copy(),
                    np.full((self.k, 2), np.nan),
                )
            q1 = posterior.dot(high_bits)
            q0 = posterior.dot(low_bits)
            weights = q0 + q1 * rate
            structural = (
                self.gradient(beta, weights)
                if transpose is None
                else transpose(weights)
            )
            gap_score = (q1 * (self.failures - H * rate)).sum(axis=0)
            return -ll / self.n, -np.r_[
                structural.dot(transform), gap_score[free]
            ] / self.n

        if not len(x):
            return evaluate(x, True)

        # A longer curvature history can cut expensive evaluations on larger
        # designs. Give a stalled fit another try with the original history.
        def optimize(history):
            result = minimize(
                evaluate,
                x,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=dict(
                    maxiter=self.iterate,
                    maxcor=history,
                    ftol=2e-15,
                    gtol=1e-9,
                    maxls=40,
                ),
            )
            projected = result.jac.copy()
            for i in range(len(z), len(x)):
                if result.x[i] <= self.floor + 1e-9:
                    projected[i] = min(projected[i], 0)
                if result.x[i] >= -1e-9:
                    projected[i] = max(projected[i], 0)
            if (
                not result.success
                or not np.all(np.isfinite(projected))
                or np.max(np.abs(projected)) > 2e-5
            ):
                raise ArithmeticError(
                    f"Structural optimization: {result.message}"
                )
            return evaluate(result.x, True)

        history = max(10, min(30, len(x)))
        try:
            return optimize(history)
        except (ArithmeticError, np.linalg.LinAlgError):
            if history == 10:
                raise
            last_shares = None
            return optimize(10)

    def _start(self, cells, parent, scale):
        """Adjust intercepts for the proposed support and initial gaps."""
        bits = self.bits[list(cells)]
        varying = np.ptp(bits, axis=0).astype(bool)
        gaps = np.where(varying, -scale, 0.0)
        beta = self.base if parent is None else parent.beta
        p0 = np.full(len(cells), 1 / len(cells))
        old_mean = np.ones(self.k)
        if parent is not None:
            old = np.ptp(self.bits[list(parent.support)], axis=0).astype(bool)
            gaps[old & varying] = np.clip(parent.gaps[old & varying], -8, -0.2)
            old_mean = parent.weights.dot(np.exp(self.bits * parent.gaps))
            shared = parent.weights[list(cells)]
            if shared.sum():
                p0 = 0.5 * p0 + 0.5 * shared / shared.sum()
        # A seed with pooled intercepts and only downward rate shifts can
        # put all weight on the pooled type before the gaps have moved.
        adjustment = np.zeros_like(beta)
        adjustment[self.intercepts] = np.log(
            old_mean / p0.dot(np.exp(bits * gaps))
        )
        return beta + self.project(adjustment), gaps

    def fit(self, cells, parent, scale, embedded=False):
        if embedded:
            # At the parent's locations the full simplex contains its weights.
            # Other starts can move away from stationary singleton margins.
            beta, gaps = parent.beta, parent.gaps
        else:
            beta, gaps = self._start(cells, parent, scale)
        fit = self._solve(cells, beta, gaps, np.zeros(self.k, bool))
        # Changing a constant one-bit to a normalized singleton shifts the
        # intercept. Refit under the original structural restrictions.
        if len(fit.support) < len(cells):
            return self.fit_reduced(fit)
        return self.check_floor(fit)

    def fit_reduced(self, fit):
        bits = self.bits[list(fit.support)]
        varying = np.ptp(bits, axis=0).astype(bool)
        gaps = fit.gaps.copy()
        gaps[~varying] = 0
        previous = fit
        beta = fit.beta.copy()
        adjustment = np.zeros_like(beta)
        adjustment[self.intercepts] = bits[0] * ~varying * fit.gaps
        beta += self.project(adjustment)
        fit = self._solve(fit.support, beta, gaps, fit.fixed & varying)
        fit.floor_checks[fit.fixed] = previous.floor_checks[fit.fixed]
        if len(fit.support) < len(previous.support):
            return self.fit_reduced(fit)
        return self.check_floor(fit)

    def check_floor(self, fit):
        # A numerical stop on a nearly flat tail often precedes the floor.
        # Compare observed log likelihood after refitting free terms.
        varying = np.ptp(self.bits[list(fit.support)], axis=0).astype(bool)
        candidate = (
            varying & (fit.gaps <= max(self.floor + 1e-7, -10.0)) & ~fit.fixed
        )
        original_ll = fit.ll
        for j in np.flatnonzero(candidate):
            fixed = fit.fixed.copy()
            fixed[j] = True
            fit.floor_checks[j, 0] = fit.gaps[j]
            try:
                bounded = self._solve(fit.support, fit.beta, fit.gaps, fixed)
            except (ArithmeticError, np.linalg.LinAlgError):
                if fit.gaps[j] <= self.floor + 1e-7:
                    raise
                continue
            fit.floor_checks[j, 1] = bounded.ll - fit.ll
            if bounded.ll >= original_ll - self.floortol:
                bounded.floor_checks = fit.floor_checks.copy()
                fit = bounded
                remaining = np.ptp(
                    self.bits[list(fit.support)], axis=0
                ).astype(bool)
                if not np.array_equal(varying, remaining):
                    return self.fit_reduced(fit)
        return fit


def _forward_pairs(allowed):
    # Bits shared by both cells have zero gap. Retain the distinct starting
    # intercepts used when the pair includes the initial pooled cell.
    seen = set()
    for a, b in combinations(allowed, 2):
        key = (a & ~b, b & ~a, a == allowed[0])
        if key not in seen:
            seen.add(key)
            yield a, b


def search(
    model,
    allowed,
    starts,
    maxpoints,
    criterion,
    lltol,
    log=None,
    warm=None,
    *,
    progress=None,
):
    """Grow the support across plateaus and compare with the full grid."""
    allowed = tuple(sorted(allowed))
    m = len(allowed)
    by_size = {}
    bic_fits = {}

    def degrees(fit):
        margins = np.ptp(model.bits[list(fit.support)], axis=0).sum()
        return model.nstruct + margins + len(fit.support) - 1

    def bic(fit):
        return -2 * fit.ll + np.log(model.n) * degrees(fit)

    def track(items, stage, total):
        if progress is None:
            yield from items
            return
        progress(stage, 0, total)
        for done, item in enumerate(items, 1):
            yield item
            progress(stage, done, total)

    # Attempts, converged fits, and converged starts spanning the candidate.
    counts = np.zeros((maxpoints, 3), dtype=int)
    pooled = model.fit((allowed[0],), None, 1.0)
    by_size[1] = bic_fits[1] = pooled
    counts[0] = 1, 1, 1
    best_parent = pooled
    grown = (allowed[0],)

    def attempt(face, parent, scale, embedded=False):
        counts[len(face) - 1, 0] += 1
        try:
            fit = model.fit(face, parent, scale, embedded=embedded)
            # Distinct cells coincide if a free gap is estimated exactly zero.
            while True:
                bits = model.bits[list(fit.support)][:, fit.gaps != 0]
                _, first = np.unique(bits, axis=0, return_index=True)
                if len(first) == len(bits):
                    break
                reduced = tuple(sorted(np.asarray(fit.support)[first]))
                fit = model.fit(reduced, fit, scale)
        except (ArithmeticError, np.linalg.LinAlgError):
            return None
        counts[len(face) - 1, 1] += 1
        # A smaller embedded solution can be stationary when its added
        # types coincide. Fresh starts separate every varying margin. A
        # stored or embedded fit also qualifies if it already spans this
        # whole face. The fitted shares may legitimately collapse to one.
        if not embedded or parent.support == tuple(face):
            counts[len(face) - 1, 2] += 1
        k = len(fit.support)
        if k not in by_size or fit.ll > by_size[k].ll:
            by_size[k] = fit
        if k not in bic_fits or bic(fit) < bic(bic_fits[k]):
            bic_fits[k] = fit
        return fit

    if warm is not None:
        if len(warm.support) > maxpoints or not set(warm.support).issubset(
            allowed
        ):
            raise ValueError(
                "Warm support conflicts with maxpoints() or exclude()."
            )
        if progress:
            progress("Stored starting fit", 0, 1)
        initial = attempt(warm.support, warm, 1.6, embedded=True)
        if progress:
            progress("Stored starting fit", 1, 1)
        if initial is None:
            raise ValueError(
                "The supplied starting support could not be refitted."
            )
    for size in range(2, maxpoints + 1):
        faces = (
            list(_forward_pairs(allowed))
            if size == 2
            else (
                tuple(sorted((*grown, c))) for c in allowed if c not in grown
            )
        )
        winner, best_face = None, None
        total = len(faces) if size == 2 else m - len(grown)
        before = counts[size - 1].copy()
        for face in track(faces, f"Forward search ({size} cells)", total):
            candidate = attempt(face, best_parent, 1.6)
            if candidate is not None and (
                winner is None or candidate.ll > winner.ll
            ):
                winner, best_face = candidate, face
        if log:
            log(
                size,
                max(f.ll for f in by_size.values()),
                counts[size - 1] - before,
            )
        if winner is None:
            # Try the largest model even if an earlier stage failed.
            break
        if size in by_size and by_size[size].ll > winner.ll:
            winner = by_size[size]
            best_face = winner.support
        grown, best_parent = best_face, winner
    if maxpoints > 1:
        # Independent starts avoid inheriting every label and local maximum
        # from a single greedy sequence. A user cap is respected throughout.
        faces = allowed if maxpoints == m else tuple(sorted(grown))
        if len(faces) < maxpoints:
            faces = allowed[:maxpoints]
        eligible = [
            fit for fit in by_size.values() if set(fit.support).issubset(faces)
        ]

        # Include the embedded start in the count when it is available.
        def restarts():
            if eligible:
                yield max(eligible, key=lambda fit: fit.ll), 1.6, True
            for trial in range(starts):
                yield (
                    None,
                    (1.0, 3.0, 5.0)[trial % 3] * (1 + 0.15 * (trial // 3)),
                    False,
                )

        for parent, scale, embedded in track(
            restarts(),
            f"Restarts ({len(faces)} cells)",
            starts + bool(eligible),
        ):
            attempt(faces, parent, scale, embedded=embedded)

    # Refit every one-cell deletion from the best large-support solutions.
    # This can find a smaller matching face missed by forward additions.
    for k in range(maxpoints, 1, -1):
        if k in by_size:
            parent = by_size[k]
            if k > 2:
                for c in track(
                    parent.support,
                    f"Deletion checks ({k} to {k - 1} cells)",
                    k,
                ):
                    attempt(
                        tuple(i for i in parent.support if i != c), parent, 1.6
                    )

    best_ll = max(f.ll for f in by_size.values())
    path = np.full((maxpoints, 8), np.nan)
    path[:, 5:] = counts
    for limit in range(1, maxpoints + 1):
        feasible = [k for k in by_size if k <= limit]
        if criterion == "ll":
            k = max(feasible, key=lambda k: (by_size[k].ll, -k))
            fit = by_size[k]
        else:
            k = min(feasible, key=lambda k: (bic(bic_fits[k]), k))
            fit = bic_fits[k]
        path[limit - 1, :5] = (
            fit.ll,
            best_ll - fit.ll,
            k,
            degrees(fit),
            bic(fit),
        )
    if criterion == "ll":
        chosen = min(k for k, f in by_size.items() if best_ll - f.ll <= lltol)
        selected = by_size[chosen]
    else:
        selected = min(
            bic_fits.values(), key=lambda f: (bic(f), len(f.support))
        )
    full_checked = maxpoints == m and counts[-1, 2] > 0
    return selected, path, full_checked
