"""Finite-state and event-time integration for landmark predictions."""

import re

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm, expm_frechet


def stop_links(text, k):
    links = {}
    for pair in re.sub(r"\s*=\s*", "=", text.strip()).split():
        m = re.fullmatch(r"([A-Za-z_]\w*)=(\d+)", pair)
        if not m or not 1 <= int(m[2]) <= k or m[1] in links:
            raise ValueError(
                "Specify eventstop(stopvar=# ...) once per fitted stop "
                "variable."
            )
        links[m[1]] = int(m[2]) - 1
    return links


def closure_links(text, k, causes):
    """Map each permanently closing intermediate process to its blockers."""
    result = {}
    for pair in re.sub(r"\s*=\s*", "=", text.strip()).split():
        match = re.fullmatch(r"(\d+)=(\d+)", pair)
        if not match:
            raise ValueError("Specify closeon(process=event ...).")
        j, source = (int(value) - 1 for value in match.groups())
        if not (0 <= j < k and 0 <= source < k) or j == source or j in causes:
            raise ValueError(
                "closeon() requires a nonterminal process and a "
                "distinct modeled event."
            )
        result.setdefault(j, set()).add(source)
    return result


def forecast_equations(model):
    """Trace dependencies back from the target and competing hazards."""
    needed = np.zeros_like(model.failed)
    active_horizon = model.h.max() > 0 or model.stat == "hazard"
    target = np.ix_(model.keep, model.causes)
    needed[target] = active_horizon & ~model.closed[target]
    pending = np.zeros_like(needed)
    for j in model.track:
        eligible = ~(model.observed[:, j] | model.closed[:, j])
        if np.any((eligible & (model.end[:, j] < model.L))[model.keep]):
            raise ValueError(
                "A tracked event was censored before the landmark."
            )
        pending[model.keep, j] = eligible[model.keep] & active_horizon
        needed[:, j] |= pending[:, j]
    for _ in range(model.K):
        previous = needed.copy()
        for j, triggers in enumerate(model.triggers):
            for r, (source, start, stop, _, _) in enumerate(triggers):
                stopper = model.stop_sources[j][r]
                if source is None:
                    opens = (start < stop) & (
                        (start < model.L + model.h.max())
                        | (
                            (model.stat == "hazard")
                            & (start == model.L + model.h.max())
                        )
                    )
                else:
                    # An unobserved endpoint of the prediction cannot trigger
                    # another transition before the prediction itself ends.
                    opens = model.observed[:, source] | (
                        source not in model.causes
                    )
                    opens &= ~model.closed[:, source]
                active = needed[:, j] & opens & (stop > model.L)
                for k in (source, stopper):
                    if k is None or k in model.causes or k == model.policy:
                        continue
                    # A closed nonfailure is permanent once observed. An open
                    # process censored before the landmark has unknown history.
                    terminal = model.observed[:, k] | model.closed[:, k]
                    relevant = active & ~terminal
                    if np.any(relevant & (model.end[:, k] < model.L)):
                        raise ValueError(
                            "A required modeled event was censored before "
                            "the landmark."
                        )
                    pending[:, k] |= relevant
                    needed[:, k] |= relevant
        for j, blockers in model.blockers.items():
            for source in blockers:
                if source == model.policy or source in model.causes:
                    continue
                relevant = needed[:, j] & ~(
                    model.observed[:, source] | model.closed[:, source]
                )
                if np.any(relevant & (model.end[:, source] < model.L)):
                    raise ValueError(
                        "A required closure event has unknown history."
                    )
                pending[:, source] |= relevant
                needed[:, source] |= relevant
        if np.array_equal(previous, needed):
            break
    return needed, pending


class Projection:
    """One subject's forecast clocks, all measured relative to the landmark."""

    def __init__(self, m, row, force=False):
        self.pairs = {}
        self.target, *self.competing = m.causes
        self.pending = list(np.flatnonzero(m.pending[row]))
        self.hazards = [
            j for j in m.causes if not m.closed[row, j]
        ] + self.pending
        self.blockers = m.blockers
        if force:
            self.hazards = [
                j
                for j in self.hazards
                if m.policy not in self.blockers.get(j, ())
            ]
        self.blocks = {}
        self.triggers = {}
        self.boundaries = set()
        self.lags = {}
        land = m.L[row]
        for j in self.hazards:
            blocks = [(np.empty(0), [m.code[f"hazard{j + 1}"]])]
            for (cuts, values), offset in [
                (m.duration[j], land),
                (m.calendar[j], land + m.O[row]),
            ]:
                if len(cuts):
                    blocks.append((cuts - offset, values))
                    self.boundaries.update(cuts - offset)
            self.blocks[j] = blocks
            if m.pairs[j]:
                self.pairs[j] = (*m.pairs[j], m.code[f"postjoint{j + 1}"])
            triggers = []
            for r, (source, starts, stops, cuts, values) in enumerate(
                m.triggers[j]
            ):
                stopper = m.stop_sources[j][r]
                start, stop = starts[row] - land, stops[row] - land
                if source is not None and not m.observed[row, source]:
                    start = np.inf
                if stopper is not None and not m.observed[row, stopper]:
                    stop = np.inf
                if m.policy is not None:
                    if source == m.policy:
                        start = 0.0 if force else np.inf
                    if stopper == m.policy:
                        stop = 0.0 if force else np.inf
                if np.isfinite(start):
                    self.boundaries.update(start + cuts)
                if np.isfinite(stop):
                    self.boundaries.add(stop)
                if source in self.pending and len(cuts) > 1 and stop > 0:
                    self.lags.setdefault(source, set()).update(cuts[1:])
                triggers.append((source, start, stopper, stop, cuts, values))
            self.triggers[j] = triggers

    def features(self, j, t, history):
        codes = [
            v[np.searchsorted(c, t, side="right")] for c, v in self.blocks[j]
        ]
        active = []
        for source, start, stopper, stop, cuts, values in self.triggers[j]:
            start = history.get(source, start)
            on = start <= t < history.get(stopper, stop)
            active.append(on)
            if on:
                codes.append(
                    values[np.searchsorted(start + cuts, t, side="right")]
                )
        if j in self.pairs:
            a, b, joint = self.pairs[j]
            if active[a] and active[b]:
                codes.append(joint)
        return np.array([c for c in codes if c], dtype=int)

    def edges(self, lo, hi, history):
        edges = self.boundaries.copy()
        for k, t in history.items():
            edges.update(t + c for c in self.lags.get(k, ()))
        return [lo] + sorted(t for t in edges if lo < t < hi) + [hi]

    def eligible(self, j, history):
        return j not in history and (
            not self.blockers
            or history.keys().isdisjoint(self.blockers.get(j, ()))
        )

    def markov_risks(self, lp, horizons, gradient):
        """One forward trajectory and its cumulative-incidence adjoints."""
        # Transient states encode completed intermediate events. The last
        # state absorbs the target. Competing endpoints leave the system.
        n = 2 ** len(self.pending)
        histories = [
            {j: 0.0 for k, j in enumerate(self.pending) if state & (1 << k)}
            for state in range(n)
        ]
        requested = {h: i for i, h in enumerate(horizons)}
        edges = sorted(requested.keys() | set(self.edges(0, horizons[-1], {})))
        risks = np.zeros(len(horizons))
        slopes = np.zeros((len(horizons), len(lp))) if gradient else None
        p = np.zeros(n + 1)
        p[0] = 1.0
        saved = []
        for lo, hi in zip(edges, edges[1:]):
            dt = hi - lo
            matrix = np.zeros((n + 1, n + 1))
            records = []
            for state, history in enumerate(histories):
                for j in self.hazards:
                    if not self.eligible(j, history):
                        continue
                    codes = self.features(j, (lo + hi) / 2, history)
                    rate = np.exp(lp[codes].sum())
                    dest = n if j == self.target else None
                    if j in self.pending:
                        dest = state | (1 << self.pending.index(j))
                    matrix[state, state] -= rate
                    if dest is not None:
                        matrix[state, dest] += rate
                    if gradient:
                        records.append((state, dest, codes, rate))
            matrix *= dt
            transition = expm(matrix)
            if gradient:
                saved.append((hi, matrix, transition, dt, p, records))
            p = p @ transition
            if hi in requested:
                risks[requested[hi]] = p[n]
        if gradient:
            adjoints = np.zeros((len(horizons), n + 1))
            basis = np.eye(n + 1)
            first = len(horizons)
            for interval in reversed(saved):
                hi, matrix, transition, dt, previous, records = interval
                if hi in requested:
                    first = requested[hi]
                    adjoints[first, n] = 1.0
                active = adjoints[first:]
                # When many horizons depend on this interval, differentiate
                # each state once and combine by linearity of the Fréchet map.
                use_basis = len(active) > n + 1
                directions = basis if use_basis else active
                local = (
                    np.zeros((n + 1, len(lp))) if use_basis else slopes[first:]
                )
                for row, direction in zip(local, directions):
                    adj = dt * expm_frechet(
                        matrix.T,
                        np.outer(previous, direction),
                        compute_expm=False,
                    )
                    for state, dest, codes, rate in records:
                        effect = -adj[state, state]
                        if dest is not None:
                            effect += adj[state, dest]
                        row[codes] += rate * effect
                if use_basis:
                    slopes[first:] += active @ local
                adjoints[first:] = active @ transition.T
        return risks, slopes

    def timed(self, lp, horizon, gradient):
        # Condition on the next jump and carry its actual time into the child
        # state. Differentiate the original jump density at fixed jump time.
        size = len(lp) if gradient else 0

        def visit(begin, history):
            out = np.zeros(1 + size)
            survival = 1.0
            integrated_score = np.zeros(size)
            hazards = [j for j in self.hazards if self.eligible(j, history)]
            edges = self.edges(begin, horizon, history)
            for lo, hi in zip(edges, edges[1:]):
                features = [
                    self.features(j, (lo + hi) / 2, history) for j in hazards
                ]
                rates = np.exp([lp[c].sum() for c in features])
                total = rates.sum()
                if not total or lo == hi:
                    continue
                z = total * (hi - lo)
                any_jump = -np.expm1(-z)
                score = np.zeros((len(hazards), size))
                if gradient:
                    for i, c in enumerate(features):
                        score[i, c] = 1.0
                ds = rates.dot(score)
                factor = survival * any_jump / total
                out[0] += factor * rates[0]
                ratio = z / np.expm1(z) if 0 < z < 600 else float(z == 0)
                out[1:] += (
                    factor
                    * rates[0]
                    * (score[0] - integrated_score + (ratio - 1) * ds / total)
                )
                for i, j in enumerate(hazards):
                    if j not in self.pending:
                        continue

                    def conditional(u):
                        elapsed = -np.log1p(-u * any_jump) / total
                        child = visit(
                            lo + elapsed, {**history, j: lo + elapsed}
                        )
                        child[1:] += child[0] * (
                            score[i] - integrated_score - elapsed * ds
                        )
                        return child

                    # Kinks when a new lag boundary coincides with a known
                    # calendar/duration boundary, a prior lag, or the horizon.
                    points = {
                        b - c for b in edges for c in self.lags.get(j, ())
                    }
                    splits = [
                        -np.expm1(-total * (t - lo)) / any_jump
                        for t in points
                        if lo < t < hi
                    ]
                    integral, _, info = quad_vec(
                        conditional,
                        0.0,
                        1.0,
                        points=splits,
                        epsabs=2e-10,
                        epsrel=2e-9,
                        full_output=True,
                    )
                    if not info.success:
                        raise ValueError(
                            "Future event-time quadrature failed to reach "
                            "tolerance."
                        )
                    out += factor * rates[i] * integral
                survival *= np.exp(-z)
                integrated_score += (hi - lo) * ds
                if survival == 0:
                    break
            return out

        result = visit(0.0, {})
        return result[0], result[1:]


def future_batch(model, ids, lp, gradient, force=False):
    risk = np.zeros((len(ids), len(model.grid), len(model.h)))
    jac = np.zeros((*risk.shape, lp.shape[-1])) if gradient else None
    horizons, inverse = np.unique(model.h, return_inverse=True)
    if horizons[-1] == 0:
        return risk, jac
    for i, row in enumerate(ids):
        path = Projection(model, row, force)
        if path.target not in path.hazards:
            continue
        for c, b in enumerate(lp[i]):
            if not path.lags:
                values, slopes = path.markov_risks(b, horizons, gradient)
                risk[i, c] = values[inverse]
                if gradient:
                    jac[i, c] = slopes[inverse]
            else:
                for k, horizon in enumerate(horizons):
                    if horizon > 0:
                        value, slope = path.timed(b, horizon, gradient)
                        risk[i, c, inverse == k] = value
                        if gradient:
                            jac[i, c, inverse == k] = slope
    return risk, jac


def paired_batch(model, ids, lp):
    """Use one historical posterior and differentiate both prospective arms."""
    now, dnow = future_batch(model, ids, lp, True, force=True)
    defer, ddefer = future_batch(model, ids, lp, True)
    risks = np.stack((now, defer, now - defer), axis=-1)
    slopes = np.stack((dnow, ddefer, dnow - ddefer), axis=-2)
    return risks.reshape(*risks.shape[:2], -1), slopes.reshape(
        *slopes.shape[:2], -1, lp.shape[-1]
    )


class RiskBatches:
    """Conditional risk curves for one prediction call and covariate profile."""

    def __init__(self, model, gradient):
        self.model = model
        self.gradient = gradient
        self.cache = {}
        self.cache_bytes = 0
        # Permanent modeled shifts depend only on which events have occurred.
        # With a clock, external schedule or stop, integrate each spell.
        self.stationary = all(
            not len(model.duration[j][0])
            and not len(model.calendar[j][0])
            and all(
                source is not None and len(cuts) == 1
                for source, _, _, cuts, _ in model.triggers[j]
            )
            and not model.local(f"shiftstops{j + 1}")
            for j in range(model.K)
        )
        self.batch_size = 64
        if self.stationary:
            outputs = len(model.h) * len(model.labels)
            columns = 1 + model.layout.neq if gradient else 1
            row_bytes = 8 * len(model.grid) * outputs * columns
            # Bound a dense conditional Jacobian and its expanded copies.
            limit = max(1, min(512, (8 * 1024**2) // row_bytes))
            self.batch_size = 1 << (limit.bit_length() - 1)

    def evaluate(self, ids, lp):
        if self.model.policy is not None:
            return paired_batch(self.model, ids, lp)
        return future_batch(self.model, ids, lp, self.gradient)

    def __call__(self, ids, lp):
        if not self.stationary:
            return self.evaluate(ids, lp)

        # The key includes every type's rates and initial transition status.
        # Historical posteriors and their derivatives stay spell-specific.
        model = self.model
        rows = np.column_stack(
            (
                lp.reshape(len(ids), -1),
                model.observed[ids],
                model.pending[ids],
                model.closed[ids],
            )
        )
        packed = np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))
        unique, first, inverse = np.unique(
            np.ascontiguousarray(rows).view(packed).ravel(),
            return_index=True,
            return_inverse=True,
        )
        keys = [row.tobytes() for row in unique]
        curves = [self.cache.get(key) for key in keys]
        missing = [i for i, curve in enumerate(curves) if curve is None]
        if missing:
            which = first[missing]
            values, slopes = self.evaluate(ids[which], lp[which])
            for i, index in enumerate(missing):
                slope = slopes[i] if self.gradient else None
                curves[index] = values[i], slope
                key = keys[index]
                size = len(key) + values[i].nbytes + 256
                if slope is not None:
                    size += slope.nbytes
                if self.cache_bytes + size <= 8 * 1024**2:
                    # Copies keep a single retained row from pinning its batch.
                    self.cache[key] = (
                        values[i].copy(),
                        slope.copy() if self.gradient else None,
                    )
                    self.cache_bytes += size
        risks = np.stack([curve[0] for curve in curves])[inverse]
        jac = None
        if self.gradient:
            jac = np.stack([curve[1] for curve in curves])[inverse]
        return risks, jac
