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
                    opens = (start <= model.L) | (source not in model.causes)
                    opens &= ~model.closed[:, source]
                active = needed[:, j] & opens & (stop > model.L)
                for k in (source, stopper):
                    if k is None or k in model.causes:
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
        if np.array_equal(previous, needed):
            break
    return needed, pending


class Projection:
    """One subject's forecast clocks, all measured relative to the landmark."""

    def __init__(self, m, row):
        self.target, *self.competing = m.causes
        self.pending = list(np.flatnonzero(m.pending[row]))
        self.hazards = [
            j for j in m.causes if not m.closed[row, j]
        ] + self.pending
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
        for source, start, stopper, stop, cuts, values in self.triggers[j]:
            start = history.get(source, start)
            if start <= t < history.get(stopper, stop):
                codes.append(
                    values[np.searchsorted(start + cuts, t, side="right")]
                )
        return np.array([c for c in codes if c], dtype=int)

    def edges(self, lo, hi, history):
        edges = self.boundaries.copy()
        for k, t in history.items():
            edges.update(t + c for c in self.lags.get(k, ()))
        return [lo] + sorted(t for t in edges if lo < t < hi) + [hi]

    def markov(self, lp, horizon, gradient):
        # A transient state records which intermediate events have occurred.
        count = 2 ** len(self.pending)
        target = count
        p = np.zeros(count + 1)
        p[0] = 1.0
        saved = []
        edges = self.edges(0.0, horizon, {})
        for lo, hi in zip(edges, edges[1:]):
            dt = hi - lo
            Q = np.zeros((count + 1, count + 1))
            records = []
            for state in range(count):
                history = {
                    k: 0.0
                    for i, k in enumerate(self.pending)
                    if state & (1 << i)
                }
                for j in self.hazards:
                    if j in history:
                        continue
                    codes = self.features(j, (lo + hi) / 2, history)
                    rate = np.exp(lp[codes].sum())
                    dest = target if j == self.target else None
                    if j in self.pending:
                        dest = state | (1 << self.pending.index(j))
                    Q[state, state] -= rate
                    if dest is not None:
                        Q[state, dest] += rate
                    if gradient:
                        records.append((state, dest, codes, rate))
            A = Q * dt
            E = expm(A)
            if gradient:
                saved.append((A, E, dt, p, records))
            p = p.dot(E)
        g = np.zeros_like(lp)
        if gradient:
            v = np.eye(1, count + 1, target).ravel()
            for A, E, dt, previous, records in reversed(saved):
                adj = dt * expm_frechet(
                    A.T, np.outer(previous, v), compute_expm=False
                )
                for state, dest, codes, rate in records:
                    g[codes] += rate * (
                        (0.0 if dest is None else adj[state, dest])
                        - adj[state, state]
                    )
                v = E.dot(v)
        return p[target], g

    def timed(self, lp, horizon, gradient):
        # Condition on the next jump and carry its actual time into the child
        # state. Differentiate the original jump density at fixed jump time.
        size = len(lp) if gradient else 0

        def visit(begin, history):
            out = np.zeros(1 + size)
            survival = 1.0
            integrated_score = np.zeros(size)
            hazards = [j for j in self.hazards if j not in history]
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


def future_batch(model, ids, lp, gradient):
    risk = np.empty((len(ids), len(model.grid), len(model.h)))
    jac = np.zeros((*risk.shape, lp.shape[-1])) if gradient else None
    for i, row in enumerate(ids):
        path = Projection(model, row)
        method = path.timed if path.lags else path.markov
        for c, b in enumerate(lp[i]):
            for h, horizon in enumerate(model.h):
                if horizon == 0 or path.target not in path.hazards:
                    risk[i, c, h] = 0.0
                    continue
                value, slope = method(b, horizon, gradient)
                risk[i, c, h] = value
                if gradient:
                    jac[i, c, h] = slope
    return risk, jac
