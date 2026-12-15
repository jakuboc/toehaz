"""Finite-state and event-time integration for landmark predictions."""

import re
from math import factorial

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm, expm_frechet
from scipy.special import hyp1f1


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
    """Use fitted times for known cutoffs and forecast times for jumps."""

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
            self.pending = [j for j in self.pending if j in self.hazards]
        self.blocks = {}
        self.triggers = {}
        self.boundaries = set()
        self.lags = {}
        self.landmark = land = m.L[row]
        self.forced = m.policy if force else -1
        for j in self.hazards:
            blocks = [(np.empty(0), [m.code[f"hazard{j + 1}"]])]
            for (cuts, values), origin in [
                (m.duration[j], 0.0),
                (m.calendar[j], m.O[row]),
            ]:
                if len(cuts):
                    dates = cuts - origin
                    blocks.append((dates, values))
                    self.boundaries.update(dates - land)
            self.blocks[j] = blocks
            if m.pairs[j]:
                self.pairs[j] = (*m.pairs[j], m.code[f"postjoint{j + 1}"])
            triggers = []
            for r, (source, starts, stops, cuts, values) in enumerate(
                m.triggers[j]
            ):
                stopper = m.stop_sources[j][r]
                start, stop = starts[row], stops[row]
                if source is not None and not m.observed[row, source]:
                    start = np.inf
                if stopper is not None and not m.observed[row, stopper]:
                    stop = np.inf
                if stopper == self.forced:
                    stop = land
                dates = None
                if source == self.forced:
                    dates = cuts
                    self.boundaries.update(dates)
                elif np.isfinite(start):
                    dates = start + cuts
                    self.boundaries.update(dates - land)
                if np.isfinite(stop):
                    self.boundaries.add(stop - land)
                if source in self.pending:
                    # Even an immediate event cannot reach a band that
                    # starts at or after the window's fixed stop.
                    reachable = [cut for cut in cuts[1:] if cut < stop - land]
                    if reachable:
                        self.lags.setdefault(source, set()).update(reachable)
                triggers.append((source, dates, stopper, stop, cuts, values))
            self.triggers[j] = triggers
        self.first_lag = min(
            (min(cuts) for cuts in self.lags.values()), default=np.inf
        )

    def features(self, j, t, history):
        # Compare known dates on the original follow-up clock. Subtracting
        # the landmark before adding a lag can change the side of an exact
        # fractional cutoff, which matters for instantaneous hazards.
        elapsed = self.landmark + t
        codes = [
            v[np.searchsorted(c, elapsed, side="right")]
            for c, v in self.blocks[j]
        ]
        active = []
        for source, dates, stopper, stop, cuts, values in self.triggers[j]:
            at = t if source == self.forced else elapsed
            if source in history:
                dates = history[source] + cuts
                at = t
            open_window = (
                t < history[stopper] if stopper in history else elapsed < stop
            )
            on = open_window and dates is not None and dates[0] <= at
            active.append(on)
            if on:
                codes.append(values[np.searchsorted(dates, at, side="right")])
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

    def target_risks(self, lp, horizons, gradient):
        """Integrate the sole open endpoint under a fixed schedule."""
        requested = {h: i for i, h in enumerate(horizons)}
        edges = sorted(requested.keys() | set(self.edges(0, horizons[-1], {})))
        risks = np.zeros(len(horizons))
        slopes = np.zeros((len(horizons), len(lp))) if gradient else None
        if gradient:
            change = np.zeros_like(lp)
        cumulative = 0.0
        for lo, hi in zip(edges, edges[1:]):
            codes = self.features(self.target, (lo + hi) / 2, {})
            exposure = np.exp(lp[codes].sum() + np.log(hi - lo))
            cumulative += exposure
            if gradient:
                change[codes] += exposure
            if hi in requested:
                i = requested[hi]
                risks[i] = -np.expm1(-cumulative)
                if gradient and np.isfinite(cumulative):
                    slopes[i] = np.exp(-cumulative) * change
        return risks, slopes

    def markov_risks(self, lp, horizons, gradient):
        """One forward trajectory and its cumulative-incidence adjoints."""
        if self.hazards == [self.target]:
            return self.target_risks(lp, horizons, gradient)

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

    def one_event_risks(self, lp, horizon, gradient):
        """Integrate one pending event, sharing its schedule across types."""
        (event,) = self.pending
        fixed = self.edges(0.0, horizon, {})
        knots = set(fixed)
        for boundary in fixed:
            for lag in self.lags[event]:
                crossing = boundary - lag
                if 0 < crossing < horizon:
                    knots.add(crossing)
        knots = sorted(knots)
        rate_ids = {}

        def rate_index(j, at, history):
            codes = tuple(self.features(j, at, history))
            return rate_ids.setdefault(codes, len(rate_ids))

        # Until the intermediate occurs, the spell can experience either
        # event. After it occurs at s, only the target remains at risk.
        before, after = [], []
        for lo, hi in zip(knots, knots[1:]):
            middle = (lo + hi) / 2
            target = rate_index(self.target, middle, {})
            intermediate = rate_index(event, middle, {})
            before.append((target, intermediate))
            history = {event: lo}
            post = self.edges(lo, horizon, history)
            segments = [
                (rate_index(self.target, (a + b) / 2, history), b - a)
                for a, b in zip(post, post[1:])
            ]
            after.append(segments)
        width = np.diff(knots)
        pre_time = np.zeros((len(knots), len(rate_ids)))
        post_time = np.zeros_like(pre_time)
        target_index, event_index = np.array(before).T
        steps = np.arange(1, len(knots))
        pre_time[steps, target_index] = width
        pre_time[steps, event_index] += width
        np.cumsum(pre_time, axis=0, out=pre_time)
        for row, segments in enumerate(after):
            for rate, duration in segments:
                post_time[row, rate] += duration

        # A(s) is the cumulative pre-event rate up to s. H(s) is the
        # cumulative target rate from s to the horizon given that event.
        # Between consecutive knots all fixed and moving boundaries stay
        # in the same order, so both exposure vectors are affine in s.
        design = np.zeros((len(rate_ids), lp.shape[1]))
        for codes, index in rate_ids.items():
            design[index, list(codes)] = 1.0

        # These are small, per-spell products. Using the NumPy contraction
        # also avoids spurious floating-point warnings from Accelerate BLAS.
        hazards = np.exp(np.einsum("cp,rp->cr", lp, design))
        a = np.einsum("cr,kr->ck", hazards, pre_time)
        h = np.einsum("cr,kr->ck", hazards, post_time)
        left, right = _exp_weights(a)
        alive_left, alive_right = _exp_weights(a + h)
        target_left, target_right = left - alive_left, right - alive_right
        _small_target_weights(a, h, target_left, target_right)
        pre_weight = (left + right) * width
        post_weight = (target_left + target_right) * width
        target_rate = hazards[:, target_index]
        event_rate = hazards[:, event_index]
        incidence = target_rate * pre_weight + event_rate * post_weight
        risk = incidence.sum(axis=1)
        if not gradient:
            return risk, None

        # Differentiate at fixed intermediate event time. The two endpoint
        # weights integrate the left and right affine basis functions.
        def exposure_score(weight, exposure):
            return np.einsum("ck,k,kr->cr", weight, width, exposure)

        pre_left = target_rate * left + event_rate * target_left
        pre_right = target_rate * right + event_rate * target_right
        slope = (
            -exposure_score(pre_left, pre_time[:-1])
            - exposure_score(pre_right, pre_time[1:])
            + exposure_score(event_rate * alive_left, post_time[:-1])
            + exposure_score(event_rate * alive_right, post_time[1:])
        )
        for row, direct, mediated in zip(slope, pre_weight, post_weight):
            np.add.at(row, target_index, direct)
            np.add.at(row, event_index, mediated)
        return risk, np.einsum("cr,rp->cp", slope * hazards, design)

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


def _midpoint(x):
    """Even and odd parts of the two weights for |x| <= 1/4."""
    u = x * x
    even = 1 / 362880 + u / 39916800
    even = 1 / 120 + u * (1 / 5040 + u * even)
    even = 1 + u * (1 / 6 + u * even)
    odd = 1 / 3991680 + u / 518918400
    odd = 1 / 840 + u * (1 / 45360 + u * odd)
    odd = x * (1 / 3 + u * (1 / 30 + u * odd))
    return even, odd


def _exp_weights(cumulative):
    """Integrate exp(-linear hazard) against both unit-interval bases."""
    a, b = cumulative[..., :-1], cumulative[..., 1:]
    half = 0.5 * (b - a)
    wide = np.abs(half) > 0.25
    # Around the midpoint, the weights are proportional to g +/- g',
    # where g(x) = sinh(x)/x. Truncate after x^10 and x^11 respectively.
    # At |x| <= 1/4 both omitted tails are below 1e-17. This also covers
    # equal rates without division and handles both directions at once.
    x = np.where(wide, 0.0, half)
    even, odd = _midpoint(x)
    scale = 0.5 * np.exp(-0.5 * a - 0.5 * b)
    left = scale * (even + odd)
    right = scale * (even - odd)

    if wide.any():
        # Factor out the smaller exponent to avoid overflow in sinh.
        change = half[wide]
        z = 2 * np.abs(change)
        mass = -np.expm1(-z) / z
        far = (mass - np.exp(-z)) / z
        level = np.exp(-np.minimum(a[wide], b[wide]))
        left[wide] = level * np.where(change > 0, mass - far, far)
        right[wide] = level * np.where(change > 0, far, mass - far)
    return left, right


_M4 = tuple(1 / ((k + 5) * factorial(k)) for k in range(13, -1, -1))


def _exp_moments(z):
    """Moments M_k = integral t^k exp(-zt) dt on [0,1] for z >= 0."""
    # For z <= 0.5 the first omitted M_4 term has magnitude at most
    # 0.5^14 / (19 * 14!) < 4e-17. Use the same downward recurrence
    # with a hypergeometric M_4 for larger increments.
    large = z > 64
    has_large = large.any()
    x = np.minimum(z, 64) if has_large else z
    tail = np.exp(-x)
    u = np.minimum(x, 0.5)
    m4 = _M4[0]
    for coefficient in _M4[1:]:
        m4 = coefficient - u * m4
    wide = x > 0.5
    if wide.any():
        m4[wide] = hyp1f1(5.0, 6.0, -x[wide]) / 5
    m3 = (tail + x * m4) / 4
    m2 = (tail + x * m3) / 3
    m1 = (tail + x * m2) / 2
    m0 = tail + x * m1
    # Beyond 64 the relative error of replacing the upper limit by
    # infinity is below 1.3e-22 for all five moments.
    if has_large:
        inverse = 1 / z[large]
        m0[large] = inverse
        m1[large] = inverse * inverse
        m2[large] = 2 * m1[large] * inverse
        m3[large] = 3 * m2[large] * inverse
        m4[large] = 4 * m3[large] * inverse
    return m0, m1, m2, m3, m4


def _rare_weights(start, stop, initial, final):
    """Integrate a rare target's incidence without subtracting survivals."""
    # The cubic expansion of 1-exp(-H) has relative error < 5e-17
    # for 0 <= H < 1e-5. The pre-event cumulative hazard is nondecreasing.
    moments = _exp_moments(stop - start)
    left, right = _rare_polynomial(initial, final - initial, moments)
    scale = np.exp(-start)
    return scale * left, scale * right


def _rare_polynomial(initial, change, moments):
    """Cubic incidence integrated against the two endpoint bases."""
    m0, m1, m2, m3, m4 = moments
    p0 = initial * (1 - initial / 2 + initial * initial / 6)
    p1 = change * (1 - initial + initial * initial / 2)
    p2 = -change * change * (1 - initial) / 2
    p3 = change * change * change / 6
    left = p0 * (m0 - m1) + p1 * (m1 - m2) + p2 * (m2 - m3) + p3 * (m3 - m4)
    right = p0 * m1 + p1 * m2 + p2 * m3 + p3 * m4
    return left, right


def _small_target_weights(a, h, left, right):
    """Replace only the intervals at risk of cancellation."""
    peak = np.maximum(h[..., :-1], h[..., 1:])
    small = (peak > 0) & (peak < 1e-5)
    if small.any():
        left[small], right[small] = _rare_weights(
            a[..., :-1][small],
            a[..., 1:][small],
            h[..., :-1][small],
            h[..., 1:][small],
        )


def reference_batch(model, ids, lp, gradient, force=False):
    """General finite-state and adaptive solver, also used as a reference."""
    risk = np.zeros((len(ids), len(model.grid), len(model.h)))
    jac = np.zeros((*risk.shape, lp.shape[-1])) if gradient else None
    horizons, inverse = np.unique(model.h, return_inverse=True)
    if horizons[-1] == 0:
        return risk, jac
    for i, row in enumerate(ids):
        path = Projection(model, row, force)
        if path.target not in path.hazards:
            continue
        nshort = np.searchsorted(horizons, path.first_lag, side="right")
        if nshort:
            short = (
                slice(None) if nshort == len(horizons) else inverse < nshort
            )
            columns = inverse[short]
            for c, b in enumerate(lp[i]):
                values, slopes = path.markov_risks(
                    b, horizons[:nshort], gradient
                )
                risk[i, c, short] = values[columns]
                if gradient:
                    jac[i, c, short] = slopes[columns]
        for k in range(nshort, len(horizons)):
            horizon = horizons[k]
            if len(path.pending) == 1 and not path.competing:
                values, slopes = path.one_event_risks(lp[i], horizon, gradient)
                for column in np.flatnonzero(inverse == k):
                    risk[i, :, column] = values
                    if gradient:
                        jac[i, :, column] = slopes
            else:
                for c, b in enumerate(lp[i]):
                    value, slope = path.timed(b, horizon, gradient)
                    risk[i, c, inverse == k] = value
                    if gradient:
                        jac[i, c, inverse == k] = slope
    return risk, jac


def future_batch(model, ids, lp, gradient, force=False):
    from toehaz_policy import policy_batch

    return policy_batch(model, ids, lp, gradient, force)


def paired_batch(model, ids, lp):
    """Use one historical posterior and differentiate both prospective arms."""
    if getattr(model, "decompose", None) is None:
        now, dnow = future_batch(model, ids, lp, True, force=True)
        defer, ddefer = future_batch(model, ids, lp, True)
    else:
        from toehaz_policy import policy_batch

        now, dnow = policy_batch(model, ids, lp, True, True, split=True)
        defer, ddefer = policy_batch(model, ids, lp, True, False, split=True)
    risks = np.stack((now, defer, now - defer), axis=-1)
    slopes = np.stack((dnow, ddefer, dnow - ddefer), axis=-2)
    return risks.reshape(*risks.shape[:2], -1), slopes.reshape(
        *slopes.shape[:2], -1, lp.shape[-1]
    )


class RiskBatches:
    """Conditional risk curves for one call and covariate profile."""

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
