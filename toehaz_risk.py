"""Landmark cumulative incidence under piecewise-constant toehaz rates."""

import json
import re
from datetime import date
from time import monotonic
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from toehaz_design import validate_design

jax.config.update("jax_enable_x64", True)

FORECAST_API = 2


@jax.tree_util.register_pytree_node_class
class RiskLayout(NamedTuple):
    columns: np.ndarray
    equations: np.ndarray
    coefficients: np.ndarray
    neq: int
    bits: np.ndarray
    gaps: np.ndarray
    logits: np.ndarray
    independent: bool
    causes: np.ndarray

    def tree_flatten(self):
        # Only the equation count and mixture form control compiled branches.
        arrays = (*self[:3], *self[4:7], self.causes)
        return arrays, (self.neq, self.independent)

    @classmethod
    def tree_unflatten(cls, static, arrays):
        neq, independent = static
        return cls(*arrays[:3], neq, *arrays[3:6], independent, arrays[6])


def calendar_month(label):
    match = re.fullmatch(r"(\d{4})(?:([qm])(\d+))?", label)
    if not match:
        raise ValueError(f"Unknown fitted calendar period {label}")
    year, unit, period = match.groups()
    return int(year) * 12 + (int(period or 1) - 1) * (3 if unit == "q" else 1)


def day(month):
    return (
        date(int(month) // 12, int(month) % 12 + 1, 1) - date(1960, 1, 1)
    ).days


def _rates(linear, groups):
    return jnp.stack(
        [
            sum(jnp.take_along_axis(linear, idx, axis=1) for idx in group)
            for group in groups
        ],
        axis=2,
    )


class Landmark(NamedTuple):
    linear: np.ndarray
    rates: np.ndarray
    shifts: np.ndarray
    weights: np.ndarray
    exposure: np.ndarray
    other_exposure: Optional[np.ndarray]
    total: np.ndarray
    events: np.ndarray


def _landmark(b, inputs, layout):
    """Rates and the contributions of every spell to the type posterior."""
    x, groups, history_dt, _, events, _, _, *other = inputs
    cols, eqs, coef, neq, bits, gaps, logits, independent, _causes = layout
    linear = x @ jnp.zeros((x.shape[1], neq)).at[cols, eqs].set(b[coef])
    rates = _rates(linear, groups)
    if not gaps.size:
        shifts = jnp.zeros_like(bits, dtype=b.dtype)
    else:
        shifts = bits * b[gaps]
    if independent:
        logmass = bits @ b[logits]
    else:
        logmass = jnp.append(b[logits], 0.0)
    # The common endpoint rate cancels from the posterior type probabilities.
    # Integrate each history only until its own effective endpoint or landmark.
    multiplier = jnp.exp(shifts)
    exposure = jnp.exp(rates) * history_dt
    H = exposure.sum(axis=1)
    other_exposure = None
    if other:
        owners, covariates, bands, dt, counts = other[0]
        past = (
            jnp.zeros((len(owners), neq)).at[:, eqs].add(covariates * b[coef])
        )
        other_exposure = jnp.exp(_rates(past, bands)) * dt
        H = H.at[owners].add(other_exposure.sum(axis=1))
        events = jnp.asarray(events).at[owners].add(counts)
    weights = jax.nn.softmax(
        logmass + events @ shifts.T - H @ multiplier.T, axis=1
    )
    return Landmark(
        linear, rates, shifts, weights, exposure, other_exposure, H, events
    )


def landmark_parameters(b, inputs, layout):
    """Shared equation predictors, frailty offsets, and landmark posterior."""
    return _landmark(b, inputs, layout)[:4]


def _intervals(history, inputs, causes):
    """Total integrated hazards and cause fractions by time and type."""
    logh = (
        history.rates[:, :, causes, None]
        + history.shifts.T[None, None, causes, :]
    )
    active = inputs[6][:, None, :, None]
    any_open = active.any(axis=2)
    # A row with all causes closed has zero risk and zero derivative.
    # Give logsumexp a finite argument even on that inactive branch.
    masked = jnp.where(active, logh, -jnp.inf)
    total_log = jax.scipy.special.logsumexp(
        jnp.where(any_open[:, :, None, :], masked, 0.0), axis=2
    )
    interval = (
        jnp.where(any_open, jnp.exp(total_log), 0.0) * inputs[3][:, :, None]
    )
    return interval, jnp.exp(masked - total_log[:, :, None, :])


def _left_survival(interval):
    return jnp.exp(
        -jnp.concatenate(
            (
                jnp.zeros_like(interval[:, :1]),
                jnp.cumsum(interval[:, :-1], axis=1),
            ),
            axis=1,
        )
    )


def cumulative_risk(b, inputs, layout, survival=False):
    """First-event probability or survival under a known hazard schedule."""
    history = _landmark(b, inputs, layout)
    interval, share = _intervals(history, inputs, layout.causes)
    horizon_mask = inputs[5]
    if survival:
        # Accumulate log survival directly to retain very small tail values.
        cumulative = jnp.einsum("ntc,nth->nhc", interval, horizon_mask)
        return (history.weights[:, None, :] * jnp.exp(-cumulative)).sum(axis=2)
    increments = (
        _left_survival(interval) * (-jnp.expm1(-interval)) * share[:, :, 0]
    )
    mixed = (increments * history.weights[:, None, :]).sum(axis=2)
    return jnp.einsum("nt,nth->nh", mixed, horizon_mask)


def _compact_edges(edges):
    """Remove zero-width intervals without compiling each distinct width."""
    width = edges.shape[1] - 1
    if width <= 16 or not len(edges):
        return edges
    positive = edges[:, 1:] > edges[:, :-1]
    sizes = positive.sum(axis=1)
    used = int(sizes.max())
    # Use multiples of 16 for common grids and coarser bins for long
    # calendars. Preserve at least one slot for an all-zero landmark.
    step = 1 << max(4, (used - 1).bit_length() - 2)
    slots = max(1, (used + step - 1) // step) * step
    if slots >= width:
        return edges
    compact = np.broadcast_to(edges[:, -1:], (len(edges), slots + 1)).copy()
    compact[np.arange(slots + 1) < sizes[:, None]] = edges[:, :-1][positive]
    return compact


class RiskDesign:
    def __init__(self, local, column):
        self.other_spells = None
        self.local = local
        self.column = column
        self.K = int(local("k"))
        self.causes = [int(local("outcome")) - 1] + [
            int(c) - 1 for c in local("competing").split()
        ]
        if len(set(self.causes)) != len(self.causes) or not all(
            0 <= j < self.K for j in self.causes
        ):
            raise ValueError(
                "competing() must contain distinct other equation numbers."
            )
        self.h = np.array(list(map(float, local("horizons").split())))
        self.stat = local("statistic") or "risk"
        if self.stat not in {
            "risk",
            "state",
            "time",
            "survival",
            "hazard",
            "posterior",
        }:
            raise ValueError("Unknown prediction statistic.")
        self.track = [int(j) - 1 for j in local("track").split()]
        if any(
            j in self.causes or j < 0 or j >= self.K for j in self.track
        ) or len(set(self.track)) != len(self.track):
            raise ValueError(
                "track() requires distinct nonterminal equation numbers."
            )
        if self.track and self.stat not in {"state", "time"}:
            raise ValueError(
                "Use track() with statistic(state) or statistic(time)."
            )
        if self.stat == "posterior" and (
            local("competing") or len(self.h) != 1 or self.h[0] != 0
        ):
            raise ValueError(
                "Posterior probabilities require a single horizon of zero."
            )
        self.L = column(local("start"))
        if np.any(self.L < 0):
            raise ValueError("Landmarks must be nonnegative elapsed times.")
        self.T = np.column_stack([column(t) for t in local("times").split()])
        self.D = np.column_stack(
            [column(t) for t in local("failures").split()]
        )
        self.O = (
            column(local("origin"))
            if local("origin")
            else np.zeros_like(self.L)
        )
        policy = local("intervene")
        self.policy = int(policy) - 1 if policy else None
        self.left = self.policy is not None or bool(local("lefthistory"))
        self.cutoff = np.nextafter(self.L, -np.inf) if self.left else self.L
        self.occurred = self.D == 1
        self.observed = self.occurred & (self.T <= self.cutoff[:, None])
        for j in range(self.K):
            name = local(f"entryactive{j + 1}")
            if name:
                flag = column(name)
                if not np.isin(flag, [0, 1]).all():
                    raise ValueError(f"{name} must equal 0 or 1.")
                active = flag == 1
                at_origin = (self.T[:, j] == 0) & (self.D[:, j] == 0)
                if np.any(active & ~at_origin):
                    raise ValueError(
                        "An active entry state requires zero duration and "
                        f"zero failure in hazard {j + 1}."
                    )
                # Entry states precede even a left-limit policy at time zero.
                self.occurred[active, j] = True
                self.observed[active, j] = True
        from toehaz_future import closure_links

        endpoints = () if self.stat == "posterior" else self.causes
        self.blockers = closure_links(local("closeon"), self.K, endpoints)
        if self.policy is not None and (
            self.policy in self.causes or not 0 <= self.policy < self.K
        ):
            raise ValueError(
                "intervene() must select a nonterminal modeled event."
            )
        intermediate = local("decompose")
        self.decompose = int(intermediate) - 1 if intermediate else None
        if self.decompose is not None:
            if (
                self.policy is None
                or self.stat != "risk"
                or len(self.causes) != 1
                or self.decompose in (self.causes[0], self.policy)
                or not 0 <= self.decompose < self.K
            ):
                raise ValueError(
                    "decompose() requires an intervention, a distinct "
                    "intermediate equation and no competing endpoints."
                )
            # Its timing matters for the split even if it has no effect
            # on the target rate. Trace its own dependencies as for states.
            self.track = [self.decompose]
        self.eq = local("equations").split()
        variables = local("design").split()
        blocks = list(
            dict.fromkeys(
                e for e in self.eq if re.match(r"^(hazard|dur|cal|post)", e)
            )
        )
        self.code = {e: i + 1 for i, e in enumerate(blocks)}
        varlist = list(
            dict.fromkeys(v for v in variables if v not in (".", ".omit"))
        )
        self.X = np.column_stack(
            [np.ones_like(self.L)] + [column(v) for v in varlist]
        )
        indices = [
            i
            for i, e in enumerate(self.eq)
            if e in self.code and variables[i] != ".omit"
        ]
        columns = np.array(
            [
                0 if variables[i] == "." else varlist.index(variables[i]) + 1
                for i in indices
            ]
        )
        equations = np.array([self.code[self.eq[i]] for i in indices])
        cells = local("cells").split()
        independent = local("frailty") == "independent"
        pooled = local("frailty") == "none" or len(cells) == 1
        self.grid = (
            np.zeros((1, self.K))
            if pooled
            else np.array([list(map(int, c[1:])) for c in cells])
            if cells
            else (np.arange(2**self.K)[:, None] >> np.arange(self.K)) % 2
        )
        gaps = (
            []
            if pooled
            else [
                self.eq.index(("u", "v")[j] if self.K == 2 else f"u{j + 1}")
                for j in range(self.K)
            ]
        )
        logits = (
            [self.eq.index(f"p{j + 1}") for j in range(self.K)]
            if independent
            else [
                self.eq.index("p" + "".join(map(str, row)))
                for row in self.grid[:-1]
            ]
        )
        self.baseline = np.array(
            [self.code[f"hazard{j + 1}"] for j in range(self.K)]
        )
        self.layout = RiskLayout(
            columns,
            equations,
            np.array(indices),
            len(blocks) + 1,
            self.grid,
            np.array(gaps, int),
            np.array(logits, int),
            independent,
            np.array(self.causes),
        )
        from toehaz_states import state_labels

        labels = [self.stat]
        if self.stat in {"state", "time"}:
            labels = state_labels(self.track, self.causes)
        elif self.stat == "posterior":
            labels = cells or [
                "p" + "".join(str(int(bit)) for bit in row)
                for row in self.grid
            ]
            if local("frailty") == "none":
                labels = ["pooled"]
        if self.policy is not None:
            labels = ["force_now", "defer", "difference"]
            if self.decompose is not None:
                for part in ("before", "after"):
                    labels.extend(
                        f"{part}_{arm}"
                        for arm in ("force", "defer", "difference")
                    )
        component = local("component")
        if component and component not in labels:
            raise ValueError(
                "Unknown component. Available: " + " ".join(labels)
            )
        self.components = (
            [labels.index(component)]
            if component
            else list(range(len(labels)))
        )
        self.labels = [labels[i] for i in self.components]
        if local("generate") and len(self.labels) != 1:
            raise ValueError(
                "Choose one component() for an individual prediction."
            )
        self.end = self.T.copy()
        self.triggers, self.duration, self.calendar = [], [], []
        self.calrange = []
        from toehaz_future import stop_links

        self.stop_links = stop_links(local("eventstop"), self.K)
        self.stop_sources = []
        self.pairs = []
        for j in range(self.K):
            self.add_equation(j)
        fitted_stops = {
            v
            for j in range(self.K)
            for v in local(f"shiftstops{j + 1}").split()
        }
        if self.stop_links.keys() - fitted_stops:
            raise ValueError(
                "eventstop() must name stop variables used in the fitted "
                "model."
            )
        good = np.isfinite(self.X).all(axis=1) & np.isfinite(self.O)
        good &= (
            np.isfinite(self.T) & (self.T >= 0) & np.isin(self.D, [0, 1])
        ).all(axis=1)
        closed = np.array(
            [bool(local(f"closed{j + 1}")) for j in range(self.K)]
        )
        self.closed = (
            closed & ~self.occurred & (self.T <= self.cutoff[:, None])
        )
        self.failed = (self.D == 1) & (self.end == self.T)
        for j, blockers in self.blockers.items():
            for k in blockers:
                # The blocker establishes nonoccurrence only if the
                # recipient's history was observed through that date.
                self.closed[:, j] |= (
                    self.observed[:, k]
                    & ~self.observed[:, j]
                    & (self.end[:, j] >= self.T[:, k])
                )

        for j in [] if self.stat == "posterior" else self.causes:
            good &= (
                (self.end[:, j] >= self.L) | self.closed[:, j]
            ) & ~self.observed[:, j]
        if self.policy is not None:
            for k in self.blockers.get(self.policy, ()):
                good &= (
                    (self.end[:, k] >= self.L) | self.closed[:, k]
                ) & ~self.observed[:, k]
            for j in [self.policy, self.causes[0]]:
                good &= (self.end[:, j] >= self.L) & ~self.observed[:, j]

        self.history = np.minimum(self.end, self.L[:, None])
        for j, blockers in self.blockers.items():
            for k in blockers:
                # Only eligible spells and their contributing histories can
                # affect the forecast. Validate up to the landmark.
                happened = good & self.observed[:, k]
                if np.any(happened & (self.history[:, j] > self.T[:, k])):
                    raise ValueError(
                        "Observed follow-up extends beyond the "
                        "declared closure."
                    )
                tied = (
                    happened
                    & self.observed[:, j]
                    & self.failed[:, j]
                    & (self.T[:, j] == self.T[:, k])
                )
                if np.any(tied):
                    if np.any(tied & (self.D[:, k] == 0)):
                        raise ValueError(
                            "An incident failure follows a closure already "
                            "active at entry."
                        )
                    self.check_order(j, k, tied)

        self.keep = np.flatnonzero(good)
        if not len(self.keep) and not local("generate"):
            raise ValueError("No complete subjects at risk at the landmark.")
        self.events = self.failed & (self.end <= self.cutoff[:, None])
        if not pooled and np.any(
            (self.observed & (self.D == 1) & ~self.events)[self.keep]
        ):
            raise ValueError(
                "A pre-landmark failure follows loss of its modeled hazard "
                "history; the conditional frailty weights are unidentified "
                "for this history."
            )
        from toehaz_future import forecast_equations

        self.needed, self.pending = forecast_equations(self)
        if self.decompose is not None:
            extra = self.pending.any(axis=0)
            extra[self.decompose] = False
            if extra.any():
                raise ValueError(
                    "decompose() cannot integrate additional pending "
                    "intermediate events. Omit decompose() for total risk."
                )
        self.validate_future()

    def check_order(self, process, blocker, tied):
        """Resolve same-day failures using the fitted ordering."""
        order = self.local("ties").split()
        if self.K == 2 and len(order) == 1:
            if order[0] in ("first", "second"):
                first = 1 if order[0] == "first" else 2
            else:
                first = self.column(order[0])[tied]
            ranks = [first, 3 - first]
        elif len(order) == self.K and all(v.isdigit() for v in order):
            ranks = [order.index(str(j + 1)) + 1 for j in range(self.K)]
        elif len(order) == self.K:
            ranks = [self.column(v)[tied] for v in order]
        else:
            raise ValueError(
                "Tied historical closure events require ties() in the fit."
            )
        a, b = ranks[process], ranks[blocker]
        if not np.all(
            (a >= 1)
            & (b <= self.K)
            & (a < b)
            & (a == np.floor(a))
            & (b == np.floor(b))
        ):
            raise ValueError(
                "The fitted ordering places a failure at or after its closure."
            )

    def add_equation(self, j):
        loc = self.local
        h = j + 1
        dur = np.fromstring(loc(f"duration{h}"), sep=" ")
        self.duration.append(
            (
                dur,
                [0] + [self.code[f"dur{h}_{b + 2}"] for b in range(len(dur))],
            )
        )
        calendar = [
            e for e in self.code if e.startswith("cal") and e.endswith(f"_{h}")
        ]
        if loc("calendar") == "custom":
            supplied = np.fromstring(loc("calendarcuts"), sep=" ")
            cuts = np.fromstring(loc(f"calendarcuts{h}"), sep=" ")
            index = np.searchsorted(supplied, cuts)
            names = [f"calcut{k + 1}_{h}" for k in index]
            if (
                np.any(index >= len(supplied))
                or not np.array_equal(supplied[index], cuts)
                or np.any(np.diff(index) != 1)
                or names != calendar
            ):
                raise ValueError(
                    f"Inconsistent calendar cutoffs for hazard {h}."
                )
            self.calendar.append((cuts, [0] + [self.code[e] for e in names]))
            # Older fits use the first retained cut for the reference band.
            ref = loc(f"calref{h}")
            if ref not in ("", "."):
                first = int(ref)
            elif len(index):
                first = index[0]
            elif loc("extendcalendar"):
                first = 0
            else:
                raise ValueError(
                    "The saved fit lacks its custom reference period. "
                    "Refit or specify extendcalendar."
                )
            last = first + len(cuts)
            low = supplied[first - 1] if first else -np.inf
            high = supplied[last] if last < len(supplied) else np.inf
            self.calrange.append((low, high))
        else:
            months = sorted(
                (calendar_month(e.split("_")[0][3:]), e) for e in calendar
            )
            self.calendar.append(
                (
                    np.array([day(m) for m, _ in months]),
                    [0] + [self.code[e] for _, e in months],
                )
            )
            width = {"year": 12, "quarter": 3, "month": 1}.get(loc("calendar"))
            if width:
                if loc(f"first{h}") != ".":
                    bounds = float(loc(f"first{h}")), float(loc(f"end{h}"))
                elif months:
                    bounds = (
                        day(months[0][0] - width),
                        day(months[-1][0] + width),
                    )
                elif loc("extendcalendar"):
                    bounds = -np.inf, np.inf
                else:
                    raise ValueError(
                        "Legacy fit with one calendar period: refit or "
                        "specify extendcalendar."
                    )
                self.calrange.append(bounds)
        pair = [int(v) - 1 for v in loc(f"shiftinteract{h}").split()]
        self.pairs.append(tuple(pair) if pair else None)
        triggers = []
        stop_sources = []
        lag = np.r_[0.0, np.fromstring(loc(f"shiftcuts{h}"), sep=" ")]
        stops = loc(f"shiftstops{h}").split()
        for r, token in enumerate(loc(f"shift{h}").split()):
            if token == "none":
                continue
            if token == "other":
                token = f"@{2 - j}"
            source = int(token[1:]) - 1 if token.startswith("@") else None
            if source is None:
                start = self.column(token)
            else:
                start = np.where(
                    self.occurred[:, source], self.T[:, source], np.inf
                )
                if not loc(f"closed{source + 1}"):
                    self.end[:, j] = np.where(
                        ~self.occurred[:, source],
                        np.minimum(self.end[:, j], self.T[:, source]),
                        self.end[:, j],
                    )
            start = np.where(np.isnan(start), np.inf, start)
            stop = (
                self.column(stops[r])
                if stops and stops[r] != "."
                else np.full_like(start, np.inf)
            )
            stop = np.where(np.isnan(stop), np.inf, stop)
            stop_source = self.stop_links.get(stops[r]) if stops else None
            if stop_source is not None:
                # Check that the modeled stop agrees with observed exposure.
                event = np.where(
                    self.observed[:, stop_source],
                    self.T[:, stop_source],
                    np.inf,
                )
                observed_until = np.minimum(self.cutoff, self.end[:, j])
                past = np.isfinite(start) & (start <= observed_until)
                # Compare the exposed history and its status at the landmark.
                end1 = np.maximum(start, np.minimum(stop, observed_until))
                end2 = np.maximum(start, np.minimum(event, observed_until))
                mismatch = (end1 != end2) | (
                    (stop <= observed_until) != (event <= observed_until)
                )
                if np.any(past & mismatch):
                    raise ValueError(
                        "The linked stop disagrees with the observed "
                        "pre-landmark history."
                    )
                stop = event
            stop_sources.append(stop_source)
            known_start = (
                np.isfinite(start)
                if source is None
                else self.observed[:, source]
            )
            if stop_source is None and np.any(known_start & (stop < start)):
                raise ValueError("A trigger stop precedes its start.")
            values = [0] + [
                self.code[f"post{h}_{r + 1}_{i + 1}"] for i in range(len(lag))
            ]
            triggers.append((source, start, stop, lag, values))
        self.triggers.append(triggers)
        self.stop_sources.append(stop_sources)

    def validate_future(self):
        ids = self.keep
        L = self.L[ids]
        finish = L + self.h.max()
        for j in range(self.K):
            if self.calrange and not self.local("extendcalendar"):
                low, high = self.calrange[j]
                until = np.where(
                    self.needed[ids, j], finish, self.history[ids, j]
                )
                if np.any(
                    (self.O[ids] < low)
                    | (
                        (self.O[ids] + until > high)
                        | (
                            (self.stat == "hazard")
                            & self.needed[ids, j]
                            & (self.O[ids] + until >= high)
                        )
                    )
                ):
                    raise ValueError(
                        "Calendar coverage exceeded. Restrict the cohort or "
                        "specify extendcalendar to carry edge effects forward."
                    )
            relevant = self.needed[ids, j]
            for r, (source, start, stop, _, _) in enumerate(self.triggers[j]):
                s, e = start[ids], stop[ids]
                if self.policy is not None and np.any(relevant):
                    stops = self.local(f"shiftstops{j + 1}").split()
                    external_stop = (
                        stops
                        and stops[r] != "."
                        and self.stop_sources[j][r] is None
                    )
                    if (source is None or external_stop) and not self.local(
                        "scheduled"
                    ):
                        raise ValueError(
                            "Use equation links and eventstop() for modeled "
                            "dates. External schedules in a paired forecast "
                            "require scheduled."
                        )

                if (
                    not self.local("scheduled")
                    and source is None
                    and np.any(
                        relevant
                        & (s > L)
                        & (
                            (s < finish)
                            | ((self.stat == "hazard") & (s == finish))
                        )
                    )
                ):
                    raise ValueError(
                        "A future external trigger requires scheduled and "
                        "a known schedule."
                    )
                if self.stop_sources[j][r] is None and not self.local(
                    "scheduled"
                ):
                    # Ignore realized future dates for modeled starts.
                    possible = (
                        (s < e)
                        if source is None
                        else (
                            (s <= L)
                            | self.pending[ids, source]
                            | np.isin(source, self.causes)
                        )
                    )
                    if np.any(
                        relevant
                        & (e > L)
                        & (
                            (e < finish)
                            | ((self.stat == "hazard") & (e == finish))
                        )
                        & possible
                    ):
                        raise ValueError(
                            "A future external stop requires scheduled or "
                            "eventstop(var=#)."
                        )

    def batch(self, ids):
        L = self.L[ids, None]
        origin = self.O[ids, None]
        end = self.history[ids]
        terminal = L + self.h
        edges = [np.zeros_like(L), L, terminal, end]
        groups = []
        for j in range(self.K):
            h = j + 1
            base = self.code[f"hazard{h}"]
            blocks = []
            for (cuts, values), offset in [
                (self.duration[j], np.zeros_like(L)),
                (self.calendar[j], -origin),
            ]:
                if len(cuts):
                    edges.append(offset + cuts)
                    blocks.append((offset, cuts, values, None))
            for source, start, stop, lag, values in self.triggers[j]:
                s, e = start[ids, None], stop[ids, None]
                if source is not None:
                    # Future observed modeled events never enter a projection.
                    s = np.where(self.observed[ids, source, None], s, np.inf)
                edges.extend((s + lag, e))
                blocks.append((s, lag, values, e))
            groups.append((base, blocks))
        edges = np.sort(np.clip(np.hstack(edges), 0, terminal[:, -1:]), axis=1)
        edges = _compact_edges(edges)
        t = edges[:, :-1]
        dt = np.diff(edges, axis=1)
        index = []
        for j, (base, blocks) in enumerate(groups):
            components = [np.full(t.shape, base, np.int32)]
            for offset, cuts, values, stop in blocks:
                # A cut starts the next band on the elapsed-time clock.
                band = sum((t >= offset + c).astype(np.int32) for c in cuts)
                if stop is not None:
                    band = np.where(t >= stop, 0, band)
                components.append(np.asarray(values, np.int32)[band])
            if self.pairs[j]:
                a, b = self.pairs[j]
                start = len(components) - len(self.triggers[j])
                active = (components[start + a] != 0) & (
                    components[start + b] != 0
                )
                components.append(
                    active.astype(np.int32) * self.code[f"postjoint{j + 1}"]
                )
            index.append(tuple(components))
        inputs = (
            self.X[ids],
            tuple(index),
            dt[:, :, None] * (t[:, :, None] < end[:, None, :]),
            dt * (t >= L),
            self.events[ids].astype(float),
            t[:, :, None] < terminal[:, None, :],
            ~self.closed[np.ix_(ids, self.causes)],
        )

        if self.other_spells is not None:
            extra = self.other_spells.batch(ids)
            if extra is not None:
                return (*inputs, extra)
        return inputs


class OtherSpells:
    """Observed history in the other spells of each forecast recipient."""

    def __init__(self, parents, history):
        self.parents = parents
        self.history = history

    def batch(self, targets):
        left = np.searchsorted(self.parents, targets)
        right = np.searchsorted(self.parents, targets, side="right")
        counts = right - left
        owner = np.repeat(np.arange(len(targets)), counts)
        if not len(owner):
            return None
        index = np.arange(len(owner)) + np.repeat(
            left - (np.cumsum(counts) - counts), counts
        )
        # Limit the number of shapes compiled when spell counts vary by batch.
        padded = 1 << (len(owner) - 1).bit_length()
        valid = np.arange(padded) < len(owner)
        owner = np.resize(owner, padded)
        index = np.resize(index, padded)
        x, bands, dt, _, events, _, _ = self.history.batch(index)
        columns = self.history.layout[0]
        return (
            owner,
            x[:, columns],
            bands,
            dt * valid[:, None, None],
            events * valid[:, None],
        )


def attach_history(
    model, rows, person, origins, read, spec=None, *, preload=None
):
    """Build other-spell histories as observed at each absolute landmark."""
    order = np.argsort(person, kind="stable")
    people = person[order]
    parents, spells, landmarks = [], [], []
    keys = person[rows[model.keep]]
    starts = np.searchsorted(people, keys)
    stops = np.searchsorted(people, keys, side="right")
    repeated = np.flatnonzero(stops - starts > 1)
    if repeated.size and origins is None:
        raise ValueError(
            "Specify origin() at estimation to order repeat spells "
            "for shared-frailty prediction."
        )
    for k in repeated:
        i = model.keep[k]
        row = rows[i]
        left, right = starts[k], stops[k]
        others = order[left:right]
        others = others[others != row]
        if not np.isfinite(origins[others]).all():
            raise ValueError("A related spell has a missing time origin.")
        age = (origins[row] - origins[others]) + model.L[i]
        observed = age >= 0
        parents.extend([i] * np.count_nonzero(observed))
        spells.extend(others[observed])
        landmarks.extend(age[observed])
    if not spells:
        return

    options = {
        "statistic": "posterior",
        "intervene": "",
        "decompose": "",
        "lefthistory": "left" if model.left else "",
        "horizons": "0",
        "start": "",
        "design": model.local("historydesign"),
        "competing": "",
        "track": "",
        "component": "",
        "generate": "",
        "atvar": "",
    }
    spells = np.asarray(spells)
    valid = model.local("validhistory")
    if valid and not np.all(read(valid, spells) == 1):
        raise ValueError("A related spell has incomplete baseline covariates.")
    original = dict(
        zip(model.local("atvar").split(), model.local("originals").split())
    )

    fitted = model.local

    def local(key):
        return options[key] if key in options else fitted(key)

    # Other spells use the observed design, including the original values
    # of any covariates changed to construct the target spell's profile.
    columns = preload(local, spells, original) if preload else {}

    def observed(name):
        if not name:
            return np.asarray(landmarks)
        if name in columns:
            return columns[name]
        return read(name, spells)

    history = RiskDesign(local, observed)
    if len(history.keep) != len(spells):
        raise ValueError(
            "Incomplete covariates or endpoints in a related spell."
        )
    if spec is not None:
        validate_design(
            spec, lambda name: observed(original.get(name, name)), len(spells)
        )
    columns.clear()
    model.other_spells = OtherSpells(np.asarray(parents), history)


def forecast_parameters(beta, batch, layout, baseline):
    linear, _, shifts, weights = landmark_parameters(beta, batch, layout)
    shape = linear.shape[0], len(layout.bits), linear.shape[1]
    lp = jnp.broadcast_to(linear[:, None, :], shape)
    return lp.at[:, :, baseline].add(shifts), weights


def forecast_sum(beta, batch, prob, slope, layout, baseline):
    """Reference expression for tests against automatic differentiation."""
    lp, w = forecast_parameters(beta, batch, layout, baseline)
    increment = jnp.einsum(
        "icq,ichq->ich", lp - jax.lax.stop_gradient(lp), slope
    )
    return jnp.einsum("ic,ich->h", w, prob + increment)


def _schedule_score(groups, score, neq):
    """Accumulate each log-rate sensitivity on every active fitted term."""
    result = jnp.zeros((len(score), neq), dtype=score.dtype)
    rows = jnp.arange(len(score))[:, None]
    for j, group in enumerate(groups):
        for index in group:
            result = result.at[rows, index].add(score[:, :, j])
    return result


def _coefficient_score(
    beta, batch, layout, history, prob, gaps, *, linear=None, direct=None
):
    """Combine the conditional forecast slope and posterior-weight change."""
    x, groups, *_ = batch
    cols, eqs, coef = layout[:3]
    result = jnp.zeros_like(beta)
    if layout.gaps.size:
        # For a softmax posterior the response to a type's log likelihood
        # is its posterior mass times its deviation from the mixture mean.
        w = history.weights
        centered = w * (prob - (w * prob).sum(axis=1, keepdims=True))
        dm = centered.sum(axis=0)
        logits = dm @ layout.bits if layout.independent else dm[:-1]
        result = result.at[layout.logits].set(logits)

        multiplier = jnp.exp(history.shifts)
        dbits = centered @ layout.bits
        dhigh = centered @ (multiplier * layout.bits)
        gaps += (history.events * dbits - history.total * dhigh).sum(axis=0)
        result = result.at[layout.gaps].set(gaps)

        # The same person's earlier spells update the posterior but carry
        # their own covariates, band indices and observation windows.
        exposure_slope = -(centered @ multiplier)
        change = history.exposure * exposure_slope[:, None, :]
        direct = change if direct is None else direct + change
        if history.other_exposure is not None:
            owners, covariates, bands, _, _ = batch[7]
            past = _schedule_score(
                bands,
                history.other_exposure * exposure_slope[owners, None, :],
                layout.neq,
            )
            previous = (past[:, eqs] * covariates).sum(axis=0)
            result = result.at[coef].add(previous)
    if direct is not None:
        change = _schedule_score(groups, direct, layout.neq)
        linear = change if linear is None else linear + change
    return result.at[coef].add((linear[:, eqs] * x[:, cols]).sum(axis=0))


def _map_outputs(function, inputs, size, history):
    """Vectorize small forecasts, limiting workspace on long schedules."""
    exposure = history.exposure.size
    if history.other_exposure is not None:
        exposure += history.other_exposure.size
    if max(size, exposure) * len(inputs[0]) > 8 * 1024**2:
        return jax.lax.map(function, inputs)
    return jax.vmap(function)(inputs)


def _fixed_gradient(beta, batch, layout, survival=False):
    """Sum analytical incidence or survival derivatives by horizon."""
    history = _landmark(beta, batch, layout)
    interval, share = _intervals(history, batch, layout.causes)
    if not survival:
        target = _left_survival(interval) * share[:, :, 0]
        increments = target * (-jnp.expm1(-interval))
        end_rate = target * jnp.exp(-interval) * interval
        first = (jnp.arange(len(layout.causes)) == 0)[None, None, :, None]

    def horizon(value):
        included = value[0][:, :, None]
        if survival:
            prob = jnp.exp(-(interval * included).sum(axis=1))
            effect = -prob[:, None, :] * interval * included
            score = share * effect[:, :, None, :]
        else:
            current = increments * included
            prob = current.sum(axis=1)
            # Changing a rate changes both the current event allocation
            # and survival into every strictly later interval.
            tail = jnp.cumsum(current[:, :0:-1], axis=1)[:, ::-1]
            later = jnp.concatenate((tail, jnp.zeros_like(current[:, :1])), 1)
            effect = end_rate * included - interval * later
            score = current[:, :, None, :] * (first - share)
            score += share * effect[:, :, None, :]

        weighted = score * history.weights[:, None, None, :]
        direct = (
            jnp.zeros_like(history.rates)
            .at[:, :, layout.causes]
            .set(weighted.sum(axis=3))
        )
        gaps = jnp.zeros(len(batch[1]), dtype=beta.dtype)
        if layout.gaps.size:
            direct_gaps = jnp.einsum(
                "ntkc,ck->k", weighted, layout.bits[:, layout.causes]
            )
            gaps = gaps.at[layout.causes].set(direct_gaps)
        jac = _coefficient_score(
            beta, batch, layout, history, prob, gaps, direct=direct
        )
        return jac, (history.weights * prob).sum()

    masks = jnp.moveaxis(batch[5], 2, 0)
    return _map_outputs(horizon, (masks,), share.size, history)


def _forecast_gradient(beta, batch, prob, slope, layout, baseline):
    """Map the integrated model's exact rate slopes to Stata coefficients."""
    history = _landmark(beta, batch, layout)

    def component(values):
        p, dp = values
        weighted = history.weights[:, :, None] * dp
        linear = weighted.sum(axis=1)
        gaps = (weighted[:, :, baseline] * layout.bits).sum(axis=(0, 1))
        return _coefficient_score(
            beta, batch, layout, history, p, gaps, linear=linear
        )

    values = (jnp.moveaxis(prob, 2, 0), jnp.moveaxis(slope, 2, 0))
    return _map_outputs(
        component, values, slope.size // prob.shape[2], history
    )


# Profiles share compiled functions. Coefficients, indices, and observations
# are run-time arguments, including when another fit has the same shapes.
_forward = jax.jit(cumulative_risk, static_argnames=("survival",))
_gradient = jax.jit(_fixed_gradient, static_argnames=("survival",))
_parameters = jax.jit(forecast_parameters)
_derivatives = jax.jit(_forecast_gradient)


def _split_derivatives(beta, batch, prob, slope, layout, baseline):
    """Pull back only the two arms' total and before-event risks."""
    rows = np.arange(prob.shape[2]).reshape(-1, 9)
    direct = rows[:, [0, 1, 3, 4]].ravel()
    partials = _derivatives(
        beta,
        batch,
        np.take(prob, direct, axis=2),
        np.take(slope, direct, axis=2),
        layout,
        baseline,
    )
    pairs = np.asarray(partials).reshape(-1, 2, 2, len(beta))
    total, before = pairs[:, 0], pairs[:, 1]
    groups = np.stack((total, before, total - before), axis=1)
    now, defer = groups[:, :, 0], groups[:, :, 1]
    return np.stack((now, defer, now - defer), axis=2).reshape(-1, len(beta))


def _read_columns(get, names, rows, limit=2**18):
    """Bound the temporary Stata lists while sharing row validation."""
    names = list(dict.fromkeys(names))
    result = {name: np.empty(len(rows)) for name in names}
    # Separate vectors let the forecast release design inputs after it
    # builds X, even when it still retains the landmark or trigger dates.
    for j in range(0, len(names), limit):
        block = names[j : j + limit]
        chunk = max(1, limit // len(block))
        for i in range(0, len(rows), chunk):
            take = slice(i, i + chunk)
            obs = rows[take].tolist()
            data = np.asarray(get(block, obs=obs, missingval=np.nan), float)
            for name, values in zip(block, data.reshape(len(obs), -1).T):
                result[name][take] = values
    return result


def _forecast_names(local, original):
    """Numeric Stata variables needed for this set of forecast rows."""
    names = [local("start"), local("origin")]
    for item in ("times", "failures", "design"):
        names.extend(local(item).split())
    names.extend(original.get(v, v) for v in local("covars").split())
    for j in range(1, int(local("k")) + 1):
        names.append(local(f"entryactive{j}"))
        names.extend(local(f"shiftstops{j}").split())
        names.extend(
            token
            for token in local(f"shift{j}").split()
            if token not in ("other", "none") and not token.startswith("@")
        )
    return [v for v in names if v and v not in (".", ".omit")]


def run():
    from sfi import Data, Macro, Matrix, Scalar, SFIToolkit

    loc = Macro.getLocal
    rows = np.flatnonzero(np.asarray(Data.get(loc("touse"))).ravel())

    def read(name, observations):
        return _read_columns(Data.get, [name], observations)[name]

    def preload(local, ids, original):
        return _read_columns(Data.get, _forecast_names(local, original), ids)

    columns = preload(loc, rows, {})

    def column(name):
        # Ties may use rank variables needed only for a realized tie.
        if name in columns:
            return columns[name]
        return read(name, rows)

    b = np.array(Matrix.get(loc("b")))[0]
    model = RiskDesign(loc, column)
    spec = json.loads(Scalar.getString(loc("check")))
    validate_design(
        spec, lambda name: column(name)[model.keep], len(model.keep)
    )
    columns.clear()
    if loc("person") and len(model.grid) > 1:

        def full(name):
            return np.asarray(Data.get(name, missingval=np.nan)).ravel()

        origins = full(loc("origin")) if loc("origin") else None
        attach_history(
            model,
            rows,
            full(loc("person")),
            origins,
            read,
            spec,
            preload=preload,
        )

    scale = float(loc("per"))
    n = len(model.keep)
    width = 2 if model.stat == "hazard" else len(model.labels)
    totals = np.zeros(len(model.h) * width)
    jac = np.zeros((len(totals), len(b)))
    Macro.setLocal("components", " ".join(model.labels))
    from toehaz_future import RiskBatches

    dynamic = model.keep[model.pending[model.keep].any(axis=1)]
    fixed = model.keep[~model.pending[model.keep].any(axis=1)]
    survival = model.stat == "survival"
    if model.stat not in {"risk", "survival"} or model.policy is not None:
        dynamic = model.keep
        fixed = np.array([], dtype=int)
    show_progress = loc("progress") == "1" and n > 0
    last_update = monotonic()
    announced = False

    def report(completed):
        nonlocal announced, last_update
        if not show_progress:
            return
        now = monotonic()
        if not (
            (completed == 0 and n >= 256)
            or now - last_update >= 5
            or (announced and completed == n)
        ):
            return
        SFIToolkit.displayln(
            f"Forecasting eligible spells   {completed:,}/{n:,}"
        )
        SFIToolkit.pollnow()
        last_update = now
        announced = True

    report(0)
    for i in range(0, len(fixed), 256):
        ids = fixed[i : i + 256]
        batch = model.batch(ids)
        if loc("generate"):
            risk = np.asarray(
                _forward(b, batch, model.layout, survival=survival)
            )[:, 0]
            if not np.isfinite(risk).all():
                raise ValueError("Nonfinite cumulative risk.")
            Data.store(
                loc("generate"), rows[ids].tolist(), (scale * risk).tolist()
            )
        else:
            J, values = _gradient(b, batch, model.layout, survival=survival)
            totals += np.asarray(values)
            jac += np.asarray(J)
        report(i + len(ids))
    if len(dynamic):
        # The numerical integration computes the derivative of each type's
        # conditional probability w.r.t. its equation log rates. Pull these
        # derivatives and the posterior derivatives back to Stata coefficients.
        derivatives = (
            _derivatives if model.decompose is None else _split_derivatives
        )
        curves = None
        batch_size = 64
        if model.stat == "risk":
            curves = RiskBatches(model, not loc("generate"))
            batch_size = curves.batch_size
        for i in range(0, len(dynamic), batch_size):
            ids = dynamic[i : i + batch_size]
            batch = model.batch(ids)
            lp, weights = _parameters(b, batch, model.layout, model.baseline)
            if curves is not None:
                prob, slope = curves(ids, np.asarray(lp))
            elif model.stat == "posterior":
                prob = np.broadcast_to(
                    np.eye(len(model.grid))[:, model.components],
                    (len(ids), len(model.grid), len(model.labels)),
                )
                slope = (
                    None
                    if loc("generate")
                    else np.zeros((*prob.shape, lp.shape[-1]))
                )
            else:
                from toehaz_states import state_batch

                prob, slope = state_batch(
                    model, ids, np.asarray(lp), not loc("generate")
                )
            risk = np.einsum("ic,ich->ih", np.asarray(weights), prob)
            if not np.isfinite(risk).all():
                raise ValueError("Nonfinite integrated risk.")
            if loc("generate"):
                if model.stat == "hazard":
                    if np.any(risk[:, 1] <= 0):
                        raise ValueError("The forecast risk set is empty.")
                    risk = risk[:, :1] / risk[:, 1:]
                Data.store(
                    loc("generate"),
                    rows[ids].tolist(),
                    (scale * risk[:, 0]).tolist(),
                )
            else:
                totals += risk.sum(axis=0)
                jac += np.asarray(
                    derivatives(
                        b, batch, prob, slope, model.layout, model.baseline
                    )
                )
            report(len(fixed) + i + len(ids))
    if not loc("generate"):
        if not np.isfinite(jac).all() or not np.isfinite(totals).all():
            raise ValueError("Nonfinite risk or gradient.")
        if model.stat == "hazard":
            density, survival = totals[::2], totals[1::2]
            if np.any(survival <= 0):
                raise ValueError("The forecast risk set is empty.")
            ratio = density / survival
            jac = (
                n * (jac[::2] - ratio[:, None] * jac[1::2]) / survival[:, None]
            )
            totals = n * ratio
        Matrix.store(loc("pred"), [list(totals * scale / n)])
        Matrix.store(loc("J"), (jac * scale / n).tolist())
    Macro.setLocal("nused", str(n))
