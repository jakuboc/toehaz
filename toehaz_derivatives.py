"""Analytical scores and observed information for piecewise hazards."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum
from jax.scipy.special import logsumexp

from toehaz_ll import _slope_groups


class Layout(NamedTuple):
    """Indices in the compact coefficient vector passed by mlad."""

    terms: tuple
    slope_groups: tuple
    gaps: tuple
    logits: tuple
    independent: bool


class Hazard(NamedTuple):
    baseline: object
    slopes: tuple
    endpoint: object
    segment: object
    spell: object
    log_width: object
    failure: object


def _layout(beta, X, equations, restricted):
    k = len(equations)
    end = np.cumsum([0] + [b.size for b in beta])
    terms, slope_groups = [], []
    start = k
    for j, eq in enumerate(equations):
        stop = start + eq["terms"].size
        columns = np.r_[end[j] : end[j + 1], end[start] : end[stop]]
        terms.append(tuple(columns.tolist()))
        groups = _slope_groups(eq, X[start + 1 : stop + 1])
        slope_groups.append(tuple((a, b) for _, a, b in groups))
        start = stop
    tail = tuple(range(end[start], end[-1]))
    gaps, logits = tail[:k], tail[k:]
    return Layout(
        tuple(terms),
        tuple(slope_groups),
        gaps,
        logits,
        not restricted and len(logits) == k,
    )


def _bands(eq, name):
    index = np.asarray(eq[name])
    if "cell_bands" in eq:
        return np.asarray(eq["cell_bands"])[index]
    return index


def _pad(values, size, fill=0):
    if size == len(values):
        return values
    out = np.full((size, *values.shape[1:]), fill, dtype=values.dtype)
    out[: len(values)] = values
    return out


def _capacities(offsets):
    """Reuse batch shapes without padding every batch to an outlier."""
    counts = np.diff(offsets)
    common = min(counts.max(), int(np.ceil(1.5 * counts.mean())))
    return np.maximum(counts, common)


def _hazard_batches(eq, baseline, slopes, order, offsets, sizes):
    baseline = np.asarray(baseline)
    failure = np.asarray(eq["fail"])
    if "log_time" in eq:
        endpoint = segment = np.empty((len(failure), 0), np.int32)
        spell = np.arange(len(failure), dtype=np.int32)
        log_width = np.asarray(eq["log_time"])
        if order is not None:
            log_width = log_width[order]
    else:
        endpoint = _bands(eq, "endpoint")
        segment = _bands(eq, "segment")
        spell = np.asarray(eq["owner"])
        log_width = np.log(np.asarray(eq["width"]))
        if order is not None:
            inverse = np.empty_like(order)
            inverse[order] = np.arange(len(order))
            spell = inverse[spell]
            permutation = np.argsort(spell, kind="stable")
            spell = spell[permutation]
            segment = segment[permutation]
            log_width = log_width[permutation]
    rows = np.searchsorted(spell, offsets)
    capacity = _capacities(rows)
    for i, size in enumerate(sizes):
        spells = slice(offsets[i], offsets[i + 1])
        if order is not None:
            spells = order[spells]
        pieces = slice(rows[i], rows[i + 1])
        yield Hazard(
            _pad(baseline[spells], size),
            tuple(_pad(z[spells], size) for z in slopes),
            _pad(endpoint[spells], size),
            _pad(segment[pieces], capacity[i]),
            _pad(spell[pieces] - offsets[i], capacity[i], size - 1),
            _pad(log_width[pieces], capacity[i], -np.inf),
            _pad(failure[spells], size),
        )


def _time_design(hazard, groups, width, endpoint):
    """Expand the fitted cut and trigger bands for one batch."""
    bands = hazard.endpoint if endpoint else hazard.segment
    if bands.shape[1] == 0:
        return jnp.zeros((len(bands), 0))
    n = len(bands)
    nterms = width - sum(
        (stop - start) * z.shape[1]
        for (start, stop), z in zip(groups, hazard.slopes)
    )
    # Band zero is the reference for every group. Discard its column.
    time = jnp.zeros((n, nterms + 1))
    time = time.at[jnp.arange(n)[:, None], bands].set(1.0)[:, 1:]
    if not groups:
        return time

    # Interleave active slopes and intercepts in Stata's compact order.
    # Leave all other blocks, including the joint shift, as indicators.
    blocks = []
    last = 0
    for (start, stop), z in zip(groups, hazard.slopes):
        if last < start:
            blocks.append(time[:, last:start])
        covars = z if endpoint else z[hazard.spell]
        values = jnp.column_stack((covars, jnp.ones(n)))
        interactions = time[:, start:stop, None] * values[:, None, :]
        blocks.append(
            interactions.reshape(n, (stop - start) * values.shape[1])
        )
        last = stop
    if last < nterms:
        blocks.append(time[:, last:])
    return jnp.column_stack(blocks)


def _integrals(hazard, owner, n, groups, beta, gap):
    """Sum exposures by spell before multiplying by fixed covariates."""
    x = hazard.baseline
    width = x.shape[1]
    slope = beta[width:]
    time = _time_design(hazard, groups, len(slope), False)
    end = _time_design(hazard, groups, len(slope), True)
    ids = hazard.spell
    baseline = x @ beta[:width]
    log_rate = hazard.log_width + baseline[ids] + time @ slope
    shifts = jnp.zeros(1) if gap is None else jnp.stack((0.0, gap))
    rates = jnp.exp(log_rate[:, None] + shifts)
    if gap is not None:
        # The scalar likelihood scales an already integrated exposure.
        # An extreme gap cannot recover a baseline rounded to zero or
        # infinity. Keep the log-scale calculation for finite positive rates.
        base = rates[:, :1]
        rates = jnp.where((base == 0) | jnp.isinf(base), base, rates)

    def within_spell(values):
        return segment_sum(values, ids, len(x), indices_are_sorted=True)

    def within_subject(values):
        if owner is None:
            return values
        return segment_sum(values, owner, n, indices_are_sorted=True)

    spell = within_spell(rates)
    exposure = within_subject(spell)
    counts = within_subject(hazard.failure)
    events = within_subject(
        hazard.failure[:, None] * jnp.column_stack((x, end))
    )
    # An infinite cumulative hazard has zero posterior probability. Exclude
    # it from the score before multiplying by zero or by a signed covariate.
    valid = jnp.isfinite(exposure)
    if owner is not None:
        valid = valid[owner]
    rates = jnp.where(valid[ids], rates, 0.0)
    spell = jnp.where(valid, spell, 0.0)
    first_time = within_spell(rates[:, :, None] * time[:, None, :])
    first = within_subject(
        jnp.concatenate(
            (spell[:, :, None] * x[:, None, :], first_time), axis=2
        )
    )
    moments = (x, time, ids, rates, spell, first_time, first, events)
    return exposure, counts, moments


def _conditional_hessian(moments, weights, owner):
    """Compute the three design cross-products at their natural row counts."""
    x, time, ids, rates, spell, first_time, _, _ = moments
    if owner is not None:
        weights = weights[owner]
    fixed = (spell * weights).sum(axis=1)
    fixed_block = -x.T @ (fixed[:, None] * x)
    if not time.shape[1]:
        return fixed_block
    varying = (first_time * weights[:, :, None]).sum(axis=1)
    cross = -x.T @ varying
    total = (rates * weights[ids]).sum(axis=1)
    time_block = -time.T @ (total[:, None] * time)
    return jnp.block([[fixed_block, cross], [cross.T, time_block]])


def _mixture(exposure, counts, gaps, logits, bits, independent):
    """Compute posterior cell shares or independent two-point marginals."""
    low = -exposure[:, :, 0]
    high = counts * gaps - exposure[:, :, 1]
    if independent:
        logp = jax.nn.log_softmax(
            jnp.stack((jnp.zeros_like(logits), logits)), axis=0
        )
        kernel = jnp.stack((low, high), axis=1) + logp
        normalizer = logsumexp(kernel, axis=1)
        shares = jnp.exp(kernel - normalizer[:, None, :])
        return shares, shares[:, 1], jnp.exp(logp[1])

    logp = jax.nn.log_softmax(jnp.append(logits, 0.0))
    kernel = logp
    for j in range(len(gaps)):
        kernel = kernel + jnp.where(
            bits[:, j], high[:, j, None], low[:, j, None]
        )
    normalizer = logsumexp(kernel, axis=1)
    posterior = jnp.exp(kernel - normalizer[:, None])
    # Sum both margins directly to preserve tiny cell probabilities.
    each = jnp.stack(
        (posterior @ (~bits).astype(float), posterior @ bits.astype(float)),
        axis=1,
    )
    return each, posterior, jnp.exp(logp[:-1])


def _posterior_covariance(
    changes, weights, each, posterior, prior, bits, independent
):
    """Covariance of conditional scores, plus expected logit curvature."""
    low, high = each[:, 0], each[:, 1]
    if independent:
        variance = low * high
        mix = jnp.diag(
            weights @ variance - weights.sum() * prior * (1 - prior)
        )
    else:
        free = posterior[:, :-1]
        mix = (
            jnp.diag(weights @ free)
            - free.T @ (weights[:, None] * free)
            - weights.sum() * (jnp.diag(prior) - jnp.outer(prior, prior))
        )

    blocks = {}
    for j, change in enumerate(changes):
        if independent:
            cross = change.T @ (weights * variance[:, j])
            blocks[j, len(changes)] = (
                jnp.zeros((len(cross), len(changes))).at[:, j].set(cross)
            )
        else:
            centered = jnp.where(
                bits[:-1, j], low[:, j, None], -high[:, j, None]
            )
            blocks[j, len(changes)] = change.T @ (
                weights[:, None] * free * centered
            )
        for k in range(j + 1):
            if k == j:
                cov = low[:, j] * high[:, j]
            elif independent:
                continue
            else:
                both = posterior @ (bits[:, j] & bits[:, k]).astype(float)
                cov = both - high[:, j] * high[:, k]
            blocks[k, j] = changes[k].T @ ((weights * cov)[:, None] * change)
    return blocks, mix


@partial(jax.jit, static_argnames=("layout", "todo"))
def _evaluate(beta, weights, owner, hazards, bits, layout, todo):
    """Evaluate one batch, retaining subject scores only for inference."""
    n = len(weights)
    gaps = beta[jnp.asarray(layout.gaps, dtype=int)]
    logits = beta[jnp.asarray(layout.logits, dtype=int)]
    terms = [jnp.asarray(idx) for idx in layout.terms]
    values = [
        _integrals(
            h,
            owner,
            n,
            groups,
            beta[idx],
            gaps[j] if len(gaps) else None,
        )
        for j, (h, idx, groups) in enumerate(
            zip(hazards, terms, layout.slope_groups)
        )
    ]
    exposure = jnp.stack([v[0] for v in values], axis=1)
    counts = jnp.column_stack([v[1] for v in values])
    if len(gaps):
        each, posterior, prior = _mixture(
            exposure, counts, gaps, logits, bits, layout.independent
        )
    else:
        each = jnp.ones_like(exposure)

    scores, changes, diagonal = [], [], []
    order = []
    for j, (idx, value) in enumerate(zip(layout.terms, values)):
        first, events = value[2][-2:]
        probs = each[:, :, j] if len(gaps) else each[:, j, :]
        expected = (probs[:, :, None] * first).sum(axis=1)
        score = events - expected
        order.extend(idx)
        if len(gaps):
            high = jnp.where(probs[:, 1] > 0, exposure[:, j, 1], 0.0)
            gap_score = counts[:, j] - high
            score = jnp.column_stack((score, probs[:, 1] * gap_score))
            order.append(layout.gaps[j])
        scores.append(score)
        if todo != 2:
            continue

        block = _conditional_hessian(value[2], weights[:, None] * probs, owner)
        if len(gaps):
            active = weights * probs[:, 1]
            cross = -first[:, 1].T @ active
            block = jnp.block(
                [[block, cross[:, None]], [cross[None, :], -(active @ high)]]
            )
            change = jnp.column_stack((first[:, 0] - first[:, 1], gap_score))
            changes.append(
                jnp.where(jnp.all(probs > 0, axis=1)[:, None], change, 0.0)
            )
        diagonal.append(block)

    if len(gaps):
        free = posterior if layout.independent else posterior[:, :-1]
        scores.append(free - prior)
        order.extend(layout.logits)
    perm = np.argsort(order)
    scores = weights[:, None] * jnp.column_stack(scores)[:, perm]
    if todo == 3:
        return scores
    gradient = scores.sum(axis=0)
    if todo == 1:
        return gradient, None

    # Observed log-likelihood Hessian = expected conditional Hessian
    # plus conditional score covariance, in Stata's compact stripe order.
    blocks = {}
    if len(gaps):
        blocks, mix = _posterior_covariance(
            changes, weights, each, posterior, prior, bits, layout.independent
        )
        diagonal.append(mix)
    for j, block in enumerate(diagonal):
        blocks[j, j] = block + blocks.get((j, j), 0.0)
        for k in range(j):
            if (k, j) not in blocks:
                blocks[k, j] = jnp.zeros((len(diagonal[k]), len(block)))
            blocks[j, k] = blocks[k, j].T
    span = range(len(diagonal))
    hessian = jnp.block([[blocks[j, k] for k in span] for j in span])
    return gradient, hessian[perm[:, None], perm]


class Evaluator:
    """A fit-local set of compact, positive-length risk intervals."""

    def __init__(self, beta, X, wt, data, equations, likelihood):
        # Use the same scalar objective for line searches and Newton steps.
        # Changing the reduction order between requests can change whether
        # Stata accepts a tiny last step near a flat maximum.
        self.likelihood = jax.jit(likelihood)
        self.last_point = None
        self.last_value = None
        self.arguments = X, wt, data
        self.layout = _layout(beta, X, equations, "supportbits" in data)
        self.nrows = len(wt)
        if "first_spell" in data:
            first = np.asarray(data["first_spell"])
            self.first = np.sort(first)
            rank = np.argsort(np.argsort(first)).astype(np.int32)
            person = rank[np.asarray(data["spell_owner"])]
            order = None
            if np.any(person[1:] < person[:-1]):
                order = np.argsort(person, kind="stable").astype(np.int32)
                person = person[order]
        else:
            self.first = person = np.arange(self.nrows, dtype=np.int32)
            order = None
        k = len(equations)
        bits = data.get("supportbits")
        if bits is None and self.layout.gaps and not self.layout.independent:
            bits = (np.arange(2**k)[:, None] >> np.arange(k)) % 2
        self.bits = None if bits is None else jnp.asarray(bits, dtype=bool)

        # Only the current batch expands the interval designs. Keep all
        # spells of a subject together, including nonadjacent estimation rows.
        n = len(self.first)
        batch_size = min(n, 4096)
        bounds = np.r_[np.arange(0, n, batch_size), n]
        offsets = np.searchsorted(person, bounds)
        # Without a subject map the spell and weight arrays must be equally
        # padded, including a short final batch. With a map only the subject
        # dimension is fixed, so the spell capacity can vary across batches.
        sizes = (
            _capacities(offsets)
            if "first_spell" in data
            else np.full(len(offsets) - 1, batch_size)
        )
        parts = []
        start = k + 1
        for j, eq in enumerate(equations):
            slopes = tuple(
                np.asarray(X[start + offset])[:, :-1]
                for offset, _ in self.layout.slope_groups[j]
            )
            parts.append(
                _hazard_batches(eq, X[j + 1], slopes, order, offsets, sizes)
            )
            start += eq["terms"].size

        weights = np.asarray(wt).ravel()[self.first]
        self.batches = []
        for i, hazards in enumerate(zip(*parts)):
            rows = slice(bounds[i], bounds[i + 1])
            owner = person[offsets[i] : offsets[i + 1]] - bounds[i]
            args = (
                _pad(weights[rows], batch_size),
                _pad(owner.astype(np.int32), sizes[i], batch_size - 1)
                if "first_spell" in data
                else None,
                hazards,
            )
            self.batches.append((rows, jax.device_put(args)))

    def evaluate(self, beta, todo):
        point = np.concatenate(beta)
        if not np.array_equal(point, self.last_point):
            self.last_value = float(self.likelihood(beta, *self.arguments))
            self.last_point = point
        if todo == 0:
            return self.last_value, None, None
        gradient = np.zeros_like(point)
        hessian = np.zeros((len(point), len(point))) if todo == 2 else None
        for _, args in self.batches:
            g, h = jax.device_get(
                _evaluate(point, *args, self.bits, self.layout, todo)
            )
            gradient += g
            if todo == 2:
                hessian += h
        return self.last_value, gradient, hessian

    def score_blocks(self, beta):
        point = np.concatenate(beta)
        for rows, args in self.batches:
            scores = np.asarray(
                _evaluate(point, *args, self.bits, self.layout, 3)
            )
            first = self.first[rows]
            start = first[0]
            stop = (
                self.first[rows.stop]
                if rows.stop < len(self.first)
                else self.nrows
            )
            # Bound memory even for a run of many spells of one person.
            for left in range(start, stop, 4096):
                right = min(left + 4096, stop)
                selected = (first >= left) & (first < right)
                block = np.zeros((right - left, len(point)))
                block[first[selected] - left] = scores[: len(first)][selected]
                yield slice(left, right), block
