"""Portable landmark benchmark, including analytical prediction derivatives.

Run from the package root in separate processes, for example:

    python tests/ordered_benchmark.py --source /path/to/0.8.3 --save old.npz
    python tests/ordered_benchmark.py --compare old.npz

Timing covers the Python risk engine, posterior, Jacobian and propagation of
a synthetic parameter covariance. It excludes data transfer and Stata. Each
case reports the first call and median repeat in the same process. Select
one case per fresh process with --case to isolate cold compilation costs.
"""

import argparse
import sys
import unittest
from pathlib import Path
from time import perf_counter

import numpy as np


def example(risk, n, outcome, invited):
    """Dispatch (1) precludes invitation (2), but not cancellation (3)."""
    rng = np.random.default_rng(15122026)
    land = rng.integers(20, 731, n).astype(float)
    start = risk.day(2018 * 12) + rng.integers(0, 730, n)
    # Day 366 of the first forecast coincides with a year and duration cut.
    land[0] = 60
    start[0] = risk.day(2020 * 12) - 60
    data = dict(
        land=land,
        start=start,
        score=rng.normal(size=n),
        dispatch=land + 800,
        invite=land if invited else land + 800,
        cancel=land + 800,
        sent=np.zeros(n),
        invited=np.full(n, float(invited)),
        cancelled=np.zeros(n),
    )
    opts = dict(
        k="3",
        times="dispatch invite cancel",
        failures="sent invited cancelled",
        start="land",
        origin="start",
        calendar="year",
        outcome=str(outcome),
        competing="3" if outcome == 1 else "",
        closeon="2=1" if outcome == 3 else "",
        shift1="@2",
        shift2="none",
        shift3="@2 @1",
        shiftinteract3="1 2",
        shiftcuts1="31 91 366",
        shiftcuts3="366",
        closed1="yes",
        closed2="yes",
        horizons="30 90 180 365 545 730",
        frailty="joint",
        cells="p100 p010 p001 p111",
    )
    terms, values, design = [], [], []

    def add(name, value, variable="."):
        terms.append(name)
        values.append(value)
        design.append(variable)

    cuts = ("183 365 730", "91 366 731", "366 426 1096")
    for j, rate in enumerate([0.0015, 0.0007, 0.00002], 1):
        add(f"hazard{j}", np.log(rate))
        add(f"hazard{j}", 0.12 * j, "score")
        opts[f"first{j}"] = str(risk.day(2018 * 12))
        opts[f"end{j}"] = str(risk.day(2024 * 12))
        opts[f"duration{j}"] = cuts[j - 1]
        for k, effect in enumerate([0.17, -0.22, 0.26], 2):
            add(f"dur{j}_{k}", effect)
        for year in range(2019, 2024):
            add(f"cal{year}_{j}", 0.06 * (year - 2021))
    for j, trigger, effects in (
        (1, 1, [1.4, 0.7, 0.4, -0.1]),
        (3, 1, [0.42, 0.14]),
        (3, 2, [-0.24, 0.36]),
    ):
        for k, effect in enumerate(effects, 1):
            add(f"post{j}_{trigger}_{k}", effect)
    add("postjoint3", 0.35)
    # Two types have rare cancellation, even at the longer horizons.
    for j, gap in enumerate([-1.2, -1.6, -8.0], 1):
        add(f"u{j}", gap)
    for term, logit in zip(opts["cells"].split()[:-1], [0.7, -0.8, 0.2]):
        add(term, logit)
    opts.update(equations=" ".join(terms), design=" ".join(design))
    model = risk.RiskDesign(lambda key: opts.get(key, ""), data.__getitem__)
    return model, np.array(values)


def forecast(risk, model, beta):
    """Use the same fixed and pending batches as ordinary margins."""
    from toehaz_future import RiskBatches

    ids = model.keep
    curves = RiskBatches(model, True)
    dynamic = model.pending[ids].any(axis=1)
    assert dynamic.all() or not dynamic.any()
    size = curves.batch_size if dynamic.any() else 256
    mean = np.zeros(len(model.h))
    jac = np.zeros((len(model.h), len(beta)))
    for i in range(0, len(ids), size):
        rows = ids[i : i + size]
        batch = model.batch(rows)
        if dynamic.any():
            spec = model.layout, model.baseline
            lp, weights = risk._parameters(beta, batch, *spec)
            p, dp = curves(rows, np.asarray(lp))
            mean += np.einsum("ic,ich->h", np.asarray(weights), p)
            jac += np.asarray(risk._derivatives(beta, batch, p, dp, *spec))
        else:
            slope, total = risk._gradient(beta, batch, model.layout)
            mean += np.asarray(total)
            jac += np.asarray(slope)
    scale = 1000 / len(ids)
    return mean * scale, jac * scale


def run(risk, n, outcome, invited):
    model, beta = example(risk, n, outcome, invited)
    assert len(model.keep) == n
    mean, jac = forecast(risk, model, beta)
    # Use a fixed non-diagonal covariance to exercise all cross-terms.
    scores = np.random.default_rng(51).normal(size=(80, len(beta)))
    vcov = np.einsum("ni,nj->ij", scores, scores) / 8000
    cov = np.einsum("hi,ij,kj->hk", jac, vcov, jac)
    return dict(
        horizons=model.h,
        N=len(model.keep),
        risk=mean,
        J=jac,
        V=cov,
        se=np.sqrt(cov.diagonal()),
    )


class BenchmarkDesign(unittest.TestCase):
    def test_landmark_histories_and_covariance(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import toehaz_risk as risk

        # Histories differ only by a natural invitation at the landmark.
        # Its type-specific rate multiplier reweights the posterior.
        weights = []
        for invited in (False, True):
            model, beta = example(risk, 4, 3, invited)
            batch = model.batch(model.keep)
            _, w = risk._parameters(beta, batch, model.layout, model.baseline)
            weights.append(np.asarray(w))
        shift = beta[model.eq.index("u2")] * model.grid[:, 1]
        updated = weights[0] * np.exp(shift)
        updated /= updated.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(weights[1], updated, atol=1e-14, rtol=0)

        result = run(risk, 4, 3, False)
        self.assertEqual(result["N"], 4)
        self.assertEqual(result["J"].shape, (6, len(beta)))
        self.assertTrue(np.all(np.diff(result["risk"]) > 0))
        self.assertTrue(np.all(result["se"] > 0))
        np.testing.assert_allclose(result["V"].diagonal(), result["se"] ** 2)


def main():
    cases = {
        "pending-cancel": (3, False),
        "pending-dispatch": (1, False),
        "invited-cancel": (3, True),
        "invited-dispatch": (1, True),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).parents[1]
    )
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--case", choices=cases)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1:
        parser.error("Use positive row and repeat counts.")
    if not (args.source / "toehaz_ordered.py").is_file():
        parser.error("--source must contain the toehaz Python modules.")
    sys.path.insert(0, str(args.source.resolve()))
    import toehaz_risk as risk

    print(f"{args.source.resolve()}  rows per history: {args.rows}")
    results = {}
    for case, spec in cases.items():
        if args.case and args.case != case:
            continue
        times = []
        for _ in range(1 + args.repeats):
            start = perf_counter()
            values = run(risk, args.rows, *spec)
            times.append(perf_counter() - start)
            for key, value in values.items():
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"{case}: nonfinite {key}")
                saved = results.setdefault(f"{case}_{key}", value)
                np.testing.assert_allclose(
                    value, saved, atol=1e-10, rtol=1e-11
                )
        print(
            f"{case:18} first {times[0]:.4f}s  "
            f"warm {np.median(times[1:]):.4f}s  "
            f"last risk {values['risk'][-1]:.6f} per 1000",
            flush=True,
        )
    if args.compare:
        with np.load(args.compare) as ref:
            for name, value in results.items():
                err = np.max(np.abs(value - ref[name]))
                print(f"{name:28} maximum absolute difference {err:.3g}")
                np.testing.assert_allclose(
                    value, ref[name], atol=1e-9, rtol=1e-11, err_msg=name
                )
    if args.save:
        np.savez(args.save, **results)


if __name__ == "__main__":
    main()
