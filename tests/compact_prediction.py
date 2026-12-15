"""Bound Stata reads and check compact grids against full forecast grids."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_risk as risk


class CompactPrediction(unittest.TestCase):
    def test_bounded_reads_preserve_row_order_and_missing_values(self):
        names = ["score", "group", "score", "origin", "age", "time"]
        rows = np.array([3, 0, 3, 2, 1])
        data = {
            v: np.array([i, i + 1, np.nan, i + 2]) for i, v in enumerate(names)
        }
        calls = []

        def get(block, obs, missingval):
            self.assertTrue(np.isnan(missingval))
            self.assertEqual(len(block), len(set(block)))
            calls.append(len(block) * len(obs))
            return np.column_stack([data[v][obs] for v in block]).tolist()

        for limit in (2, 13, 30):
            calls.clear()
            result = risk._read_columns(get, names, rows, limit)
            self.assertLessEqual(max(calls), limit)
            self.assertEqual(list(result), list(data))
            for v in result:
                np.testing.assert_array_equal(result[v], data[v][rows])
        self.assertEqual(calls, [25])

    def test_only_real_variables_are_prefetched(self):
        options = dict(
            k="3",
            start="start",
            design=". score .omit score .",
            covars="color",
            times="a b c",
            failures="da db dc",
            entryactive2="flag",
            shift1="@2 promo",
            shiftstops1=". stop",
            shift2="none",
            shift3="other",
            ties="2 3 1",
        )
        expected = "start score color a b c da db dc flag promo stop"
        names = risk._forecast_names(lambda key: options.get(key, ""), {})
        self.assertEqual(set(names), set(expected.split()))

    def test_shapes_padding_and_exact_fractional_cuts(self):
        # Empty intervals at the origin and terminal date, duplicate
        # internal cuts, and a tiny positive interval near a cutoff.
        close = np.nextafter(0.5, 1.0)
        edges = np.zeros((3, 401))
        edges[1, -6:] = [0.5, 0.5, close, 0.7, 0.7, 0.7]
        for count, slots in [(1, 16), (28, 32), (65, 96), (114, 128)]:
            edges[2, -count:] = np.arange(1, count + 1)
            compact = risk._compact_edges(edges)
            self.assertEqual(compact.shape, (3, slots + 1))
            for source, target in zip(edges, compact):
                positive = np.unique(source)
                np.testing.assert_array_equal(
                    target[: len(positive)], positive
                )
                np.testing.assert_array_equal(
                    target[len(positive) :], source[-1]
                )
        dense = np.arange(120).reshape(2, 60)
        self.assertIs(risk._compact_edges(dense), dense)

    def test_subject_profiles_and_scores_match_uncompressed(self):
        # Earlier spells retain observed baseline values when a profile
        # changes the two current spells. An extra ineligible recipient has
        # a nonestimable profile and must not enter the forecast sample.
        terms = [
            "hazard1",
            "hazard1",
            "hazard2",
            "post1_1_1",
            "post1_1_2",
            "post1_2_1",
            "post1_2_2",
            "postjoint1",
            "u",
            "v",
            "p00",
        ]
        terms.extend(f"dur1_{j + 1}" for j in range(1, 34))
        terms.extend(["calcut1_1", "calcut1_2"])
        design = ["."] * len(terms)
        design[1] = "score"
        opts = dict(
            k="2",
            outcome="1",
            start="land",
            times="cancel invite",
            failures="cancelled invited",
            shift1="@2 sale",
            shift2="none",
            entryactive2="entry",
            shiftcuts1=".25",
            shiftstops1=". expiry",
            shiftinteract1="1 2",
            closed2="yes",
            scheduled="yes",
            duration1=" ".join(map(str, range(1, 34))),
            origin="origin",
            calendar="custom",
            calendarcuts="4",
            calendarcuts1="4",
            calendarcuts2="4",
            extendcalendar="yes",
            horizons="0 .5 .5 1.25",
            frailty="joint",
            cells="p00 p11",
            atvar="score",
            originals="observed",
            covars="score",
            design=" ".join(design),
            historydesign=" ".join(design).replace("score", "observed"),
            equations=" ".join(terms),
        )
        data = dict(
            origin=[0, 0, 3, 3, 0],
            land=[0, 0, 0, 1, 1],
            cancel=[2, 2, 8, 8, 0.5],
            cancelled=[0, 1, 0, 0, 1],
            invite=[1, 1, 0, 1, 0.5],
            invited=[1, 0, 0, 1, 0],
            entry=[0, 0, 1, 0, 0],
            sale=[1, 1, 0.5, 0.75, 0.1],
            expiry=[2, 2, 1.25, 2, 2],
            score=[9, 9, 2, 2, 9],
            observed=[0, 1, 1, 1, 0],
        )
        support = {"levels": {"score": [0, 1, 2]}, "aliases": []}
        people = np.array([11, 12, 11, 12, 13])
        rows = np.array([2, 3, 4])
        origins = np.asarray(data["origin"])
        beta = np.linspace(-0.9, 0.3, len(terms))
        calls = []

        def read(name, ids):
            return np.asarray(data[name], float)[ids]

        def get(names, obs, missingval):
            calls.append(names)
            return np.column_stack([read(name, obs) for name in names])

        def preload(local, ids, original):
            names = risk._forecast_names(local, original)
            return risk._read_columns(get, names, ids)

        def local(key):
            return opts.get(key, "")

        target = preload(local, rows, {})
        model = risk.RiskDesign(local, target.__getitem__)
        np.testing.assert_array_equal(model.keep, [0, 1])
        risk.validate_design(
            support, lambda name: target[name][model.keep], len(model.keep)
        )
        risk.attach_history(
            model, rows, people, origins, read, support, preload=preload
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("observed", calls[1])
        self.assertNotIn("score", calls[1])
        np.testing.assert_array_equal(
            model.other_spells.history.X[:, 1], [0, 1]
        )

        compact = model.batch(model.keep)
        with patch.object(risk, "_compact_edges", side_effect=lambda e: e):
            full = model.batch(model.keep)
        self.assertLess(compact[2].shape[1], full[2].shape[1])
        self.assertLess(compact[7][3].shape[1], full[7][3].shape[1])

        for survival in (True, False):

            def evaluate(batch):
                _, posterior = risk.forecast_parameters(
                    beta, batch, model.layout, model.baseline
                )
                jac, values = risk._gradient(
                    beta, batch, model.layout, survival=survival
                )
                return posterior, values, jac

            for a, b in zip(evaluate(compact), evaluate(full)):
                np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()
