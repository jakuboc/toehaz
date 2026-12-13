"""Identification on linked hazards and a conservative exposure probe."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import toehaz_design as model
import toehaz_ll as ll


class ModifierSupport(unittest.TestCase):
    def test_interior_and_boundary(self):
        rows = np.array([[1, 0], [1, 1], [1, 2]], dtype=float)
        self.assertTrue(model._interior_probe(rows, np.array([1.0, 0.8])))
        for mean in (0, 2, 2.5):
            self.assertFalse(model._interior_probe(rows, np.array([1, mean])))
        # Near-singular designs and ambiguous LP solutions must fall back.
        rows[:, 1] = 1 + np.arange(3) * 1e-12
        self.assertFalse(model._interior_probe(rows, rows.mean(axis=0)))
        self.assertFalse(model._interior_probe(rows[:1], rows[0]))

    def test_cut_endpoint_and_ordinary_separation(self):
        n = 3000
        row = np.arange(n)
        group = row % 2
        stop = np.where(row % 3, 5.0, 1.0)
        stop[0] = 2.0
        eq = ll._prepare_equation(
            {
                "trigger1_1": np.full(n, 2.0),
                "stop1": stop,
                "fail1": np.ones(n),
            },
            1,
        )
        one = np.ones((n, 1))
        blocks = [one, np.column_stack((group, one))]
        full = model._support_problem(eq, blocks, full=True)
        self.assertFalse(model._separates([full]))
        self.assertIsNone(model._support_problem(eq, blocks))

        # Inconclusive probes must defer to the complete interval design.
        with patch.object(model, "_interior_probe", return_value=False):
            fallback = model._support_problem(eq, blocks)
        self.assertIsNotNone(fallback)
        self.assertFalse(model._separates([fallback]))

        eq["fail"] = (group == 0) | (stop < 2)
        separated = model._support_problem(eq, blocks)
        self.assertIsNotNone(separated)
        self.assertTrue(model._separates([separated]))

    def test_unexposed_modifier_tied_to_baseline(self):
        n = 120
        grade = np.arange(n) % 2
        data = {
            "stop1": np.where(np.arange(n) % 3, 3.0, 1.0),
            "fail1": np.ones(n),
            "trigger1_1": np.where(grade, np.inf, 2.0),
            "stop2": np.ones(n),
            "fail2": 1 - grade,
        }
        one = np.ones((n, 1))
        slope = np.column_stack((grade, one))
        aliases = model.interaction_aliases(
            [ll._prepare_equation(data, j) for j in (1, 2)],
            [[], one, slope, slope],
            [],
            True,
            modifiers={0: [(1, 1, 1)]},
        )
        # The second hazard is a simple exponential with no shifts.
        # Its grade slope can offset the unexposed first modifier.
        constraint = np.array([[0, 1, 0, -1, 0]])
        error = model.unresolved_interaction(aliases, constraint)
        self.assertIn("separation", error)

    def test_linked_through_an_unexposed_modifier(self):
        # The first modified slope has exposure but no events. Equality
        # to an unexposed second slope lets both move down. The third
        # equation can anchor that pair only when it observes group 1.
        n = 900
        row = np.arange(n)
        grade = row % 2
        stop = np.where(row % 3, 3.0, 1.0)
        raw = {
            "stop1": stop,
            "fail1": (grade == 0) | (stop < 2),
            "trigger1_1": np.full(n, 2.0),
            "stop2": stop,
            "fail2": np.ones(n),
            "trigger2_1": np.where(grade, np.inf, 2.0),
        }
        one = np.ones((n, 1))
        slope = np.column_stack((grade, one))
        design = [[], one, one, slope, slope, slope]
        restrictions = np.zeros((2, 8))
        restrictions[0, [4, 6]] = [1, -1]
        restrictions[1, [6, 2]] = [1, -1]
        for exposed in (True, False):
            with self.subTest(exposed=exposed):
                raw["stop3"] = np.where(exposed | (grade == 0), 1.0, 0.0)
                raw["fail3"] = raw["stop3"]
                hazards = [ll._prepare_equation(raw, j) for j in (1, 2, 3)]
                aliases = model.interaction_aliases(
                    hazards,
                    design,
                    [],
                    True,
                    modifiers={0: [(1, 1, 1)], 1: [(1, 1, 1)]},
                )

                # The original geometry must survive compression by mlad.
                for eq in hazards[:2]:
                    ll._cache_cells(eq, [slope])
                    self.assertIn("cell_bands", eq)
                error = model.unresolved_interaction(aliases, restrictions)
                self.assertEqual("separation" in error, not exposed)
                if exposed:
                    self.assertEqual(error, "")


if __name__ == "__main__":
    unittest.main()
