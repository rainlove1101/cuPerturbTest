"""Exact oracle for the secondary donor-law simulation."""
from decimal import Decimal, localcontext
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest

source = Path(__file__).resolve().parents[1] / "scripts/phase11/simulate_donor_conditional.py"
spec = importlib.util.spec_from_file_location("count_simulation", source)
simulation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simulation)


@pytest.mark.parametrize("scale", [1, 10**9])
def test_all_nonempty_assignments_against_decimal(scale):
    outcomes = np.array([1, 3, 5, 7], dtype=np.int64) * scale
    assignments = np.array(list(product((0, 1), repeat=4))[1:-1], dtype=np.uint8)
    with localcontext() as ctx:
        ctx.prec = 90
        values = []
        for draw in assignments:
            k = int(draw.sum())
            numerator = 4 * int(draw @ outcomes) - k * int(outcomes.sum())
            values.append(Decimal(numerator) / Decimal(4*k*(4-k)).sqrt())
        for observed, score in zip(assignments, values):
            expected = [value <= score for value in values]
            actual = simulation.left_tail_for_count_outcome(assignments, observed, outcomes)
            np.testing.assert_array_equal(actual, expected)
