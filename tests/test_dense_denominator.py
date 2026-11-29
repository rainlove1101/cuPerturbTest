"""Undefined dense scores must never enter Monte Carlo tail counts."""
import numpy as np
import pytest

pytest.importorskip("cupy")
from cuperturbtest import InvalidDenominatorError, full_score_chunked


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_all_empty_null_draws_fail_instead_of_returning_minimum_p(side):
    with pytest.raises(InvalidDenominatorError, match="null"):
        full_score_chunked([1., -1.], [1., 1.], [[1/np.sqrt(2)]*2],
                           [0], np.zeros(1000, dtype=int), [], side_code=side)


@pytest.mark.parametrize("first_invalid", ["observed", "null"])
def test_denominator_is_checked_for_observed_and_late_null_draws(first_invalid):
    observed = [1] if first_invalid == "observed" else [0]
    with pytest.raises(InvalidDenominatorError, match=first_invalid):
        full_score_chunked([1., -1.], [1., 0.], [[0., 0.]],
                           observed, [0, 1, 2], [0, 1], resample_chunk_size=1)


@pytest.mark.parametrize("terms", [
    ([np.nan, -1.], [1., 1.], [[0., 0.]]),
    ([1., -1.], [1., -1.], [[0., 0.]]),
    ([1., -1.], [1., 1.], [[0., np.inf]]),
])
def test_invalid_dense_components_are_rejected(terms):
    with pytest.raises(ValueError, match="components"):
        full_score_chunked(*terms, [0], [0, 1], [1])
