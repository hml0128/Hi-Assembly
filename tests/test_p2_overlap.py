"""Synthetic checks of predictions with and without a returning speaker."""

import numpy as np
import pytest

from scripts.p3_compare.p2_overlap import summarize


def test_overlap_averages_hits_instead_of_voting_and_excludes_newcomers():
    y = np.array([1, 0, 1])
    scores = np.array([
        [-1,  0, 1],
        [ 1, -1, 1],
        [ 2,  0, 1],
        [ 1,  1, 1],
        [ 0,  0, 1],
    ], dtype=float)
    # Returning rows each have three correct predictions among the four
    # training folds. Their held-out predictions are wrong, then correct.
    result = summarize(y, scores, np.array([0, 4, -1]))
    assert result["n_returning"] == 2 and result["n_new"] == 1
    assert result["known_accuracy"] == pytest.approx(.75)
    assert result["excluded_accuracy"] == pytest.approx(.5)
    assert result["gap"] == pytest.approx(.25)


def test_signed_gap_can_be_negative():
    scores = np.array([[0], [0], [1], [0], [0]])
    result = summarize(np.array([1]), scores, np.array([2]))
    assert result["known_accuracy"] == 0
    assert result["excluded_accuracy"] == 1
    assert result["gap"] == -1


@pytest.mark.parametrize("n", [0, 2])
def test_no_returning_observations(n):
    result = summarize(np.zeros(n, dtype=int), np.zeros((5, n)), np.full(n, -1))
    assert result["n_returning"] == 0 and result["n_new"] == n
    for key in ("known_accuracy", "excluded_accuracy", "gap"):
        assert result[key] is None


@pytest.mark.parametrize("y,scores,fold", [
    ([[0]], np.zeros((5, 1)), [0]),
    ([0], np.zeros((4, 1)), [0]),
    ([0], np.zeros((5, 2)), [0]),
    ([0], np.zeros((5, 1)), [0, 1]),
    ([0], np.zeros((5, 1)), [[0]]),
    ([2], np.zeros((5, 1)), [0]),
    ([.5], np.zeros((5, 1)), [0]),
    ([1], np.full((5, 1), np.nan), [0]),
    ([1], np.full((5, 1), np.inf), [0]),
    ([1], np.zeros((5, 1)), [-2]),
    ([1], np.zeros((5, 1)), [5]),
    ([1], np.zeros((5, 1)), [1.5]),
])
def test_invalid_inputs(y, scores, fold):
    with pytest.raises(ValueError):
        summarize(np.asarray(y), scores, np.asarray(fold))
