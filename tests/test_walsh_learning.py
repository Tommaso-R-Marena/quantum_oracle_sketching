"""Recovery of Walsh-sparse functions from samples, and where it fails."""

from __future__ import annotations

import numpy as np
import pytest

from qos.core.channel import walsh_hadamard
from qos.theory.walsh_learning import (
    WalshSparseLearner,
    lookup_prediction,
    random_parity_function,
    walsh_characters,
)


def draw(f, m, rng):
    idx = rng.integers(0, len(f), m)
    return idx, f[idx]


def test_characters_match_the_transform():
    np.testing.assert_array_equal(
        walsh_characters(np.arange(16), np.arange(16)), walsh_hadamard(np.eye(16))
    )


def test_parity_functions_are_balanced_and_sparse():
    f = random_parity_function(7, 3, np.random.default_rng(0))
    assert f.sum() == 64
    spectrum = walsh_hadamard(1.0 - 2.0 * f) / 128
    assert np.count_nonzero(np.abs(spectrum) > 1e-12) <= 8


def test_recovers_walsh_sparse_functions_from_few_samples():
    """60 samples out of 1024 inputs; a lookup table has no chance."""
    rng = np.random.default_rng(1)
    learned = looked_up = 0
    for _ in range(40):
        f = random_parity_function(10, 3, rng)
        idx, y = draw(f, 60, rng)
        learned += np.array_equal(WalshSparseLearner(10).fit(idx, y).predict(), f)
        looked_up += np.array_equal(lookup_prediction(idx, y, 1024), f)
    assert learned >= 38
    assert looked_up == 0


def test_does_not_help_on_a_random_support():
    """Flat spectrum: no better than answering 0 everywhere that was not seen."""
    rng = np.random.default_rng(2)
    f = np.zeros(256, dtype=int)
    f[rng.choice(256, 4, replace=False)] = 1
    exact = 0
    for _ in range(20):
        idx, y = draw(f, 128, rng)
        exact += np.array_equal(WalshSparseLearner(8).fit(idx, y).predict(), f)
    assert exact <= 2


def test_prediction_uses_only_the_data():
    """Functions that agree on the sampled inputs give the same prediction."""
    rng = np.random.default_rng(3)
    f = random_parity_function(6, 2, rng)
    idx, y = draw(f, 20, rng)
    g = f.copy()
    unseen = np.setdiff1d(np.arange(64), idx)
    g[unseen] = 1 - g[unseen]
    a = WalshSparseLearner(6).fit(idx, y)
    b = WalshSparseLearner(6).fit(idx, g[idx])
    np.testing.assert_array_equal(a.predict(), b.predict())
    assert a.num_samples == 20


def test_input_checks():
    with pytest.raises(RuntimeError, match="fit"):
        WalshSparseLearner(3).predict()
    with pytest.raises(ValueError, match="equally long"):
        WalshSparseLearner(3).fit(np.array([0, 1]), np.array([1]))
    with pytest.raises(ValueError, match="num_parities"):
        random_parity_function(3, 4, np.random.default_rng(0))
