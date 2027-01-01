"""Depolarizing noise: exact composition, and the optimum under noise."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qos.core.channel import boolean_output_distribution, total_variation
from qos.experiments.noise_benchmark import run_noise_crossover_experiment
from qos.primitives.noise_model import (
    DepolarizingChannel,
    noise_threshold,
    noisy_sketch_bound,
    optimal_sample_count,
    required_sample_count,
)


def test_repeated_channel_matches_step_by_step():
    p = np.random.default_rng(0).dirichlet(np.ones(8))
    step = DepolarizingChannel(3, 0.07)
    q = p
    for _ in range(5):
        q = step.apply_to_probs(q)
    np.testing.assert_allclose(step.repeated(5).apply_to_probs(p), q, atol=1e-14)


def test_limits():
    p = np.array([1.0, 0, 0, 0])
    np.testing.assert_array_equal(DepolarizingChannel(2, 0.0).apply_to_probs(p), p)
    np.testing.assert_allclose(DepolarizingChannel(2, 1.0).apply_to_probs(p), 0.25)
    assert DepolarizingChannel(2, 1.0).repeated(3).noise_rate == 1.0
    assert DepolarizingChannel(2, 1.0).repeated(0).noise_rate == 0.0


def test_diamond_distance_is_attained_by_a_bell_state():
    """Trace norm of (1-p) Phi + p (I/D x I/D) - Phi, with Phi maximally entangled."""
    d, p = 4, 0.3
    phi = np.eye(d).reshape(-1) / math.sqrt(d)
    diff = p * (np.eye(d * d) / d**2 - np.outer(phi, phi))
    assert DepolarizingChannel(2, p).diamond_distance() == pytest.approx(
        np.abs(np.linalg.eigvalsh(diff)).sum()
    )


@pytest.mark.parametrize(("dim", "noise"), [(16, 1e-7), (16, 1e-4), (256, 1e-6), (1024, 1e-5)])
def test_optimum_beats_every_other_sample_count(dim, noise):
    best, error = optimal_sample_count(dim, noise)
    grid = np.unique(np.geomspace(1, 100 * best, 3_000).astype(int))
    assert error <= min(noisy_sketch_bound(dim, int(m), noise) for m in grid) + 1e-12
    assert error == noisy_sketch_bound(dim, best, noise)


def test_small_noise_formulas():
    best, error = optimal_sample_count(64, 1e-9)
    assert best == pytest.approx(math.pi * math.sqrt(64 / 1e-9), rel=2e-3)
    assert error == pytest.approx(4 * math.pi * math.sqrt(64 * 1e-9), rel=2e-3)


def test_strong_noise_leaves_no_guarantee():
    assert optimal_sample_count(256, 1e-2) == (0, 2.0)


def test_required_samples():
    clean = required_sample_count(64, 0.1)
    assert clean == math.ceil(2 * math.pi**2 * 64 / 0.1)
    noisy = required_sample_count(64, 0.1, 1e-8)
    assert noisy > clean
    assert noisy_sketch_bound(64, noisy, 1e-8) <= 0.1 < noisy_sketch_bound(64, noisy - 1, 1e-8)


def test_unreachable_target_is_reported():
    """This used to return 1 sample."""
    threshold = noise_threshold(64, 0.1)
    assert required_sample_count(64, 0.1, 0.9 * threshold) is not None
    assert required_sample_count(64, 0.1, 1.1 * threshold) is None


def test_benchmark_rows_are_consistent():
    df = run_noise_crossover_experiment([16], [0.0, 1e-4], [200, 2_000])
    assert (df["sketch_error"] + df["noise_error"] <= df["total_bound"] + 1e-12).all()
    assert (2 * df["tvd"] <= df["total_bound"] + 1e-12).all()
    truth = np.random.default_rng(0).permutation(np.arange(16) % 2)
    expected = total_variation(
        boolean_output_distribution(truth, 200), boolean_output_distribution(truth, None)
    )
    assert df.iloc[0]["tvd"] == pytest.approx(expected)


def test_input_checks():
    with pytest.raises(ValueError, match="noise_rate"):
        DepolarizingChannel(2, 1.5)
    with pytest.raises(ValueError, match="power of two"):
        noisy_sketch_bound(12, 10, 0.1)
    with pytest.raises(ValueError, match="probabilities"):
        DepolarizingChannel(2, 0.1).apply_to_probs(np.ones(8) / 8)
