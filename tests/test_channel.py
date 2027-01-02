"""The exact sketch channel, checked against enumeration, sampling and bounds."""

from __future__ import annotations

import itertools
import math

import jax.numpy as jnp
import numpy as np
import pytest

from qos.core.channel import (
    boolean_coherences,
    boolean_diamond_distance,
    boolean_output_distribution,
    diamond_lower_bound,
    diamond_upper_bound,
    samples_for_diamond_error,
    schur_diamond_distance,
    sketch_channel,
    total_variation,
    walsh_hadamard,
)
from qos.core.oracle_sketch import q_oracle_sketch_boolean


def boolean_channel(truth: np.ndarray, num_samples: int) -> np.ndarray:
    dim = len(truth)
    return sketch_channel(np.full(dim, 1 / dim), np.pi * dim / num_samples * truth, num_samples)


def truth_table(dim: int, support: int, seed: int = 0) -> np.ndarray:
    f = np.zeros(dim)
    f[np.random.default_rng(seed).choice(dim, support, replace=False)] = 1
    return f


def test_channel_equals_enumeration_over_all_datasets():
    """Average the actual circuit over every possible data set."""
    f = np.array([1.0, 0.0, 1.0])
    probs = np.array([0.5, 0.2, 0.3])
    angles = np.array([0.7, 0.0, -1.3])
    m = 5
    expected = np.zeros((3, 3), dtype=complex)
    for data in itertools.product(range(3), repeat=m):
        phase = np.zeros(3)
        for x in data:
            phase[x] += angles[x]
        d = np.exp(1j * phase)
        expected += np.prod(probs[list(data)]) * np.outer(d, d.conj())
    np.testing.assert_allclose(sketch_channel(probs, angles, m), expected, atol=1e-12)
    assert f.sum() == 2  # the example has two points that rotate


def test_walsh_hadamard_matches_definition():
    v = np.random.default_rng(0).normal(size=(3, 16))
    x = np.arange(16)
    parity = np.array([[bin(a & b).count("1") % 2 for b in x] for a in x])
    np.testing.assert_allclose(walsh_hadamard(v), v @ (1.0 - 2.0 * parity), atol=1e-12)
    with pytest.raises(ValueError, match="power of two"):
        walsh_hadamard(np.ones(6))


def test_expected_diagonal_is_the_coherence_with_f_zero():
    f = truth_table(16, 5)
    diag, _ = q_oracle_sketch_boolean(jnp.asarray(f), 300)
    c = boolean_channel(f, 300)
    zero = int(np.flatnonzero(f == 0)[0])
    rest = np.arange(16) != zero
    np.testing.assert_allclose(np.asarray(diag)[rest], c[rest, zero], atol=1e-12)
    # ... and the channel is not the outer product of that diagonal.
    outer = np.outer(np.asarray(diag), np.asarray(diag).conj())
    assert np.abs(outer - c).max() > 1e-2


@pytest.mark.parametrize(("dim", "support"), [(4, 1), (8, 1), (8, 3), (8, 8), (16, 7)])
@pytest.mark.parametrize("per_input", [5, 60])
def test_closed_form_matches_numerical_maximisation(dim, support, per_input):
    m = per_input * dim
    f = truth_table(dim, support)
    numeric = schur_diamond_distance(boolean_channel(f, m), (-1.0) ** f)
    assert boolean_diamond_distance(dim, support, m) == pytest.approx(numeric, abs=1e-6)


@pytest.mark.parametrize("support", [1, 2, 5, 32, 63, 64])
def test_distance_lies_between_the_two_bounds(support):
    for m in (100, 1_000, 50_000):
        exact = boolean_diamond_distance(64, support, m)
        assert diamond_lower_bound(64, support, m) <= exact + 1e-12
        assert exact <= min(2.0, diamond_upper_bound(64, m)) + 1e-12


def test_constant_in_theorem_d12_is_tight():
    """Exact distance / (2 pi^2 N / M) tends to 1 - 1/K, hence to 1 for large K."""
    for support in (2, 8, 512):
        m = 10**8
        ratio = boolean_diamond_distance(1024, support, m) / diamond_upper_bound(1024, m)
        assert ratio == pytest.approx(1 - 1 / support, rel=2e-3)


def test_single_support_point_is_four_times_easier():
    m = 10**8
    ratio = boolean_diamond_distance(1024, 1, m) / diamond_upper_bound(1024, m)
    assert ratio == pytest.approx(0.25, rel=5e-3)


def test_averaged_channel_error_falls_as_one_over_m_and_single_runs_as_root():
    dim, support = 64, 32
    ms = np.array([20_000, 80_000])
    exact = np.array([boolean_diamond_distance(dim, support, int(m)) for m in ms])
    assert np.log(exact[1] / exact[0]) / np.log(4) == pytest.approx(-1.0, abs=0.01)

    rng = np.random.default_rng(1)
    single = []
    for m in ms:
        hits = rng.multinomial(m, np.full(dim, 1 / dim), size=2_000)
        single.append(np.abs(np.exp(1j * np.pi * dim / m * hits) + 1).mean())
    assert np.log(single[1] / single[0]) / np.log(4) == pytest.approx(-0.5, abs=0.02)


def test_output_distribution_matches_channel_and_monte_carlo():
    dim, m = 16, 400
    f = truth_table(dim, 6, seed=3)
    h = walsh_hadamard(np.eye(dim)) / math.sqrt(dim)
    from_channel = np.real(np.diag(h @ (boolean_channel(f, m) / dim) @ h))
    exact = boolean_output_distribution(f, m)
    np.testing.assert_allclose(exact, from_channel, atol=1e-12)
    assert exact.sum() == pytest.approx(1.0)

    hits = np.random.default_rng(0).multinomial(m, np.full(dim, 1 / dim), size=40_000)
    runs = np.abs(walsh_hadamard(np.exp(1j * np.pi * dim / m * hits * f)) / dim) ** 2
    np.testing.assert_allclose(runs.mean(axis=0), exact, atol=3e-3)


def test_output_error_is_at_most_half_the_diamond_distance():
    f = truth_table(64, 20)
    for m in (500, 5_000, 50_000):
        tvd = total_variation(
            boolean_output_distribution(f, m), boolean_output_distribution(f, None)
        )
        assert 0 < tvd <= boolean_diamond_distance(64, 20, m) / 2


def test_samples_for_diamond_error_is_the_smallest_such_count():
    m = samples_for_diamond_error(256, 128, 0.1)
    assert boolean_diamond_distance(256, 128, m) <= 0.1 < boolean_diamond_distance(256, 128, m - 1)
    assert m < 2 * math.pi**2 * 256 / 0.1


def test_edge_cases():
    assert boolean_diamond_distance(8, 0, 10) == 0.0
    assert boolean_coherences(1, 3) == (pytest.approx(-1.0), 1.0)
    assert boolean_diamond_distance(1, 1, 1) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="support"):
        boolean_diamond_distance(4, 5, 10)
    with pytest.raises(ValueError, match="positive"):
        boolean_coherences(4, 0)


def test_simulated_protocol_exceeds_half_the_bound():
    """The error can pass pi^2 N/M, so that value is not an upper bound."""
    n, m, runs = 8, 400, 100_000
    counts = np.random.default_rng(1).multinomial(m, np.full(n, 1 / n), size=runs)
    phases = np.exp(1j * np.pi * n / m * counts)  # f = 1 everywhere
    rho = phases.T @ phases.conj() / (runs * n)  # input: uniform superposition
    simulated = np.abs(np.linalg.eigvalsh(rho - np.full((n, n), 1 / n))).sum()
    assert simulated == pytest.approx(boolean_diamond_distance(n, n, m), rel=0.01)
    assert simulated > 1.5 * np.pi**2 * n / m
