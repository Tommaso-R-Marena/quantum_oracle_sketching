"""Real-valued and noisy data: exact channel, error, sample count, optimality."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from qos.core.channel import schur_diamond_distance
from qos.core.phase_sketch import (
    phase_angle,
    phase_channel,
    phase_rate_for_error,
    phase_rate_lower_bound,
    phase_success_probability,
    run_phase_sketch,
)
from qos.core.symmetric_sketch import (
    rate_for_error,
    rate_lower_bound,
    success_probability,
    symmetric_channel,
)

V = np.array([0.7, -0.2, 0.0, 1.0, -0.9])


def noisy(x, rng):
    """Uniform noise around the mean, as wide as the interval [-1, 1] allows."""
    return V[x] + (1 - np.abs(V[x])) * rng.uniform(-1, 1, size=len(x))


def exact_data(x, _rng):
    return V[x]


@pytest.mark.parametrize("draw", [noisy, exact_data])
def test_simulation_matches_exact_channel(draw):
    rng = np.random.default_rng(3)
    psi = rng.normal(size=5) + 1j * rng.normal(size=5)
    psi /= np.linalg.norm(psi)
    out = run_phase_sketch(psi, draw, 4.0, 1.9, 40_000, np.random.default_rng(4))
    average = out.T @ out.conj() / len(out)
    exact = phase_channel(V, np.outer(psi, psi.conj()), 4.0, 1.9)
    assert np.abs(average - exact).max() < 5 * np.abs(psi).max() ** 2 / math.sqrt(len(out))


@pytest.mark.parametrize("phase", [0.3, math.pi / 2, 5.0])
def test_channel_from_poisson_counts(phase):
    """Sum over the counts of + and - turns, without the closed form."""
    rate = phase + 2.0
    beta, k = phase_angle(rate, phase), np.arange(120)
    log_factorial = np.array([math.lgamma(j + 1) for j in k])

    def mean(mu, angle):
        if mu == 0:
            return 1.0
        return np.sum(np.exp(-mu + k * math.log(mu) - log_factorial) * np.exp(1j * angle * k))

    amplitude = np.array([mean(rate * (1 + v) / 2, beta) * mean(rate * (1 - v) / 2, -beta)
                          for v in V])
    coherence = np.outer(amplitude, amplitude.conj())
    np.fill_diagonal(coherence, 1)
    rho = np.full((5, 5), 0.2)
    np.testing.assert_allclose(phase_channel(V, rho, rate, phase), coherence * rho, atol=1e-12)


def test_diamond_error_and_sample_count():
    for eps, phase in ((0.1, 0.4), (0.3, 1.2), (0.05, 4.0)):
        rate = phase_rate_for_error(eps, phase, len(V))
        c = phase_success_probability(rate, phase)
        u = np.exp(1j * phase * V)
        target = np.outer(u, u.conj())
        channel = c * target + (1 - c) * np.eye(5)
        error = 2 * (1 - c) * (1 - 1 / 5)
        assert error == pytest.approx(eps)
        # independent check: the uniform superposition already shows this error
        shown = np.abs(np.linalg.eigvalsh((channel - target) / 5)).sum()
        assert shown == pytest.approx(eps)
        assert schur_diamond_distance(channel, u) == pytest.approx(eps, rel=1e-6)


def test_boolean_case():
    f = np.array([1, 0, 0, 1])
    rho = np.full((4, 4), 0.25)
    half = math.pi / 2
    assert phase_success_probability(7, half) == pytest.approx(success_probability(7))
    assert phase_rate_for_error(0.1, half, 64) == pytest.approx(rate_for_error(0.1, 64))
    assert phase_rate_lower_bound(0.1, half, 64) == pytest.approx(rate_lower_bound(0.1, 64))
    np.testing.assert_allclose(
        phase_channel(1 - 2 * f, rho, 7, half), symmetric_channel(f, rho, 7), atol=1e-14)


def test_close_to_the_lower_bound():
    for phase in (0.2, 0.9, math.pi / 2):
        for eps in (0.01, 0.1, 0.5):
            gap = phase_rate_for_error(eps, phase, 50) - phase_rate_lower_bound(eps, phase, 50)
            assert 1 < gap < 1.26


@pytest.mark.parametrize("phase", [0.5, 1.1])
def test_random_protocols_obey_the_lower_bound(phase):
    """Averaged ancilla vectors of random and of rotating protocols."""
    rng = np.random.default_rng(5)
    for rate in (0.5, 2.0, 6.0):
        limit = math.exp(-(phase**2) / (2 * (rate + 1)))
        for _ in range(100):
            vectors = []
            for sign in (1, -1):
                psi = np.array([1, 0, 0], dtype=complex)
                for _ in range(3):
                    gate = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
                    gate = 0.3 * gate + np.exp(1j * sign * phase / rate) * np.eye(3)
                    gate /= max(1, np.linalg.norm(gate, 2))
                    psi = expm(rate / 3 * (gate - np.eye(3))) @ psi
                vectors.append(np.exp(-1j * sign * phase) * psi)
            assert np.linalg.norm(sum(vectors)) / 2 <= limit


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="at least phase"):
        phase_angle(1.0, 1.5)
    with pytest.raises(ValueError, match="positive"):
        phase_rate_for_error(0.1, 0)
    with pytest.raises(ValueError, match="phase <= pi/2"):
        phase_rate_lower_bound(0.1, 2.0, 10)
    with pytest.raises(ValueError, match="1 - 1/e"):
        phase_rate_lower_bound(1.5, 1.0, 10)
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        phase_channel(np.array([1.5]), np.eye(1), 3, 1)
