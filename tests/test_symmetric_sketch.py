"""The symmetric sketch: exact channel, cancellation, many queries, optimality."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

from qos.core.channel import (
    boolean_diamond_distance,
    diamond_upper_bound,
    schur_diamond_distance,
)
from qos.core.symmetric_sketch import (
    address_local_limit,
    cancellation_overhead,
    optimal_rotation_signal,
    oracle_from_sketch,
    rate_for_error,
    rate_lower_bound,
    run_symmetric_sketch,
    success_probability,
    symmetric_angle,
    symmetric_channel,
    symmetric_diamond_distance,
)

F = np.array([1, 0, 0, 1, 1, 0])
SIGNS = 1 - 2 * F


def random_state(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("rate", [2.0, 6.0])
def test_simulation_matches_exact_channel(rate):
    psi = random_state(6, 0)
    out = run_symmetric_sketch(psi, F, rate, 40_000, np.random.default_rng(1))
    average = out.T @ out.conj() / len(out)
    exact = symmetric_channel(F, np.outer(psi, psi.conj()), rate)
    assert np.abs(average - exact).max() < 5 * np.abs(psi).max() ** 2 / math.sqrt(len(out))


def test_channel_from_poisson_counts():
    """Sum over the Poisson distribution of the counts, without the closed form."""
    rate = 3.0
    k = np.arange(80)
    log_factorial = np.array([math.lgamma(j + 1) for j in k])
    weights = np.exp(-rate + k * math.log(rate) - log_factorial)
    one = np.sum(weights * np.exp(1j * symmetric_angle(rate) * k))
    amplitude = np.where(F == 0, one, one.conj())
    coherence = np.outer(amplitude, amplitude.conj())
    np.fill_diagonal(coherence, 1)
    rho = np.full((6, 6), 1 / 6)
    np.testing.assert_allclose(symmetric_channel(F, rho, rate), coherence * rho, atol=1e-12)


@pytest.mark.parametrize("rate", [2.0, 10.0, 200.0])
def test_diamond_distance_matches_general_formula(rate):
    coherence = symmetric_channel(F, np.ones((6, 6)), rate)
    assert symmetric_diamond_distance(6, rate) == pytest.approx(
        schur_diamond_distance(coherence, SIGNS.astype(complex)), rel=1e-5)


def test_gain_over_the_original_sketch():
    """The saving is 4 (1 - 1/K) for K >= 2 and nothing for a single one."""
    domain, samples = 64, 64 * 10**5
    new = symmetric_diamond_distance(domain, samples / domain)
    for ones, gain in ((1, 1), (2, 2), (8, 3.5), (64, 63 / 16)):
        ratio = boolean_diamond_distance(domain, ones, samples) / new
        assert ratio == pytest.approx(gain * (1 if ones == 1 else 1 / (1 - 1 / domain)), rel=1e-3)


def test_cancellation_is_exact():
    psi = random_state(6, 2)
    rho = np.outer(psi, psi.conj())
    recovered = oracle_from_sketch(symmetric_channel(F, rho, 2.5), rho, 2.5)
    np.testing.assert_allclose(recovered, SIGNS[:, None] * rho * SIGNS, atol=1e-14)


def test_known_label_noise_keeps_the_form():
    """Flipped labels: a smaller effective rotation, still an exact mixture."""
    rate, flip = 9.0, 0.1
    alpha = math.asin(math.pi / (2 * rate * (1 - 2 * flip)))
    rng = np.random.default_rng(7)
    runs, n = 200_000, len(F)
    right = rng.poisson(rate * (1 - flip), size=(runs, n))
    wrong = rng.poisson(rate * flip, size=(runs, n))
    phases = np.exp(1j * alpha * SIGNS * (right - wrong))
    c = math.exp(-2 * rate * (1 - math.cos(alpha)))
    expected = c * np.outer(SIGNS, SIGNS) + (1 - c) * np.eye(n)
    assert np.abs(phases.T @ phases.conj() / runs - expected).max() < 5 / math.sqrt(runs)


def test_sampled_cancellation_is_unbiased():
    """Form the combination by sampling; compare with the biased plain average."""
    rate, shots = 4.0, 60_000
    c = success_probability(rate)
    rng = np.random.default_rng(3)
    psi = np.full(6, 6**-0.5)
    ideal = SIGNS * psi
    sketched = rng.random(shots) < 1 / (2 - c)
    accept = np.empty(shots)  # probability that the ideal output is found
    runs = run_symmetric_sketch(psi, F, rate, int(sketched.sum()), rng)
    accept[sketched] = np.abs(runs @ ideal) ** 2
    accept[~sketched] = 1 / 6  # measured address, then overlap with a uniform state
    clicks = rng.random(shots) < accept
    estimate = np.where(sketched, 1, -1) * clicks * cancellation_overhead(rate)
    spread = cancellation_overhead(rate) / math.sqrt(shots)
    assert estimate.mean() == pytest.approx(1, abs=4 * spread)
    assert abs(accept[sketched].mean() - 1) > 20 * spread


def test_many_queries():
    """An algorithm with Q queries is off by at most 1 - c^Q."""
    rate, queries = 30.0, 5
    rng = np.random.default_rng(4)
    steps = [np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))[0]
             for _ in range(queries)]
    psi = random_state(6, 5)
    ideal = sketch = np.outer(psi, psi.conj())
    for u in steps:
        ideal = u @ (SIGNS[:, None] * ideal * SIGNS) @ u.conj().T
        sketch = u @ symmetric_channel(F, sketch, rate) @ u.conj().T
    bound = 1 - success_probability(rate, queries)
    distance = np.abs(np.linalg.eigvalsh(sketch - ideal)).sum() / 2
    assert 0.1 * bound < distance <= bound
    rest = (sketch - (1 - bound) * ideal) / bound
    assert np.linalg.eigvalsh(rest).min() > -1e-12


@pytest.mark.parametrize("epsilon", [0.5, 0.1, 0.01])
def test_sample_counts(epsilon):
    domain = 1024
    rate = rate_for_error(epsilon, domain)
    assert symmetric_diamond_distance(domain, rate) == pytest.approx(epsilon, rel=1e-12)
    assert rate <= rate_for_error(epsilon) <= math.pi**2 / (2 * epsilon) + epsilon / 8
    weight = -math.log1p(-epsilon / 2 / (1 - 1 / domain))
    assert rate - rate_lower_bound(epsilon, domain) == pytest.approx(1 + weight / 4)
    original = 2 * math.pi**2 / epsilon
    assert diamond_upper_bound(domain, round(original * domain)) == pytest.approx(epsilon, rel=1e-3)
    assert original / rate > 4


@pytest.mark.parametrize("rate", [1.5, 3.0, 8.0, 30.0])
def test_limit_covers_best_rotation(rate):
    best = optimal_rotation_signal(rate)
    assert best <= address_local_limit(rate)
    if rate >= math.pi / 2:
        assert success_probability(rate) <= best


def test_search_does_not_beat_the_best_rotation():
    """Optimise gates on a qubit ancilla in two stages, including lossy gates."""
    rate, dim, stages = 3.0, 2, 2
    size = 2 * dim * dim + dim

    def branch(p: np.ndarray, label: int) -> np.ndarray:
        v = np.eye(dim, dtype=complex)[0]
        for j in range(stages):
            q = p[(2 * j + label) * size:(2 * j + label + 1) * size]
            h = (q[:4] + 1j * q[4:8]).reshape(2, 2)
            gate = expm(1j * (h + h.conj().T) / 2) @ np.diag(1 / (1 + q[8:] ** 2))
            v = expm(rate / stages * (gate - np.eye(dim))) @ v
        return v

    def loss(p: np.ndarray) -> float:
        return float(-np.linalg.norm(branch(p, 0) - branch(p, 1)) ** 2 / 4)

    rng = np.random.default_rng(6)
    found = max(-minimize(loss, 0.5 * rng.normal(size=2 * stages * size), method="L-BFGS-B",
                          options={"maxiter": 60}).fun for _ in range(4))
    optimum = optimal_rotation_signal(rate)
    assert found <= optimum + 1e-7
    assert found > 0.99 * optimum


def test_input_checks():
    with pytest.raises(ValueError, match="rate"):
        symmetric_angle(1.0)
    with pytest.raises(ValueError, match="epsilon"):
        rate_for_error(0)
    with pytest.raises(ValueError, match="bound holds"):
        rate_lower_bound(1.2, 4)
    with pytest.raises(ValueError, match="zeros and ones"):
        symmetric_channel(np.array([0, 2]), np.eye(2) / 2, 3.0)
