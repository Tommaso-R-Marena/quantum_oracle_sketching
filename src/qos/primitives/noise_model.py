# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Depolarizing noise on a sketched oracle, and the best sample count under it.

A sketch applies one gate per data point. More samples reduce the sketching
error but also add noisy gates, so with noise there is a best ``M`` and a
smallest reachable error. The model here is global depolarizing noise::

    rho -> (1 - p) rho + p I / D

after every sample gate. It commutes with all unitaries, so the combined
channel is known exactly: with probability ``(1 - p)^M`` nothing happened, and
otherwise the state is maximally mixed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qos.core.channel import diamond_upper_bound

__all__ = [
    "DepolarizingChannel",
    "noise_threshold",
    "noisy_sketch_bound",
    "optimal_sample_count",
    "required_sample_count",
]


@dataclass(frozen=True)
class DepolarizingChannel:
    """Global depolarizing channel of strength ``noise_rate`` on ``num_qubits``."""

    num_qubits: int
    noise_rate: float

    def __post_init__(self) -> None:
        if self.num_qubits < 1:
            raise ValueError("num_qubits must be positive")
        if not 0.0 <= self.noise_rate <= 1.0:
            raise ValueError("noise_rate must lie in [0, 1]")

    def repeated(self, times: int) -> DepolarizingChannel:
        """The channel applied ``times`` times in a row."""
        if times < 0:
            raise ValueError("times must be non-negative")
        if self.noise_rate == 1.0:
            return DepolarizingChannel(self.num_qubits, 1.0 if times else 0.0)
        strength = -math.expm1(times * math.log1p(-self.noise_rate))
        return DepolarizingChannel(self.num_qubits, strength)

    def apply_to_probs(self, probs: np.ndarray) -> np.ndarray:
        """Effect on a measurement distribution: mix with the uniform one."""
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (2**self.num_qubits,):
            raise ValueError(f"expected {2**self.num_qubits} probabilities, got shape {p.shape}")
        return (1.0 - self.noise_rate) * p + self.noise_rate / p.size

    def diamond_distance(self) -> float:
        """Exact diamond distance from the identity, ``2 p (1 - 1/D^2)``."""
        return 2.0 * self.noise_rate * (1.0 - 4.0 ** (-self.num_qubits))


def _num_qubits(dim: int) -> int:
    if dim < 2 or dim & (dim - 1):
        raise ValueError(f"dim must be a power of two and at least 2, got {dim}")
    return dim.bit_length() - 1


def noisy_sketch_bound(dim: int, num_samples: int, noise_per_sample: float) -> float:
    """Bound on the diamond distance of a noisy sketch from the ideal oracle.

    Theorem D.12 for the sketch plus the exact distance of ``M`` rounds of
    depolarizing noise, capped at the trivial value 2.
    """
    noise = DepolarizingChannel(_num_qubits(dim), noise_per_sample).repeated(num_samples)
    return min(2.0, diamond_upper_bound(dim, num_samples) + noise.diamond_distance())


def optimal_sample_count(dim: int, noise_per_sample: float) -> tuple[int, float]:
    """Sample count that minimises :func:`noisy_sketch_bound`.

    For small noise ``p`` this is ``M = pi sqrt(N / p)``, with error
    ``4 pi sqrt(N p)``.

    Returns:
        ``(M, bound)``, or ``(0, 2.0)`` if the noise is so strong that no number
        of samples gives a nontrivial guarantee.
    """
    if not 0.0 < noise_per_sample < 1.0:
        raise ValueError("noise_per_sample must lie in (0, 1)")
    # With r = -ln(1 - p) the derivative vanishes where
    # M^2 exp(-r M) = pi^2 N / (r (1 - 1/N^2)). The left side rises until 2 / r,
    # and the root on that branch is the minimum.
    _num_qubits(dim)
    rate = -math.log1p(-noise_per_sample)
    target = math.pi**2 * dim / (rate * (1.0 - 1.0 / dim**2))
    lo, hi = 0.0, 2.0 / rate
    if hi**2 * math.exp(-rate * hi) <= target:
        return 0, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid**2 * math.exp(-rate * mid) < target:
            lo = mid
        else:
            hi = mid
    best = min(
        (m for m in (math.floor(hi), math.ceil(hi)) if m >= 1),
        key=lambda m: noisy_sketch_bound(dim, m, noise_per_sample),
    )
    error = noisy_sketch_bound(dim, best, noise_per_sample)
    return (best, error) if error < 2.0 else (0, 2.0)


def required_sample_count(
    dim: int, epsilon_target: float, noise_per_sample: float = 0.0
) -> int | None:
    """Smallest ``M`` whose bound meets ``epsilon_target``, or ``None``.

    ``None`` means that the target cannot be reached at this noise level with
    any number of samples. (Earlier versions returned 1 in that case.)
    """
    if not 0.0 < epsilon_target < 2.0:
        raise ValueError("epsilon_target must lie in (0, 2)")
    if noise_per_sample == 0.0:
        return math.ceil(2.0 * math.pi**2 * dim / epsilon_target)
    best, error = optimal_sample_count(dim, noise_per_sample)
    if error > epsilon_target:
        return None
    lo, hi = 0, best
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if noisy_sketch_bound(dim, mid, noise_per_sample) <= epsilon_target:
            hi = mid
        else:
            lo = mid
    return hi


def noise_threshold(dim: int, epsilon_target: float) -> float:
    """Largest noise per sample gate at which ``epsilon_target`` is within reach.

    Small-noise formula ``eps^2 / (16 pi^2 N)``, from setting the optimal error
    ``4 pi sqrt(N p)`` equal to ``eps``.
    """
    _num_qubits(dim)
    return epsilon_target**2 / (16.0 * math.pi**2 * dim)
