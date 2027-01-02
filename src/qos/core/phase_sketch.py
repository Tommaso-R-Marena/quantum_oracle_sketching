# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""The symmetric sketch for real-valued and noisy data.

A sample is a pair ``(x, w)`` with uniform ``x`` and ``-1 <= w <= 1``. The value ``w`` may be
random for given ``x``; only its mean ``v(x)`` matters. The target is the phase gate
``|x> -> exp(i * phase * v(x)) |x>``. Each sample turns the phase of ``x`` by ``+beta`` with
probability ``(1 + w) / 2`` and by ``-beta`` otherwise. If ``rate * sin(beta) = phase``, the
averaged channel is exactly::

    c * (target) + (1 - c) * (measure x),    c = exp(-2 * phase * tan(beta / 2)).

``c`` depends neither on the values nor on their noise. Boolean data with ``w = (-1)^f(x)``
and ``phase = pi / 2`` give back :mod:`qos.core.symmetric_sketch`.

That a fixed rotation angle at Poisson times gives an exact evolution times a known
factor is due to Granet and Dreyer (npj Quantum Information 10, 82, 2024).
Proofs are in ``docs/theory.md``, Section 8, and in ``lean/QOS/Phases.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from qos.core.symmetric_sketch import _log_weight

__all__ = [
    "phase_angle",
    "phase_channel",
    "phase_rate_for_error",
    "phase_rate_lower_bound",
    "phase_success_probability",
    "run_phase_sketch",
]


def phase_angle(rate: float, phase: float) -> float:
    """Rotation per sample, ``arcsin(phase / rate)``."""
    if phase <= 0:
        raise ValueError("phase must be positive")
    if rate < phase:
        raise ValueError("rate must be at least phase")
    return math.asin(phase / rate)


def phase_success_probability(rate: float, phase: float) -> float:
    """Weight ``c`` of the target in the averaged channel."""
    return math.exp(-2 * phase * math.tan(phase_angle(rate, phase) / 2))


def phase_rate_for_error(epsilon: float, phase: float, domain: int | None = None) -> float:
    """Samples per address for diamond error ``epsilon``: ``phase^2 / l + l / 4``.

    ``l = ln(1 / (1 - delta))`` with ``delta = (epsilon / 2) / (1 - 1/N)``. The diamond error
    is ``2 (1 - c)(1 - 1/N)``, whatever the values are.
    """
    if phase <= 0:
        raise ValueError("phase must be positive")
    weight = _log_weight(epsilon, domain)
    return phase**2 / weight + weight / 4 if weight < 2 * phase else phase


def phase_rate_lower_bound(epsilon: float, phase: float, domain: int) -> float:
    """What every address-local protocol needs: ``phase^2 / l - 1``, for ``phase <= pi/2``."""
    if not 0 < phase <= math.pi / 2:
        raise ValueError("the bound holds for 0 < phase <= pi/2")
    weight = _log_weight(epsilon, domain)
    if weight >= 1:
        raise ValueError("the bound holds for (epsilon / 2) / (1 - 1/N) < 1 - 1/e")
    return phase**2 / weight - 1


def phase_channel(values: np.ndarray, rho: np.ndarray, rate: float, phase: float) -> np.ndarray:
    """Averaged output for the input state ``rho``; ``values`` are the means ``v(x)``."""
    v = _checked(values)
    u, c = np.exp(1j * phase * v), phase_success_probability(rate, phase)
    return np.asarray(c * u[:, None] * rho * u.conj() + (1 - c) * np.diag(np.diag(rho)))


def run_phase_sketch(
    state: np.ndarray,
    draw: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    rate: float,
    phase: float,
    runs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate the protocol sample by sample; one output state per row.

    ``draw(x, rng)`` returns one value ``w`` for each address in the array ``x``.
    """
    psi = np.asarray(state, dtype=np.complex128)
    beta, phases = phase_angle(rate, phase), np.zeros((runs, len(psi)))
    for row, count in zip(phases, rng.poisson(rate * len(psi), size=runs), strict=True):
        x = rng.integers(len(psi), size=count)
        w = _checked(draw(x, rng))
        np.add.at(row, x, np.where(2 * rng.random(count) < 1 + w, beta, -beta))
    return np.asarray(np.exp(1j * phases) * psi)


def _checked(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not (np.abs(v) <= 1).all():
        raise ValueError("values must be a vector with entries in [-1, 1]")
    return v
