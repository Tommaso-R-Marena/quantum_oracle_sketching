# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""The symmetric sketch: rotate for both labels, by opposite angles.

The sketch of Zhao et al. rotates the phase of address ``x`` when a sample
``(x, 1)`` arrives and does nothing for ``(x, 0)``. Here ``(x, 1)`` rotates by
``-alpha`` and ``(x, 0)`` by ``+alpha``. The number of samples is Poisson
distributed; ``rate`` is its mean per address, so the mean total is ``rate * N``.

If ``rate * sin(alpha) = pi / 2``, the averaged channel is exactly::

    c * (phase oracle) + (1 - c) * (measure the address),
    c = exp(-pi * tan(alpha / 2)).

Three things follow. The diamond error is ``2 (1 - c) (1 - 1/N)``, about
``pi^2 / (2 rate)``. That is four times smaller than the bound of Zhao et al., which
their sketch attains when ``f`` has many ones. An algorithm with ``Q`` queries runs without any error with probability at least
``c^Q``. And because the faulty part is a known operation, it can be subtracted,
which leaves estimates of expectation values without bias.

No protocol that touches its ancilla only at the sampled address does better by
more than a constant number of samples per address (``address_local_limit``). The
theorems are in ``docs/theory.md``, and ``lean/`` has machine-checked proofs.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "address_local_limit",
    "cancellation_overhead",
    "optimal_rotation_signal",
    "oracle_from_sketch",
    "rate_for_error",
    "rate_lower_bound",
    "run_symmetric_sketch",
    "success_probability",
    "symmetric_angle",
    "symmetric_channel",
    "symmetric_diamond_distance",
]


def symmetric_angle(rate: float) -> float:
    """Rotation per sample, ``arcsin(pi / (2 rate))``. Needs ``rate >= pi / 2``."""
    if rate < math.pi / 2:
        raise ValueError("rate must be at least pi/2 samples per address")
    return math.asin(math.pi / (2 * rate))


def success_probability(rate: float, queries: int = 1) -> float:
    """Probability ``c^Q`` that ``queries`` sketched queries all act as the oracle."""
    if queries < 0:
        raise ValueError("queries must be non-negative")
    return math.exp(-queries * math.pi * math.tan(symmetric_angle(rate) / 2))


def symmetric_diamond_distance(domain: int, rate: float) -> float:
    """Exact diamond distance to the phase oracle (without a factor 1/2).

    The error ``(1 - c) (dephase - oracle)`` is a mixture of the ``N - 1``
    nontrivial powers of the shift of phases, each at distance 2 from the oracle;
    the uniform superposition attains the value.
    """
    if domain < 1:
        raise ValueError("domain must be positive")
    return 2 * (1 - success_probability(rate)) * (1 - 1 / domain)


def _log_weight(epsilon: float, domain: int | None) -> float:
    """``ln(1 / (1 - delta))`` with ``delta = (epsilon / 2) / (1 - 1/N)``."""
    if domain is not None and domain < 2:
        raise ValueError("domain must be at least 2")
    delta = epsilon / 2 / (1 - 1 / domain if domain is not None else 1)
    if not 0 < delta < 1:
        raise ValueError("epsilon must lie in (0, 2 (1 - 1/N))")
    return -math.log1p(-delta)


def rate_for_error(epsilon: float, domain: int | None = None) -> float:
    """Samples per address at which the symmetric sketch has diamond error ``epsilon``.

    With ``l = ln(1 / (1 - delta))`` and ``delta = (epsilon / 2) / (1 - 1/N)`` this is
    ``pi^2 / (4 l) + l / 4``, about ``pi^2 / (2 epsilon)``. Without ``domain`` the value
    is enough for every ``N``.
    """
    weight = _log_weight(epsilon, domain)
    return math.pi**2 / (4 * weight) + weight / 4 if weight < math.pi else math.pi / 2


def address_local_limit(rate: float) -> float:
    """Upper bound ``exp(-pi^2 / (4 (L + 1)))``, ``L = max(rate, 3/2)``.

    No address-local protocol has a larger mean signed coherence between two
    addresses. For the symmetric sketch that coherence is ``c``.
    """
    return math.exp(-(math.pi**2) / (4 * (max(rate, 1.5) + 1)))


def rate_lower_bound(epsilon: float, domain: int) -> float:
    """Samples per address that every address-local protocol needs for ``epsilon``.

    Equals ``pi^2 / (4 l) - 1``, so :func:`rate_for_error` is at most ``1 + l / 4`` above.
    """
    weight = _log_weight(epsilon, domain)
    if weight > -math.log(0.4):
        raise ValueError("the bound holds for (epsilon / 2) / (1 - 1/N) <= 3/5")
    return math.pi**2 / (4 * weight) - 1


def optimal_rotation_signal(rate: float, grid: int = 20001) -> float:
    """Largest mean signed coherence that one fixed rotation angle can reach.

    Equals ``max_a (exp(-rate (1 - cos a)) sin(rate sin a))^2``. The best angle is a
    little smaller than :func:`symmetric_angle`, which has no systematic phase error.
    Numerical searches over general gates with an ancilla found nothing larger.
    """
    if rate < 0:
        raise ValueError("rate must be non-negative")
    a = np.linspace(0, math.pi, grid)
    return float(np.max(np.exp(-rate * (1 - np.cos(a))) * np.sin(rate * np.sin(a))) ** 2)


def _signs(truth_table: np.ndarray) -> np.ndarray:
    f = np.asarray(truth_table)
    if f.ndim != 1 or not np.isin(f, (0, 1)).all():
        raise ValueError("truth_table must be a vector of zeros and ones")
    return 1.0 - 2.0 * f


def symmetric_channel(truth_table: np.ndarray, rho: np.ndarray, rate: float) -> np.ndarray:
    """Averaged output of the symmetric sketch for the input state ``rho``."""
    signs, c = _signs(truth_table), success_probability(rate)
    return np.asarray(c * signs[:, None] * rho * signs + (1 - c) * np.diag(np.diag(rho)))


def oracle_from_sketch(sketched: np.ndarray, rho: np.ndarray, rate: float) -> np.ndarray:
    """Undo the error: ``(sketched - (1 - c) * dephased input) / c``.

    The result is the output of the perfect oracle. The function ``f`` is not
    needed. On a device the same combination is formed by sampling: see
    :func:`cancellation_overhead` for the cost.
    """
    c = success_probability(rate)
    return np.asarray((sketched - (1 - c) * np.diag(np.diag(rho))) / c)


def cancellation_overhead(rate: float, queries: int = 1) -> float:
    """Factor by which the spread of an unbiased estimate grows, ``((2 - c) / c)^Q``.

    Each query is the sketch with probability ``1 / (2 - c)`` and a measurement of the
    address with a minus sign otherwise. The number of repetitions grows by the square.
    """
    c = success_probability(rate)
    return float(((2 - c) / c) ** queries)


def run_symmetric_sketch(
    state: np.ndarray, truth_table: np.ndarray, rate: float, runs: int, rng: np.random.Generator
) -> np.ndarray:
    """Simulate the protocol sample by sample; one output state per row.

    Uses only drawn pairs ``(x, f(x))``. The labels of addresses that were not drawn
    have no influence.
    """
    psi = np.asarray(state, dtype=np.complex128)
    signs = _signs(truth_table)
    if psi.shape != signs.shape:
        raise ValueError("state and truth_table must have the same length")
    domain, alpha = len(psi), symmetric_angle(rate)
    phases = np.zeros((runs, domain))
    for row, count in zip(phases, rng.poisson(rate * domain, size=runs), strict=True):
        x = rng.integers(domain, size=count)
        np.add.at(row, x, alpha * signs[x])
    return np.asarray(np.exp(1j * phases) * psi)
