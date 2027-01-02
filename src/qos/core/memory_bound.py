# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""A limit for every device with a small memory.

The bound in :mod:`qos.core.symmetric_sketch` is for devices that touch their ancilla only
at the sampled address. Here the device may do anything with its memory, for example
store samples and use them later. ``qubits`` counts its whole memory at the chosen
checkpoints, classical bits and the address register included.

Theorem 7 in ``docs/theory.md``: cut the data into ``n`` batches, let
``p = 1 - exp(-rate / n) <= 1/8`` be the probability that a batch contains a given address, and
``L = max(n p / (1 - 4 p), 3/2)``. Averaged over all functions, the fidelity with the ideal
output is at most ``exp(-pi^2 / (4 (L + 1))) + 2 kappa`` with::

    kappa = n * b * (1 + sqrt(p) + n p) / sqrt(1 - p) + 2 / N,    b = sqrt(2 ln(2) qubits / N).

If ``qubits / N`` goes to 0, this becomes the address-local bound. The symmetric sketch is then
optimal among all devices, up to about one sample per address. The constants are not tight:
the bound says something only if ``N`` is very much larger than ``qubits``.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["memory_fidelity_limit", "memory_kappa", "memory_rate_lower_bound"]


def memory_kappa(rate: float, domain: float, qubits: float, batches: int) -> float:
    """Loss term of the bound for a given number of batches."""
    if min(rate, domain, qubits) <= 0 or batches < 1:
        raise ValueError("rate, domain, qubits and batches must be positive")
    p = -math.expm1(-rate / batches)
    b = math.sqrt(2 * math.log(2) * qubits / domain)
    spread = batches * b * (1 + math.sqrt(p) + batches * p) / math.sqrt(1 - p)
    return spread + 2 / domain


def memory_fidelity_limit(rate: float, domain: float, qubits: float) -> float:
    """Largest possible mean fidelity (at most 1), with the best number of batches."""
    best = 1.0
    first = math.ceil(8 * rate)
    for n in np.unique(np.geomspace(first, first * 1e9, 800).astype(np.int64)):
        p = -math.expm1(-rate / n)
        length = max(n * p / (1 - 4 * p), 1.5)
        limit = math.exp(-(math.pi**2) / (4 * (length + 1)))
        best = min(best, limit + 2 * memory_kappa(rate, domain, qubits, int(n)))
    return best


def memory_rate_lower_bound(epsilon: float, domain: float, qubits: float) -> float:
    """Samples per address that every device with this memory needs for diamond error ``epsilon``.

    Returns 0 if ``domain`` is too small for the bound to say anything.
    """
    if not 0 < epsilon < 2:
        raise ValueError("epsilon must lie in (0, 2)")
    low, high = 0.0, math.pi**2 / epsilon
    for _ in range(40):
        middle = (low + high) / 2
        if memory_fidelity_limit(middle, domain, qubits) < 1 - epsilon / 2:
            low = middle
        else:
            high = middle
    return low
