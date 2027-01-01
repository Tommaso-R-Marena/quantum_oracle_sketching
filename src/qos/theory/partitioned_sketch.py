# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Sketching an oracle block by block: why splitting does not save samples.

Earlier versions of this repository claimed that a ``k``-level hierarchical
sketch needs only ``N Q^{2-1/k}`` samples. That claim is withdrawn: the sample
counts were assigned by the formula and never measured, and the argument given
for the formula does not hold.

Split the domain into blocks of sizes ``s_1, ..., s_k`` and give block ``l``
its own sketch with ``M_l`` samples drawn from that block. Theorem D.12 of Zhao
et al. bounds the error of block ``l`` by ``2 pi^2 s_l / M_l``, and since

    max_l s_l / M_l  >=  (sum_l s_l) / (sum_l M_l),

the worst block has no better guarantee than one sketch of the whole domain
with the same total ``M``. Proportional allocation ``M_l ~ s_l`` attains
equality. The dependence on the number of queries stays ``Q^2`` as well.

The exact error, from :func:`partitioned_channel`, is smaller by the factor
``1 - 1/s_l`` of Proposition 2 in ``docs/theory.md``. That only matters for tiny
blocks. At ``s_l = 1`` it reaches zero, because one sample per block then means
looking up every input once; the sketch has turned into a table.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ["partitioned_bound", "partitioned_channel", "proportional_allocation"]


def partitioned_bound(block_sizes: Sequence[int], allocation: Sequence[int]) -> float:
    """Largest Theorem D.12 bound over the blocks, ``max_l 2 pi^2 s_l / M_l``."""
    if len(block_sizes) != len(allocation) or not block_sizes:
        raise ValueError("need one sample count per block")
    if min(block_sizes) < 1 or min(allocation) < 1:
        raise ValueError("block sizes and sample counts must be positive")
    return max(
        2.0 * math.pi**2 * s / m for s, m in zip(block_sizes, allocation, strict=True)
    )


def proportional_allocation(block_sizes: Sequence[int], total: int) -> list[int]:
    """Split ``total`` samples in proportion to block size (largest remainder)."""
    size = sum(block_sizes)
    if total < len(block_sizes):
        raise ValueError("need at least one sample per block")
    shares = [total * s / size for s in block_sizes]
    counts = [max(1, int(x)) for x in shares]
    order = sorted(range(len(shares)), key=lambda i: shares[i] - int(shares[i]), reverse=True)
    i = 0
    while sum(counts) < total:
        counts[order[i % len(order)]] += 1
        i += 1
    while sum(counts) > total:
        counts[int(np.argmax(counts))] -= 1
    return counts


def partitioned_channel(
    truth_table: np.ndarray, blocks: Sequence[np.ndarray], allocation: Sequence[int]
) -> np.ndarray:
    """Exact coherence matrix when every block has its own sketch.

    Args:
        truth_table: ``f`` as a 0/1 vector.
        blocks: Index arrays that partition the domain.
        allocation: Samples ``M_l`` drawn uniformly from each block.

    Returns:
        ``C`` with the convention of :func:`qos.core.channel.sketch_channel`.
    """
    f = np.asarray(truth_table, dtype=np.float64)
    covered = np.sort(np.concatenate([np.asarray(b) for b in blocks]))
    if not np.array_equal(covered, np.arange(len(f))):
        raise ValueError("blocks must partition the domain")
    log_c = np.zeros((len(f), len(f)), dtype=np.complex128)
    for block, m in zip(blocks, allocation, strict=True):
        size = len(block)
        a = np.zeros(len(f), dtype=np.complex128)
        a[block] = np.expm1(1j * math.pi * size / m * f[block]) / size
        with np.errstate(divide="ignore"):
            log_c += m * np.log1p(a[:, None] + a.conj()[None, :])
    c = np.exp(log_c)
    np.fill_diagonal(c, 1.0)
    return c
