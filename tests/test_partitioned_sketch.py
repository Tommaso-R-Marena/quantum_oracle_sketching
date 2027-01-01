"""Splitting an oracle into blocks does not reduce the sample count."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qos.core.channel import boolean_diamond_distance, schur_diamond_distance
from qos.theory.partitioned_sketch import (
    partitioned_bound,
    partitioned_channel,
    proportional_allocation,
)


def test_no_allocation_beats_one_sketch():
    rng = np.random.default_rng(0)
    for _ in range(200):
        sizes = rng.integers(1, 50, size=rng.integers(1, 6)).tolist()
        counts = rng.integers(1, 500, size=len(sizes)).tolist()
        whole = partitioned_bound([sum(sizes)], [sum(counts)])
        assert partitioned_bound(sizes, counts) >= whole * (1 - 1e-12)


def test_proportional_allocation_attains_the_bound():
    sizes = [8, 4, 4]
    counts = proportional_allocation(sizes, 1_600)
    assert counts == [800, 400, 400]
    assert partitioned_bound(sizes, counts) == pytest.approx(2 * math.pi**2 * 16 / 1_600)
    assert sum(proportional_allocation([3, 3, 1], 11)) == 11


def test_one_block_is_the_ordinary_sketch():
    f = np.ones(8)
    c = partitioned_channel(f, [np.arange(8)], [400])
    assert schur_diamond_distance(c, (-1.0) ** f) == pytest.approx(
        boolean_diamond_distance(8, 8, 400), abs=1e-6
    )


def test_exact_error_changes_only_by_the_finite_block_factor():
    f = np.ones(16)
    m = 16 * 2_000
    whole = boolean_diamond_distance(16, 16, m) / (1 - 1 / 16)
    for num_blocks in (2, 4):
        size = 16 // num_blocks
        blocks = np.split(np.arange(16), num_blocks)
        c = partitioned_channel(f, blocks, proportional_allocation([size] * num_blocks, m))
        exact = schur_diamond_distance(c, (-1.0) ** f)
        assert exact >= whole * (1 - 1 / size) * 0.99
        assert exact <= whole


def test_blocks_of_size_one_are_a_lookup():
    f = np.array([1, 0, 1, 1])
    c = partitioned_channel(f, [np.array([i]) for i in range(4)], [1] * 4)
    u = (-1.0) ** f
    np.testing.assert_allclose(c, np.outer(u, u), atol=1e-12)


def test_blocks_must_cover_the_domain():
    with pytest.raises(ValueError, match="partition"):
        partitioned_channel(np.ones(4), [np.array([0, 1])], [10])
    with pytest.raises(ValueError, match="per block"):
        partitioned_bound([1, 2], [3])
