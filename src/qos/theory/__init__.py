# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Structured oracles and readout on top of quantum oracle sketching.

``sample_bounds``
    What sparsity does and does not buy, with an honest simulation.
``partitioned_sketch``
    Splitting an oracle into blocks; a negative result.
``walsh_learning``
    Classical recovery of Walsh-sparse functions from the same samples.
``interferometric_shadow``
    The readout of Lemma F.16 in Zhao et al. (arXiv:2604.07639).
"""

from __future__ import annotations

from qos.theory.interferometric_shadow import InterferometricClassicalShadow
from qos.theory.partitioned_sketch import partitioned_bound, partitioned_channel
from qos.theory.sample_bounds import simulate_strategies, strategy_costs
from qos.theory.walsh_learning import WalshSparseLearner

__all__ = [
    "InterferometricClassicalShadow",
    "WalshSparseLearner",
    "partitioned_bound",
    "partitioned_channel",
    "simulate_strategies",
    "strategy_costs",
]
