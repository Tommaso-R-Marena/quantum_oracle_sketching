# Copyright 2026 Haimeng Zhao and co-authors (original work)
# Copyright 2026 Tommaso R. Marena (modifications)
# SPDX-License-Identifier: Apache-2.0
# Derived from data_generation.py in https://github.com/haimengzhao/quantum-oracle-sketching
# and modified; see NOTICE.
"""Data sampling interfaces for vectors, matrices, Boolean functions, and k-Forrelation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

from qos.config import int_dtype, real_dtype
from qos.utils.numerical import fwht  # O(N log N) vector WHT, not the matrix builder

__all__ = ["matrix_data", "vector_data", "boolean_data", "k_forrelation_data"]


class matrix_data:
    """Sparse-matrix data generator for matrix-row-index oracle benchmarks."""
    def __init__(self, matrix: jax.Array) -> None:
        self.matrix = matrix.astype(real_dtype)
        self.shape = matrix.shape
        self.num_generated_samples: int = 0
        self._nz_rows, self._nz_cols = jnp.nonzero(self.matrix)
        self._nz_rows = self._nz_rows.astype(int_dtype)
        self._nz_cols = self._nz_cols.astype(int_dtype)
        self._nnz = int(self._nz_rows.shape[0])

    def get_matrix_element_data(
        self,
        key: jax.Array,
        num_samples: int,
        return_values: bool = True,
    ) -> tuple[jax.Array, ...]:
        """Return sampled matrix-element data (indices, values) for the given key."""
        self.num_generated_samples += num_samples
        sampled_indices = random.randint(key, shape=(
            num_samples,), minval=0, maxval=self._nnz, dtype=int_dtype)
        sampled_rows = self._nz_rows[sampled_indices]
        sampled_cols = self._nz_cols[sampled_indices]
        if return_values:
            sampled_values = self.matrix[sampled_rows, sampled_cols]
            return sampled_rows, sampled_cols, sampled_values
        return sampled_rows, sampled_cols

    def get_row_data(
        self, key: jax.Array, num_samples: int
    ) -> tuple[jax.Array, jax.Array]:
        """Return sampled row data (indices, values) for the given key."""
        num_rows = self.shape[0]
        sampled_rows = random.choice(key, jnp.arange(
            num_rows, dtype=int_dtype), shape=(num_samples,), replace=True)
        sampled_row_vectors = self.matrix[sampled_rows]
        self.num_generated_samples += num_samples
        return sampled_rows, sampled_row_vectors


class vector_data:
    """General dense-vector data generator for state-sketch benchmarks."""
    def __init__(self, vector: jax.Array) -> None:
        self.vector = vector.astype(real_dtype)
        self.length = int(vector.shape[0])
        self.num_generated_samples: int = 0

    def get_data(
        self, key: jax.Array, num_samples: int
    ) -> tuple[jax.Array, jax.Array]:
        """Return sampled vector data (indices, values) for the given key."""
        sampled_indices = random.choice(key, jnp.arange(self.length, dtype=int_dtype), shape=(
            num_samples,), replace=True).astype(int_dtype)
        sampled_values = self.vector[sampled_indices]
        self.num_generated_samples += num_samples
        return sampled_indices, sampled_values


class boolean_data:
    """Boolean truth-table data generator for oracle-sketch benchmarks."""
    def __init__(self, truth_table: jax.Array) -> None:
        self.truth_table = truth_table.astype(int_dtype)
        self.length = int(truth_table.shape[0])
        self.num_generated_samples: int = 0

    def get_data(
        self, key: jax.Array, num_samples: int
    ) -> tuple[jax.Array, jax.Array]:
        """Return sampled boolean data (indices, values) for the given key."""
        sampled_indices = random.choice(key, jnp.arange(self.length, dtype=int_dtype), shape=(
            num_samples,), replace=True).astype(int_dtype)
        sampled_values = self.truth_table[sampled_indices]
        self.num_generated_samples += num_samples
        return sampled_indices, sampled_values


class k_forrelation_data:
    """Instances of the ``k``-Forrelation problem.

    For ``f_1, ..., f_k : {0,1}^n -> {+1,-1}`` and ``N = 2^n``,

        Phi = <0| H D_1 H D_2 H ... D_k H |0>
            = N^{-(k+1)/2} sum_{x_1..x_k} f_1(x_1) (-1)^{x_1.x_2} f_2(x_2) ... f_k(x_k),

    where ``D_i`` is the phase oracle of ``f_i`` and ``H`` the normalised
    Hadamard transform (Aaronson and Ambainis, arXiv:1411.5729).

    Args:
        n: Number of bits.
        k: Number of functions.
        noise_level: Probability with which each function value is flipped.
    """

    def __init__(self, n: int, k: int, noise_level: float = 0.0) -> None:
        if n < 1 or k < 1:
            raise ValueError("n and k must be positive")
        if not 0.0 <= noise_level <= 1.0:
            raise ValueError("noise_level must lie in [0, 1]")
        self.n = n
        self.k = k
        self.noise_level = noise_level
        self.dim = 2**n

    def _flip(self, key: jax.Array, values: jax.Array) -> jax.Array:
        flips = random.bernoulli(key, p=self.noise_level, shape=values.shape)
        return jnp.where(flips, -values, values)

    def sample_functions(self, key: jax.Array) -> list[jax.Array]:
        """Independent uniformly random functions; ``Phi`` is about ``N^{-1/2}``."""
        keys = random.split(key, 2 * self.k)
        return [
            self._flip(keys[2 * i + 1], random.choice(
                keys[2 * i], jnp.array([-1.0, 1.0], dtype=real_dtype), shape=(self.dim,)))
            for i in range(self.k)
        ]

    def sample_forrelated_functions(self, key: jax.Array) -> list[jax.Array]:
        """Correlated functions with ``Phi`` close to ``sqrt(2/pi) = 0.80``.

        ``f_2, ..., f_k`` are random and ``f_1`` is the sign of the transform it
        is compared with. (For ``k = 1`` this is a constant function.)
        """
        keys = random.split(key, self.k + 1)
        rest = [
            random.choice(k, jnp.array([-1.0, 1.0], dtype=real_dtype), shape=(self.dim,))
            for k in keys[1:self.k]
        ]
        amplitude = self._transform(rest)
        first = jnp.where(amplitude >= 0, 1.0, -1.0)
        return [self._flip(random.fold_in(keys[0], i), f) for i, f in enumerate([first, *rest])]

    def _transform(self, diagonals: list[jax.Array]) -> jax.Array:
        """``H D_1 H D_2 ... D_m H |0>`` for the given diagonals."""
        root = jnp.sqrt(self.dim)
        state = jnp.full((self.dim,), 1.0 / root)
        for diagonal in reversed(diagonals):
            state = fwht(diagonal * state) / root
        return state

    def compute_exact_forrelation(self, functions: list[jax.Array]) -> float:
        """``Phi`` for the given functions."""
        return self.quantum_query_algorithm(functions)

    def quantum_query_algorithm(self, oracle_diagonals: list[jax.Array]) -> float:
        """Mean outcome of a Hadamard test on ``H O_1 H O_2 ... O_k H``.

        Each of the ``k`` oracles is used once. For sketched oracles pass their
        expected diagonals: the Hadamard test only sees the coherence between
        "oracle applied" and "oracle not applied", so the expected diagonal
        gives its mean outcome exactly.
        """
        if len(oracle_diagonals) != self.k:
            raise ValueError(f"expected {self.k} diagonals, got {len(oracle_diagonals)}")
        return float(jnp.real(self._transform(oracle_diagonals)[0]))

    def classical_query_scale(self) -> float:
        """``N^{1-1/k}``, the classical query complexity without constants and logs.

        Bansal and Sinha (arXiv:2008.07003) prove the lower bound up to
        logarithms and factors that depend only on ``k``.
        """
        return float(self.dim ** (1.0 - 1.0 / self.k))
