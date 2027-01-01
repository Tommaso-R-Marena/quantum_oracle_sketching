# Copyright 2026 Haimeng Zhao and co-authors (original work)
# Copyright 2026 Tommaso R. Marena (modifications)
# SPDX-License-Identifier: Apache-2.0
# Derived from qos.py in https://github.com/haimengzhao/quantum-oracle-sketching
# and modified; see NOTICE.
"""Quantum oracle sketching: expected-unitary constructions.

Each function returns the expected operator of a sketch built from
``unit_num_samples`` data points. For Boolean oracles, ``qos.core.channel`` has
the exact averaged channel and its diamond distance to the ideal oracle.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

from qos.config import DEFAULT_CONFIG, int_dtype, real_dtype


def _expected_phase_diagonal(
    probs: jax.Array, angles: jax.Array, num_samples: int
) -> jax.Array:
    """``E[prod_i exp(i angle(x_i) |x_i><x_i|)]`` for ``num_samples`` draws from ``probs``."""
    return jnp.exp(num_samples * jnp.log1p(probs * jnp.expm1(1j * angles)))


def q_oracle_sketch_boolean(
    truth_table: jax.Array,
    unit_num_samples: int,
) -> tuple[jax.Array, int]:
    """Expected diagonal of a Boolean phase-oracle sketch with uniform data.

    Zhao et al. (arXiv:2604.07639), Theorem D.12 with ``p = 1/N``, ``t = pi N``:
    ``M >= 2 pi^2 N / eps`` samples give diamond distance at most ``eps`` for
    one oracle use. The error of the averaged channel falls as ``1/M``; the
    phase error of one particular run falls as ``1/sqrt(M)``.

    Args:
        truth_table: Boolean function ``f in {0,1}^N`` as a length-N array.
        unit_num_samples: Number of samples ``M``.

    Returns:
        ``(diag, M)`` where ``diag`` approximates ``(-1)^{f(x)}``.
    """
    num_samples = int(unit_num_samples)
    f = truth_table.astype(real_dtype)
    dim = f.shape[0]
    probs = jnp.full((dim,), 1.0 / dim, dtype=real_dtype)
    return _expected_phase_diagonal(probs, jnp.pi * dim / num_samples * f, num_samples), num_samples


def q_oracle_sketch_boolean_known_support(
    truth_table: jax.Array,
    support: jax.Array,
    unit_num_samples: int,
) -> tuple[jax.Array, int]:
    """Expected diagonal when the data is drawn from a known set ``S``.

    This is Theorem D.12 with ``p = 1/|S|`` and ``t = pi |S|``, so
    ``2 pi^2 |S| / eps`` samples suffice. It helps only if the data source
    itself draws from ``S`` (or can be queried there). If the source is uniform
    over all ``N`` inputs, keeping just the samples in ``S`` discards a fraction
    ``1 - |S|/N`` of them and the total is back at ``2 pi^2 N / eps``.

    Args:
        truth_table: Boolean function as a length-N array.
        support: Boolean mask of ``S``; must contain every ``x`` with ``f(x)=1``.
        unit_num_samples: Number of samples ``M``, all drawn from ``S``.

    Returns:
        ``(diag, M)``.

    Raises:
        ValueError: If ``S`` is empty or misses a point with ``f(x) = 1``.
    """
    num_samples = int(unit_num_samples)
    f = truth_table.astype(real_dtype)
    mask = support.astype(bool)
    size = int(jnp.sum(mask))
    if size == 0:
        raise ValueError("support is empty")
    if bool(jnp.any((f != 0) & ~mask)):
        raise ValueError("support must contain every input with f(x) = 1")
    probs = mask.astype(real_dtype) / size
    return _expected_phase_diagonal(probs, jnp.pi * size / num_samples * f, num_samples), num_samples


def q_oracle_sketch_boolean_adaptive(
    truth_table: jax.Array,
    unit_num_samples: int,
    pilot_frac: float = 0.5,
    key: jax.Array | None = None,
) -> tuple[jax.Array, int, jax.Array]:
    """Learn part of the function from a pilot, then sketch the rest.

    The pilot draws ``pilot_frac * M`` uniform samples ``(x, f(x))`` and stores
    the support points it hits, which takes ``log2 N`` bits each. Their phases
    are then applied exactly. The remaining samples form a uniform sketch that
    acts on the inputs the pilot did not see.

    What to expect (``docs/theory.md``, section 3):

    * Once the pilot has ``N ln(K/delta)`` samples it has seen the whole support
      with probability ``1 - delta``, and the oracle is exact for any number of
      queries. That is classical learning, in ``K log2 N`` bits.
    * Before that point the worst-case error is hardly better than the uniform
      sketch, because one missed support point is enough to keep it large.
    * No method that sees only uniform samples can use fewer than about
      ``N ln(1/eps)`` of them, so there is no ``N/K`` saving.

    Args:
        truth_table: Boolean function as a length-N array. Only the values at
            sampled inputs are used for the pilot.
        unit_num_samples: Total samples ``M``, pilot included.
        pilot_frac: Fraction of samples spent on the pilot, in ``[0, 1]``.
        key: JAX PRNG key for the pilot draws (default ``PRNGKey(0)``).

    Returns:
        ``(diag, M, known)``: the expected diagonal given the pilot outcome,
        the total sample count, and a mask of the inputs seen in the pilot.
    """
    if not 0.0 <= pilot_frac <= 1.0:
        raise ValueError("pilot_frac must lie in [0, 1]")
    if key is None:
        key = random.PRNGKey(0)
    total = int(unit_num_samples)
    num_pilot = int(pilot_frac * total)
    num_main = total - num_pilot

    f = truth_table.astype(real_dtype)
    dim = f.shape[0]
    drawn = random.randint(key, (num_pilot,), 0, dim)
    known = jnp.zeros((dim,), dtype=bool).at[drawn].set(True)

    exact = jnp.exp(1j * jnp.pi * f)
    if num_main == 0:
        return jnp.where(known, exact, 1.0 + 0.0j), total, known
    sketched, _ = q_oracle_sketch_boolean(truth_table, num_main)
    return jnp.where(known, exact, sketched), total, known


# ---------------------------------------------------------------------------
# Matrix oracle APIs
# ---------------------------------------------------------------------------

def q_oracle_sketch_matrix_element(
    matrix: jax.Array,
    unit_num_samples: int,
) -> tuple[jax.Array, int]:
    """Sparse matrix-element oracle: block-diagonal sine component.

    vmap-safe: no Python-level bool/float conversion of traced arrays.
    """
    dims = matrix.shape
    nnz = jnp.sum((matrix != 0).astype(real_dtype))
    nnz_safe = jnp.where(nnz > 0, nnz, jnp.ones((), dtype=real_dtype))
    prob = jnp.where(matrix != 0, 1.0 / nnz_safe, 0.0).astype(real_dtype)
    t = nnz_safe
    log_diag = jnp.log1p(
        prob * jnp.expm1(1j * t / unit_num_samples * jnp.arcsin(matrix))
    )
    diag = jnp.exp(unit_num_samples * log_diag).reshape(dims[0] * dims[1])
    sin = (diag - diag.conj()) / (2j)
    return sin, int(unit_num_samples)


def q_oracle_sketch_matrix_row_index(
    matrix: jax.Array,
    unit_num_samples: int,
    max_row_sparsity: int | None = None,
) -> tuple[jax.Array, int]:
    """Sparse matrix row-index oracle via expected phase accumulation.

    NOT vmapped -- called from a Python loop in the benchmark, so
    .item() concretization of traced scalars is safe here.

    Args:
        matrix: 2-D array of shape (rows, cols).
        unit_num_samples: Sample budget M.
        max_row_sparsity: If provided, caps the sparsity dimension to avoid
            allocating a full rows x cols tensor. Defaults to the true max
            nonzero count per row (computed eagerly via .item()).
    """
    dims = matrix.shape
    if max_row_sparsity is not None:
        sparsity = int(max_row_sparsity)
    else:
        # .item() forces eager evaluation -- safe because this function is
        # never traced under vmap/jit.
        sparsity = int(jnp.max(jnp.sum(matrix != 0, axis=1)).item())
        sparsity = max(sparsity, 1)  # guard against all-zero matrix

    bitlength_col = int(jnp.ceil(jnp.log2(max(dims[1], 2))))
    nz_col_indices = jnp.argsort(matrix != 0, axis=1, descending=True)[:, :sparsity]
    bit_positions = jnp.arange(bitlength_col - 1, -1, -1)
    col_bits = (nz_col_indices[..., None] >> bit_positions) & 1
    t = jnp.pi * dims[0]
    prob = jnp.ones((dims[0],), dtype=real_dtype) / dims[0]
    log_diag = jnp.log1p(
        prob[:, None, None] * jnp.expm1(1j * t / unit_num_samples * col_bits)
    )
    diag = jnp.exp(unit_num_samples * log_diag)
    controlled_diag = jnp.stack([jnp.ones_like(diag), diag], axis=-1)
    hadamard = jnp.array([[1, 1], [1, -1]], dtype=real_dtype) / jnp.sqrt(2)
    xor_oracle = jnp.einsum("am,ijkm,mn->ijkan", hadamard, controlled_diag, hadamard)
    state = xor_oracle[:, :, 0, :, 0]
    for bit in range(1, bitlength_col):
        state = jnp.einsum(
            "ija,ijb->ijab", state, xor_oracle[:, :, bit, :, 0]
        ).reshape(dims[0], sparsity, -1)
    return state[:, :, : dims[1]], int(unit_num_samples)


def q_oracle_sketch_matrix_index(
    matrix: jax.Array,
    unit_num_samples: int,
    axis: int,
    degree: int = DEFAULT_CONFIG.sign_degree,
    scale: float = DEFAULT_CONFIG.sign_rescale,
    angle_set: jax.Array | None = None,
) -> tuple[jax.Array, int]:
    """Block encoding of the sparse row or column index oracle.

    Maps ``|i>|k>|0> -> |i>|k>|j(i, k)>``, where ``j(i, k)`` is the position of
    the ``k``-th nonzero in row ``i`` (``axis=0``) or column ``i`` (``axis=1``).
    The rank register ``|k>`` is kept. Uses 2 ancilla qubits; the index register
    is padded to a power of two for the binary search.

    The construction is the original authors': sketch a phase proportional to
    the number of nonzeros before position ``l``, threshold it with a QSVT sign
    polynomial, and use the resulting comparison oracle in a binary search.

    Args:
        matrix: Array of shape ``(num_rows, num_cols)``.
        unit_num_samples: Samples per sketched gate.
        axis: ``0`` for the row index oracle, ``1`` for the column index oracle.
        degree: Odd degree of the sign polynomial.
        scale: Target magnitude of the sign function.
        angle_set: Precomputed QSVT angles; computed here if ``None``.

    Returns:
        ``(oracle, num_samples)``. The oracle has shape
        ``(num_rows, sparsity, num_cols)`` for ``axis=0`` and
        ``(num_cols, sparsity, num_rows)`` for ``axis=1``.
    """
    from qos.qsvt.angles import get_qsvt_angles_sign
    from qos.qsvt.transform import apply_qsvt_diag

    support = (matrix != 0) if axis == 0 else (matrix != 0).T
    num_rows, orig_num_cols = support.shape
    bitlength_col = max(int(jnp.ceil(jnp.log2(orig_num_cols))), 1)
    num_cols = 2**bitlength_col
    sparsity = max(int(jnp.max(jnp.count_nonzero(support, axis=1))), 1)
    nnz = max(int(jnp.count_nonzero(support)), 1)

    # 1. Counter phase pi/(2s+1) * (#{nonzeros before l in row i} - k + 1/2).
    #    Only the counting part needs data; the k part is a fixed gate.
    t = jnp.pi * nnz / (2 * sparsity + 1)
    k_phase_scale = jnp.pi / (2 * sparsity + 1)
    prob = support.astype(real_dtype) / nnz
    prob = jnp.pad(prob, ((0, 0), (0, num_cols - orig_num_cols)))
    prob = jnp.cumsum(prob, axis=1) - prob
    log_diag = unit_num_samples * jnp.log1p(prob * jnp.expm1(1j * t / unit_num_samples))
    k_indices = jnp.arange(sparsity, dtype=int_dtype) + 1
    log_diag = log_diag[:, None, :] - 1j * (k_indices[None, :, None] - 0.5) * k_phase_scale
    diag = jnp.exp(log_diag).reshape(num_rows * sparsity * num_cols)

    # 2. Linear combination of unitaries: phase -> sine.
    sin = (diag - jnp.conj(diag)) / (2j)
    cos = (diag + jnp.conj(diag)) / 2
    block_encoding = jnp.stack(
        [jnp.stack([sin, cos], axis=0), jnp.stack([cos, -sin], axis=0)], axis=0
    )

    # 3. Sign function: phase oracle for 1[count(i, l) < k].
    if angle_set is None:
        threshold = float(jnp.pi / (4 * sparsity + 2)) * DEFAULT_CONFIG.sign_threshold_factor
        angle_set, scale = get_qsvt_angles_sign(degree=degree, threshold=threshold, rescale=scale)
        angle_set = angle_set.astype(real_dtype)
    block_encoding = apply_qsvt_diag(block_encoding, num_ancilla=1, angle_set=angle_set)
    phase_oracle = jnp.real(block_encoding[0, 0]).reshape(num_rows, sparsity, num_cols)

    # 4. Phase oracle -> XOR oracle.
    hadamard = jnp.array([[1, 1], [1, -1]], dtype=real_dtype) / jnp.sqrt(2)
    controlled = jnp.stack([jnp.ones_like(phase_oracle), phase_oracle], axis=-1)
    xor_oracle = jnp.einsum("am,ijkm,mn->ijkan", hadamard, controlled, hadamard)

    # 5. Binary search for the k-th nonzero, most significant bit first.
    state = jnp.zeros((num_cols, 2), dtype=real_dtype).at[0, 0].set(1.0)
    state = jnp.tile(state[None, None, :, :], (num_rows, sparsity, 1, 1))
    full = (num_rows, sparsity, num_cols, 2)
    for bit in range(bitlength_col - 1, -1, -1):
        split = (num_rows, sparsity, 1 << (bitlength_col - bit - 1), 2, 1 << bit, 2)
        state = state.reshape(split)[:, :, :, ::-1].reshape(full)
        state = jnp.einsum("ijkan,ijkn->ijka", xor_oracle, state)
        state = state.reshape(split)[:, :, :, ::-1]
        state = state.transpose(0, 1, 2, 5, 4, 3).reshape(full)

    total_samples = int(unit_num_samples) * int(angle_set.shape[0] - 1) * bitlength_col
    return state[:, :, :orig_num_cols, 0], total_samples
