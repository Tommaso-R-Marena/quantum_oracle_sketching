# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Interferometric classical shadow (Zhao et al., arXiv:2604.07639, Lemma F.16).

A trained model lives in a quantum state ``|w>``. The goal is a classical data
set, measured once, from which ``<w|x>`` can be predicted later for any ``|x>``
without going back to the quantum computer. An ordinary shadow of ``|w>`` only
gives ``|<w|x>|^2``, so the sign is lost. Lemma F.16 keeps it with one ancilla:

1. Prepare ``|w~> = (|0>|0> + |1>|w>) / sqrt(2)`` with one controlled
   preparation of ``|w>``.
2. Apply a uniformly random Clifford ``U`` on ``n + 1`` qubits, measure ``b``,
   and store the stabilizer state ``|r> = U^dagger |b>``. That is the snapshot.
3. For a test vector, estimate ``tr(O |w~><w~|) = Re <x|w>`` with
   ``O = |x+><x+| - |x-><x-|``, ``|x+-> = (|0>|0> +- |1>|x>) / sqrt(2)``.

Since ``tr O = 0``, the single-shot estimate from the inverse Clifford channel is

    (2^{n+1} + 1) <r|O|r> = (2^{n+1} + 1) * 2 Re( conj(r_0) <x|r_1> ),

where ``r_0 = <0,0|r>`` and ``r_1`` is the half of ``|r>`` with ancilla 1.
Dropping "Re" gives the whole complex overlap, because the imaginary part is the
same estimate for the test vector ``i |x>``.

Random Cliffords form a 3-design, which fixes the single-shot variance:

    (D + 1) / (D + 2) * (3 + |<x|w>|^2) - (Re <x|w>)^2,     D = 2^{n+1}.

It is never above 4, so the error is at most about ``2 / sqrt(T)`` and does
**not** depend on the sparsity of ``x``. Sparsity enters only for a guarantee over *all*
``s``-sparse vectors at once, where a covering net replaces ``log m`` by
``s log(D)`` (Theorem F.13).

This is a simulation: ``build_shadow`` needs the amplitudes of ``|w>`` to draw
measurement outcomes. ``predict`` uses the stored snapshots and nothing else.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from qos.config import real_dtype

__all__ = ["InterferometricClassicalShadow", "shots_for_accuracy"]

#: Upper bound on the second moment of a single-shot estimate of Re <w|x>.
VARIANCE_BOUND = 4.0


def shots_for_accuracy(epsilon: float, num_vectors: int, delta: float) -> tuple[int, int]:
    """Shots for error ``epsilon`` on ``num_vectors`` overlaps, each part, w.p. ``1 - delta``.

    Median of means as in Huang, Kueng and Preskill, Nature Physics 16, 1050
    (2020): ``2 ln(2 m / delta)`` batches of ``34 * variance / eps^2`` shots, with
    ``m`` counting the real and the imaginary part separately.

    Returns:
        ``(num_shadows, num_batches)`` to pass to the class below. The constants
        are for the proof; in practice far fewer shots suffice.
    """
    if not (0 < epsilon <= 1 and 0 < delta < 1 and num_vectors >= 1):
        raise ValueError("need 0 < epsilon <= 1, 0 < delta < 1 and num_vectors >= 1")
    batches = math.ceil(2 * math.log(2 * 2 * num_vectors / delta))
    per_batch = math.ceil(34 * VARIANCE_BOUND / epsilon**2)
    return batches * per_batch, batches


class InterferometricClassicalShadow:
    """Classical data set for predicting ``<w|x>`` offline.

    Args:
        weight_state: Amplitudes of ``|w>``, length ``2^n``; normalised here.
        num_shadows: Number of measurements ``T``.
        key: JAX PRNG key for the Cliffords and the outcomes.

    Example:
        >>> shadow = InterferometricClassicalShadow(w, num_shadows=2000).build_shadow()
        >>> shadow.predict(x)   # columns: Re <w|x>, Im <w|x>
    """

    def __init__(
        self,
        weight_state: jax.Array,
        num_shadows: int = 1000,
        key: jax.Array | None = None,
    ) -> None:
        w = np.array(weight_state, dtype=np.complex128)
        norm = np.linalg.norm(w)
        if w.ndim != 1 or w.size & (w.size - 1) or w.size == 0:
            raise ValueError(f"weight_state length must be a power of two, got shape {w.shape}")
        if norm == 0:
            raise ValueError("weight_state is zero")
        if num_shadows < 1:
            raise ValueError("num_shadows must be positive")
        self.num_shadows = int(num_shadows)
        self.dim = int(w.size)
        self._key = key if key is not None else jax.random.PRNGKey(0)
        self._weight_state: np.ndarray | None = w / norm
        self._snapshots: np.ndarray | None = None

    @classmethod
    def from_snapshots(cls, snapshots: np.ndarray) -> InterferometricClassicalShadow:
        """Rebuild a shadow from stored data, without any weight state."""
        data = np.array(snapshots, dtype=np.complex128)
        if data.ndim != 2 or data.shape[1] < 2 or data.shape[1] & (data.shape[1] - 1):
            raise ValueError("snapshots must have shape (T, 2^(n+1))")
        self = cls.__new__(cls)
        self.num_shadows, self.dim = data.shape[0], data.shape[1] // 2
        self._key = None
        self._weight_state = None
        self._snapshots = data
        return self

    @property
    def snapshots(self) -> np.ndarray:
        """Measured stabilizer states ``U^dagger |b>``, shape ``(T, 2^(n+1))``.

        A real device would store the Clifford tableau and the outcome, which
        is ``O(n^2)`` bits per shot; the simulation keeps the amplitudes.
        """
        if self._snapshots is None:
            raise RuntimeError("call build_shadow() first")
        return self._snapshots

    def build_shadow(self) -> InterferometricClassicalShadow:
        """Measure ``T`` copies of ``|w~>`` in random Clifford bases.

        The weight state is dropped afterwards, as it would be on hardware.
        """
        from qiskit.quantum_info import random_clifford

        if self._weight_state is None:
            raise RuntimeError("the weight state was already measured")
        full = 2 * self.dim
        num_qubits = full.bit_length() - 1
        state = np.zeros(full, dtype=np.complex128)
        state[0] = 1.0 / math.sqrt(2.0)  # |0>|0>, ancilla is the top bit
        state[self.dim:] = self._weight_state / math.sqrt(2.0)

        seed = int(jax.random.randint(self._key, (), 0, 2**31 - 1))
        rng = np.random.default_rng(seed)
        snapshots = np.empty((self.num_shadows, full), dtype=np.complex128)
        for shot in range(self.num_shadows):
            unitary = random_clifford(num_qubits, seed=rng).to_matrix()
            probs = np.abs(unitary @ state) ** 2
            outcome = int(rng.choice(full, p=probs / probs.sum()))
            snapshots[shot] = unitary[outcome].conj()
        self._snapshots = snapshots
        self._weight_state = None
        return self

    def single_shot_estimates(self, test_vectors: jax.Array) -> np.ndarray:
        """Unbiased estimates of ``<w|x>`` from each shot, shape ``(T, m)``, complex."""
        x = np.atleast_2d(np.asarray(test_vectors, dtype=np.complex128))
        if x.shape[1] != self.dim:
            raise ValueError(f"test vectors must have length {self.dim}, got {x.shape[1]}")
        snaps = self.snapshots
        overlap = snaps[:, self.dim:] @ x.conj().T  # <x|r_1>
        xw = (2 * self.dim + 1) * 2.0 * snaps[:, :1].conj() * overlap  # estimates <x|w>
        return xw.conj()

    def predict(self, test_vectors: jax.Array, num_batches: int = 1) -> jax.Array:
        """Predict the overlap with each test vector from the stored snapshots.

        Args:
            test_vectors: Shape ``(m, 2^n)`` or ``(2^n,)``. The estimate is
                linear in the vector, so it need not be normalised, but the
                error grows with its norm.
            num_batches: Number of batches for a median of means. ``1`` is the
                plain average, which has the smallest typical error.

        Returns:
            Array of shape ``(m, 2)`` with ``Re <w|x>`` and ``Im <w|x>``.
        """
        if not 1 <= num_batches <= self.num_shadows:
            raise ValueError("num_batches must lie between 1 and num_shadows")
        shots = self.single_shot_estimates(test_vectors)
        means = np.stack([part.mean(axis=0) for part in np.array_split(shots, num_batches)])
        out = np.stack([np.median(means.real, axis=0), np.median(means.imag, axis=0)], axis=1)
        return jnp.asarray(out, dtype=real_dtype)

    def single_shot_variance(self, overlap: complex) -> float:
        """Exact variance of one shot for a unit vector with ``<w|x> = overlap``.

        This is for the real part; pass ``1j * overlap`` for the imaginary part.
        """
        full = 2 * self.dim
        return (full + 1) / (full + 2) * (3 + abs(overlap) ** 2) - complex(overlap).real ** 2

    def standard_error_bound(self) -> float:
        """Bound ``2 / sqrt(T)`` on the standard error, for unit test vectors."""
        return math.sqrt(VARIANCE_BOUND / self.num_shadows)
