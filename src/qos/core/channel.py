# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Exact channel of a sketched Boolean phase oracle.

A sketch draws ``M`` data points ``x_i ~ p`` and applies the gate
``exp(i * theta(x_i) * |x_i><x_i|)`` for each. Every gate is diagonal, so the
channel averaged over the data multiplies each matrix element of the input
state by a fixed number::

    rho[x, y]  ->  C[x, y] * rho[x, y],
    C[x, y] = (1 + a[x] + conj(a[y])) ** M   for x != y,     C[x, x] = 1,
    a[x]    = p[x] * (exp(i * theta[x]) - 1).

The functions below evaluate ``C`` and its distance to the ideal oracle with no
sampling error and no bound. They are what the verification scripts compare
with Theorem D.12 of Zhao et al. (arXiv:2604.07639).

Two things that are easy to get wrong, and that this module makes explicit:

* The *averaged* channel converges as ``1/M``. A *single* run has random phase
  errors of size ``1/sqrt(M)``. Both are true; the averaged channel is what a
  quantum algorithm experiences (the mixing lemma).
* The "expected diagonal" ``(1 + a) ** M`` returned by
  ``q_oracle_sketch_boolean`` is ``C`` against a basis state with ``f = 0``. On
  its own it does not determine the output statistics of a circuit, because
  ``C`` is not the outer product of that diagonal with itself.

``docs/theory.md`` has the derivations.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

__all__ = [
    "boolean_coherences",
    "boolean_diamond_distance",
    "boolean_output_distribution",
    "diamond_lower_bound",
    "diamond_upper_bound",
    "samples_for_diamond_error",
    "schur_diamond_distance",
    "sketch_channel",
    "total_variation",
    "walsh_hadamard",
]


def walsh_hadamard(v: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform along the last axis."""
    a = np.array(v, dtype=np.result_type(v, np.float64))
    n = a.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError(f"length must be a power of two, got {n}")
    h = 1
    while h < n:
        a = a.reshape(*a.shape[:-1], -1, 2, h)
        a = np.stack([a[..., 0, :] + a[..., 1, :], a[..., 0, :] - a[..., 1, :]], axis=-2)
        a = a.reshape(*a.shape[:-3], n)
        h *= 2
    return a


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two probability vectors."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def sketch_channel(probs: np.ndarray, angles: np.ndarray, num_samples: int) -> np.ndarray:
    """Coherence matrix ``C`` of a sketch with general sampling law and angles.

    Args:
        probs: Sampling distribution over the ``N`` basis states.
        angles: Rotation ``theta[x]`` applied when ``x`` is drawn.
        num_samples: Number of samples ``M``.

    Returns:
        ``C`` with shape ``(N, N)``; the channel is ``rho -> C * rho``
        (elementwise).
    """
    a = np.asarray(probs) * np.expm1(1j * np.asarray(angles, dtype=np.float64))
    c = np.exp(num_samples * np.log1p(a[:, None] + a.conj()[None, :]))
    np.fill_diagonal(c, 1.0)
    return c


def schur_diamond_distance(
    channel: np.ndarray, target: np.ndarray, restarts: int = 4, seed: int = 0
) -> float:
    """Diamond distance between ``rho -> C * rho`` and a diagonal unitary.

    For a difference ``D = C - u u^dagger`` this is the maximum over probability
    vectors ``w`` of the trace norm of ``sqrt(w) D sqrt(w)``. The objective is
    concave in ``w`` and no ancilla is needed (``docs/theory.md``, Lemma 1), so
    local search finds the global maximum. Intended for ``N`` up to about 32;
    use :func:`boolean_diamond_distance` for uniform Boolean sketches.

    Args:
        channel: Coherence matrix ``C``.
        target: Diagonal ``u`` of the ideal unitary.
        restarts: Random starting points, to guard against slow convergence.
        seed: Seed for the starting points.
    """
    u = np.asarray(target, dtype=np.complex128)
    d = channel - np.outer(u, u.conj())

    def objective(z: np.ndarray) -> float:
        r = np.abs(z) / np.linalg.norm(z)
        return -float(np.abs(np.linalg.eigvalsh(r[:, None] * d * r[None, :])).sum())

    rng = np.random.default_rng(seed)
    starts = [np.ones(len(u))] + [rng.random(len(u)) + 0.05 for _ in range(restarts)]
    return max(-minimize(objective, z0, method="L-BFGS-B").fun for z0 in starts)


def boolean_coherences(domain: int, num_samples: int) -> tuple[complex, float]:
    """The two nontrivial entries of ``C`` for a uniform Boolean sketch.

    With ``p = 1/N`` and ``t = pi * N`` the coherence matrix only takes the
    values ``1``, ``b`` and ``c``:

    Returns:
        ``(b, c)``, where ``b = C[x, y]`` for ``f(x) = 1, f(y) = 0`` and
        ``c = C[x, y]`` for two different points with ``f = 1``.
    """
    if domain < 1 or num_samples < 1:
        raise ValueError("domain and num_samples must be positive")
    p = 1.0 / domain
    theta = math.pi * domain / num_samples
    if domain == 1:  # the single point is hit every time
        return complex(np.exp(1j * math.pi)), 1.0
    b = complex(np.exp(num_samples * np.log1p(p * np.expm1(1j * theta))))
    base = 1.0 - 4.0 * p * math.sin(theta / 2.0) ** 2
    # base < 0 only at N <= 3 with very few samples.
    c = math.exp(num_samples * math.log(base)) if base > 0 else float(base) ** num_samples
    return b, float(c)


def boolean_diamond_distance(domain: int, support: int, num_samples: int) -> float:
    """Exact diamond distance of a uniform Boolean sketch from the ideal oracle.

    Args:
        domain: ``N``, the size of the domain that samples are drawn from.
        support: ``K``, the number of points with ``f = 1``.
        num_samples: ``M``, samples used for this one oracle.

    Returns:
        ``|| E[V_M ... V_1] - U ||_diamond``, between 0 and 2.

    Mathematical note:
        By symmetry the optimal input puts weight ``q`` uniformly on the support
        and ``1 - q`` off it. The difference matrix then has ``K - 1`` equal
        eigenvalues and one 2x2 block, which gives the closed form in ``h``.
    """
    if not 0 <= support <= domain:
        raise ValueError("support must lie between 0 and domain")
    if support == 0:
        return 0.0
    b, c = boolean_coherences(domain, num_samples)
    gamma = (1.0 - c) * (1.0 - 1.0 / support)
    beta_sq = abs(b + 1.0) ** 2

    def h(q: float) -> float:
        return gamma * q + math.sqrt(gamma**2 * q**2 + 4.0 * beta_sq * q * (1.0 - q))

    if support == domain:
        return h(1.0)
    res = minimize_scalar(lambda q: -h(q), bounds=(0.0, 1.0), method="bounded",
                          options={"xatol": 1e-10})
    return max(-float(res.fun), h(1.0))


def diamond_upper_bound(domain: int, num_samples: int) -> float:
    """Theorem D.12 of Zhao et al. for ``p = 1/N``, ``t = pi N``: ``2 pi^2 N / M``."""
    return 2.0 * math.pi**2 * domain / num_samples


def diamond_lower_bound(domain: int, support: int, num_samples: int) -> float:
    """Lower bound from one input state, the uniform superposition on the support.

    ``2 (1 - 1/K) (1 - c)``, which tends to ``(1 - 1/K) * 2 pi^2 N / M``. With
    :func:`diamond_upper_bound` it shows that the constant 2 in Theorem D.12
    cannot be improved (``docs/theory.md``, Proposition 2).
    """
    if support < 1:
        return 0.0
    _, c = boolean_coherences(domain, num_samples)
    return 2.0 * (1.0 - 1.0 / support) * (1.0 - c)


def samples_for_diamond_error(domain: int, support: int, epsilon: float) -> int:
    """Smallest ``M`` at which the exact diamond distance drops to ``epsilon``."""
    if not 0 < epsilon < 2:
        raise ValueError("epsilon must lie in (0, 2)")
    if support == 0:
        return 1
    hi = max(1, math.ceil(2.0 * math.pi**2 * domain / epsilon))
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if boolean_diamond_distance(domain, support, mid) <= epsilon:
            hi = mid
        else:
            lo = mid
    return hi


def boolean_output_distribution(truth_table: np.ndarray, num_samples: int | None) -> np.ndarray:
    """Output distribution of ``H^n . oracle . H^n |0>``.

    Args:
        truth_table: ``f`` as a 0/1 vector of length ``N = 2^n``.
        num_samples: Samples ``M`` in the sketched oracle, or ``None`` for the
            ideal oracle.

    Returns:
        Probability of each measurement outcome, exactly, for the channel
        averaged over the data.
    """
    f = np.asarray(truth_table, dtype=np.float64)
    n = f.shape[0]
    if num_samples is None:
        return walsh_hadamard(1.0 - 2.0 * f) ** 2 / n**2
    b, c = boolean_coherences(n, num_samples)
    # C = v v^dagger + (c - |b|^2) f f^T + (1 - c) diag(f),  v = 1 + (b - 1) f
    amp = np.abs(walsh_hadamard(1.0 + (b - 1.0) * f)) ** 2
    cross = (c - abs(b) ** 2) * walsh_hadamard(f) ** 2
    return (amp + cross + (1.0 - c) * f.sum()) / n**2
