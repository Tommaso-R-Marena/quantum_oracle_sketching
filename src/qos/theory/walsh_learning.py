# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Learning a Walsh-sparse Boolean function from random samples.

If ``(-1)^f`` is a combination of a few Walsh characters
``chi_s(x) = (-1)^{popcount(s & x)}``, it can be recovered classically from far
fewer samples than a sketch needs. This module does so with orthogonal matching
pursuit, which is a textbook compressed-sensing method; nothing here is new.

It replaces the "variational warmstart" of earlier versions, which

* minimised a loss against the exact oracle, so the data it reported using was
  not the data it used;
* expanded in indicator functions of single inputs, not in Fourier modes;
* gave the same answer as looking up the sampled values in a table.

:class:`WalshSparseLearner` sees only ``(x, f(x))`` pairs. It helps exactly when
``(-1)^f`` is Walsh-sparse: parities, juntas, low-degree structure. It does not
help for a random support, whose Walsh spectrum is flat, and
``scripts/verify_warmstart_ablation.py`` reports both cases.
"""

from __future__ import annotations

import numpy as np

from qos.core.channel import walsh_hadamard

__all__ = [
    "WalshSparseLearner",
    "lookup_prediction",
    "random_parity_function",
    "walsh_characters",
]


def walsh_characters(points: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Matrix ``chi_s(x)`` with one row per point and one column per mode."""
    joint = np.asarray(points, dtype=np.int64)[:, None] & np.asarray(modes, dtype=np.int64)
    parity = joint.copy()
    shift = 32
    while shift:
        parity ^= parity >> shift
        shift >>= 1
    return 1.0 - 2.0 * (parity & 1)


class WalshSparseLearner:
    """Fit ``(-1)^f`` with at most ``max_modes`` Walsh characters.

    Args:
        num_bits: ``n``; the domain has ``2^n`` inputs.
        max_modes: Largest number of characters to select.
        tol: Stop once the mean squared residual on the data is below this.

    Attributes:
        modes: Selected characters, after :meth:`fit`.
        coefficients: Their least-squares coefficients.
        num_samples: Number of data points used, repeats included.
    """

    def __init__(self, num_bits: int, max_modes: int = 8, tol: float = 1e-10) -> None:
        if num_bits < 1 or max_modes < 1:
            raise ValueError("num_bits and max_modes must be positive")
        self.num_bits = num_bits
        self.max_modes = max_modes
        self.tol = tol
        self.modes = np.zeros(0, dtype=np.int64)
        self.coefficients = np.zeros(0)
        self.num_samples = 0

    def fit(self, indices: np.ndarray, values: np.ndarray) -> WalshSparseLearner:
        """Fit to data ``(x_i, f(x_i))`` with values in {0, 1}."""
        idx = np.asarray(indices, dtype=np.int64)
        y = 1.0 - 2.0 * np.asarray(values, dtype=np.float64)
        if idx.size == 0 or idx.shape != y.shape:
            raise ValueError("indices and values must be non-empty and equally long")
        self.num_samples = int(idx.size)
        modes: list[int] = []
        coef = np.zeros(0)
        residual = y
        for _ in range(min(self.max_modes, idx.size)):
            # Correlation of the residual with all 2^n characters at once.
            binned = np.bincount(idx, weights=residual, minlength=2**self.num_bits)
            corr = np.abs(walsh_hadamard(binned))
            corr[modes] = -1.0
            modes.append(int(np.argmax(corr)))
            design = walsh_characters(idx, np.array(modes))
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            residual = y - design @ coef
            if float(np.mean(residual**2)) < self.tol:
                break
        self.modes, self.coefficients = np.array(modes, dtype=np.int64), coef
        return self

    def predict(self) -> np.ndarray:
        """Predicted truth table on all ``2^n`` inputs, values in {0, 1}."""
        if self.modes.size == 0:
            raise RuntimeError("call fit() first")
        spectrum = np.zeros(2**self.num_bits)
        spectrum[self.modes] = self.coefficients
        return (walsh_hadamard(spectrum) < 0).astype(np.int64)


def lookup_prediction(indices: np.ndarray, values: np.ndarray, domain: int) -> np.ndarray:
    """Baseline: remember the sampled values and predict 0 everywhere else."""
    table = np.zeros(domain, dtype=np.int64)
    table[np.asarray(indices)] = np.asarray(values)
    return table


def random_parity_function(
    num_bits: int, num_parities: int, rng: np.random.Generator
) -> np.ndarray:
    """Random balanced Boolean function of ``num_parities`` independent parities.

    ``(-1)^f`` has at most ``2^num_parities`` nonzero Walsh coefficients.
    """
    if not 1 <= num_parities <= num_bits:
        raise ValueError("num_parities must lie between 1 and num_bits")
    x = np.arange(2**num_bits, dtype=np.int64)
    while True:
        masks = rng.choice(np.arange(1, 2**num_bits), size=num_parities, replace=False)
        cell = ((1 - walsh_characters(x, masks)) // 2).astype(np.int64) @ (1 << np.arange(num_parities))
        if np.unique(cell).size == 2**num_parities:  # masks are independent
            break
    table = np.repeat([0, 1], 2 ** (num_parities - 1))
    return rng.permutation(table)[cell]
