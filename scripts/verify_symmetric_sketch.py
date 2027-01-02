# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""The symmetric sketch against the original one and against the lower bound.

Left: exact diamond error for the same number of samples, and the smallest error
that any address-local protocol can have (Theorem 4 in ``docs/theory.md``).

Right: Grover search with three sketched queries. The plain estimate of the success
probability is biased. Subtracting the known error removes the bias at every sample
count; the error bars show the price.

    PYTHONPATH=src python scripts/verify_symmetric_sketch.py
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, reference_line, save_csv, save_figure, use_style

from qos.core.channel import boolean_diamond_distance, samples_for_diamond_error
from qos.core.memory_bound import memory_rate_lower_bound
from qos.core.symmetric_sketch import (
    address_local_limit,
    cancellation_overhead,
    rate_for_error,
    rate_lower_bound,
    success_probability,
    symmetric_angle,
    symmetric_diamond_distance,
)

N, K = 1_024, 512
EPSILONS = (0.5, 0.2, 0.1, 0.05, 0.01)
GROVER_N, QUERIES, SHOTS = 16, 3, 40_000
GROVER_RATES = (4, 6, 10, 16, 25, 40, 63, 100)


def error_table() -> pd.DataFrame:
    return pd.DataFrame([{
        "N": N, "K": K, "samples_per_input": rate,
        "original": boolean_diamond_distance(N, K, round(rate * N)),
        "symmetric": symmetric_diamond_distance(N, rate),
        "lower_bound": 2 * (1 - 1 / N) * (1 - address_local_limit(rate)),
    } for rate in np.geomspace(10, 1e4, 31)])


def cost_table() -> pd.DataFrame:
    return pd.DataFrame([{
        "N": N, "K": K, "epsilon": eps,
        "lower_bound": rate_lower_bound(eps, N),
        "symmetric": rate_for_error(eps, N),
        "original": samples_for_diamond_error(N, K, eps) / N,
    } for eps in EPSILONS])


def memory_table() -> pd.DataFrame:
    """Samples per input that any device with a limited memory needs (Theorem 7)."""
    return pd.DataFrame([{
        "epsilon": eps, "qubits": qubits, "log2_N": bits,
        "every_device": memory_rate_lower_bound(eps, 2.0**bits, qubits),
        "symmetric": rate_for_error(eps),
    } for eps in (0.5, 0.1) for qubits in (100, 10_000) for bits in (40, 50, 60, 70)])


def grover(rate: float, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
    """Output states of ``SHOTS`` runs and the sign of each run.

    With a generator, each query is the sketch or, with a minus sign, a measurement of
    the address. Without one, all queries are perfect.
    """
    signs = np.ones(GROVER_N)
    signs[0] = -1
    shots = SHOTS if rng is not None else 1
    psi = np.full((shots, GROVER_N), GROVER_N**-0.5, dtype=complex)
    weight = np.ones(shots)
    for _ in range(QUERIES):
        if rng is None:
            psi = psi * signs
        else:
            phases = symmetric_angle(rate) * signs * rng.poisson(rate, size=psi.shape)
            measure = rng.random(shots) > 1 / (2 - success_probability(rate))
            cumulative = np.cumsum(np.abs(psi) ** 2, axis=1)
            drawn = rng.random((shots, 1)) * cumulative[:, -1:]
            found = np.eye(GROVER_N)[(cumulative < drawn).sum(axis=1)]
            psi = np.where(measure[:, None], found, np.exp(1j * phases) * psi)
            weight[measure] *= -1
        psi = 2 * psi.mean(axis=1, keepdims=True) - psi
    return psi, weight


def plain_success(rate: float) -> float:
    """Exact success probability when every query is the plain symmetric sketch."""
    signs = np.ones(GROVER_N)
    signs[0] = -1
    c = success_probability(rate)
    rho = np.full((GROVER_N, GROVER_N), 1 / GROVER_N)
    diffusion = 2 / GROVER_N - np.eye(GROVER_N)
    for _ in range(QUERIES):
        rho = c * signs[:, None] * rho * signs + (1 - c) * np.diag(np.diag(rho))
        rho = diffusion @ rho @ diffusion
    return float(rho[0, 0])


def grover_table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ideal = float(np.abs(grover(1, None)[0][0, 0]) ** 2)
    rows = []
    for rate in GROVER_RATES:
        psi, weight = grover(rate, rng)
        clicks = rng.random(SHOTS) < np.abs(psi[:, 0]) ** 2
        estimates = cancellation_overhead(rate, QUERIES) * weight * clicks
        rows.append({
            "N": GROVER_N, "queries": QUERIES, "shots": SHOTS, "samples_per_input": rate,
            "ideal": ideal, "plain": plain_success(rate), "corrected": estimates.mean(),
            "standard_error": estimates.std(ddof=1) / math.sqrt(SHOTS),
        })
    return pd.DataFrame(rows)


def main() -> None:
    errors, search = error_table(), grover_table()
    save_csv(errors, "symmetric_sketch_error")
    save_csv(cost_table(), "symmetric_sketch_costs")
    save_csv(search, "symmetric_sketch_grover")
    save_csv(memory_table(), "symmetric_sketch_memory")

    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    x = errors["samples_per_input"]
    left.plot(x, errors["original"], color=COLORS[0], label="Original sketch")
    left.plot(x, errors["symmetric"], color=COLORS[1], label="Symmetric sketch")
    reference_line(left, x, errors["lower_bound"], "Lower bound")
    left.lines[-1].set_zorder(3)
    left.set(xscale="log", yscale="log", xlabel="Samples per input M / N",
             ylabel="Diamond error")
    left.set_title(f"One query, N = {N:,}, K = {K}")
    left.legend(loc="lower left")

    x = search["samples_per_input"]
    reference_line(right, x, search["ideal"], "Perfect oracle")
    right.plot(x, search["plain"], color=COLORS[1], marker="o", label="Symmetric sketch")
    right.errorbar(x, search["corrected"], yerr=2 * search["standard_error"], color=COLORS[2],
                   marker="s", linestyle="", elinewidth=1.4, capsize=3,
                   label="Same, error subtracted")
    right.set(xscale="log", xlabel="Samples per input and query", ylabel="Success probability",
              ylim=(0, 1.08))
    right.set_title(f"Grover search, N = {GROVER_N}, {QUERIES} queries")
    right.legend(loc="lower right")
    fig.tight_layout(w_pad=2)
    save_figure(fig, "symmetric_sketch")


if __name__ == "__main__":
    main()
