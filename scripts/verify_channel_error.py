# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Error of the sketched oracle against the number of samples.

Shows three things at once:

* the exact diamond distance of the averaged channel (no simulation noise),
* that it stays below the bound of Theorem D.12 in Zhao et al. and above the
  lower bound of Proposition 2 in ``docs/theory.md``, both of order ``1/M``,
* that the error of a single run falls only as ``1/sqrt(M)``.

The right panel shows the exact distance divided by the bound for large ``M``:
it follows ``1 - 1/K``, so the constant in Theorem D.12 cannot be improved.

    PYTHONPATH=src python scripts/verify_channel_error.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, INK, MARKERS, reference_line, save_csv, save_figure, use_style

from qos.core.channel import (
    boolean_diamond_distance,
    boolean_output_distribution,
    diamond_lower_bound,
    diamond_upper_bound,
    total_variation,
)

N, K = 64, 32
SAMPLES_PER_INPUT = (10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000)
RUNS = 2_000
SUPPORTS = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1_024)
N_TIGHT, M_TIGHT = 1_024, 10**8


def error_table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.arange(N) < K).astype(float)
    ideal = boolean_output_distribution(truth, None)
    rows = []
    for c in SAMPLES_PER_INPUT:
        m = c * N
        hits = rng.multinomial(m, np.full(N, 1 / N), size=RUNS)[:, truth == 1]
        single = np.abs(np.exp(1j * np.pi * N / m * hits) + 1).max(axis=1)
        rows.append({
            "N": N,
            "K": K,
            "M": m,
            "diamond_exact": boolean_diamond_distance(N, K, m),
            "diamond_upper_bound": diamond_upper_bound(N, m),
            "diamond_lower_bound": diamond_lower_bound(N, K, m),
            "output_tvd": total_variation(boolean_output_distribution(truth, m), ideal),
            "single_run_error_mean": single.mean(),
            "single_run_error_sem": single.std(ddof=1) / np.sqrt(RUNS),
        })
    return pd.DataFrame(rows)


def tightness_table() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "N": N_TIGHT,
            "K": k,
            "M": M_TIGHT,
            "exact_over_bound": boolean_diamond_distance(N_TIGHT, k, M_TIGHT)
            / diamond_upper_bound(N_TIGHT, M_TIGHT),
            "one_minus_one_over_K": 1 - 1 / k,
        }
        for k in SUPPORTS
    ])


def slope(df: pd.DataFrame, column: str) -> float:
    """Log-log slope over the last decade of ``M``."""
    tail = df[df["M"] >= df["M"].max() / 10]
    return float(np.polyfit(np.log(tail["M"]), np.log(tail[column]), 1)[0])


def main() -> None:
    df, tight = error_table(), tightness_table()
    save_csv(df, "channel_error")
    save_csv(tight, "channel_error_tightness")
    for column in ("diamond_exact", "output_tvd", "single_run_error_mean"):
        print(f"slope of {column}: {slope(df, column):+.3f}")

    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.2), width_ratios=(1.35, 1))
    reference_line(left, df["M"], df["diamond_upper_bound"], r"Bound $2\pi^2N/M$")
    series = (
        ("single_run_error_mean", "One run, largest error"),
        ("diamond_exact", "Averaged channel, exact"),
        ("output_tvd", "Output distribution (TVD)"),
    )
    for (column, label), color, marker in zip(series, COLORS, MARKERS, strict=False):
        left.plot(df["M"], df[column], color=color, marker=marker, label=label)
    left.set(xscale="log", yscale="log", xlabel="Samples M", ylabel="Error", ylim=(3e-5, 40))
    left.set_title(f"Error against samples, N = {N}, K = {K}")
    left.legend(loc="lower left")

    grid = np.geomspace(2, 1_024, 200)
    reference_line(right, grid, 1 - 1 / grid, r"$1 - 1/K$")
    right.plot(tight["K"], tight["exact_over_bound"], color=COLORS[1], marker="s", linestyle="",
               label="Exact distance / bound")
    right.annotate("K = 1: 1/4", (1, tight["exact_over_bound"][0]), textcoords="offset points",
                   xytext=(9, -3), fontsize=8, color=INK)
    right.set(xscale="log", xlabel="Number of ones K", ylabel="Ratio", ylim=(0, 1.06))
    right.set_title(f"The bound is tight, N = {N_TIGHT:,}")
    right.legend(loc="lower right")
    fig.tight_layout(w_pad=2)
    save_figure(fig, "channel_error")


if __name__ == "__main__":
    main()
