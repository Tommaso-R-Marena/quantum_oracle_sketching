# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Smallest sample count that reaches a target error, computed exactly.

Compares the exact requirement with ``2 pi^2 N / epsilon`` from Theorem D.12 of
Zhao et al., as ``N`` and ``epsilon`` vary. Nothing is sampled here: the channel
error has a closed form, so the smallest ``M`` is found by bisection.

    PYTHONPATH=src python scripts/verify_sample_complexity.py
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, reference_line, save_csv, save_figure, use_style

from qos.core.channel import samples_for_diamond_error

EPSILON = 0.1
LOG_N = range(2, 21, 2)
N_FIXED = 1_024
EPSILONS = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def row(sweep: str, n: int, epsilon: float) -> dict[str, object]:
    exact = samples_for_diamond_error(n, n // 2, epsilon)
    bound = math.ceil(2 * math.pi**2 * n / epsilon)
    return {"sweep": sweep, "N": n, "K": n // 2, "epsilon": epsilon, "M_exact": exact,
            "M_bound": bound, "exact_over_bound": exact / bound}


def slope(x: pd.Series, y: pd.Series) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main() -> None:
    rows = [row("N", 2**n, EPSILON) for n in LOG_N]
    rows += [row("epsilon", N_FIXED, eps) for eps in EPSILONS]
    df = pd.DataFrame(rows)
    save_csv(df, "sample_complexity")
    by_n, by_eps = (df[df["sweep"] == s] for s in ("N", "epsilon"))
    large = by_n[by_n["N"] >= 256]
    print(f"M ~ N^{slope(large['N'], large['M_exact']):.3f}, "
          f"M ~ epsilon^{slope(by_eps['epsilon'], by_eps['M_exact']):.3f}")

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    panels = ((by_n, "N", "Domain size N", f"Error target {EPSILON}"),
              (by_eps, "epsilon", r"Error target $\epsilon$", f"N = {N_FIXED:,}"))
    for ax, (part, column, label, title) in zip(axes, panels, strict=True):
        reference_line(ax, part[column], part["M_bound"], r"Bound $2\pi^2N/\epsilon$")
        ax.plot(part[column], part["M_exact"], color=COLORS[0], marker="o", label="Exact requirement")
        ax.set(xscale="log", yscale="log", xlabel=label, ylabel="Samples M")
        ax.set_title(title)
    axes[0].legend(loc="upper left")
    fig.tight_layout(w_pad=2)
    save_figure(fig, "sample_complexity")


if __name__ == "__main__":
    main()
