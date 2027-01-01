# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""What sparsity buys when the function has only ``K`` ones.

Left: simulated worst-case error over the inputs for four strategies that are
given the same number of samples. Right: samples needed for an algorithm that
uses the oracle ``Q`` times.

* Sketching ignores sparsity and pays ``Q^2``.
* Remembering the support points is exact once all are found, after about
  ``N ln(K/delta)`` samples and ``K log2 N`` bits, for any ``Q``.
* Only a source restricted to the support replaces ``N`` by ``K``.

    PYTHONPATH=src python scripts/verify_sparse_strategies.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from common import COLORS, INK, MARKERS, reference_line, save_csv, save_figure, use_style

from qos.theory.sample_bounds import simulate_strategies, strategy_costs

N, K = 256, 4
SAMPLES = [2**i for i in range(6, 19)]
TRIALS = 1_000
N_COST, K_COST, EPSILON = 2**20, 16, 0.1
QUERIES = (1, 2, 5, 10, 20, 50, 100)
LABELS = {
    "uniform": "Sketch everything",
    "learn": "Remember the support",
    "hybrid": "Half pilot, half sketch",
    "known_support": "Source limited to support",
}


def main() -> None:
    sim = pd.DataFrame(simulate_strategies(N, K, SAMPLES, num_trials=TRIALS, seed=0))
    save_csv(sim, "sparse_strategies")
    costs = []
    for q in QUERIES:
        c = strategy_costs(N_COST, K_COST, EPSILON, q)
        costs.append({"N": N_COST, "K": K_COST, "epsilon": EPSILON, "Q": q, "M_sketch": c.uniform,
                      "M_learn": c.learn, "M_known_support": c.known_support,
                      "M_lower_bound": c.lower_bound})
    cost = pd.DataFrame(costs)
    save_csv(cost, "sparse_strategy_costs")

    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for (name, label), color, marker in zip(LABELS.items(), COLORS, MARKERS, strict=True):
        part = sim[sim["strategy"] == name]
        left.plot(part["M"], part["error_mean"], color=color, marker=marker, label=label)
    left.set(xscale="log", xlabel="Samples M", ylabel="Largest error over inputs", ylim=(-0.05, 2.1))
    left.set_title(f"Simulation, N = {N}, K = {K}")

    reference_line(right, cost["Q"], cost["M_lower_bound"], "Lower bound, uniform data")
    right.plot(cost["Q"], cost["M_sketch"], color=COLORS[0], marker=MARKERS[0], label=LABELS["uniform"])
    right.plot(cost["Q"], cost["M_learn"], color=COLORS[1], marker=MARKERS[1], label=LABELS["learn"])
    right.annotate(r"$\propto Q^2$", (20, cost.loc[cost["Q"] == 20, "M_sketch"].item()),
                   textcoords="offset points", xytext=(-30, 4), fontsize=9, color=INK)
    right.set(xscale="log", yscale="log", xlabel="Oracle uses Q", ylabel="Samples needed")
    right.set_title(rf"Cost, N = $2^{{20}}$, K = {K_COST}, error {EPSILON}")
    fig.tight_layout(w_pad=2)
    handles, labels = left.get_legend_handles_labels()
    bound, bound_label = right.get_legend_handles_labels()
    fig.legend([*handles, bound[0]], [*labels, bound_label[0]], loc="upper center",
               bbox_to_anchor=(0.5, 0.02), ncols=3)
    save_figure(fig, "sparse_strategies")


if __name__ == "__main__":
    main()
