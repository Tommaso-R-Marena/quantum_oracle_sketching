# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""When can a function be learned outright from few samples?

Compares two ways to predict the whole truth table from ``M`` random samples:

* a Walsh-sparse fit (orthogonal matching pursuit, standard compressed sensing),
* a lookup table that answers 0 for inputs it has not seen.

on three kinds of function: a Boolean function of three random parities, a
random support of 16 points, and a fully random truth table. The fit helps only
in the first case, where the assumption behind it is true.

    PYTHONPATH=src python scripts/verify_walsh_learning.py
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, MARKERS, save_csv, save_figure, use_style

from qos.theory.walsh_learning import WalshSparseLearner, lookup_prediction, random_parity_function

BITS = 8
DOMAIN = 2**BITS
SUPPORT = 16
SAMPLES = (16, 24, 32, 48, 64, 128, 256, 512, 1_024, 2_048, 4_096)
TRIALS = 200


def random_support(rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(np.arange(DOMAIN) < SUPPORT).astype(int)


FAMILIES: dict[str, Callable[[np.random.Generator], np.ndarray]] = {
    "three_parities": lambda rng: random_parity_function(BITS, 3, rng),
    "random_support": random_support,
    "random_table": lambda rng: rng.integers(0, 2, DOMAIN),
}
TITLES = {
    "three_parities": "Function of 3 parities",
    "random_support": f"Random support, K = {SUPPORT}",
    "random_table": "Random truth table",
}


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for family, draw in FAMILIES.items():
        for m in SAMPLES:
            exact = {"walsh_fit": 0, "lookup": 0}
            wrong = {"walsh_fit": 0.0, "lookup": 0.0}
            for _ in range(TRIALS):
                f = draw(rng)
                idx = rng.integers(0, DOMAIN, m)
                guesses = {
                    "walsh_fit": WalshSparseLearner(BITS).fit(idx, f[idx]).predict(),
                    "lookup": lookup_prediction(idx, f[idx], DOMAIN),
                }
                for name, guess in guesses.items():
                    exact[name] += int(np.array_equal(guess, f))
                    wrong[name] += float(np.mean(guess != f))
            rows += [
                {"family": family, "N": DOMAIN, "M": m, "method": name, "trials": TRIALS,
                 "exact_rate": exact[name] / TRIALS, "wrong_fraction": wrong[name] / TRIALS}
                for name in exact
            ]
    df = pd.DataFrame(rows)
    save_csv(df, "walsh_learning")

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    names = (("walsh_fit", "Walsh-sparse fit"), ("lookup", "Lookup table"))
    for ax, family in zip(axes, FAMILIES, strict=True):
        for (name, label), color, marker in zip(names, COLORS, MARKERS, strict=False):
            part = df[(df["family"] == family) & (df["method"] == name)]
            ax.plot(part["M"], part["exact_rate"], color=color, marker=marker, label=label)
        ax.set(xscale="log", xlabel="Samples M", ylim=(-0.05, 1.05))
        ax.set_title(TITLES[family])
    axes[0].set_ylabel("Share of exact predictions")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=2)
    save_figure(fig, "walsh_learning")


if __name__ == "__main__":
    main()
