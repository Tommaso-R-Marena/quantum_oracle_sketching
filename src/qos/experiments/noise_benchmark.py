# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Sketching error against gate noise, for one depolarizing error per sample gate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from qos.core.channel import (
    boolean_diamond_distance,
    boolean_output_distribution,
    total_variation,
)
from qos.primitives.noise_model import (
    DepolarizingChannel,
    noisy_sketch_bound,
    optimal_sample_count,
)

__all__ = ["main", "run_noise_benchmark", "run_noise_crossover_experiment"]


def run_noise_crossover_experiment(
    dims: list[int],
    noise_rates: list[float],
    sample_grid: list[int],
    seed: int = 0,
) -> pd.DataFrame:
    """Error of a noisy sketch for every ``(dim, noise rate, M)``.

    All quantities are exact for the channel averaged over the data, so there
    are no trials and no error bars.

    Args:
        dims: Oracle dimensions (powers of two).
        noise_rates: Depolarizing strength after each sample gate.
        sample_grid: Values of ``M``.
        seed: Seed for the balanced random truth table of each dimension.

    Returns:
        Columns ``dim, noise_rate, num_samples, sketch_error`` (exact diamond
        distance without noise), ``noise_error`` (exact diamond distance of the
        noise alone), ``total_bound`` (Theorem D.12 plus noise) and ``tvd``
        (exact output distance of ``H^n . oracle . H^n`` with both effects).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for dim in dims:
        truth = rng.permutation(np.arange(dim) % 2)
        ideal = boolean_output_distribution(truth, None)
        for eta in noise_rates:
            step = DepolarizingChannel(dim.bit_length() - 1, eta)
            for m in sample_grid:
                noise = step.repeated(m)
                probs = noise.apply_to_probs(boolean_output_distribution(truth, m))
                rows.append({
                    "dim": dim,
                    "noise_rate": eta,
                    "num_samples": m,
                    "sketch_error": boolean_diamond_distance(dim, int(truth.sum()), m),
                    "noise_error": noise.diamond_distance(),
                    "total_bound": noisy_sketch_bound(dim, m, eta),
                    "tvd": total_variation(probs, ideal),
                })
    return pd.DataFrame(rows)


def run_noise_benchmark(
    dim: int = 256,
    output_dir: str | Path = "./results/",
    noise_rates: list[float] | None = None,
    sample_grid: list[int] | None = None,
    save: bool = True,
) -> dict[str, object]:
    """Sweep noise and sample count for one dimension.

    Args:
        dim: Oracle dimension (power of two).
        output_dir: Where the CSV and the plot go.
        noise_rates: Depolarizing strengths per sample gate. Default
            ``[0, 1e-7, 1e-6, 1e-5, 1e-4]``.
        sample_grid: Values of ``M``. Default: 25 points from ``10 N`` to ``10^4 N``.
        save: Write ``noise_crossover.csv`` and ``noise_crossover.pdf``.

    Returns:
        Dictionary with ``dataframe``, ``optimum`` (best ``M`` and bound per
        noise rate), ``noise_rates``, ``dim`` and ``output_dir``.
    """
    if noise_rates is None:
        noise_rates = [0.0, 1e-7, 1e-6, 1e-5, 1e-4]
    if sample_grid is None:
        sample_grid = [int(m) for m in np.geomspace(10 * dim, 10_000 * dim, 25)]
    out = Path(output_dir)

    df = run_noise_crossover_experiment([dim], noise_rates, sample_grid)
    optimum = pd.DataFrame(
        [(eta, *optimal_sample_count(dim, eta)) for eta in noise_rates if eta > 0],
        columns=["noise_rate", "best_num_samples", "best_bound"],
    )

    if save:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "noise_crossover.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        for eta, g in df.groupby("noise_rate"):
            ax.plot(g["num_samples"], g["total_bound"], label=f"p = {eta:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Samples M")
        ax.set_ylabel("Diamond distance (bound)")
        ax.set_title(f"Noisy sketch, N = {dim}")
        ax.legend(title="Noise per sample gate")
        fig.tight_layout()
        fig.savefig(out / "noise_crossover.pdf")
        plt.close(fig)

    return {
        "dataframe": df,
        "optimum": optimum,
        "noise_rates": noise_rates,
        "dim": dim,
        "output_dir": str(out),
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--output-dir", type=str, default="./results/")
    args = parser.parse_args()
    result = run_noise_benchmark(dim=args.dim, output_dir=args.output_dir)
    print(result["optimum"])


if __name__ == "__main__":
    main()
