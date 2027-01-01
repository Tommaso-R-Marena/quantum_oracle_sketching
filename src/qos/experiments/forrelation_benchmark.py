# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""k-Forrelation with sketched oracles: error against samples per oracle."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from qos.core.oracle_sketch import q_oracle_sketch_boolean
from qos.data.generation import k_forrelation_data

__all__ = ["main", "run_forrelation_benchmark", "run_k_forrelation_sweep"]


def run_k_forrelation_sweep(
    n_values: list[int],
    k_values: list[int],
    num_samples_list: list[int],
    num_trials: int,
    seed: int = 0,
) -> pd.DataFrame:
    """Error of the ``k``-query algorithm when every oracle is sketched.

    Each instance is forrelated (``Phi`` near 0.8). Every one of its ``k``
    functions gets its own sketch with ``M`` samples, so the run uses ``k M``
    samples in total.

    Args:
        n_values: Numbers of bits; the oracles have dimension ``2^n``.
        k_values: Numbers of functions.
        num_samples_list: Samples ``M`` per oracle.
        num_trials: Random instances per configuration.
        seed: Seed for the instances.

    Returns:
        Columns ``n, k, M, phi_mean, qos_error, qos_error_std``, where the error
        is ``|Phi_sketched - Phi|``.
    """
    rows = []
    for n in n_values:
        for k in k_values:
            generator = k_forrelation_data(n=n, k=k)
            keys = jax.random.split(jax.random.PRNGKey(seed), num_trials)
            instances = [generator.sample_forrelated_functions(key) for key in keys]
            exact = np.array([generator.compute_exact_forrelation(fs) for fs in instances])
            for m in num_samples_list:
                estimates = [
                    generator.quantum_query_algorithm(
                        [q_oracle_sketch_boolean((1 - f) / 2, m)[0] for f in fs]
                    )
                    for fs in instances
                ]
                errors = np.abs(np.array(estimates) - exact)
                rows.append({
                    "n": n,
                    "k": k,
                    "M": m,
                    "phi_mean": float(exact.mean()),
                    "qos_error": float(errors.mean()),
                    "qos_error_std": float(errors.std()),
                })
    return pd.DataFrame(rows)


def run_forrelation_benchmark(
    dim: int = 256,
    num_trials: int = 3,
    output_dir: str | Path = "./results/",
    k_values: list[int] | None = None,
    num_samples_list: list[int] | None = None,
    save: bool = True,
) -> dict[str, object]:
    """Sweep ``k`` and ``M`` at one dimension.

    Args:
        dim: Oracle dimension (power of two).
        num_trials: Random instances per configuration.
        output_dir: Where the CSV and the plot go.
        k_values: Numbers of functions. Default ``[2, 3, 4]``.
        num_samples_list: Samples per oracle. Default ``N`` times 10 to 10000.
        save: Write ``forrelation_k_sweep.csv`` and ``forrelation_k_sweep.pdf``.

    Returns:
        Dictionary with ``dataframe`` and the settings that were used.
    """
    n = dim.bit_length() - 1
    if dim < 2 or 2**n != dim:
        raise ValueError(f"dim={dim} is not a power of 2.")
    if k_values is None:
        k_values = [2, 3, 4]
    if num_samples_list is None:
        num_samples_list = [c * dim for c in (10, 30, 100, 300, 1000, 3000, 10_000)]
    out = Path(output_dir)

    df = run_k_forrelation_sweep([n], k_values, num_samples_list, num_trials)

    if save:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "forrelation_k_sweep.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        for k_val, g in df.groupby("k"):
            ax.plot(g["M"], g["qos_error"], marker="o", label=f"k = {k_val}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Samples per oracle M")
        ax.set_ylabel("Error in the forrelation value")
        ax.set_title(f"k-Forrelation with sketched oracles, N = {dim}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "forrelation_k_sweep.pdf")
        plt.close(fig)

    return {
        "dataframe": df,
        "k_values": k_values,
        "num_samples_list": num_samples_list,
        "dim": dim,
        "num_trials": num_trials,
        "output_dir": str(out),
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default="./results/")
    args = parser.parse_args()
    result = run_forrelation_benchmark(
        dim=args.dim, num_trials=args.num_trials, output_dir=args.output_dir
    )
    print(result["dataframe"])


if __name__ == "__main__":
    main()
