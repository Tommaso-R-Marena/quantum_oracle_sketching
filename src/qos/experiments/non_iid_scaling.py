# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Repeated data: each draw appears ``R`` times in a row in the stream.

``R`` copies of one draw rotate the same input by ``R`` times the angle, so the
sketch is the same as one built from ``M / R`` independent samples. This is the
simplest case of Theorem D.16 in Zhao et al., where the sample count grows with
the repetition number of the data source.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from qos.core.channel import boolean_diamond_distance
from qos.core.sampling import q_oracle_sketch_boolean

__all__ = ["fit_non_iid_exponent", "main", "run_non_iid_scaling", "run_non_iid_scaling_experiment"]


def _repeated_stream(
    dim: int, repetition: int, num_samples: int, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Stream for the parity-of-the-index function, each draw repeated in a row."""
    draws = jax.random.randint(key, (num_samples // repetition,), 0, dim)
    idx = jnp.repeat(draws, repetition)
    return idx, jnp.mod(idx, 2)


def run_non_iid_scaling_experiment(
    dim: int,
    repetition_numbers: list[int],
    total_samples_list: list[int],
    num_trials: int,
    key: jax.Array,
) -> pd.DataFrame:
    """Error for every ``(R, M)``.

    Args:
        dim: Oracle dimension (even).
        repetition_numbers: Values of ``R``; each must divide every ``M``.
        total_samples_list: Values of ``M``.
        num_trials: Streams drawn per configuration.
        key: JAX PRNG key.

    Returns:
        Columns ``R, M, M_per_R``; ``error_mean`` and ``error_std``, the phase
        error of single streams averaged over the inputs with ``f = 1``; and
        ``diamond_distance``, the exact error of the averaged channel.
    """
    if dim % 2:
        raise ValueError("dim must be even")
    odd = np.arange(dim) % 2 == 1
    rows = []
    for r in repetition_numbers:
        for m in total_samples_list:
            if m % r or m < r:
                raise ValueError(f"M={m} is not a multiple of R={r}")
            errs = []
            for _ in range(num_trials):
                key, sub = jax.random.split(key)
                diag = np.asarray(q_oracle_sketch_boolean(_repeated_stream(dim, r, m, sub), dim))
                errs.append(float(np.abs(diag[odd] + 1.0).mean()))
            rows.append({
                "R": r,
                "M": m,
                "M_per_R": m // r,
                "error_mean": float(np.mean(errs)),
                "error_std": float(np.std(errs)),
                "diamond_distance": boolean_diamond_distance(dim, dim // 2, m // r),
            })
    return pd.DataFrame(rows)


def fit_non_iid_exponent(df: pd.DataFrame, column: str = "error_mean") -> dict[str, float]:
    """Fit ``error = C M^a R^b``.

    Expect ``a = -1/2, b = 1/2`` for single streams (``error_mean``) and
    ``a = -1, b = 1`` for the averaged channel (``diamond_distance``), once ``M``
    is large enough for the error to be small.
    """
    x = np.column_stack([np.log(df["M"]), np.log(df["R"]), np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(x, np.log(df[column]), rcond=None)
    return {
        "M_exponent": float(coef[0]),
        "R_exponent": float(coef[1]),
        "intercept": float(coef[2]),
    }


def run_non_iid_scaling(
    dim: int = 256,
    num_trials: int = 3,
    output_dir: str | Path = "./results/",
    repetition_numbers: list[int] | None = None,
    total_samples_list: list[int] | None = None,
    seed: int = 0,
    save: bool = True,
) -> dict[str, object]:
    """Sweep the repetition number and the sample count.

    Args:
        dim: Oracle dimension (even).
        num_trials: Streams per configuration.
        output_dir: Where the CSV and the plot go.
        repetition_numbers: Values of ``R``. Default ``[1, 2, 4, 8]``.
        total_samples_list: Values of ``M``. Default ``N`` times
            ``[800, 1600, 3200, 6400]``, past the regime where the error saturates.
        seed: JAX PRNG seed.
        save: Write ``non_iid_scaling.csv`` and ``non_iid_scaling.pdf``.

    Returns:
        Dictionary with ``dataframe``, ``fit`` (single streams),
        ``fit_diamond`` (averaged channel) and the settings that were used.
    """
    if repetition_numbers is None:
        repetition_numbers = [1, 2, 4, 8]
    if total_samples_list is None:
        total_samples_list = [c * dim for c in (800, 1600, 3200, 6400)]
    out = Path(output_dir)

    df = run_non_iid_scaling_experiment(
        dim, repetition_numbers, total_samples_list, num_trials, jax.random.PRNGKey(seed)
    )

    if save:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "non_iid_scaling.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        labels = (("M", "Samples M"), ("M_per_R", "Independent samples M / R"))
        for ax, (column, label) in zip(axes, labels, strict=True):
            for r, g in df.groupby("R"):
                ax.plot(g[column], g["error_mean"], marker="o", label=f"R = {r}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(label)
        axes[0].set_ylabel("Mean phase error of one stream")
        axes[0].legend()
        fig.suptitle(f"Repeated data, N = {dim}")
        fig.tight_layout()
        fig.savefig(out / "non_iid_scaling.pdf")
        plt.close(fig)

    return {
        "dataframe": df,
        "fit": fit_non_iid_exponent(df),
        "fit_diamond": fit_non_iid_exponent(df, "diamond_distance"),
        "repetition_numbers": repetition_numbers,
        "total_samples_list": total_samples_list,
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
    result = run_non_iid_scaling(
        dim=args.dim, num_trials=args.num_trials, output_dir=args.output_dir
    )
    print("single streams: ", result["fit"])
    print("averaged channel:", result["fit_diamond"])


if __name__ == "__main__":
    main()
