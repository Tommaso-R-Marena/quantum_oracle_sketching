# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Quantum-kernel classifier on sketched states against a linear classifier.

A small synthetic test of whether sketched states carry usable features. It is
not evidence of an advantage: the task is linear, and the linear classifier is
normally the better of the two.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold

from qos.core.state_sketch import fit_kernel_svm_from_states, q_state_sketch_flat

__all__ = ["run_kernel_benchmark", "run_kernel_vs_linear_benchmark", "main"]


def run_kernel_vs_linear_benchmark(
    n_samples_list: list[int],
    dim: int,
    samples_per_state: int | None = None,
) -> pd.DataFrame:
    """Cross-validated accuracy of both classifiers on synthetic data.

    Args:
        n_samples_list: Numbers of data points.
        dim: Number of +1/-1 features.
        samples_per_state: Samples per sketched state. Default ``100 * dim``.

    Returns:
        Columns ``n_train, kernel_acc, linear_acc, kernel_memory,
        linear_memory``. The last two count the stored training states and the
        stored weights.
    """
    budget = 100 * dim if samples_per_state is None else samples_per_state
    features, labels = make_classification(
        n_samples=max(n_samples_list) * 2,
        n_features=dim,
        n_informative=min(8, dim),
        random_state=0,
    )
    x = jnp.where(jnp.asarray(features) >= 0, 1.0, -1.0)
    y = jnp.asarray(2 * labels - 1)
    states = jax.vmap(lambda v: q_state_sketch_flat(v, budget)[0])(x)
    folds = KFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for n_train in n_samples_list:
        acc_k, acc_l = [], []
        for train, test in folds.split(np.arange(n_train)):
            alpha = fit_kernel_svm_from_states(states[train], y[train])
            overlap = jnp.abs(states[test].conj() @ states[train].T) ** 2
            acc_k.append(float(jnp.mean(jnp.where(overlap @ alpha >= 0, 1, -1) == y[test])))
            w = jnp.linalg.lstsq(x[train], y[train], rcond=None)[0]
            acc_l.append(float(jnp.mean(jnp.where(x[test] @ w >= 0, 1, -1) == y[test])))
        rows.append({
            "n_train": n_train,
            "kernel_acc": float(np.mean(acc_k)),
            "linear_acc": float(np.mean(acc_l)),
            "kernel_memory": n_train,
            "linear_memory": dim,
        })
    return pd.DataFrame(rows)


def run_kernel_benchmark(
    dim: int = 64,
    num_trials: int = 1,
    output_dir: str | Path = "./results/",
    n_samples_list: list[int] | None = None,
    save: bool = True,
) -> dict[str, object]:
    """Run the comparison for one feature dimension.

    Runs ``run_kernel_vs_linear_benchmark`` and optionally saves a plot
    and CSV to ``output_dir``.

    Args:
        dim: Feature dimension for the synthetic classification task.
        num_trials: Kept for API consistency with other benchmarks;
            cross-validation fold count is fixed at 5.
        output_dir: Directory for saved artefacts.
        n_samples_list: Training set sizes to evaluate.  Defaults to
            ``[32, 64, 96, 128]``.
        save: Whether to save CSV and plot.  Set False in unit tests.

    Returns:
        Dictionary with keys:

        - ``dataframe``:       full ``pd.DataFrame`` of raw results.
        - ``summary``:         per-n_train mean accuracy table.
        - ``dim``:             feature dimension used.
        - ``num_trials``:      passed-through value.
        - ``n_samples_list``:  training sizes swept.
        - ``output_dir``:      resolved output directory (str).
    """
    del num_trials  # cross-validation handles repetition internally

    if n_samples_list is None:
        n_samples_list = [32, 64, 96, 128]

    out = Path(output_dir)
    if save:
        out.mkdir(parents=True, exist_ok=True)

    df = run_kernel_vs_linear_benchmark(n_samples_list, dim)

    summary = (
        df.groupby("n_train")[["kernel_acc", "linear_acc"]]
        .mean()
        .reset_index()
    )

    if save:
        df.to_csv(out / "kernel_vs_linear_accuracy.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(df["n_train"], df["kernel_acc"], marker="o", label="Kernel on sketched states")
        ax.plot(df["n_train"], df["linear_acc"], marker="s", label="Linear")
        ax.set_xlabel("Data points (5-fold cross-validation)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Quantum kernel against linear classifier, {dim} features")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "kernel_vs_linear_accuracy.pdf")
        plt.close(fig)

    return {
        "dataframe": df,
        "summary": summary,
        "dim": dim,
        "num_trials": 1,
        "n_samples_list": n_samples_list,
        "output_dir": str(out),
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="./results/")
    args = parser.parse_args()
    run_kernel_benchmark(
        dim=args.dim,
        num_trials=args.num_trials,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
