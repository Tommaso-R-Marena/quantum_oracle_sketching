"""Shared real-dataset experiment utilities and runner."""

from __future__ import annotations

import json
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_validate
from tqdm import tqdm

from qos.experiments.plotting import (
    COLORS,
    LABELS,
    LINEWIDTH_MARKER,
    MARKERS,
    MARKERSIZE,
    add_text_annotations,
    finalize_accuracy_plot,
    get_sorted_arrays,
)


def compute_space_metrics(
    X_sparse,
    task: str = "ls-svm",
) -> dict[str, int]:
    """Machine size of the four algorithms, as counted by Zhao et al.

    Follows Appendix A of arXiv:2604.07639. Classical sizes count stored
    numbers, the quantum size counts logical qubits.

    Parameters
    ----------
    X_sparse : scipy.sparse matrix, shape (N, D)
    task : "ls-svm" (classification) or "pca"

    Returns
    -------
    dict:
        'space_sparse', 'space_qram' : number of nonzeros         (Eq. A3)
        'space_streaming' : D                                     (Eq. A4)
        'space_quantum'   : 2 ceil(log2(N + 2D)) + ceil(log2(s + 1)) + 4
                            for "ls-svm"                          (Eq. A9)
                            2 ceil(log2(N + D)) + ceil(log2(s)) + 4
                            for "pca"                             (Eq. A10)
        '_N', '_D', '_N_nnz', '_s' : the inputs to these formulas; s is the
                            largest number of nonzeros in a row or column
    """
    if task not in ("ls-svm", "pca"):
        raise ValueError(f"task must be 'ls-svm' or 'pca', got {task!r}")
    X_sparse = sp.csr_matrix(X_sparse)
    N, D = X_sparse.shape
    N_nnz = X_sparse.nnz

    space_sparse = N_nnz
    space_qram = N_nnz
    space_streaming = D

    row_nnz = np.diff(X_sparse.tocsr().indptr)
    col_nnz = np.diff(X_sparse.tocsc().indptr)
    s = int(max(row_nnz.max(), col_nnz.max()))

    # Regularisation adds D rows to the matrix and one nonzero to each column.
    dim, sparsity = (N + 2 * D, s + 1) if task == "ls-svm" else (N + D, max(s, 1))
    # +3 ancilla qubits for the block encoding, +1 for the Hadamard test
    space_quantum = 2 * math.ceil(math.log2(max(dim, 2))) + math.ceil(math.log2(sparsity)) + 3 + 1

    return {
        "space_sparse": space_sparse,
        "space_qram": space_qram,
        "space_streaming": space_streaming,
        "space_quantum": space_quantum,
        "_N": N,
        "_D": D,
        "_N_nnz": N_nnz,
        "_s": s,
    }


def run_classification_experiment(
    X,
    y,
    sweep_values: list[int],
    filter_fn,
    dataset_name: str,
    output_prefix: str,
    clf_alpha: float = 10.0,
    cv_folds: int = 5,
    clf_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a classification sweep over feature-filter thresholds.

    Args:
        X: Feature matrix (dense or sparse).
        y: Labels.
        sweep_values: List of threshold values to sweep.
        filter_fn: Callable ``(X, threshold) -> (X_filtered, info_dict)``.
        dataset_name: Human-readable dataset name.
        output_prefix: Prefix for output JSON/PDF files.
        clf_alpha: Ridge regularization strength.
        cv_folds: Number of cross-validation folds.
        clf_kwargs: Extra classifier kwargs.

    Returns:
        Dict of results suitable for JSON. Besides accuracy it has the balanced
        accuracy (mean over classes, 0.5 for guessing between two) and the
        accuracy of always predicting the most common class. On unbalanced data
        plain accuracy says little.
    """
    results: dict[str, Any] = {
        "thresholds": [],
        "space_streaming": [],
        "space_sparse": [],
        "space_qram": [],
        "space_quantum": [],
        "accuracies_mean": [],
        "accuracies_std": [],
        "balanced_accuracies_mean": [],
        "balanced_accuracies_std": [],
        "majority_baseline": float(np.unique(y, return_counts=True)[1].max() / len(y)),
    }

    tqdm.write(f"Running classification sweep on {dataset_name}...")
    for threshold in tqdm(sweep_values, desc="Sweep"):
        X_filtered, info = filter_fn(X, threshold)
        if X_filtered is None or (hasattr(X_filtered, "shape") and X_filtered.shape[1] == 0):
            continue

        spaces = compute_space_metrics(X_filtered)

        kwargs = {"random_state": 42, "alpha": clf_alpha, "solver": "auto"}
        if clf_kwargs:
            kwargs.update(clf_kwargs)
        clf = RidgeClassifier(**kwargs)

        try:
            scores = cross_validate(
                clf, X_filtered, y, cv=cv_folds, scoring=["accuracy", "balanced_accuracy"]
            )
        except Exception as exc:
            tqdm.write(f"Skipping threshold={threshold} due to error: {exc}")
            continue

        results["thresholds"].append(threshold)
        results["space_streaming"].append(spaces["space_streaming"])
        results["space_sparse"].append(spaces["space_sparse"])
        results["space_qram"].append(spaces["space_qram"])
        results["space_quantum"].append(spaces["space_quantum"])
        for key, name in (
            ("accuracies", "test_accuracy"),
            ("balanced_accuracies", "test_balanced_accuracy"),
        ):
            results[f"{key}_mean"].append(float(scores[name].mean()))
            results[f"{key}_std"].append(float(scores[name].std() / np.sqrt(cv_folds)))

    # Save JSON
    json_path = f"{output_prefix}_size_vs_accuracy.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    tqdm.write(f"Saved raw data to {json_path}")
    return results


def document_frequency_filter(X, min_count: int) -> tuple[Any, dict[str, Any]]:
    """Keep the columns with at least ``min_count`` nonzero entries."""
    mask = X.getnnz(axis=0) >= min_count
    return (X[:, mask], {"num_features": int(mask.sum())}) if mask.any() else (None, {})


def _leading_variance(X, n_components: int) -> float:
    """Sum of the largest squared singular values of ``X``, without centring."""
    matrix = X if sp.issparse(X) else np.asarray(X)
    svd = TruncatedSVD(n_components=min(n_components, matrix.shape[1] - 1), random_state=42)
    return float(np.sum(svd.fit(matrix).singular_values_ ** 2))


def run_pca_experiment(
    X,
    y,
    sweep_values: list[int],
    filter_fn,
    dataset_name: str,
    output_prefix: str,
    n_components: int = 1,
) -> dict[str, Any]:
    """Run a PCA variance-recovery sweep over feature-filter thresholds.

    Each point drops features and finds the first principal component of what is
    left. ``variance_recovered`` is the variance it explains in the full matrix
    ``X``, divided by what the first component of ``X`` itself explains. This is
    the measure of Zhao et al. (Appendix A 1; the data is not centred). It is 1
    when nothing is lost.

    Args:
        X: Full feature matrix, dense or sparse. Turn raw text into features
            first; ``document_frequency_filter`` then drops rare terms.
        y: Labels (unused but kept for API consistency).
        sweep_values: Threshold values.
        filter_fn: ``(X, threshold) -> (X_filtered, info_dict)``.
        dataset_name: Dataset name.
        output_prefix: File prefix.
        n_components: Number of principal components to retain.

    Returns:
        Results dict.
    """
    full_variance = _leading_variance(X, n_components)
    results: dict[str, Any] = {
        "thresholds": [],
        "space_streaming": [],
        "space_sparse": [],
        "space_qram": [],
        "space_quantum": [],
        "variance_recovered": [],
    }

    tqdm.write(f"Running PCA sweep on {dataset_name}...")
    for threshold in tqdm(sweep_values, desc="PCA Sweep"):
        X_filtered, info = filter_fn(X, threshold)
        if X_filtered is None or (hasattr(X_filtered, "shape") and X_filtered.shape[1] == 0):
            continue

        spaces = compute_space_metrics(X_filtered, task="pca")

        try:
            # Sparse data must stay sparse: a dense copy of the 20 Newsgroups
            # matrix would need about 10 GB.
            variance = _leading_variance(X_filtered, n_components) / full_variance
        except Exception as exc:
            tqdm.write(f"Skipping threshold={threshold} due to SVD error: {exc}")
            continue

        results["thresholds"].append(threshold)
        results["space_streaming"].append(spaces["space_streaming"])
        results["space_sparse"].append(spaces["space_sparse"])
        results["space_qram"].append(spaces["space_qram"])
        results["space_quantum"].append(spaces["space_quantum"])
        results["variance_recovered"].append(variance)

    json_path = f"{output_prefix}_size_vs_variance.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    tqdm.write(f"Saved raw data to {json_path}")
    return results


def _legend_below() -> None:
    """Put the legend under the axes, where it cannot hide data."""
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize="small")


def plot_experiment_results(
    results: dict[str, Any],
    title: str,
    output_prefix: str,
    xlabel: str = "Accuracy",
    xticks: list[float] | None = None,
    xtick_labels: list[str] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] = (1e1, 1e7),
    text_positions: dict[str, tuple[float, float]] | None = None,
    metric: str = "accuracies",
) -> None:
    """Plot machine size against ``metric``: "accuracies" or "balanced_accuracies"."""
    curve_specs = [
        ("quantum", "Quantum oracle sketching", "#CD591A", "-", "D", 0, 30),
        ("qram", "QRAM-based quantum", "#808080", "--", "o", 0, 20),
        ("sparse", "Classical sparse-matrix", "#606060", "-", "X", 0, 50),
        ("streaming", "Classical streaming", "#2657AF", "-", "P", 0, 50),
    ]

    plt.figure(figsize=(3.5, 3.5))
    for key, label, color, linestyle, marker, linewidth, marker_size in curve_specs:
        xm, xs, ym = get_sorted_arrays(
            results[f"{metric}_mean"],
            results[f"{metric}_std"],
            results[f"space_{key}"],
        )
        plt.fill_betweenx(ym, xm - xs, xm + xs, color=color, alpha=0.2, edgecolor="none")
        plt.plot(xm, ym, linestyle=linestyle, color=color, linewidth=1.5, alpha=0.9, label=label)
        plt.scatter(xm, ym, marker=marker, color=color,
                    alpha=0.9, s=marker_size, linewidth=linewidth)

    if text_positions is not None:
        add_text_annotations(text_positions)

    _legend_below()

    finalize_accuracy_plot(
        title=title,
        xlabel=xlabel,
        ylim=ylim,
        xticks=xticks,
        xtick_labels=xtick_labels,
        xlim=xlim,
        save_path=f"{output_prefix}_size_vs_accuracy.pdf",
    )


def plot_pca_results(
    results: dict[str, Any],
    title: str,
    output_prefix: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] = (1e1, 1e7),
) -> None:
    """Plot PCA variance recovery results."""
    keys = ["streaming", "sparse", "qram", "quantum"]

    plt.figure(figsize=(3.5, 3.5))
    for k in keys:
        data = sorted(
            zip(results["variance_recovered"], results[f"space_{k}"], strict=True),
            key=lambda item: item[1],
        )
        x_vals = np.array([d[0] for d in data])
        y_vals = np.array([d[1] for d in data])

        plt.plot(x_vals, y_vals, linestyle="-", color=COLORS[k], linewidth=1.5, alpha=0.9)
        plt.scatter(
            x_vals, y_vals, marker=MARKERS[k], color=COLORS[k],
            label=LABELS[k], alpha=0.9, s=MARKERSIZE[k], linewidth=LINEWIDTH_MARKER[k]
        )

    plt.yscale("log")
    plt.xlabel("Variance recovered")
    plt.ylabel("Machine size")
    plt.ylim(*ylim)
    plt.tick_params(direction="in", which="both", top=False, right=True)
    plt.grid(True, which="major", ls="-", alpha=0.1)
    plt.title(title, fontsize="medium")
    _legend_below()
    plt.savefig(f"{output_prefix}_size_vs_variance.pdf", bbox_inches="tight")
    print(f"Saved {output_prefix}_size_vs_variance.pdf")
    plt.close()
