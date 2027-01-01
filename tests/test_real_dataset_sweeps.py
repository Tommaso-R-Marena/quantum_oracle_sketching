"""Checks of the sweep helpers on small synthetic data."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("sklearn")
pytest.importorskip("tqdm")

from qos.experiments.real_datasets.shared import (  # noqa: E402
    compute_space_metrics,
    run_classification_experiment,
    run_pca_experiment,
)

EXAMPLES = sorted((Path(__file__).parents[1] / "examples" / "real_datasets").glob("*/run.py"))


def _min_count_filter(X, threshold):
    mask = np.asarray((X != 0).sum(axis=0)).ravel() >= threshold
    return X[:, mask], {}


def test_pca_sweep_keeps_sparse_data_sparse(tmp_path, monkeypatch):
    X = sp.random(300, 80, density=0.1, random_state=0, format="csr")
    thresholds = [1, 30]
    largest = np.linalg.svd(X.toarray(), compute_uv=False)[0]
    expected = []
    for threshold in thresholds:
        dense = _min_count_filter(X, threshold)[0].toarray()
        expected.append((np.linalg.svd(dense, compute_uv=False)[0] / largest) ** 2)

    def refuse(self, *args, **kwargs):
        raise AssertionError("the sweep made a dense copy")

    monkeypatch.setattr(type(X), "toarray", refuse)
    result = run_pca_experiment(
        X, None, thresholds, _min_count_filter, "synthetic", str(tmp_path / "out")
    )
    assert result["thresholds"] == thresholds
    np.testing.assert_allclose(result["variance_recovered"], expected, rtol=1e-4)
    assert result["variance_recovered"][0] == pytest.approx(1.0)


def test_dropping_features_cannot_recover_more_variance(tmp_path):
    """The lifted component explains variance of the full data, as in the paper."""
    rng = np.random.default_rng(3)
    scales = np.linspace(0.2, 3.0, 40)
    X = (rng.normal(size=(2000, 40)) + 0.5) * scales
    drops = [0, 10, 20, 30]
    result = run_pca_experiment(
        X, None, drops, lambda X, k: (X[:, : 40 - k], {}), "normal", str(tmp_path / "out")
    )
    assert np.all(np.diff(result["variance_recovered"]) < 0)
    full = np.linalg.svd(X, compute_uv=False)[0] ** 2
    for k, value in zip(drops, result["variance_recovered"], strict=True):
        component = np.linalg.svd(X[:, : 40 - k])[2][0]
        lifted = np.concatenate([component, np.zeros(k)])
        assert value == pytest.approx(np.sum((X @ lifted) ** 2) / full, rel=1e-3)


def test_space_metrics_follow_the_paper():
    """Equations A3, A4, A9 and A10 of arXiv:2604.07639."""
    X = sp.random(100, 40, density=0.1, random_state=1, format="csr")
    s = int(max(X.getnnz(axis=0).max(), X.getnnz(axis=1).max()))
    svm, pca = compute_space_metrics(X), compute_space_metrics(X, task="pca")
    assert svm["space_sparse"] == svm["space_qram"] == X.nnz
    assert svm["space_streaming"] == 40
    assert svm["space_quantum"] == 2 * 8 + math.ceil(math.log2(s + 1)) + 4  # N + 2D = 180
    assert pca["space_quantum"] == 2 * 8 + math.ceil(math.log2(s)) + 4  # N + D = 140
    wide = sp.identity(100, format="csr")  # N + 2D = 300, N + D = 200, s = 1
    assert compute_space_metrics(wide)["space_quantum"] == 2 * 9 + 1 + 4
    assert compute_space_metrics(wide, task="pca")["space_quantum"] == 2 * 8 + 0 + 4
    with pytest.raises(ValueError):
        compute_space_metrics(X, task="svm")


def test_uninformative_features_score_no_better_than_guessing(tmp_path):
    """On unbalanced data plain accuracy is high without any signal."""
    X = sp.random(1000, 20, density=0.3, random_state=2, format="csr")
    y = np.zeros(1000, dtype=int)
    y[:50] = 1
    result = run_classification_experiment(
        X, y, [1], _min_count_filter, "noise", str(tmp_path / "out")
    )
    assert result["majority_baseline"] == 0.95
    assert result["accuracies_mean"][0] > 0.94
    assert abs(result["balanced_accuracies_mean"][0] - 0.5) < 0.02


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.parent.name)
def test_examples_can_be_imported(path):
    spec = importlib.util.spec_from_file_location(f"example_{path.parent.name}", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
