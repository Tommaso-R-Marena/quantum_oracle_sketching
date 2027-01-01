"""Checks of the sweep helpers on small synthetic data."""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("sklearn")
pytest.importorskip("tqdm")

from sklearn.decomposition import TruncatedSVD  # noqa: E402

from qos.experiments.real_datasets.shared import run_pca_experiment  # noqa: E402


def _min_count_filter(X, threshold):
    mask = np.asarray((X != 0).sum(axis=0)).ravel() >= threshold
    return X[:, mask], {}


def test_pca_sweep_keeps_sparse_data_sparse(tmp_path, monkeypatch):
    X = sp.random(300, 80, density=0.1, random_state=0, format="csr")
    thresholds = [1, 30]
    expected = []
    for threshold in thresholds:
        dense = _min_count_filter(X, threshold)[0].toarray()
        svd = TruncatedSVD(n_components=2, random_state=42).fit(dense)
        expected.append(svd.explained_variance_ratio_.sum())

    def refuse(self, *args, **kwargs):
        raise AssertionError("the sweep made a dense copy")

    monkeypatch.setattr(type(X), "toarray", refuse)
    result = run_pca_experiment(
        X, None, thresholds, _min_count_filter, "synthetic", str(tmp_path / "out")
    )
    assert result["thresholds"] == thresholds
    np.testing.assert_allclose(result["variance_recovered"], expected, rtol=1e-8)
