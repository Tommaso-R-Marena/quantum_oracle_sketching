"""Repeated data behaves like M / R independent samples."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from qos.experiments.non_iid_scaling import (
    fit_non_iid_exponent,
    run_non_iid_scaling_experiment,
)


@pytest.fixture(scope="module")
def sweep():
    return run_non_iid_scaling_experiment(
        32, [1, 4], [25_600, 102_400], 150, jax.random.PRNGKey(0)
    )


def test_exponents(sweep):
    single = fit_non_iid_exponent(sweep)
    assert single["M_exponent"] == pytest.approx(-0.5, abs=0.05)
    assert single["R_exponent"] == pytest.approx(0.5, abs=0.05)
    channel = fit_non_iid_exponent(sweep, "diamond_distance")
    assert channel["M_exponent"] == pytest.approx(-1.0, abs=0.01)
    assert channel["R_exponent"] == pytest.approx(1.0, abs=0.01)


def test_only_m_over_r_matters(sweep):
    same = sweep[sweep["M_per_R"] == 25_600]
    assert len(same) == 2
    assert np.ptp(same["diamond_distance"]) == 0.0
    assert same["error_mean"].max() / same["error_mean"].min() < 1.15


def test_input_checks():
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="multiple"):
        run_non_iid_scaling_experiment(8, [3], [100], 1, key)
    with pytest.raises(ValueError, match="even"):
        run_non_iid_scaling_experiment(7, [1], [100], 1, key)
