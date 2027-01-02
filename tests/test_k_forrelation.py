"""k-Forrelation: definition, instances, and the sketched algorithm."""

from __future__ import annotations

import itertools
import math

import jax
import numpy as np
import pytest

from qos.data.generation import k_forrelation_data
from qos.experiments.forrelation_benchmark import run_forrelation_benchmark


@pytest.mark.parametrize("k", [1, 2, 3])
def test_matches_the_defining_sum(k):
    """Phi = N^{-(k+1)/2} sum f_1(x_1) (-1)^{x_1.x_2} f_2(x_2) ... f_k(x_k)."""
    gen = k_forrelation_data(n=2, k=k)
    fs = [np.asarray(f) for f in gen.sample_functions(jax.random.PRNGKey(k))]
    total = 0.0
    for xs in itertools.product(range(4), repeat=k):
        term = math.prod(f[x] for f, x in zip(fs, xs, strict=True))
        term *= math.prod((-1) ** bin(a & b).count("1") for a, b in itertools.pairwise(xs))
        total += term
    assert gen.compute_exact_forrelation(fs) == pytest.approx(total / 4 ** ((k + 1) / 2))


def test_instances_are_far_apart():
    gen = k_forrelation_data(n=8, k=3)
    keys = jax.random.split(jax.random.PRNGKey(0), 20)
    random_phi = [gen.compute_exact_forrelation(gen.sample_functions(k)) for k in keys]
    planted = [gen.compute_exact_forrelation(gen.sample_forrelated_functions(k)) for k in keys]
    assert np.sqrt(np.mean(np.square(random_phi))) == pytest.approx(1 / 16, rel=0.5)
    assert np.mean(planted) == pytest.approx(math.sqrt(2 / math.pi), abs=0.03)


def test_noise_flips_the_stated_fraction():
    key = jax.random.PRNGKey(1)
    clean = k_forrelation_data(10, 2).sample_functions(key)
    noisy = k_forrelation_data(10, 2, noise_level=0.3).sample_functions(key)
    flipped = np.mean([np.mean(np.asarray(a) != np.asarray(b)) for a, b in zip(clean, noisy, strict=True)])
    assert flipped == pytest.approx(0.3, abs=0.04)


def test_sketched_algorithm_converges_as_one_over_m():
    df = run_forrelation_benchmark(
        dim=32, num_trials=2, k_values=[2], num_samples_list=[32_000, 128_000], save=False
    )["dataframe"]
    err = df["qos_error"].to_numpy()
    assert err[1] < 0.01
    assert err[0] / err[1] == pytest.approx(4.0, rel=0.05)


def test_query_scale_and_checks():
    assert k_forrelation_data(10, 4).classical_query_scale() == pytest.approx(1024**0.75)
    with pytest.raises(ValueError, match="expected 2"):
        k_forrelation_data(3, 2).quantum_query_algorithm([np.ones(8)])
    with pytest.raises(ValueError, match="power of 2"):
        run_forrelation_benchmark(dim=12, save=False)
