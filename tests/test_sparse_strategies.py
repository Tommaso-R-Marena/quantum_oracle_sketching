"""What sparsity buys: the pilot oracle, the restricted source, and the bounds."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qos.core.channel import boolean_diamond_distance, schur_diamond_distance, sketch_channel
from qos.core.oracle_sketch import (
    q_oracle_sketch_boolean,
    q_oracle_sketch_boolean_adaptive,
    q_oracle_sketch_boolean_known_support,
)
from qos.core.sampling import q_oracle_sketch_boolean_importance
from qos.theory.sample_bounds import (
    discovery_lower_bound,
    learning_samples,
    random_sparse_function,
    simulate_strategies,
    sketch_samples,
    strategy_costs,
)

N, K = 64, 4


@pytest.fixture
def sparse():
    return random_sparse_function(N, K, jax.random.PRNGKey(3))


def test_random_sparse_function_has_exact_support(sparse):
    assert sparse.shape == (N,)
    assert int(sparse.sum()) == K


class TestPilotOracle:
    def test_depends_on_the_key(self, sparse):
        """The pilot must really draw data (it once ignored the key)."""
        masks = [
            np.asarray(q_oracle_sketch_boolean_adaptive(sparse, 64, key=jax.random.PRNGKey(s))[2])
            for s in range(5)
        ]
        assert len({m.tobytes() for m in masks}) == 5

    def test_exact_where_seen_and_sketched_elsewhere(self, sparse):
        diag, total, known = q_oracle_sketch_boolean_adaptive(
            sparse, 200, pilot_frac=0.25, key=jax.random.PRNGKey(1)
        )
        assert total == 200
        target = (-1.0) ** np.asarray(sparse)
        rest, _ = q_oracle_sketch_boolean(sparse, 150)
        np.testing.assert_allclose(np.asarray(diag)[known], target[known], atol=1e-12)
        np.testing.assert_allclose(np.asarray(diag)[~known], np.asarray(rest)[~known], atol=1e-12)

    def test_cannot_know_an_unseen_support_point(self):
        """Two functions that differ only at an unseen input get the same pilot result."""
        key = jax.random.PRNGKey(0)
        f = jnp.zeros(N, dtype=jnp.int32)
        d0, _, known = q_oracle_sketch_boolean_adaptive(f, 40, pilot_frac=1.0, key=key)
        unseen = int(np.flatnonzero(~np.asarray(known))[0])
        d1, _, _ = q_oracle_sketch_boolean_adaptive(f.at[unseen].set(1), 40, pilot_frac=1.0, key=key)
        np.testing.assert_array_equal(np.asarray(d0), np.asarray(d1))

    def test_zero_pilot_is_the_uniform_sketch(self, sparse):
        diag, _, known = q_oracle_sketch_boolean_adaptive(sparse, 500, pilot_frac=0.0)
        np.testing.assert_allclose(diag, q_oracle_sketch_boolean(sparse, 500)[0], atol=1e-14)
        assert not known.any()

    def test_learning_samples_give_an_exact_oracle(self, sparse):
        m = learning_samples(N, K, 0.01)
        exact = 0
        for seed in range(30):
            diag, _, _ = q_oracle_sketch_boolean_adaptive(
                sparse, m, pilot_frac=1.0, key=jax.random.PRNGKey(seed)
            )
            exact += np.allclose(diag, (-1.0) ** np.asarray(sparse))
        assert exact >= 28

    def test_rejects_bad_fraction(self, sparse):
        with pytest.raises(ValueError, match="pilot_frac"):
            q_oracle_sketch_boolean_adaptive(sparse, 10, pilot_frac=1.5)


class TestKnownSupport:
    def test_error_is_that_of_a_smaller_domain(self, sparse):
        mask = sparse.astype(bool).at[:12].set(True)
        size = int(mask.sum())
        diag, _ = q_oracle_sketch_boolean_known_support(sparse, mask, 900)
        on = np.asarray(sparse, dtype=bool)
        small, _ = q_oracle_sketch_boolean(jnp.ones(size), 900)
        np.testing.assert_allclose(np.asarray(diag)[on], small[0], atol=1e-12)
        np.testing.assert_allclose(np.asarray(diag)[~on], 1.0, atol=1e-12)

    def test_rejects_a_set_that_misses_support(self, sparse):
        with pytest.raises(ValueError, match="contain"):
            q_oracle_sketch_boolean_known_support(sparse, 1 - sparse, 10)
        with pytest.raises(ValueError, match="empty"):
            q_oracle_sketch_boolean_known_support(sparse, jnp.zeros(N), 10)

    def test_rejection_sampling_from_uniform_data_removes_the_gain(self):
        """Accepting a sample with probability |S|/N reproduces the uniform sketch."""
        f = np.zeros(16)
        f[:3] = 1
        m, size = 480, 4
        uniform = sketch_channel(np.full(16, 1 / 16), np.pi * 16 / m * f, m)
        accepted = m * size // 16
        inside = np.where(np.arange(16) < size, 1 / size, 0.0)
        restricted = sketch_channel(inside, np.pi * size / accepted * f, accepted)
        u = (-1.0) ** f
        assert schur_diamond_distance(restricted, u) == pytest.approx(
            schur_diamond_distance(uniform, u), rel=0.06
        )


class TestBounds:
    def test_query_dependence_is_quadratic(self):
        assert sketch_samples(N, 0.1, 10) == pytest.approx(100 * sketch_samples(N, 0.1), rel=1e-4)

    def test_sketch_samples_reach_the_target(self):
        for support in (1, 7, N):
            assert boolean_diamond_distance(N, support, sketch_samples(N, 0.05)) <= 0.05

    def test_no_strategy_on_uniform_data_goes_below_the_lower_bound(self):
        for support in (1, 16, 1024):
            c = strategy_costs(2**14, support, 0.1)
            assert c.lower_bound <= c.learn
            assert c.lower_bound <= c.uniform
            assert c.known_support_uniform_source == pytest.approx(c.uniform, rel=1e-2)

    def test_lower_bound_is_the_probability_of_never_seeing_the_point(self):
        m = discovery_lower_bound(500, 0.1)
        assert (1 - 1 / 500) ** m <= 0.1 < (1 - 1 / 500) ** (m - 1)

    def test_learning_cost_has_no_query_dependence(self):
        one, many = strategy_costs(N, K, 0.1, 1), strategy_costs(N, K, 0.1, 50)
        assert one.learn == many.learn
        assert many.uniform > 2_000 * one.uniform

    @pytest.mark.parametrize("bad", [0.0, 2.5])
    def test_rejects_bad_epsilon(self, bad):
        with pytest.raises(ValueError, match="epsilon"):
            sketch_samples(N, bad)


def test_simulation_matches_theory():
    rows = {
        (r["strategy"], r["M"]): r
        for r in simulate_strategies(128, 4, [256, 2_048, 65_536], num_trials=600, seed=5)
    }
    # Coupon collector: all four support points seen.
    p_all = (1 - math.exp(-256 / 128)) ** 4
    assert rows["learn", 256]["support_found"] == pytest.approx(p_all, abs=0.06)
    # Learning is exact once the support is found; sketches keep a residual error.
    assert rows["learn", 2_048]["error_mean"] < 1e-12
    assert rows["uniform", 2_048]["error_mean"] > 1.0
    # Long runs: error is the largest of four Gaussians of width pi sqrt(N/M).
    sigma = math.pi * math.sqrt(128 / 65_536)
    assert rows["uniform", 65_536]["error_mean"] == pytest.approx(1.46 * sigma, rel=0.1)
    # A source restricted to the support needs N/K times fewer samples. The
    # factor is the finite-K correction sqrt(1 - 1/K) of the binomial variance.
    assert rows["known_support", 2_048]["error_mean"] == pytest.approx(
        rows["uniform", 65_536]["error_mean"] * math.sqrt(1 - 1 / 4), rel=0.12
    )


def test_importance_sketch_has_the_stated_mean_and_spread():
    """Phase of each input: mean pi f(x), deviation pi sqrt((1 - p) / (M p))."""
    probs = jnp.array([0.4, 0.3, 0.2, 0.1])
    f = jnp.array([1, 0, 1, 1])
    m, runs = 20_000, 400

    def one_run(key):
        idx = jax.random.choice(key, 4, shape=(m,), p=probs)
        return jnp.angle(-q_oracle_sketch_boolean_importance((idx, f[idx]), probs))

    offset = np.asarray(jax.vmap(one_run)(jax.random.split(jax.random.PRNGKey(0), runs)))
    p = np.asarray(probs)
    spread = np.pi * np.sqrt((1 - p) / (m * p))
    for x in (0, 2, 3):
        assert abs(offset[:, x].mean()) < 4 * spread[x] / np.sqrt(runs)
        assert offset[:, x].std() == pytest.approx(spread[x], rel=0.15)
