"""Lemma F.16: predictions from stored snapshots only, at the predicted error."""

from __future__ import annotations

import inspect

import jax
import numpy as np
import pytest

from qos.theory.interferometric_shadow import InterferometricClassicalShadow, shots_for_accuracy


def unit(rng, *shape):
    v = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@pytest.fixture(scope="module")
def shadow_and_state():
    w = unit(np.random.default_rng(0), 8)
    return InterferometricClassicalShadow(w, 3_000, jax.random.PRNGKey(0)).build_shadow(), w


def test_estimates_are_unbiased_with_the_exact_variance(shadow_and_state):
    shadow, w = shadow_and_state
    x = unit(np.random.default_rng(1), 200, 8)
    truth = x @ w.conj()
    shots = shadow.single_shot_estimates(x)
    z = (shots.mean(axis=0) - truth) / np.sqrt(4 / shadow.num_shadows)
    assert np.abs(z.real).max() < 4
    assert np.abs(z.imag).max() < 4
    expected = np.mean([shadow.single_shot_variance(t) for t in truth])
    assert shots.real.var(axis=0).mean() == pytest.approx(expected, rel=0.05)
    expected_imag = np.mean([shadow.single_shot_variance(1j * t) for t in truth])
    assert shots.imag.var(axis=0).mean() == pytest.approx(expected_imag, rel=0.05)


def test_the_sign_is_recovered(shadow_and_state):
    """An ordinary shadow of |w> gives |<w|x>|^2 and cannot tell w from -w."""
    shadow, w = shadow_and_state
    plus, minus, rotated = np.asarray(shadow.predict(np.stack([w, -w, 1j * w])))
    np.testing.assert_allclose(plus, [1, 0], atol=0.15)
    np.testing.assert_allclose(minus, [-1, 0], atol=0.15)
    np.testing.assert_allclose(rotated, [0, 1], atol=0.15)


def test_error_does_not_depend_on_sparsity(shadow_and_state):
    shadow, w = shadow_and_state
    rng = np.random.default_rng(2)
    rms = {}
    for s in (1, 2, 8):
        x = np.zeros((400, 8), dtype=complex)
        for row in x:
            row[rng.choice(8, s, replace=False)] = unit(rng, s)
        err = shadow.single_shot_estimates(x).real - (x @ w.conj()).real
        rms[s] = np.sqrt((err**2).mean())
    assert max(rms.values()) / min(rms.values()) < 1.1


def test_error_falls_as_one_over_root_t():
    w = unit(np.random.default_rng(3), 4)
    x = unit(np.random.default_rng(4), 300, 4)
    truth = (x @ w.conj()).real
    shots = InterferometricClassicalShadow(w, 6_400, jax.random.PRNGKey(5)).build_shadow()
    est = shots.single_shot_estimates(x).real
    rms = [
        np.sqrt(np.mean((est.reshape(-1, t, 300).mean(axis=1) - truth) ** 2)) for t in (100, 400)
    ]
    assert rms[0] / rms[1] == pytest.approx(2.0, rel=0.15)


def test_prediction_needs_nothing_but_the_snapshots(shadow_and_state):
    shadow, _ = shadow_and_state
    x = unit(np.random.default_rng(6), 5, 8)
    assert shadow._weight_state is None
    rebuilt = InterferometricClassicalShadow.from_snapshots(shadow.snapshots)
    np.testing.assert_array_equal(shadow.predict(x), rebuilt.predict(x))
    assert "weight" not in inspect.getsource(InterferometricClassicalShadow.predict)
    with pytest.raises(RuntimeError, match="already measured"):
        rebuilt.build_shadow()


def test_snapshots_are_stabilizer_states(shadow_and_state):
    """Amplitudes of a stabilizer state all have the same size or vanish."""
    shadow, _ = shadow_and_state
    for snap in shadow.snapshots[:50]:
        size = np.abs(snap)
        support = size > 1e-9
        np.testing.assert_allclose(size[support], 1 / np.sqrt(support.sum()), atol=1e-9)


def test_reproducible_and_key_dependent():
    w = np.array([1.0, 1.0])
    a, b, c = (
        InterferometricClassicalShadow(w, 20, jax.random.PRNGKey(s)).build_shadow().snapshots
        for s in (0, 0, 1)
    )
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_median_of_means_meets_the_guarantee():
    shots, batches = shots_for_accuracy(1.0, num_vectors=3, delta=0.5)
    w = unit(np.random.default_rng(7), 2)
    x = unit(np.random.default_rng(8), 3, 2)
    shadow = InterferometricClassicalShadow(w, shots, jax.random.PRNGKey(9)).build_shadow()
    pred = np.asarray(shadow.predict(x, num_batches=batches))
    truth = x @ w.conj()
    assert np.abs(pred - np.stack([truth.real, truth.imag], axis=1)).max() < 1.0


def test_input_checks(shadow_and_state):
    shadow, _ = shadow_and_state
    with pytest.raises(ValueError, match="power of two"):
        InterferometricClassicalShadow(np.ones(3))
    with pytest.raises(ValueError, match="zero"):
        InterferometricClassicalShadow(np.zeros(4))
    with pytest.raises(RuntimeError, match="build_shadow"):
        InterferometricClassicalShadow(np.ones(2)).predict(np.ones(2))
    with pytest.raises(ValueError, match="length 8"):
        shadow.predict(np.ones(4))
    with pytest.raises(ValueError, match="num_batches"):
        shadow.predict(np.ones(8), num_batches=0)
