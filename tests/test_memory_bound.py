"""Devices with memory: every step of Theorem 7, checked exactly on small random devices."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm

from qos.core.memory_bound import memory_fidelity_limit, memory_kappa, memory_rate_lower_bound
from qos.core.symmetric_sketch import address_local_limit, rate_for_error, success_probability

N, D, BATCHES = 3, 6, 2  # three addresses, one memory qubit, two batches
SUBSETS = [a for r in range(N + 1) for a in itertools.combinations(range(N), r)]
FUNCTIONS = list(itertools.product((0, 1), repeat=N))
EYE = np.eye(N)
TOL = 1e-6  # distances are square roots of rounding errors


class Device:
    """A random channel per batch, for each set of sampled addresses and their labels."""

    def __init__(self, seed: int, stores: bool, strength: float, p: float, angle: float):
        self.rng, self.p = np.random.default_rng(seed), p
        self.kraus = {(j, a, g): self._kraus(a, g, stores, strength, angle)
                      for j in range(BATCHES) for a in SUBSETS
                      for g in itertools.product((0, 1), repeat=len(a))}

    def _kraus(self, addresses, labels, stores, strength, angle):
        phase = np.ones(N, complex)
        for x, label in zip(addresses, labels, strict=True):
            phase[x] = np.exp(1j * angle * (1 - 2 * label))
        gate = np.kron(np.diag(phase), np.eye(2))
        if stores and sum(labels) % 2:  # write the parity of the labels to the memory
            gate = gate @ np.kron(EYE, [[0, 1], [1, 0]])
        out = []
        for weight in self.rng.dirichlet([1, 1]):
            h = self.rng.normal(size=(D, D)) + 1j * self.rng.normal(size=(D, D))
            out.append(math.sqrt(weight) * expm(0.5j * strength * (h + h.conj().T)) @ gate)
        return out

    def given(self, j, f, x, seen):
        """Kraus operators of batch ``j`` if the address ``x`` is (not) in it."""
        out = []
        for a in SUBSETS:
            if (x in a) == seen:
                q = math.prod(self.p if z in a else 1 - self.p for z in range(N) if z != x)
                out += [math.sqrt(q) * k for k in self.kraus[j, a, tuple(f[z] for z in a)]]
        return out


def extend(kraus, state):
    """Apply a channel to a purified state; the environment (columns) grows."""
    return np.concatenate([np.kron(EYE, k) @ state for k in kraus], axis=1)


def root(rho):
    w, v = np.linalg.eigh(rho)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def bures(a, b):
    overlap = np.linalg.svd(a.conj().T @ b, compute_uv=False).sum()
    return math.sqrt(max(0.0, 2 - 2 * overlap))


def amplitude(f, state):
    """Overlap with the ideal output; the memory qubit joins the environment."""
    return sum((1 - 2 * f[z]) * N**-0.5 * state[z * D + 2 * z : z * D + 2 * z + 2]
               for z in range(N))


START = np.zeros((N * D, 1), complex)
START[[x * D + 2 * x for x in range(N)]] = N**-0.5


@pytest.mark.parametrize(("seed", "stores", "strength", "p", "angle"), [
    (0, False, 0.0, 0.12, 0.9), (1, True, 0.05, 0.12, 1.4), (2, True, 0.4, 0.03, 1.4),
])
def test_every_step_of_the_proof(seed, stores, strength, p, angle):
    dev = Device(seed, stores, strength, p, angle)
    # square roots of the states after each batch, and how far a batch with/without x ends
    states, gap = {}, {}
    for f in FUNCTIONS:
        states[f] = [root(START @ START.conj().T)]
        for j in range(BATCHES):
            parts = [extend(dev.given(j, f, 0, s), states[f][-1]) for s in (False, True)]
            rho = (1 - p) * parts[0] @ parts[0].conj().T + p * parts[1] @ parts[1].conj().T
            states[f].append(root(rho))
        for x, j in itertools.product(range(N), range(BATCHES)):
            gap[f, x, j] = [bures(extend(dev.given(j, f, x, s), states[f][j]), states[f][j + 1])
                            for s in (False, True)]
        # (a) a small memory cannot tell which addresses were in the batch
        for j in range(BATCHES):
            info = sum((1 - p) * gap[f, x, j][0] ** 2 + p * gap[f, x, j][1] ** 2 for x in range(N))
            assert info <= 2 * math.log(D)
    fidelity = {f: np.linalg.norm(amplitude(f, states[f][-1])) ** 2 for f in FUNCTIONS}
    mu = BATCHES * p / (1 - 4 * p)
    beta = math.sqrt(address_local_limit(mu))
    total = kappa = 0.0
    for f, x in itertools.product(FUNCTIONS, range(N)):
        both = [f[:x] + (b,) + f[x + 1 :] for b in (0, 1)]
        ref = [START]  # the run that never sees x
        for j in range(BATCHES):
            ref.append(extend(dev.given(j, f, x, False), ref[-1]))
        share, mean, jumps, drift = [0.0, 0.0], [0, 0], 0.0, 0.0
        for b, g in enumerate(both):
            far = [sum(gap[g, x, i][0] for i in range(j)) for j in range(BATCHES + 1)]
            fix = []
            for j in range(BATCHES):
                # (b) the reference stays close to the real state
                assert bures(ref[j], states[g][j]) <= far[j] + TOL
                seen = extend(dev.given(j, g, x, True), ref[j])
                u, _, v = np.linalg.svd(seen.conj().T @ ref[j + 1])
                fix.append(u @ v)  # Uhlmann: a unitary on the environment
                jump = np.linalg.norm(seen @ fix[j] - ref[j + 1])
                assert jump <= far[j] + gap[g, x, j][1] + far[j + 1] + TOL
                jumps += p * jump / 2
            drift += far[-1] / 2
            check = 0.0
            for history in itertools.product((False, True), repeat=BATCHES):
                weight, state = 1.0, START
                for j, s in enumerate(history):
                    weight *= p if s else 1 - p
                    state = extend(dev.given(j, g, x, s), state)
                    if s:
                        state = state @ fix[j]
                c = amplitude(g, state)
                part = state[x * D + 2 * x : x * D + 2 * x + 2]
                share[b] += weight * (1 - 2 * b) * N**-0.5 * np.vdot(c, part).real
                check += weight * np.linalg.norm(c) ** 2
                mean[b] = mean[b] + weight * state
            assert check == pytest.approx(fidelity[g])  # the corrections change nothing real
        # (c) the speed limit
        half = math.sqrt(N) * np.linalg.norm((mean[0] - mean[1])[x * D : (x + 1) * D]) / 2
        assert half <= beta + TOL
        # (d) the share of one address
        rest = np.linalg.norm(amplitude(both[0], ref[-1]) + amplitude(both[1], ref[-1])) / 2
        assert sum(share) / 2 <= (rest * beta + jumps + 1 / N) / N + TOL
        total += sum(share) / 2
        kappa += (jumps + drift + 2 / N) / N / len(FUNCTIONS)
    average = np.mean(list(fidelity.values()))
    assert average * len(FUNCTIONS) == pytest.approx(total)
    assert average <= beta**2 + 2 * kappa


def test_limit_is_the_address_local_one_for_large_domains():
    for rate in (3.0, 20.0):
        assert memory_fidelity_limit(rate, 1e60, 100) == pytest.approx(
            address_local_limit(rate), abs=1e-4)
    for eps in (0.5, 0.1):
        bound = memory_rate_lower_bound(eps, 1e60, 100)
        assert 1 < rate_for_error(eps) - bound < 1.1


@pytest.mark.parametrize("rate", [3.0, 8.0, 50.0])
@pytest.mark.parametrize("domain", [2.0**20, 2.0**50, 2.0**80])
def test_sketch_obeys_the_limit(rate, domain):
    assert success_probability(rate) <= memory_fidelity_limit(rate, domain, math.log2(domain))


def test_large_memories_do_better():
    """Storing the labels beats the limit for small memories, so a limit on memory is needed."""
    rate, domain = 5.0, 2.0**60
    missing = math.exp(-rate)
    stored = (1 - missing) ** 2 * (1 - 1 / domain) + 1 / domain
    assert stored > 0.98 > 0.67 > memory_fidelity_limit(rate, domain, 100)
    assert memory_fidelity_limit(rate, domain, domain) == 1


def test_monotone_in_memory_and_domain():
    bounds = [memory_rate_lower_bound(0.5, 2.0**50, q) for q in (1e2, 1e4, 1e6)]
    assert bounds[0] > bounds[1] > bounds[2] > 0
    assert memory_kappa(5, 2.0**50, 100, 100) < memory_kappa(5, 2.0**40, 100, 100)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="positive"):
        memory_kappa(0, 10, 1, 1)
    with pytest.raises(ValueError, match="epsilon"):
        memory_rate_lower_bound(2, 10, 1)
