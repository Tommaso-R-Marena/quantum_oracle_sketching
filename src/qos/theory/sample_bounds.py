# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Sample counts for sketching a K-sparse Boolean oracle, and a fair simulation.

Three strategies for a function ``f`` on ``N`` inputs with ``K`` ones, all fed
by uniform random samples ``(x, f(x))``:

``uniform``
    Sketch everything (Zhao et al., Theorem D.12).
``learn``
    Remember the support points seen; treat every other input as 0.
``hybrid``
    Learn from a pilot, then sketch the inputs the pilot missed.

and one that needs a stronger data source:

``known_support``
    Samples drawn from a known set of size ``K`` that contains the support.

None of them reduces the ``N`` in the sample count to ``K`` when the data is
uniform: an input that was never sampled cannot be told apart from one with
``f = 0``, which already costs about ``N ln(1/epsilon)`` samples. ``docs/theory.md``,
section 3 has the short proofs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "StrategyCosts",
    "discovery_lower_bound",
    "learning_samples",
    "random_sparse_function",
    "simulate_strategies",
    "sketch_samples",
    "strategy_costs",
]


def _check_error(epsilon: float) -> None:
    if not 0 < epsilon <= 2:
        raise ValueError("epsilon must lie in (0, 2]")


def sketch_samples(size: int, epsilon: float, num_queries: int = 1) -> int:
    """Samples for ``num_queries`` sketched oracle uses with total error ``epsilon``.

    Each use gets a fresh sketch with error ``epsilon / Q``, so Theorem D.12 gives
    ``Q * 2 pi^2 size / (epsilon / Q) = 2 pi^2 size Q^2 / epsilon``.

    Args:
        size: Size of the set the data is drawn from uniformly (``N``, or ``K``
            for a source restricted to a known support).
        epsilon: Total diamond distance.
        num_queries: Number of oracle uses ``Q``.
    """
    _check_error(epsilon)
    return math.ceil(2.0 * math.pi**2 * size * num_queries**2 / epsilon)


def learning_samples(domain: int, support: int, delta: float) -> int:
    """Uniform samples that hit all ``K`` support points with probability ``1 - delta``.

    Union bound: a given point is missed with probability ``(1 - 1/N)^M``, which
    is at most ``exp(-M/N)``, so ``M = N ln(K/delta)`` suffices. The learned
    table then answers any number of queries exactly.
    """
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0, 1)")
    if support == 0:
        return 0
    return math.ceil(domain * math.log(support / delta))


def discovery_lower_bound(domain: int, epsilon: float) -> int:
    """Uniform samples that *any* method needs, already for ``K = 1``.

    With probability ``(1 - 1/N)^M`` the one input with ``f = 1`` is never
    drawn, and the data is then the same as for ``f = 0``. The two ideal oracles
    are perfectly distinguishable, so if both are produced with diamond error at
    most ``epsilon`` then ``(1 - 1/N)^M <= epsilon``. Hence ``M`` is at least
    about ``N ln(1/epsilon)``, whatever the method does with the data.
    """
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie in (0, 1)")
    if domain == 1:
        return 1
    return math.ceil(math.log(epsilon) / math.log1p(-1.0 / domain))


@dataclass(frozen=True)
class StrategyCosts:
    """Sample and memory cost of each strategy for one problem size.

    Attributes:
        domain: ``N``.
        support: ``K``.
        epsilon: Total diamond error over all queries.
        num_queries: ``Q``.
        uniform: Uniform samples for the plain sketch.
        known_support: Samples from the support for the restricted sketch.
        known_support_uniform_source: The same when the samples must be picked
            out of a uniform stream (divide by the acceptance rate ``K/N``).
        learn: Uniform samples to learn the whole support.
        learn_memory_bits: Classical memory for the learned support.
        lower_bound: Uniform samples any method needs.
    """

    domain: int
    support: int
    epsilon: float
    num_queries: int
    uniform: int
    known_support: int
    known_support_uniform_source: int
    learn: int
    learn_memory_bits: int
    lower_bound: int


def strategy_costs(
    domain: int, support: int, epsilon: float, num_queries: int = 1, delta: float | None = None
) -> StrategyCosts:
    """Compare the strategies at total diamond error ``epsilon < 1``.

    ``delta`` is the failure probability of learning. It defaults to
    ``epsilon / 2``, because a failed run costs at most 2 in diamond distance.
    """
    if not 1 <= support <= domain:
        raise ValueError("support must lie between 1 and domain")
    if delta is None:
        delta = epsilon / 2
    known = sketch_samples(support, epsilon, num_queries)
    return StrategyCosts(
        domain=domain,
        support=support,
        epsilon=epsilon,
        num_queries=num_queries,
        uniform=sketch_samples(domain, epsilon, num_queries),
        known_support=known,
        known_support_uniform_source=math.ceil(known * domain / support),
        learn=learning_samples(domain, support, delta),
        learn_memory_bits=support * max(1, math.ceil(math.log2(domain))),
        lower_bound=discovery_lower_bound(domain, epsilon),
    )


def random_sparse_function(domain: int, support: int, key: jax.Array) -> jax.Array:
    """Boolean function with exactly ``support`` ones at random positions."""
    positions = jax.random.choice(key, domain, shape=(support,), replace=False)
    return jnp.zeros((domain,), dtype=jnp.int32).at[positions].set(1)


def _sketch_phases(counts: np.ndarray, domain: int, num_samples: int) -> np.ndarray:
    """Phase on each support point after a uniform sketch with these hit counts."""
    return math.pi * domain * counts / num_samples


def simulate_strategies(
    domain: int,
    support: int,
    sample_counts: Sequence[int],
    num_trials: int = 200,
    pilot_frac: float = 0.5,
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Monte Carlo error of each strategy, from drawn samples only.

    Every trial draws real sample counts from a multinomial distribution; no
    noise is added and no analytic formula is used. The error of a trial is the
    largest phase-factor error over the support,
    ``max_{f(x)=1} |d(x) - (-1)|``, which lies between 0 and 2.

    Args:
        domain: ``N``.
        support: ``K``.
        sample_counts: Values of ``M`` to simulate.
        num_trials: Independent trials per ``M``.
        pilot_frac: Pilot share for the hybrid strategy.
        seed: Seed for NumPy's generator.

    Returns:
        One row per ``(strategy, M)`` with the mean error, its standard error,
        and the fraction of trials in which the whole support was seen (NaN
        for the strategies that do not look for it).
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    # By symmetry the support may sit on the first K inputs; the last category
    # collects every sample that falls outside it.
    cell = np.append(np.full(support, 1.0 / domain), 1.0 - support / domain)

    def hits(m: int) -> np.ndarray:
        return rng.multinomial(m, cell, size=num_trials)[:, :support]

    for m in sample_counts:
        m = int(m)
        pilot = int(pilot_frac * m)
        main = max(m - pilot, 1)
        all_hits, pilot_hits, main_hits = hits(m), hits(pilot), hits(main)
        source_hits = rng.multinomial(m, np.full(support, 1.0 / support), size=num_trials)
        phases = {
            "uniform": _sketch_phases(all_hits, domain, m),
            "learn": np.where(all_hits > 0, math.pi, 0.0),
            "hybrid": np.where(pilot_hits > 0, math.pi, _sketch_phases(main_hits, domain, main)),
            "known_support": _sketch_phases(source_hits, support, m),
        }
        seen = {"learn": all_hits, "hybrid": pilot_hits}
        for name, phase in phases.items():
            err = np.abs(np.exp(1j * phase) + 1.0).max(axis=1)
            rows.append({
                "strategy": name,
                "N": domain,
                "K": support,
                "M": m,
                "error_mean": float(err.mean()),
                "error_sem": float(err.std(ddof=1) / math.sqrt(num_trials)),
                "support_found": float((seen[name] > 0).all(axis=1).mean()) if name in seen else math.nan,
                "trials": num_trials,
            })
    return rows
