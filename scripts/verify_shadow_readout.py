# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Error of the interferometric classical shadow (Lemma F.16 in Zhao et al.).

Measures one weight state ``T`` times, stores the outcomes, and predicts inner
products with test vectors of different sparsity. The error falls as
``1/sqrt(T)`` and does not depend on the sparsity.

    PYTHONPATH=src python scripts/verify_shadow_readout.py
"""

from __future__ import annotations

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, MARKERS, reference_line, save_csv, save_figure, use_style

from qos.theory.interferometric_shadow import InterferometricClassicalShadow

DIM = 16
TOTAL_SHOTS = 6_400
SHOTS = (25, 50, 100, 200, 400, 800, 1_600)
SPARSITIES = (1, 4, 16)
VECTORS = 300


def sparse_units(rng: np.random.Generator, sparsity: int) -> np.ndarray:
    x = np.zeros((VECTORS, DIM), dtype=complex)
    for row in x:
        v = rng.normal(size=sparsity) + 1j * rng.normal(size=sparsity)
        row[rng.choice(DIM, sparsity, replace=False)] = v / np.linalg.norm(v)
    return x


def main() -> None:
    rng = np.random.default_rng(0)
    w = rng.normal(size=DIM) + 1j * rng.normal(size=DIM)
    w /= np.linalg.norm(w)
    shadow = InterferometricClassicalShadow(w, TOTAL_SHOTS, jax.random.PRNGKey(0)).build_shadow()
    rows = []
    for s in SPARSITIES:
        x = sparse_units(rng, s)
        truth = (x @ w.conj()).real
        shots = shadow.single_shot_estimates(x).real
        for t in SHOTS:
            groups = shots.reshape(TOTAL_SHOTS // t, t, VECTORS).mean(axis=1)
            rows.append({"dim": DIM, "sparsity": s, "T": t, "groups": TOTAL_SHOTS // t,
                         "rms_error": float(np.sqrt(np.mean((groups - truth) ** 2))),
                         "bound": 2 / np.sqrt(t)})
    df = pd.DataFrame(rows)
    save_csv(df, "shadow_readout")
    for s, part in df.groupby("sparsity"):
        fit = np.polyfit(np.log(part["T"]), np.log(part["rms_error"]), 1)[0]
        print(f"sparsity {s}: error ~ T^{fit:.3f}")

    use_style()
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    reference_line(ax, SHOTS, 2 / np.sqrt(SHOTS), r"Bound $2/\sqrt{T}$")
    for (s, part), color, marker in zip(df.groupby("sparsity"), COLORS, MARKERS, strict=False):
        ax.plot(part["T"], part["rms_error"], color=color, marker=marker,
                label=f"{s} nonzero {'entry' if s == 1 else 'entries'}")
    ax.set(xscale="log", yscale="log", xlabel="Stored measurements T", ylabel="RMS error of Re⟨w|x⟩")
    ax.set_title(f"Shadow readout, dimension {DIM}")
    ax.legend(loc="lower left")
    save_figure(fig, "shadow_readout")


if __name__ == "__main__":
    main()
