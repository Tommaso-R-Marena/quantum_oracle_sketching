# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""More samples help the sketch but add noise: where is the best trade-off?

Each sample costs one gate. If every such gate is followed by depolarizing noise
of strength ``p``, the error bound is ``2 pi^2 N / M`` from sketching plus about
``2 p M`` from noise. The best ``M`` is near ``pi sqrt(N / p)``.

    PYTHONPATH=src python scripts/verify_noise_tradeoff.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLORS, INK, RAMP, reference_line, save_csv, save_figure, use_style

from qos.primitives.noise_model import noise_threshold, noisy_sketch_bound, optimal_sample_count

N = 64
NOISE = (1e-10, 1e-8, 1e-6, 1e-4)
EPSILON = 0.1
LOG_N = range(2, 21, 2)


def main() -> None:
    rows = []
    for m in np.unique(np.geomspace(1e3, 1e9, 61).astype(np.int64)):
        rows += [{"N": N, "noise_per_sample": p, "M": int(m),
                  "error_bound": noisy_sketch_bound(N, int(m), p)} for p in NOISE]
    df = pd.DataFrame(rows)
    save_csv(df, "noise_tradeoff")
    best = []
    for p in NOISE:
        m, error = optimal_sample_count(N, p)
        best.append({"N": N, "noise_per_sample": p, "M_best": m, "error_bound": error})
    save_csv(pd.DataFrame(best), "noise_optimum")
    limits = pd.DataFrame([
        {"N": 2**n, "epsilon": EPSILON, "noise_threshold": noise_threshold(2**n, EPSILON)}
        for n in LOG_N
    ])
    save_csv(limits, "noise_threshold")

    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for p, color in zip(NOISE, reversed(RAMP), strict=True):
        part = df[df["noise_per_sample"] == p]
        left.plot(part["M"], part["error_bound"], color=color,
                  label=rf"$p = 10^{{{round(np.log10(p))}}}$")
    points = pd.DataFrame(best)
    points = points[points["M_best"] > 0]
    left.plot(points["M_best"], points["error_bound"], marker="o", linestyle="", color=INK,
              label="Best M")
    left.set(xscale="log", yscale="log", xlabel="Samples M", ylabel="Bound on the error",
             ylim=(3e-4, 3))
    left.set_title(f"Noise per sample p, N = {N}")
    left.legend(loc="lower left", fontsize=7.5)

    reference_line(right, limits["N"], EPSILON**2 / (16 * np.pi**2 * limits["N"]),
                   r"$\epsilon^2/(16\pi^2N)$")
    right.plot(limits["N"], limits["noise_threshold"], color=COLORS[0], marker="o",
               label="Largest noise allowed")
    right.set(xscale="log", yscale="log", xlabel="Domain size N", ylabel="Noise per sample p")
    right.set_title(f"Noise allowed for error {EPSILON}")
    right.legend(loc="lower left")
    fig.tight_layout(w_pad=2)
    save_figure(fig, "noise_tradeoff")


if __name__ == "__main__":
    main()
