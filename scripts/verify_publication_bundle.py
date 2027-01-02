# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Check the generated results: files exist, and the numbers support the text.

Exit code 0 if everything holds, 1 with a list of problems otherwise. The value
checks fail if a code change breaks a statement made in the README or the paper.

    PYTHONPATH=src python scripts/verify_publication_bundle.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from common import FIGURES, RAW_DATA, TABLES

FIGURE_NAMES = (
    "channel_error", "sample_complexity", "sparse_strategies", "walsh_learning",
    "shadow_readout", "noise_tradeoff", "symmetric_sketch",
)
CSV_NAMES = (
    "channel_error", "channel_error_tightness", "sample_complexity", "sparse_strategies",
    "sparse_strategy_costs", "walsh_learning", "shadow_readout", "noise_tradeoff",
    "noise_optimum", "noise_threshold", "ibm_qpu_baselines", "symmetric_sketch_error",
    "symmetric_sketch_costs", "symmetric_sketch_grover",
    "symmetric_sketch_memory",
)
TABLE_NAMES = (
    "summary.md", "table_sample_complexity.tex", "table_sparse_costs.tex",
    "table_noise_threshold.tex", "table_symmetric_costs.tex",
    "table_memory.tex",
)


def missing_files() -> list[str]:
    paths = [FIGURES / f"{n}.{ext}" for n in FIGURE_NAMES for ext in ("pdf", "png")]
    paths += [RAW_DATA / f"{n}.csv" for n in CSV_NAMES]
    paths += [TABLES / n for n in TABLE_NAMES]
    return [f"missing or empty: {p.name}" for p in paths if not p.is_file() or not p.stat().st_size]


def log_slope(x: pd.Series, y: pd.Series) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def failed_claims() -> list[str]:
    data = {name: pd.read_csv(RAW_DATA / f"{name}.csv") for name in CSV_NAMES}
    channel, tight = data["channel_error"], data["channel_error_tightness"]
    tail = channel[channel["M"] >= channel["M"].max() / 10]
    complexity = data["sample_complexity"]
    sim = data["sparse_strategies"].pivot(index="M", columns="strategy", values="error_mean")
    costs = data["sparse_strategy_costs"]
    walsh = data["walsh_learning"].set_index(["family", "method", "M"])["exact_rate"].sort_index()
    shadow = data["shadow_readout"]
    device = data["ibm_qpu_baselines"].set_index("n")
    new, new_costs = data["symmetric_sketch_error"], data["symmetric_sketch_costs"]
    grover = data["symmetric_sketch_grover"]
    memory = data["symmetric_sketch_memory"]
    large_k = tight[tight["K"] >= 2]
    claims = {
        "averaged error falls as 1/M":
            abs(log_slope(tail["M"], tail["diamond_exact"]) + 1) < 0.02,
        "single-run error falls as 1/sqrt(M)":
            abs(log_slope(tail["M"], tail["single_run_error_mean"]) + 0.5) < 0.03,
        "exact error lies between the two bounds":
            (channel["diamond_exact"] <= channel["diamond_upper_bound"]).all()
            and (channel["diamond_exact"] >= channel["diamond_lower_bound"] * (1 - 1e-5)).all(),
        "exact / bound follows 1 - 1/K":
            np.allclose(large_k["exact_over_bound"], large_k["one_minus_one_over_K"], atol=2e-3),
        "the bound is never below the exact sample count":
            (complexity["exact_over_bound"] <= 1).all(),
        "the symmetric sketch needs about four times fewer samples":
            (new["original"] / new["symmetric"]).iloc[-1] > 3.98
            and (new_costs["original"] / new_costs["symmetric"]).between(3.9, 4.02).all(),
        "the symmetric sketch is within 1.23 samples per input of the lower bound":
            (new["symmetric"] >= new["lower_bound"]).all()
            and (new_costs["symmetric"] - new_costs["lower_bound"]).between(1, 1.23).all(),
        "no device with a small memory gets far below the symmetric sketch for large N":
            (memory["every_device"] < memory["symmetric"]).all()
            and memory.groupby(["epsilon", "qubits"])["every_device"].is_monotonic_increasing.all()
            and (memory["every_device"] / memory["symmetric"])[memory["log2_N"] == 70].min() > 0.85,
        "subtracting the error removes the bias in Grover search":
            ((grover["corrected"] - grover["ideal"]).abs() < 4 * grover["standard_error"]).all()
            and (grover["ideal"] - grover["plain"]).min() > 10 * grover["standard_error"].min(),
        "remembering the support beats the sketch on uniform data":
            (sim["learn"] <= sim["uniform"] + 0.02).all(),
        "no cost on uniform data is below the lower bound":
            (costs["M_learn"] >= costs["M_lower_bound"]).all()
            and (costs["M_sketch"] >= costs["M_lower_bound"]).all(),
        "the Walsh fit finds parity functions from 64 samples, a lookup does not":
            walsh["three_parities", "walsh_fit", 64] > 0.95
            and walsh["three_parities", "lookup", 64] == 0,
        "the Walsh fit does not help on random functions":
            walsh["random_support", "walsh_fit"].max() < 0.05
            and walsh["random_table", "walsh_fit"].max() < 0.05,
        "the 3-qubit hardware run beats random bits, the 4-qubit one cannot":
            device["fidelity_device"][3] > device["fidelity_random_bits"][3] + 0.4
            and device["p_tvd_random_bits_at_most_device"][4] > 0.05,
        "shadow errors respect 2/sqrt(T)":
            (shadow["rms_error"] <= shadow["bound"]).all(),
    }
    return [f"claim does not hold: {text}" for text, holds in claims.items() if not holds]


def main() -> int:
    problems = missing_files() or failed_claims()
    if problems:
        print("Publication bundle has problems:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    print(f"Publication bundle OK: {len(FIGURE_NAMES)} figures, {len(CSV_NAMES)} CSV files, "
          f"{len(TABLE_NAMES)} tables, and the stated results hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
