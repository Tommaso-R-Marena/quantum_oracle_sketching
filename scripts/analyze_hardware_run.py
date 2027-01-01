# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""What the recorded IBM run does and does not show.

``results/raw_data/ibm_qpu_run.json`` holds the counts of two circuits run on
``ibm_marrakesh`` in May 2026. This script rebuilds the ideal output of each
circuit and puts the measured agreement next to two references:

* a perfect device with the same number of shots,
* a device that returns uniformly random bits.

A circuit is informative only if the two references are far apart.

    PYTHONPATH=src python scripts/analyze_hardware_run.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from common import RAW_DATA, save_csv

from qos.core.channel import total_variation, walsh_hadamard
from qos.core.oracle_sketch import q_oracle_sketch_boolean

SEED, NUM_SAMPLES = 42, 1_024  # settings of the recorded run
REPEATS = 20_000


def classical_fidelity(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Squared Bhattacharyya coefficient, as in the recorded run."""
    return np.sum(np.sqrt(p * q), axis=-1) ** 2


def ideal_distribution(num_qubits: int) -> np.ndarray:
    """Output of the circuit ``H^n D H^n |0>`` that was submitted."""
    dim = 2**num_qubits
    truth = np.random.default_rng(SEED).integers(0, 2, size=dim)
    diag = np.asarray(q_oracle_sketch_boolean(truth, NUM_SAMPLES)[0])
    probs = np.abs(walsh_hadamard(diag / np.abs(diag)) / dim) ** 2
    return probs / probs.sum()


def main() -> None:
    record = json.loads((RAW_DATA / "ibm_qpu_run.json").read_text(encoding="utf-8"))
    shots = record["shots"]
    rng = np.random.default_rng(0)
    rows = []
    for key, result in record["results"].items():
        n = int(key)
        ideal = ideal_distribution(n)
        measured = np.zeros(2**n)
        for bits, count in result["counts"].items():
            measured[int(bits, 2)] = count / shots
        assert abs(total_variation(measured, ideal) - result["tvd_vs_ideal"]) < 1e-3
        row: dict[str, float] = {"n": n, "shots": shots}
        row["tvd_device"] = total_variation(measured, ideal)
        row["fidelity_device"] = float(classical_fidelity(measured, ideal))
        for name, source in (("perfect", ideal), ("random_bits", np.full(2**n, 2.0**-n))):
            draws = rng.multinomial(shots, source, size=REPEATS) / shots
            tvds = 0.5 * np.abs(draws - ideal).sum(axis=1)
            row[f"tvd_{name}"] = tvds.mean()
            row[f"fidelity_{name}"] = classical_fidelity(draws, ideal).mean()
            row[f"p_tvd_{name}_at_most_device"] = float(np.mean(tvds <= row["tvd_device"]))
            row[f"p_tvd_{name}_at_least_device"] = float(np.mean(tvds >= row["tvd_device"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    save_csv(df, "ibm_qpu_baselines")
    print(df.T.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
