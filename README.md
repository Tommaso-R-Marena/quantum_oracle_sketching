# Quantum Oracle Sketching

[![CI](https://github.com/Tommaso-R-Marena/quantum_oracle_sketching/actions/workflows/ci.yml/badge.svg)](https://github.com/Tommaso-R-Marena/quantum_oracle_sketching/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tommaso-R-Marena/quantum_oracle_sketching/blob/main/notebooks/02_results_walkthrough.ipynb)

Quantum oracle sketching loads classical data into a quantum algorithm one random
sample at a time, without storing the data set. It was introduced by Zhao, Zlokapa,
Neven, Babbush, Preskill, McClean and Huang in
[*Exponential quantum advantage in processing massive classical data*](https://arxiv.org/abs/2604.07639).

This repository started as a fork of
[their code](https://github.com/haimengzhao/quantum-oracle-sketching) and has been
changed substantially. It is packaged as a Python library (`qos`) on JAX. It adds an exact error analysis, a
variant of the sketch that needs up to four times fewer samples, a proof that small memories
cannot do better, with the main parts checked in Lean, a study of what sparsity buys, a working shadow readout, and a noise analysis. It is independent
work and has not been reviewed or endorsed by the original authors.

> **Version 2 withdraws the main claims of version 1** (the `N/K`, `Q^(1/k)` and
> `N/K_F` sample savings). They do not hold.
> [`archive/v1`](archive/v1/README.md) explains why, claim by claim.

## Results

The task: a function `f` on `N` inputs has `K` ones, samples `(x, f(x))` arrive at
random, and we want the phase oracle `(-1)^f`. Errors are diamond distances.

| Question | Answer |
|---|---|
| How accurate is the sketch? | There is an exact formula. For large `M` and `K >= 2` the error is `(1 - 1/K) · 2π²N/M`. |
| Can the bound of Zhao et al. (Theorem D.12) be improved? | Not for their sketch: the exact error approaches the bound as `K` grows. At `N = 2^20`, `K = N/2` and error 0.1 it needs 97.5% of the bound. |
| Is there a better sketch? | Yes. Rotate for both labels, in opposite directions. This needs about `π²/(2ε)` samples per input instead of `2π²/ε`. |
| Can that be improved further? | By at most 1.23 samples per input (for errors up to about 1.2), for protocols that act only on the sampled input. |
| Can a device that stores samples do better? | Not with a small memory. For a fixed error and `o(N)` qubits, classical bits included, the same limit holds as `N` grows. The bound needs a very large `N` to be useful. With about `N` bits a device does better. |
| Does it work for noisy or real-valued data? | Yes. The phase `exp(iΦ·E[w\|x])` can be built from noisy samples `(x, w)`, and the noise costs no extra samples. |
| Can the remaining error be removed? | From estimates, yes. The new sketch is exactly a mixture of the perfect oracle and a measurement, so its effect can be subtracted without knowing `f`. |
| Does it take fewer samples if `f` is sparse? | Not on uniform data. Any method needs about `N ln(1/ε)` samples, even for `K = 1`. |
| What helps when `f` is sparse? | Remembering the ones. About `N ln(K/δ)` samples and `K log₂N` bits give an exact oracle for any number of uses. |
| Does splitting the domain help? | No, for any split and any allocation of samples. |
| Does structure help? | Yes, if it is really there. Functions of three parities on 8 bits are learned from about 48 samples, against about 2,000 for a lookup table. The method is standard. |
| How well does the shadow readout work? | Error at most `2/√T` after `T` measurements, whatever the sparsity of the test vector. |
| How much noise is tolerable? | About `ε²/(16π²N)` per sample, or `6e-8` for `N = 1024` and `ε = 0.1`. That calls for error correction. |

![Error of the sketched oracle against the number of samples, and the ratio of the exact error to the bound](results/figures/channel_error.png)

![Error of both sketches with the lower bound, and a Grover search with and without the correction](results/figures/symmetric_sketch.png)

These results are not in the original paper. The proofs are in
[`docs/theory.md`](docs/theory.md). They are tested numerically but not peer reviewed.
The main theorems about the new sketch are also [checked in Lean 4](lean/README.md); of the
memory bound, only the second half is. The new sketch rests on a fact about Poisson distributed gates
found by [Granet and Dreyer](https://arxiv.org/abs/2308.03694).

## Install

```bash
git clone https://github.com/Tommaso-R-Marena/quantum_oracle_sketching.git
cd quantum_oracle_sketching
pip install -e ".[dev,noise,kernel]"
```

Add `singlecell,datasets` for the real-data experiments and `hardware` for IBM devices.

## Use

```python
import jax
import jax.numpy as jnp
from qos.core.oracle_sketch import q_oracle_sketch_boolean
from qos.core.channel import boolean_diamond_distance, samples_for_diamond_error

f = jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (1024,)).astype(jnp.int32)

# The sketched phase oracle, averaged over the data
diag, num_samples = q_oracle_sketch_boolean(f, 200_000)

# Its exact error, and the samples needed for error 0.1
K = int(f.sum())
print(boolean_diamond_distance(1024, K, num_samples))
print(samples_for_diamond_error(1024, K, 0.1))
```

Predict signed overlaps with a stored state, from measurements alone:

```python
from qos.theory import InterferometricClassicalShadow

w = jnp.array([0.5, -0.5, 0.5, 0.5])
shadow = InterferometricClassicalShadow(w, num_shadows=2000).build_shadow()
print(shadow.predict(jnp.eye(4))[:, 0])  # close to w
```

## Notebooks

| Notebook | Content | Time on a CPU |
|---|---|---|
| [`01_qos_quickstart`](notebooks/01_qos_quickstart.ipynb) | State and oracle sketching, amplitude amplification | under 1 min |
| [`02_results_walkthrough`](notebooks/02_results_walkthrough.ipynb) | Every result in the table above, checked in a few lines | under 1 min |
| [`00_publication_figures`](notebooks/00_publication_figures.ipynb) | All figures and tables | 1 min |
| [`hardware_ibm_colab`](notebooks/hardware_ibm_colab.ipynb) | Simulation, optional run on an IBM device, recorded run | under 1 min |
| [`real_datasets_colab`](notebooks/real_datasets_colab.ipynb) | Accuracy against machine size on six data sets | minutes (fast mode) to hours |

Copies with their outputs are in `results/notebooks_executed/`.

## Reproduce

```bash
pytest tests -n auto                                   # tests, about two minutes
python scripts/generate_all_figures.py                 # CSV files, figures, tables
PYTHONPATH=src python scripts/verify_publication_bundle.py  # the results still support the text
python scripts/run_notebooks_headless.py --jobs 2      # notebooks
```

[`results/tables/summary.md`](results/tables/summary.md) lists the main numbers and
the CSV file behind each. CI runs all four steps.

## Hardware run

Two circuits ran on `ibm_marrakesh` in May 2026, with 300 shots each (job
`d8dscqnd0j8c73f4njqg`, [raw record](results/raw_data/ibm_qpu_run.json)).

| Qubits | Fidelity, device | Perfect device | Random bits | Reading |
|---|---|---|---|---|
| 3 | 0.983 | 0.997 | 0.497 | The oracle worked |
| 4 | 0.991 | 0.987 | 0.987 | No information: the ideal output is uniform |

The circuits used the averaged diagonal scaled to unit size, so they test a small
phase oracle, not sketching itself. The notebook contains a better test that has not
yet run on a device.

## Real data

The data-set experiments train a classical ridge classifier on fewer and fewer
features and compute, from formulas in the paper, how many logical qubits the
quantum method would need. They do not simulate the quantum algorithm. The tasks and
the way features are dropped differ from the paper, so the accuracies cannot be
compared with it. The notebook lists the differences.

## Layout

```
src/qos/core/         state and oracle sketches, exact channel, symmetric sketch, memory bound
src/qos/qsvt/         quantum singular value transformation
src/qos/primitives/   amplitude amplification, noise model
src/qos/theory/       sample bounds, partitioning, learning, shadow readout
src/qos/experiments/  benchmarks and data-set loaders
scripts/              figures, tables, checks
docs/theory.md        statements and proofs
lean/                 machine-checked proofs for the symmetric sketch
paper/                draft manuscript
archive/v1/           withdrawn version 1 material
```

## Cite

Cite the original paper for the method:

```bibtex
@article{zhao2026exponential,
  title   = {Exponential quantum advantage in processing massive classical data},
  author  = {Zhao, Haimeng and Zlokapa, Alexander and Neven, Hartmut and Babbush, Ryan
             and Preskill, John and McClean, Jarrod R. and Huang, Hsin-Yuan},
  journal = {arXiv:2604.07639},
  year    = {2026}
}
```

For the additions in this repository, use [`CITATION.cff`](CITATION.cff).

## License

Apache License 2.0, as the original code. [`NOTICE`](NOTICE) lists which files are
derived from it and which are new.
