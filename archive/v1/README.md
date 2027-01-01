# Version 1 material (withdrawn)

Paper drafts, notes, notebooks and results from versions 1.0 to 1.3.4. They are
kept for the record. **Their main claims do not hold. Please do not cite or reuse
them.** What replaces them is in [`docs/theory.md`](../../docs/theory.md).

| Claim in version 1 | What is wrong | Now |
|---|---|---|
| An adaptive oracle needs order `K Q^2` samples instead of `N Q^2` | Impossible on uniform data: about `N ln(1/epsilon)` samples are needed just to find a single `1`. The code used the truth table in place of pilot data. Algorithm 1, run as printed, reached its target error in 0 to 5% of runs, not the stated 95% or more. | Lower bound and fair comparison, `docs/theory.md` section 3 |
| Hierarchical sketching needs order `N Q^(2-1/k)` samples | Splitting the domain cannot beat a single sketch, whatever the allocation. | `qos.theory.partitioned_sketch` |
| A variational warm start needs `K_F` instead of `N` samples | The fit was trained on the exact answer. Given the same data, it did as well as a lookup table. | `qos.theory.walsh_learning` |
| The total variation distance falls as `M^(-1/2)` | The measured slopes were -0.83 to -1.41. For the averaged sketch the exact slope is -1. | `results/figures/channel_error.pdf` |
| Shadow error grows with the sparsity of the test vector | It does not, for a fixed vector. The code also used the stored state to predict. | `qos.theory.interferometric_shadow` |
| Hardware validation at 4 qubits, fidelity 0.991 | The ideal output is uniform, so random bits score 0.987. The 3-qubit result is sound. | `notebooks/hardware_ibm_colab.ipynb` |
| PBMC68k accuracy of 0.978, "improved" over 0.92 in the original paper | Always predicting the larger class scores 0.958. The paper's task is a different one, and the 0.92 had no source. | `notebooks/real_datasets_colab.ipynb` |
| PBMC3k cell-type accuracy of 0.873 | The labels were not cell types but the sign of a principal component of the same data. | Published annotation |
| Lean proofs of the main theorems | There are no Lean files. | |
| The original authors provide no public code | They do, and this repository is derived from it. | [`NOTICE`](../../NOTICE) |

The notebooks and scripts here import names that no longer exist. To run them,
check out commit `58218d3`.
