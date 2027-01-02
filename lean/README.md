# Machine-checked proofs for the symmetric sketch

Lean 4 proofs of the main results in Sections 7 and 8 of [`docs/theory.md`](../docs/theory.md),
and of part of Section 9.
Lean checks every step, so you only have to trust the definitions and the statements
below, not the proofs.

## Build

Install [elan](https://github.com/leanprover/elan), then run this in the folder `lean`:

```bash
lake exe cache get      # download a compiled Mathlib
lake build
lake env lean Check.lean
```

The last command lists the axioms behind each theorem. Only Lean's three standard ones
appear: `propext`, `Classical.choice` and `Quot.sound`. CI runs the same check.

## What is proved

`X` is the set of inputs and `N` its size. A `Protocol` is address-local, and
`Protocol.rate` is its mean number of samples per input. `DiamondLE Φ Ψ ε` says that no
test on any input state, with any finite reference system, tells `Φ` and `Ψ` apart by
more than `ε / 2` in probability.

| Theorem | Statement | In the notes |
|---|---|---|
| `Protocol.output_apply` | The averaged channel of a protocol multiplies each matrix entry by an overlap of ancilla vectors | Theorem 4 (a) |
| `flow_bound` | Speed limit: a vector can only turn if it gets shorter | Theorem 4 (b) |
| `half_difference_bound` | The vectors for the two labels cannot point apart and stay long | Theorem 4 (c) |
| `Protocol.error_ge` | `(1 - 1/N)(1 - exp(-π²/(4(L+1)))) ≤ ε/2` for every address-local protocol | Theorem 4 |
| `Protocol.rate_ge` | The same bound, solved for the number of samples: at least `π²/(4ℓ) - 1` | Theorem 4 |
| `symmetricSketch_output` | The symmetric sketch is exactly `c · oracle + (1 - c) · measurement` | Proposition 3 |
| `exists_protocol_sharp` | It reaches error `ε` with exactly `π²/(4ℓ) + ℓ/4` samples per input | Sample count |
| `exists_protocol` | `π²/(2ε) + ε/8` samples per input are enough | Sample count |
| `oracle_eq_of_sketch` | The oracle is a fixed combination of the sketch and the measurement | Subtraction |
| `sketch_algorithm` | With `Q` queries, acceptance probabilities change by at most `1 - c^Q` | Many queries |
| `windows_le` | The factors of successive queries multiply, even if the ancilla is kept | Proposition 5, main step |
| `realSketch_output` | For noisy real-valued data the sketch is exactly `c · phase gate + (1 - c) · measurement` | Proposition 6 |
| `realSketch_error` | Its error is at most `2 (1 - c)`, for all values and all noise | Proposition 6 |
| `Protocol.phase_signal_le` | The bound of Theorem 4 (c) for phases `±Φ` with `Φ ≤ π/2` | Lower bound in Section 8 |
| `meanRun_bound` | Speed limit for batches that contain an input with probability `p` | Theorem 7 (d) |
| `memory_bound` | Mean fidelity at most `exp(-π²/(4(L+1))) + 2κ`, **given** the closeness of batches with and without `x` | Theorem 7 (d) to (f) |

Here `δ = (ε/2)/(1 - 1/N)` and `ℓ = log (1/(1 - δ))`.

## What is not proved here

- A general channel that does nothing away from the sampled input can be written so that
  only its first Kraus operator acts there. The definition of `Gate` and `sample`
  builds this in. The short argument is in the notes, Theorem 4 (a).
- The rest of Proposition 5, and the sample counts for subtracting the error over many
  queries.
- That the diamond error of the symmetric sketch is not smaller than stated. Only the
  upper bound is proved in Lean.
- That a small memory implies the hypotheses `hδ` and `he` of `memory_bound`. This is the
  information-theoretic half of Theorem 7, steps (a) and (b) and Uhlmann's theorem in (c). It is
  proved in the notes and checked numerically in `tests/test_memory_bound.py`. So Lean does not
  prove Theorem 7 as a whole.
- In Section 8: the exact sample count and the average over the signs in the lower bound.
  That random turns by `±β` have the mean phase used in `scalarGate` is `meanPhase_eq`.
