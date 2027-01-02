# Theory notes

What this repository adds to quantum oracle sketching (Zhao et al.,
[arXiv:2604.07639](https://arxiv.org/abs/2604.07639)), with proofs. Theorem
numbers with a letter (D.12, D.14, F.16) refer to that paper.

| Section | Result | Code |
|---|---|---|
| 1 | The averaged sketch is an explicit channel | `qos.core.channel.sketch_channel` |
| 2 | Its exact diamond error; the constant in Theorem D.12 is optimal | `boolean_diamond_distance` |
| 3 | What sparsity does and does not buy | `qos.theory.sample_bounds`, `partitioned_sketch` |
| 4 | Learning a structured function instead of sketching it | `qos.theory.walsh_learning` |
| 5 | Readout with an interferometric shadow: exact variance | `qos.theory.interferometric_shadow` |
| 6 | Noise: best sample count and threshold | `qos.primitives.noise_model` |

Sections 1, 2 and 6 and the exact variance in Section 5 were derived here. The
arguments are short and use standard tools. They have been checked numerically
(see `tests/`), but not peer reviewed.

**Setting.** `f: {0..N-1} -> {0,1}` has `K` ones. A sample is a pair `(x, f(x))`
with `x ~ p`. The sketch applies `exp(i t f(x)/M) |x><x| + (rest)` for each of `M`
samples and aims at `U = sum_x exp(i t p(x) f(x)) |x><x|`. For uniform `p = 1/N`
and `t = pi N` the target is the phase oracle `(-1)^f`, and each sample rotates
its own basis state by `theta = pi N / M`. Errors are diamond norms without the
factor 1/2, as in the original paper, so they lie in `[0, 2]`.

---

## 1. The averaged sketch is an explicit channel

In one run, input `x` picks up the phase `theta_x m_x`, where `m_x` counts how
often `x` was sampled. Averaged over the data, the sketch acts as
`rho -> C o rho` (entrywise product) with

    C[x,x] = 1,    C[x,y] = (1 + a_x + conj(a_y))^M  for x != y,
    a_x = p_x (exp(i theta_x) - 1).

*Proof.* The samples are independent, so `C[x,y]` is the `M`-th power of the
one-sample average of `exp(i theta_x 1[z=x] - i theta_y 1[z=y])`, which is
`1 - p_x - p_y + p_x exp(i theta_x) + p_y exp(-i theta_y)`. ∎

For the phase oracle with uniform data there are only three values:

    1                                        x, y both with f = 0
    b = (1 + (exp(i theta) - 1)/N)^M         f(x) = 1, f(y) = 0
    c = (1 - (4/N) sin^2(theta/2))^M         f(x) = f(y) = 1, x != y

Two different error scales follow. In a *single run* the phase fluctuates by
about `pi sqrt(N/M)`, so the error falls as `M^(-1/2)` (Lemma D.11). The
*averaged* channel, which is what an algorithm with fresh data experiences, has
an error of order `N/M` (Theorem D.12).

## 2. Exact diamond error

**Lemma 1.** Let `D` be Hermitian and `Phi(rho) = D o rho`. Then

    ||Phi||_diamond = max_w || sqrt(w) D sqrt(w) ||_1,

where `w` runs over probability vectors and `sqrt(w)` is the diagonal matrix with
entries `sqrt(w_x)`. The right-hand side is concave in `w`.

*Proof.* `Phi` preserves Hermiticity, so the maximum is attained at a pure state
of system and ancilla, `|psi> = sum_x sqrt(w_x) |x>|phi_x>`. Then
`(Phi ⊗ id)(psi) = W sqrt(w) D sqrt(w) W^*` with the isometry
`W|x> = |x>|phi_x>`, and isometries preserve the trace norm. Any choice of
`phi_x` gives the same value, so no ancilla is needed. For concavity, take
`w = s w' + (1-s) w''` and use an ancilla qubit as a flag,
`sqrt(s)|psi'>|0> + sqrt(1-s)|psi''>|1>`. It has system weights `w`, so its value is
`g(w)`. Dephasing the flag commutes with `Phi` and cannot increase the trace norm,
and leaves `s g(w') + (1-s) g(w'')`. ∎

**Proposition 2.** For uniform data and `1 <= K <= N`, let
`gamma = (1 - 1/K)(1 - c)`. The diamond distance between the averaged sketch and
the phase oracle is

    d = max_{0<=q<=1}  gamma q + sqrt( gamma^2 q^2 + 4 |1+b|^2 q (1-q) ),

with `q = 1` forced when `K = N`. In particular:

1. `2 gamma <= d <= 2 pi^2 N / M`.
2. If `gamma >= |1+b|`, or if `K = N`, then `d = 2 (1 - 1/K)(1 - c)` exactly.
3. For fixed `N`, as `M` grows, `d · M / (2 pi^2 N)` tends to `1 - 1/K` for
   `K >= 2`, and to `(1 - 1/N)/4` for `K = 1`.

*Proof.* Multiply row and column `x` by `(-1)^f(x)`, which changes no trace norm.
The difference between sketch and target becomes a matrix `D` that is `0` on the
diagonal and where both inputs have `f = 0`, `-(1-c)` between two different inputs
with `f = 1`, and `-(1+b)` or its conjugate between the two groups. `D` does not
change when inputs are permuted inside a group. By concavity the best `w` is
constant on each group: total weight `q` on the support and `1-q` off it.

Split the space into the two uniform vectors and their complements. On the `K-1`
support directions orthogonal to the uniform one, `sqrt(w) D sqrt(w)` equals
`q(1-c)/K`, which adds `gamma q` to the trace norm. Off the support the
complement contributes `0`. The two uniform vectors give the block

    [ -gamma q                     -(1+b) sqrt(q(1-q)) ]
    [ -conj(1+b) sqrt(q(1-q))       0                  ]

whose two eigenvalues have opposite signs and absolute values adding up to
`sqrt(gamma^2 q^2 + 4|1+b|^2 q(1-q))`. This is the formula.

(1) `q = 1` gives the lower bound; the upper bound is Theorem D.12 with
`p_max = 1/N`, `t = pi N`. (2) The objective is concave in `q`, and its slope at
`q = 1` is `2 (gamma^2 - |1+b|^2)/gamma`. If that is not negative, the maximum is
at `q = 1`. (3) Expanding in `1/M`, `1 - c = pi^2 N/M + O(M^-2)` and
`|1+b| = (pi^2 N / 2M)(1 - 1/N) + O(M^-2)`. For `K >= 2` the condition in (2)
therefore holds for large `M`. For `K = 1` we have `gamma = 0`, and the maximum,
at `q = 1/2`, is `|1+b|`. ∎

**The constant 2 in Theorem D.12 is optimal.** The theorem asks for
`M >= 2 p_max t^2 / epsilon`. By (3) the sketch needs
`(1 - 1/K) · 2 p_max t^2 / epsilon` samples to leading order, so no smaller
constant works for all `N` and `K`. Example: for `N = 2^20`, `K = N/2` and
`epsilon = 0.1` the exact requirement is 97.5% of the bound. Zhao et al. prove
that the *order* is optimal for any method (Theorem D.14); this statement is about
the constant, for their sketch.

**Repeated use.** If `Q` independent sketches act one after the other, the
coherences multiply, and `c` becomes `c^Q`. The error then grows as `Q · 2 pi^2 N/M`
to first order, so the count `2 pi^2 N Q^2 / epsilon` over all queries
(Theorem D.13) is attained too.

**Other work.** A [preprint by Sepulveda-Jimenez](https://doi.org/10.5281/zenodo.19985473)
(May 2026, Theorem 3.3) states the bound `pi^2 N/M` for the same channel and norm. That is
too small by up to a factor of two. For `N = K = 8` and `M = 400` it gives 0.197, and
the exact value is 0.313. `tests/test_channel.py` confirms this by simulating the
protocol.

## 3. What sparsity does and does not buy

Suppose `f` has only `K << N` ones and the data is uniform on all `N` inputs.

**Sketching does not notice.** By Proposition 2 the sample count is
`(1 - 1/K) 2 pi^2 N / epsilon`. It does not shrink to order `K`.

**Learning the support.** Store each `x` seen with `f(x) = 1`, and treat all
other inputs as 0. A given support point is missed with probability
`(1 - 1/N)^M <= exp(-M/N)`. So `M = N ln(K/delta)` samples find the whole support
with probability at least `1 - delta`. The oracle is then exact, for any number of
queries `Q`, and the cost is `K log2 N` classical bits.

**Lower bound.** Any method, quantum or classical, that turns `M` uniform samples
into an oracle with diamond error at most `epsilon` for every `f` with at most one
`1` needs `(1 - 1/N)^M <= epsilon`, that is, about `N ln(1/epsilon)` samples.

*Proof.* Compare `f = 0` with the function that is 1 only at `x0`. With
probability `r = (1 - 1/N)^M` the data never shows `x0` and is the same in both
cases. The two averaged output channels are therefore `r A + (1-r) B` and
`r A + (1-r) B'`, at distance at most `2(1-r)`. The two target oracles are at
distance 2. By the triangle inequality `2 <= 2(1-r) + 2 epsilon`. ∎

So no strategy on uniform data can replace `N` by `K`, and learning is within a
factor `ln(K/delta)/ln(1/epsilon)` of optimal.

**A better source does help.** If samples come from a known set `S` that contains
the support, `N` is replaced by `|S|`. Filtering a uniform stream down to `S`
accepts a fraction `|S|/N` of the samples, which cancels the gain.

**Using a pilot and then sketching the rest** (`q_oracle_sketch_boolean_adaptive`)
is correct but not useful: the worst-case error stays large until the pilot has
found the whole support, and then there is nothing left to sketch.

**Splitting the domain into blocks.** With block sizes `s_l` and sample counts
`M_l`, the bound for each block is `2 pi^2 s_l / M_l`, and
`max_l s_l/M_l >= (sum s_l)/(sum M_l)`. So no allocation beats a single sketch.
The exact error changes only by the factor `1 - 1/s_l` from Proposition 2, which
matters for tiny blocks. Blocks of size 1 are a lookup table.

**Relation to Theorem D.14.** That theorem proves that order `p_max t^2 Q^2/epsilon`
samples are necessary. Learning with `N ln(N/delta)` samples for every `Q` is no
contradiction: the theorem covers data whose probabilities `p(x)` are unknown and
enter the target `exp(i t p(x) f(x))`, so they must be estimated precisely. Here
`p` is known and the target is `(-1)^f`. What sketching saves in this setting is
memory: it needs about `log2 N` qubits, while a table of a general `f` needs `N`
bits. For `K` of order `polylog N` the learned support is just as small, and
learning is the better choice.

## 4. Learning a structured function

If `(-1)^f` is a combination of few Walsh characters, `f` can be recovered exactly
from far fewer than `N` samples by sparse regression. `WalshSparseLearner` uses
orthogonal matching pursuit, a standard compressed-sensing method; nothing here is
new. It is included because it shows where structure really does help. On 8 bits,
random functions of three parities are recovered from about 48 samples, while a
lookup table needs about 2,000. On a random support, or a random truth table, the
assumption is false and the method fails.

## 5. Interferometric shadow

Lemma F.16 reads out `<x|w>` with its phase. Prepare
`(|0>|0> + |1>|w>)/sqrt(2)` on `n+1` qubits, apply a random Clifford, measure, and
store the resulting stabilizer state `r = (r_0, r_1)`. With `D = 2^(n+1)`,

    2 (D+1) conj(r_0[0]) <x|r_1>

is an unbiased estimate of `<x|w>` from one stored outcome. Because the Clifford
group is a 3-design, its variance is known exactly. For a unit vector `x`,

    Var[Re] = (D+1)/(D+2) · (3 + |<x|w>|^2) - (Re <x|w>)^2  <=  4.

The mean of `T` stored outcomes therefore has standard error at most `2/sqrt(T)`,
for any `x`. The sparsity of `x` plays no role for a fixed `x`; it enters in the
original paper when the guarantee must hold for all sparse `x` at once.

## 6. Noise

Let each sample gate be followed by global depolarizing noise of strength `p` on
`n = log2 N` qubits. Depolarizing noise commutes with the gates, so after `M`
samples the error is at most

    2 pi^2 N / M  +  2 (1 - (1-p)^M)(1 - 1/N^2).

For small `p` the best choice is `M ~ pi sqrt(N/p)`, and the bound there is
`4 pi sqrt(N p)`. An error `epsilon` can be guaranteed only if about
`p <= epsilon^2 / (16 pi^2 N)`. For `N = 1024` and `epsilon = 0.1` this is
`6e-8` per sample, far below the error rates of today's hardware, so a useful
sketch needs error correction. This is a statement about the bound, for one simple
noise model.

The scaling `epsilon^2 / N` was noted before, in the preprint cited in section 2.

---

Earlier versions of these notes claimed sample counts of order `K Q^2` (adaptive),
`N Q^(2-1/k)` (hierarchical) and `K_F Q^2` (warm start) on uniform data. Section 3
shows that the first is impossible and that the second has no basis; the third
held only because the learner was given the truth table. Those notes are kept in
[`archive/v1`](../archive/v1/README.md).
