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
| 7 | A modified sketch: four times fewer samples, an error that can be subtracted, and a matching lower bound | `qos.core.symmetric_sketch`, [`lean/`](../lean/README.md) |
| 8 | The same sketch for real-valued and noisy data | `qos.core.phase_sketch`, `lean/` |
| 9 | No device with a small memory does better, if `N` is large | `qos.core.memory_bound`, partly in `lean/` |

Sections 1, 2 and 6 to 9 and the exact variance in Section 5 were derived here; Section 7
says what was known before. The arguments use standard tools. They have been checked
numerically (see `tests/`), and the core of Sections 7 and 8 and part of Section 9 are proved in Lean. Nothing here has been
peer reviewed.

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
the constant, for their sketch. Section 7 gives a different sketch that needs four
times fewer samples.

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

## 7. A sketch with four times fewer samples, and why it cannot be beaten by much

**The symmetric sketch.** The original sketch turns the phase of `x` by `theta` for a
sample `(x, 1)` and does nothing for `(x, 0)`. Instead, turn it by `-alpha` for
`(x, 1)` and by `+alpha` for `(x, 0)`. The two labels then need to end up half a turn
apart, so each has to move only a quarter turn. Since the noise grows with the square
of the distance, it drops by a factor of four. Take a Poisson distributed number of
samples with mean `lambda N`. The counts of different inputs are then independent, and
the error takes a very simple form.

**Proposition 3.** Let `lambda sin(alpha) = pi/2` and `c = exp(-2 lambda (1 - cos alpha))`,
which equals `exp(-pi tan(alpha/2))`. Averaged over the data, the symmetric sketch is

    c · (phase oracle) + (1 - c) · (measure the input register in the basis |x>),

exactly, for every `f`. Its diamond distance to the phase oracle is
`2 (1 - c)(1 - 1/N)`.

*Proof.* Input `x` collects the phase `s_x alpha m_x` with `s_x = (-1)^f(x)` and `m_x`
Poisson with mean `lambda`. Its average is

    exp(lambda (exp(i s_x alpha) - 1)) = exp(-lambda (1 - cos alpha)) · i s_x.

For `x != y` the counts are independent, so the matrix entry `(x, y)` is multiplied by
`(i s_x)(-i s_y) exp(-2 lambda (1 - cos alpha)) = c s_x s_y`. Diagonal entries do not
change. This is the stated mixture. Write `U` for the oracle and `D` for the
measurement. The error is `(1 - c)(D - U)`. `D` is an equal mixture of `N` channels, one
of which is `U`, namely `rho -> Z^k U rho U Z^-k` with `Z = sum_x exp(2 pi i x/N)|x><x|`.
So `D - U` is `1 - 1/N` times a difference of two channels, of norm at most
`2 (1 - 1/N)`, and the uniform superposition attains this. ∎

**Sample count.** Let `delta = (epsilon/2)/(1 - 1/N)` and `l = ln(1/(1 - delta))`.
Solving for `lambda`, diamond error `epsilon` takes exactly

    lambda = pi^2/(4 l) + l/4    samples per input,

which is at most `pi^2/(2 epsilon) + epsilon/8` for `delta <= 0.95`. The bound for the original sketch is
`2 pi^2/epsilon`. By Proposition 2 the original needs `4 (1 - 1/K)/(1 - 1/N)` times as many
samples as the symmetric sketch to leading order if `K >= 2`. For `K = 1` they are equally good.

| Diamond error | Lower bound (Theorem 4) | Symmetric sketch | Original sketch, `K = N/2` |
|---|---|---|---|
| 0.5 | 7.57 | 8.64 | 34.2 |
| 0.1 | 47.1 | 48.1 | 192 |
| 0.01 | 490.8 | 491.8 | 1,965 |

(Samples per input for `N = 1024`, from `results/raw_data/symmetric_sketch_costs.csv`.)

**The error can be subtracted.** By Proposition 3,

    U = (1/c) · (symmetric sketch) - ((1 - c)/c) · (measure the input register).

The combination does not depend on `f`. To estimate the acceptance probability of an
algorithm with `Q` queries, replace each query by the sketch with probability
`1/(2 - c)` and by the measurement otherwise. Multiply the outcome by
`((2 - c)/c)^Q`, with a minus sign for every measurement. The mean is the value for the
perfect oracle, with no bias at all. This is probabilistic error cancellation (Temme,
Bravyi and Gambetta, 2017). It normally needs a model of the noise. Here the noise is
known exactly. With `lambda` near `pi^2 Q`, reaching standard error `delta` takes about
`e pi^2 N Q^2/delta^2` samples in total. Without the correction the bias forces
`lambda` of order `Q/delta`, and the total is of order `N Q^2/delta^3`. The gain is for
estimating numbers; it does not produce a better output state.

**Many queries.** `Q` queries in a row are all perfect with probability at least `c^Q`,
so acceptance probabilities change by at most `1 - c^Q`.

### No protocol of this kind does better

**The class.** A device holds the input register and an ancilla of any size. When a
sample `(z, f(z))` arrives, it applies to the ancilla any channel that depends on `z`,
`f(z)` and the time, but only in the part of the superposition where the register
contains `z`. Elsewhere it does nothing. Between samples it may apply any unitary to the
ancilla that is controlled by the register. At the end the ancilla is discarded. The
number of samples is Poisson with mean `lambda N`. Call such a protocol *address-local*.
Both sketches are of this kind, without an ancilla.

**Theorem 4.** If an address-local protocol has diamond error at most `epsilon` for every
`f`, then for `L = max(lambda, 3/2)`

    (1 - 1/N) (1 - exp(-pi^2 / (4 (L + 1)))) <= epsilon/2.

For `delta <= 3/5` this gives `lambda >= pi^2/(4 l) - 1`, with `delta` and `l` as above. So
the symmetric sketch uses at most `1 + l/4 <= 1.23` samples per input more than the best
address-local protocol.

*Proof.* (a) *The channel.* A channel that is the identity away from the sampled input
has Kraus operators that are multiples of 1 there. They can be chosen such that only the
first one is nonzero there, and equal to 1. Let `T` be that operator at the sampled
input, a contraction. In the block `R` of the joint state between inputs `x != y`, a
sample of `x` replaces `R` by `T_x R`, a sample of `y` by `R T_y*`, and other samples do
nothing. Summing over the Poisson distribution, a period with `dt` samples per input
multiplies `R` by `exp(dt (T_x - 1))` from the left and by the adjoint for `y` from the
right. The protocol therefore multiplies the matrix entry `(x, y)` by `<psi_y, psi_x>`.
Here `psi_x = psi_x(f(x))` starts as the unit vector of the ancilla and follows
`d psi = (T_x - 1) psi dt` and the unitaries.

(b) *Speed limit.* Each step moves `psi` towards a vector `T psi` that is not longer. If
`psi` turns at angular speed `s <= 1`, then `ln |psi|` decreases at least at the rate
`1 - sqrt(1 - s^2) >= s^2/2`. A vector at angle `t` from where the unitaries alone would
have taken it has therefore length at most `exp(-t^2/(2 lambda))`, by Cauchy-Schwarz.

(c) *Two labels.* Let `d = (psi_x(0) - psi_x(1))/2`, and let `g` be the angle between `d`
and the vector `r` without samples. Since `cos u <= exp(-u^2/2)`, the component of
`psi_x(0)` along `d` is at most the maximum of `exp(-t^2/(2 lambda) - u^2/2)` over
`t + u >= g`, which is `exp(-g^2/(2 (lambda + 1)))`. In the same way the component of
`-psi_x(1)` is at most `exp(-(pi - g)^2/(2 (lambda + 1)))`. `|d|` is half the sum of the
two components. The sum is largest at `g = pi/2` if `lambda + 1 >= pi^2/4`, because
`cosh v <= exp(v^2/2)`. So `|d| <= exp(-pi^2/(8 (lambda + 1)))`.

(d) *Average over `f`.* For `x != y` the average of `(-1)^(f(x)+f(y)) <psi_y, psi_x>` over
all `f` is `<d_y, d_x>`, at most `B = exp(-pi^2/(4 (lambda + 1)))`. Feed in the uniform
superposition and test for the ideal output. Averaged over `f`, the test passes with
probability at most `1 - (1 - 1/N)(1 - B)`, while with the oracle it always passes. Some
`f` is at least as bad as the average. ∎

**Proposition 5 (queries one after another).** Let an algorithm make `Q` queries, one
after the other, each to a fresh register, and let the device keep its ancilla from one
query to the next. Let `L_j >= 3/2` bound the mean number of samples per input during query
`j`. Then there is an input state for which the overlap with the ideal output, averaged over
`f`, is at most

    1 - r (1 - exp(-sum_j pi^2/(4 (L_j + 1)))),    r = (1 - Q/N)^Q,

if `Q` divides `N`. So trace-norm error `epsilon < 2r` for every `f` and input needs at least
`N (pi^2 Q^2/(4 ln(1/(1 - epsilon/(2r)))) - Q)` samples in total, about
`pi^2 N Q^2/(2 epsilon)`. The symmetric sketch reaches this.

*Proof.* Split the inputs into `Q` blocks of size `N/Q` and give query `j` the uniform
superposition over block `j`. Take two lists `x_1..x_Q` and `y_1..y_Q` with `x_j != y_j`
for all `j`; this is the fraction `r` of all pairs of lists. Their `2Q` labels are
independent. As in (d), averaging with signs turns query `j` into the linear map
`(W_j(0) - W_j(1))/2` on the ancilla. By (c) this map shortens every vector by the factor
`exp(-pi^2/(8 (L_j + 1)))` or more, and the factors multiply. Other pairs contribute at
most 1. The sample count follows from Cauchy-Schwarz,
`sum_j (L_j + 1) >= Q^2 / sum_j 1/(L_j + 1)`. ∎

Queries made at the same time can share samples, so this says nothing about them.

**What is not covered.**
- *Shared memory.* A device that remembers samples for later is not address-local. With
  about `N` bits it can store `f` from about `N ln(1/epsilon)` samples, far fewer than
  `pi^2 N/(2 epsilon)`. Section 9 shows that a small memory does not help.
- *A fixed number of samples.* With `M` samples at hand, draw a Poisson number with mean
  `M - sqrt(2 M ln(1/eta))`. It exceeds `M` with probability at most `eta`.
- *Wrong labels.* If each label is flipped with known probability `eta`, choose `alpha`
  with `lambda (1 - 2 eta) sin(alpha) = pi/2`. Proposition 3 and the correction still hold
  exactly, with `c = exp(-2 lambda (1 - cos alpha))`. The sample count grows by about
  `1/(1 - 2 eta)^2`.

**Machine-checked proofs.** The folder [`lean/`](../lean/README.md) contains proofs in
Lean 4 of the formula and the error bound of Proposition 3, the sample count, the
subtraction identity for one query, the bound `1 - c^Q`, Theorem 4, and the step "the
factors multiply" in Proposition 5. They also cover Proposition 6 and part of Theorem 7 below. The README there says which statement is which, and
what was only proved on paper.

**Is it new?** One ingredient is not. Granet and Dreyer
([npj Quantum Information 10, 82, 2024](https://arxiv.org/abs/2308.03694)) apply gates of a
fixed angle at Poisson distributed times and get the exact time evolution times a known
factor, `exp(-2 t sum_n |c_n| tan(tau_n/2))` in their equation (10). The factor
`exp(-pi tan(alpha/2))` in Proposition 3 is the same formula in our setting. Koczor, Morton
and Benjamin ([2024](https://arxiv.org/abs/2305.19881)) and Kiumi and Koczor
([2025](https://arxiv.org/abs/2410.16850)) use related random angles. They treat a known
Hamiltonian and estimates of expectation values. Our searches in January 2027 found no
earlier statement of the rest: the use for sketching with the gain of up to four, the
averaged channel as a mixture with a measurement and its diamond error, the lower bounds
of Theorems 4 and 7, and Proposition 5. The searches were short, and a specialist may know more.

## 8. Real-valued and noisy data

Samples are now pairs `(x, w)` with uniform `x` and `-1 <= w <= 1`. The value `w` may be
random for given `x`, as in regression. Let `v(x)` be its mean. The target is the phase
gate `|x> -> exp(i Phi v(x)) |x>` for a chosen `Phi > 0`. For a sample `(x, w)` turn the
phase of `x` by `+beta` with probability `(1 + w)/2` and by `-beta` otherwise. The number of
samples is Poisson with mean `lambda N`.

**Proposition 6.** Let `lambda sin(beta) = Phi` and `c = exp(-2 lambda (1 - cos beta))`, which
equals `exp(-2 Phi tan(beta/2))`. The averaged channel is exactly

    c · (phase gate) + (1 - c) · (measure the input register),

for all means `v` and every kind of noise in `w`. Its diamond error is `2 (1 - c)(1 - 1/N)`, and
error `epsilon` takes exactly `lambda = Phi^2/l + l/4` samples per input if `l <= 2 Phi`, with `l`
as in Section 7.

*Proof.* One sample of `x` multiplies the amplitude of `x` by a phase with mean
`(1 + v)/2 · exp(i beta) + (1 - v)/2 · exp(-i beta) = cos(beta) + i v sin(beta)`. Over a Poisson
number of samples this becomes

    exp(lambda (cos(beta) - 1 + i v sin(beta))) = sqrt(c) exp(i Phi v).

Different inputs are independent, so the entry `(x, y)` is multiplied by
`c exp(i Phi (v(x) - v(y)))`, and the diagonal does not change. The error is computed as in
Proposition 3. For the count, `l = 2 Phi tan(beta/2)` and
`sin(beta) = 2u/(1 + u^2)` with `u = tan(beta/2) = l/(2 Phi)` give `lambda = Phi/sin(beta) = Phi^2/l + l/4`. ∎

So the phase gate of a conditional mean `E[w|x]` can be built straight from noisy samples,
without estimating the mean first. The noise has no effect on the sample count, because the
coin already has the largest possible variance. Boolean data are the case `w = (-1)^f(x)`,
`Phi = pi/2`. For real-valued data the leading term `2 Phi^2 N/epsilon` is the same as in Theorem
D.12 of Zhao et al. The factor of four in Section 7 comes from centring the labels `0, 1`.
New here are the exact channel and the next bound.

**Lower bound.** Let `0 < Phi <= pi/2` and `l < 1`. Every address-local protocol with diamond
error at most `epsilon` for all `v(x) = ±1` needs `lambda >= Phi^2/l - 1`.

*Proof.* As for Theorem 4, with `d = (exp(-i Phi) psi(+1) + exp(i Phi) psi(-1))/2`. The two vectors
obey the speed limit from `exp(-i Phi) r` and `exp(i Phi) r`, which are at angle `2 Phi`. So the
angles `g`, `g'` between `d` and these two satisfy `g + g' >= 2 Phi`. As in (c),
`|d| <= exp(-Phi^2/(2 (L + 1)))` for every `L >= lambda` with `L + 1 >= Phi^2`. The average (d) then gives
`(1 - 1/N)(1 - exp(-Phi^2/(L + 1))) <= epsilon/2`. If `lambda < Phi^2/l - 1`, some
`L < Phi^2/l - 1` is allowed, which contradicts this. ∎

For larger `Phi` the bound with `pi/2` still applies, but it is no longer close to the sketch.

## 9. Devices with a small memory

Section 7 leaves open whether a device can do better if it stores a few samples, or anything
else, for later. For large `N` it cannot.

**The model.** The device has `S` qubits in all. The input register and classical bits
count. For each sample it applies any channel to all of its memory, depending on the sample
and the time. It may do anything between samples. The number of samples is Poisson with
mean `lambda N`. The limit `S` has to hold only at `n` moments, the ends of the batches
below.

**Theorem 7.** Let such a device have diamond error at most `epsilon` for every `f`. Take any integer
`n` with `p = 1 - exp(-lambda/n) <= 1/8`. Then

    1 - epsilon/2 <= exp(-pi^2/(4 (L + 1))) + 2 kappa,

    L = max(n p/(1 - 4p), 3/2),    b = sqrt(2 ln(2) S/N),
    kappa = n b (1 + sqrt(p) + n p)/sqrt(1 - p) + 2/N.

**Corollary.** Fix `epsilon` with `epsilon/2 <= 3/5` and let `S/N -> 0` as `N` grows. Then every such device needs at least
`pi^2/(4 l) - 1 - o(1)` samples per input, where `l = ln(1/(1 - epsilon/2))`. The symmetric sketch
uses `pi^2/(4 l) + l/4`.

So with any memory of `o(N)` qubits the symmetric sketch is optimal up to about one sample per
input. With about `N` bits this is no longer true (Section 3). For fixed `epsilon` the memory
that is needed to beat the sketch is therefore of order `N`.

*Proof of the corollary.* Let `n` grow so slowly that `n b -> 0`. Then `p -> 0`, `n p -> lambda`,
`L -> max(lambda, 3/2)` and `kappa -> 0` for bounded `lambda`. ∎

*Proof of Theorem 7.* Cut the data into `n` batches of `lambda/n` samples per input. A batch contains
a given input with probability `p`, independently for different inputs and batches. Feed
in half of a maximally entangled state with a reference register `R`. Let `rho_j` be the state
of `R` and the device after `j` batches. Distances are Bures distances `B`, with
`B^2 = 2 - 2F` and `F(rho, sigma) = ||sqrt(rho) sqrt(sigma)||_1`. They satisfy the triangle
inequality and do not grow under channels.

(a) *A small memory does not know what was in the batch.* Fix `f` and a batch `j`. Let `A_x` say
whether the batch contains `x`, and let `rho^(x,0)`, `rho^(x,1)` be the state after the batch given
`A_x`. The state of `R` does not depend on `A = (A_x)`, so `I(A : R, device) = I(A : device | R)`,
which is at most `2 ln 2 · S`. The `A_x` are independent, so their separate informations add up to no more
than this. Relative entropy is at least `-2 ln F >= B^2`. Hence

    sum_x [ (1 - p) B(rho^(x,0), rho_(j+1))^2 + p B(rho^(x,1), rho_(j+1))^2 ] <= 2 ln(2) S = b^2 N.

Write `B0_j(f,x)` and `B1_j(f,x)` for the two distances. By Cauchy-Schwarz their averages over `x` are
at most `b/sqrt(1 - p)` and `b/sqrt(p)`.

(b) *The run that never sees `x`.* Let `sigma_j` be the state after `j` batches given that none of them
contained `x`. It does not depend on `f(x)`. By the triangle inequality
`B(sigma_j, rho_j) <= E_j`, where `E_j = B0_0 + ... + B0_(j-1)`. Now let batch `j` act on `sigma_j`, once
given that it contains `x` and once given that it does not. The two results are at distance at most
`J_j = E_j + B1_j + E_(j+1)`, by comparing both with `rho_(j+1)`.

(c) *Vectors.* Describe a batch without `x` by an isometry `V_j` from the device to the device and an
environment, and a batch with `x` and label `a` by an isometry `W_j^a`. Let `chi_j` be the purification
of `sigma_j` that the `V_j` produce. By Uhlmann's theorem there is a unitary `C_j^a` on the environment such
that `C_j^a W_j^a chi_j` is within `J_j` of `V_j chi_j = chi_(j+1)`. Insert these unitaries whenever a batch
contains `x`. They act on the environment only, so they change nothing that the device does. For
each pattern of batches with and without `x`, the final vector is then within the sum of the
`J_j` over the batches with `x` of the same vector `chi_n`. On average this is at most
`eta = p sum_j J_j`.

(d) *Speed limit.* Average the vectors over the patterns. In the branch where `R` contains `x`, each
batch maps the mean vector `psi` to `(1 - p) V psi + p C W^a psi`. The first map is the same for both
labels and preserves lengths and angles. The second does not lengthen. This is the
situation of Theorem 4 (b) in discrete steps. A step turns the vector by an angle `s` only if
`ln |psi|` drops by at least `(1 - 4p) s^2/(2p)`. So (b) and (c) of that proof hold with
`n p/(1 - 4p)` in place of `lambda`. Half the difference of the mean vectors for the two labels has
length at most `beta = exp(-pi^2/(8 (L + 1)))`.

(e) *One input.* The fidelity with the ideal output is `|c|^2`, averaged over patterns, where
`c = N^(-1/2) sum_z s_z <z,z|final vector>` is a vector of the environment. Split it as
`sum_x <c, N^(-1/2) s_x <x,x|final vector>>` and use the description (c) for the term of `x`. Replace `c` by
its value for `chi_n` without the summand `z = x`, called `c'`. This costs at most `(eta + 1/N)/N`. What remains
is linear in the final vector, and `c'` is the same for both labels. Averaged over the label of `x`, the
term is at most `(|c'| beta + eta + 1/N)/N`, with `eta` averaged over the label as well. By (b),
`|c'| <= sqrt(F_f) + E_n + 1/N`, where `F_f` is the fidelity for `f`.

(f) *Sum.* Sum over `x` and average over `f`. Let `F` be the mean fidelity. With (a), the mean of `E_j` is at most
`j b/sqrt(1 - p)`, so the mean of `eta` is at most `n sqrt(p) b + p n^2 b/sqrt(1 - p)`. Therefore

    F <= beta sqrt(F) + kappa <= (beta^2 + F)/2 + kappa,

which gives `F <= beta^2 + 2 kappa`. Diamond error `epsilon` for every `f` implies `F >= 1 - epsilon/2`. ∎

**How large must `N` be?** Very large. The bound is weak until `N` exceeds `S` by many orders of
magnitude. Samples per input that every device needs (`memory_rate_lower_bound`):

| Diamond error | Qubits | `N = 2^40` | `N = 2^50` | `N = 2^60` | `N = 2^70` | Symmetric sketch |
|---|---|---|---|---|---|---|
| 0.5 | 100 | 5.8 | 7.2 | 7.5 | 7.6 | 8.6 |
| 0.5 | 10,000 | 4.1 | 6.5 | 7.3 | 7.5 | 8.6 |
| 0.1 | 100 | 14.4 | 30.3 | 42.3 | 46.1 | 48.1 |
| 0.1 | 10,000 | 7.2 | 19.3 | 35.3 | 44.2 | 48.1 |

(From `results/raw_data/symmetric_sketch_memory.csv`.)

As `epsilon` gets smaller, the proof needs `S` well below `epsilon^6 N` to give the leading term
`pi^2/(2 epsilon)` (take `n = lambda/p` with a small fixed `p`). This power comes from adding up
distances in (b) and is probably far from optimal. In the other direction, a device that learns `f` block by block, `S` inputs at a time,
needs about `(N^2/S) ln(1/epsilon)` samples. That beats the sketch once `S` is above order
`epsilon N ln(1/epsilon)`. What happens in between is open.

**Checks.** `tests/test_memory_bound.py` builds random devices with a memory qubit, some of which store
labels, and confirms (a) to (f) one by one with explicit purifications. These devices are far
too small for the final bound to say anything. In Lean, `memory_bound` proves (d), (e) and (f), and the part
of (c) that adds up the distances. The estimates (a) and (b) and Uhlmann's theorem enter there as assumptions.

---

Earlier versions of these notes claimed sample counts of order `K Q^2` (adaptive),
`N Q^(2-1/k)` (hierarchical) and `K_F Q^2` (warm start) on uniform data. Section 3
shows that the first is impossible and that the second has no basis; the third
held only because the learner was given the truth table. Those notes are kept in
[`archive/v1`](../archive/v1/README.md).
