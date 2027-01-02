/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Flow

/-!
# Address-local sketching protocols

A device holds an address register (basis `X`) and an ancilla with state space `H`, of any
finite dimension. Samples `(z, f z)` with uniformly random `z` arrive one at a time. In
the part of the superposition with address `z` the device applies a quantum channel to
the ancilla, which may depend on `z`, on the label `f z` and on time. In the other parts
it does nothing. Between samples it may apply any address-controlled unitary to the
ancilla. At the end the ancilla is discarded.

The number of samples in each stage is Poisson distributed. `Protocol.rate` is the
mean number of samples per address, so the mean total is `rate * card X`.

`Protocol.output_apply` computes the resulting channel.
-/

open NormedSpace InnerProductSpace InnerProductGeometry

namespace QOS

attribute [local instance] InnerProductSpace.complexToReal

section Exp

variable {A : Type*} [NormedRing A] [NormedAlgebra ℂ A] [CompleteSpace A]

/-- Left multiplication. -/
noncomputable abbrev lmul (a : A) : A →L[ℂ] A := ContinuousLinearMap.mul ℂ A a
/-- Right multiplication. -/
noncomputable abbrev rmul (a : A) : A →L[ℂ] A := (ContinuousLinearMap.mul ℂ A).flip a

omit [CompleteSpace A] in
lemma lmul_pow (a r : A) (n : ℕ) : (lmul a ^ n) r = a ^ n * r := by
  induction n generalizing r with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, pow_succ, mul_assoc]
    change (lmul a ^ n) (a * r) = _
    rw [ih]

omit [CompleteSpace A] in
lemma rmul_pow (a r : A) (n : ℕ) : (rmul a ^ n) r = r * a ^ n := by
  induction n generalizing r with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, pow_succ', ← mul_assoc]
    change (rmul a ^ n) (r * a) = _
    rw [ih]

lemma exp_apply_hasSum (E : A →L[ℂ] A) (r : A) :
    HasSum (fun n : ℕ => (n.factorial⁻¹ : ℂ) • (E ^ n) r) (exp E r) :=
  (exp_series_hasSum_exp' (𝕂 := ℂ) E).mapL (ContinuousLinearMap.apply ℂ A r)

lemma exp_lmul (a r : A) : exp (lmul a) r = exp a * r := by
  refine (exp_apply_hasSum _ _).unique ?_
  simp_rw [lmul_pow, ← smul_mul_assoc]
  exact (exp_series_hasSum_exp' (𝕂 := ℂ) a).mul_right r

lemma exp_rmul (a r : A) : exp (rmul a) r = r * exp a := by
  refine (exp_apply_hasSum _ _).unique ?_
  simp_rw [rmul_pow, ← mul_smul_comm]
  exact (exp_series_hasSum_exp' (𝕂 := ℂ) a).mul_left r

lemma exp_lmul_add_rmul (a b r : A) : exp (lmul a + rmul b) r = exp a * r * exp b := by
  have hc : Commute (lmul a) (rmul b) := by
    ext1 r
    change a * (r * b) = a * r * b
    rw [mul_assoc]
  let _ : NormedAlgebra ℚ (A →L[ℂ] A) := NormedAlgebra.restrictScalars ℚ ℂ _
  rw [exp_add_of_commute hc]
  change exp (lmul a) (exp (rmul b) r) = _
  rw [exp_rmul, exp_lmul, mul_assoc]

omit [CompleteSpace A] in
lemma smul_pow_apply (c : ℂ) (E : A →L[ℂ] A) (r : A) (n : ℕ) :
    ((c • E) ^ n) r = c ^ n • (E ^ n) r := by
  induction n generalizing r with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, pow_succ, pow_succ]
    change ((c • E) ^ n) (c • E r) = (c ^ n * c) • (E ^ n) (E r)
    rw [ih, map_smul, smul_smul]

/-- A Poisson mixture of powers is an exponential. -/
lemma poisson_hasSum (E : A →L[ℂ] A) (L : ℝ) (r : A) :
    HasSum (fun n : ℕ => ((Real.exp (-L) * L ^ n / n.factorial : ℝ) : ℂ) • (E ^ n) r)
      (exp ((L : ℂ) • (E - 1)) r) := by
  have h : exp ((L : ℂ) • (E - 1)) = (Real.exp (-L) : ℂ) • exp ((L : ℂ) • E) := by
    have h : (L : ℂ) • (E - 1) = (L : ℂ) • E + algebraMap ℂ (A →L[ℂ] A) (-L) := by
      rw [Algebra.algebraMap_eq_smul_one, smul_sub, neg_smul, sub_eq_add_neg]
    have hc : Commute ((L : ℂ) • E) (algebraMap ℂ (A →L[ℂ] A) (-L)) :=
      (Algebra.commutes _ _).symm
    let _ : NormedAlgebra ℚ (A →L[ℂ] A) := NormedAlgebra.restrictScalars ℚ ℂ _
    rw [h, exp_add_of_commute hc, ← algebraMap_exp_comm, ← Algebra.commutes,
      ← Algebra.smul_def, ← Complex.exp_eq_exp_ℂ]
    push_cast
    rfl
  rw [h]
  have := (exp_apply_hasSum ((L : ℂ) • E) r).const_smul (Real.exp (-L) : ℂ)
  refine this.congr_fun fun n => ?_
  rw [smul_pow_apply, smul_smul, smul_smul]
  congr 1
  push_cast
  ring

end Exp

variable {X : Type*} [Fintype X] [DecidableEq X]
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- A quantum channel on the ancilla, given by Kraus operators. `kraus 0` is the operator
that stays coherent with the addresses on which the device does nothing. -/
structure Gate (H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] where
  /-- number of Kraus operators besides `kraus 0` -/
  n : ℕ
  /-- the Kraus operators -/
  kraus : Fin (n + 1) → H →L[ℂ] H
  complete : ∑ i, star (kraus i) * kraus i = 1

/-- Operators on address ⊗ ancilla, as blocks indexed by pairs of addresses. -/
abbrev Blocks (X H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H] :=
  X → X → H →L[ℂ] H

/-- Kraus operator `i` of the full device for a sample at address `z`, on address `x`. -/
noncomputable def Gate.block (G : Gate H) (z x : X) (i : Fin (G.n + 1)) : H →L[ℂ] H :=
  if x = z then G.kraus i else if i = 0 then 1 else 0

/-- Processing one sample with address `z`. -/
noncomputable def sample (G : Gate H) (z : X) (R : Blocks X H) : Blocks X H :=
  fun x y => ∑ i, G.block z x i * R x y * star (G.block z y i)

/-- The average over one uniformly random sample. -/
noncomputable def average (g : X → Gate H) (R : Blocks X H) : Blocks X H :=
  fun x y => (Fintype.card X : ℂ)⁻¹ • ∑ z, sample (g z) z R x y

/-- The average over a Poisson number of samples with mean `lam * card X`. -/
noncomputable def poissonStage (lam : ℝ) (g : X → Gate H) (R : Blocks X H) : Blocks X H :=
  fun x y => ∑' m : ℕ, ((Real.exp (-(lam * Fintype.card X)) * (lam * Fintype.card X) ^ m /
    m.factorial : ℝ) : ℂ) • ((average g)^[m] R) x y

/-- `average` acts on each block separately. -/
noncomputable def blockMap (g : X → Gate H) (x y : X) : (H →L[ℂ] H) →L[ℂ] (H →L[ℂ] H) :=
  (Fintype.card X : ℂ)⁻¹ • ∑ z, ∑ i, (lmul ((g z).block z x i)) * (rmul (star ((g z).block z y i)))

lemma average_eq (g : X → Gate H) (R : Blocks X H) (x y : X) :
    average g R x y = blockMap g x y (R x y) := by
  simp [average, blockMap, sample, mul_assoc]

lemma average_iterate (g : X → Gate H) (R : Blocks X H) (x y : X) (m : ℕ) :
    ((average g)^[m] R) x y = (blockMap g x y ^ m) (R x y) := by
  induction m generalizing R with
  | zero => simp
  | succ m ih =>
    rw [Function.iterate_succ_apply, ih, average_eq, pow_succ]
    rfl

lemma poissonStage_hasSum (lam : ℝ) (g : X → Gate H) (R : Blocks X H) (x y : X) :
    HasSum (fun m : ℕ => ((Real.exp (-(lam * Fintype.card X)) * (lam * Fintype.card X) ^ m /
      m.factorial : ℝ) : ℂ) • ((average g)^[m] R) x y) (poissonStage lam g R x y) := by
  have h := poisson_hasSum (blockMap g x y) (lam * Fintype.card X) (R x y)
  simp_rw [← average_iterate] at h
  rw [poissonStage, h.tsum_eq]
  exact h

/-- Blocks between different addresses see only `kraus 0`. -/
lemma blockMap_off (g : X → Gate H) {x y : X} (hxy : x ≠ y) :
    blockMap g x y - 1 = (Fintype.card X : ℂ)⁻¹ •
      (lmul ((g x).kraus 0 - 1) + rmul (star ((g y).kraus 0) - 1)) := by
  have hN : (Fintype.card X : ℂ) ≠ 0 := by
    have : Nonempty X := ⟨x⟩
    exact_mod_cast Fintype.card_ne_zero
  ext1 R
  have hz : ∀ z, ∑ i, (g z).block z x i * (R * star ((g z).block z y i)) =
      R + ((if z = x then ((g x).kraus 0 - 1) * R else 0) +
        (if z = y then R * (star ((g y).kraus 0) - 1) else 0)) := by
    intro z
    by_cases h1 : z = x
    · subst h1
      have h2 : ¬ y = z := fun h => hxy h.symm
      simp only [Gate.block, ite_true, h2, hxy, ite_false]
      rw [Finset.sum_eq_single 0 (by intro i _ hi; simp [hi]) (by simp)]
      simp [sub_mul]
    · by_cases h2 : z = y
      · subst h2
        have h3 : ¬ x = z := fun h => h1 h.symm
        simp only [Gate.block, ite_true, h3, h1, ite_false]
        rw [Finset.sum_eq_single 0 (by intro i _ hi; simp [hi]) (by simp)]
        simp [mul_sub]
      · have h3 : ¬ x = z := fun h => h1 h.symm
        have h4 : ¬ y = z := fun h => h2 h.symm
        simp only [Gate.block, h1, h2, h3, h4, ite_false]
        rw [Finset.sum_eq_single 0 (by intro i _ hi; simp [hi]) (by simp)]
        simp
  have lhs : (blockMap g x y - 1) R = (Fintype.card X : ℂ)⁻¹ •
      (∑ z, ∑ i, (g z).block z x i * (R * star ((g z).block z y i))) - R := by
    simp [blockMap]
  rw [lhs]
  simp_rw [hz]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_ite_eq' , Finset.sum_ite_eq']
  simp only [Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℂ, smul_add, smul_smul, inv_mul_cancel₀ hN, one_smul,
    add_sub_cancel_left]
  rfl

/-- The averaged stage, between different addresses. -/
theorem poissonStage_off (lam : ℝ) (g : X → Gate H) (R : Blocks X H) {x y : X} (hxy : x ≠ y) :
    poissonStage lam g R x y =
      flow lam ((g x).kraus 0) * R x y * star (flow lam ((g y).kraus 0)) := by
  have hN : (Fintype.card X : ℂ) ≠ 0 := by
    have : Nonempty X := ⟨x⟩
    exact_mod_cast Fintype.card_ne_zero
  have h := poisson_hasSum (blockMap g x y) (lam * Fintype.card X) (R x y)
  simp_rw [← average_iterate] at h
  rw [poissonStage, h.tsum_eq, blockMap_off g hxy, smul_smul]
  have e : ((lam * Fintype.card X : ℝ) : ℂ) * (Fintype.card X : ℂ)⁻¹ = lam := by
    push_cast; field_simp
  rw [e, smul_add]
  have e1 : (lam : ℂ) • lmul ((g x).kraus 0 - 1) = lmul ((lam : ℂ) • ((g x).kraus 0 - 1)) :=
    (map_smul _ _ _).symm
  have e2 : (lam : ℂ) • rmul (star ((g y).kraus 0) - 1) =
      rmul ((lam : ℂ) • (star ((g y).kraus 0) - 1)) := (map_smul _ _ _).symm
  rw [e1, e2, exp_lmul_add_rmul, flow, flow]
  congr 2
  rw [star_exp]
  congr 1
  simp [star_smul]

end QOS
