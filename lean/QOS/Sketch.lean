/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Bound

/-!
# The symmetric sketch

Rotate the phase of the sampled address by `+α` if the label is 0 and by `-α` if it is 1.
No ancilla is needed. If the mean number `lam` of samples per address satisfies
`lam * sin α = π / 2`, the averaged channel is *exactly* the phase oracle with probability
`c = exp (-2 lam (1 - cos α))`, and a measurement of the address otherwise.
-/

open InnerProductGeometry Matrix NormedSpace
open scoped ComplexOrder

namespace QOS

variable {X : Type} [Fintype X] [DecidableEq X]

/-- Measuring the address and forgetting the result: only the diagonal survives. -/
def dephase (ρ : Matrix X X ℂ) : Matrix X X ℂ := fun x y => if x = y then ρ x y else 0

/-- Multiplication by a phase, as a gate on the trivial ancilla `ℂ`. -/
noncomputable def phaseGate (θ : ℝ) : Gate ℂ where
  n := 0
  kraus := fun _ => Complex.exp (θ * Complex.I) • 1
  complete := by
    have h : star (Complex.exp (θ * Complex.I)) * Complex.exp (θ * Complex.I) = 1 := by
      change (starRingEnd ℂ) _ * _ = 1
      rw [← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq,
        Complex.norm_exp_ofReal_mul_I]
      simp
    simp only [star_smul, star_one, smul_mul_smul_comm, one_mul, h, one_smul]
    simp

/-- The symmetric sketch. -/
noncomputable def symmetricSketch (X : Type) (lam α : ℝ) (hlam : 0 ≤ lam) : Protocol X ℂ where
  anc := 1
  anc_norm := norm_one
  stages := [{
    rate := lam
    rate_nonneg := hlam
    gate := fun _ b => phaseGate (if b then -α else α)
    free := fun _ => 1
    free_isometry := by simp }]

omit [Fintype X] [DecidableEq X] in
lemma symmetricSketch_rate (lam α : ℝ) (hlam : 0 ≤ lam) :
    (symmetricSketch X lam α hlam).rate = lam := by
  simp [symmetricSketch, Protocol.rate]

lemma flow_phaseGate (lam θ : ℝ) :
    flow lam ((phaseGate θ).kraus 0) 1 =
      Complex.exp (lam * (Complex.exp (θ * Complex.I) - 1)) := by
  have h : (lam : ℂ) • ((phaseGate θ).kraus 0 - 1) =
      algebraMap ℂ (ℂ →L[ℂ] ℂ) (lam * (Complex.exp (θ * Complex.I) - 1)) := by
    refine ContinuousLinearMap.ext fun z => ?_
    change (lam : ℂ) * (Complex.exp (θ * Complex.I) * z - z) = _ * z
    ring
  let _ : NormedAlgebra ℚ (ℂ →L[ℂ] ℂ) := NormedAlgebra.restrictScalars ℚ ℂ _
  rw [flow, h, ← algebraMap_exp_comm, Algebra.algebraMap_eq_smul_one, ← Complex.exp_eq_exp_ℂ]
  change Complex.exp _ • (1 : ℂ) = _
  rw [smul_eq_mul, mul_one]

omit [Fintype X] [DecidableEq X] in
lemma branch_symmetricSketch {lam α : ℝ} (hlam : 0 ≤ lam)
    (h : lam * Real.sin α = Real.pi / 2) (x : X) (b : Bool) :
    (symmetricSketch X lam α hlam).branch x b =
      Real.exp (-(lam * (1 - Real.cos α))) * (sgn b * Complex.I) := by
  have h1 : (symmetricSketch X lam α hlam).branch x b =
      Complex.exp (lam * (Complex.exp (((if b then -α else α : ℝ) : ℂ) * Complex.I) - 1)) := by
    rw [← flow_phaseGate]
    rfl
  have h2 : (lam : ℂ) * Complex.sin α = Real.pi / 2 := by exact_mod_cast congrArg Complex.ofReal h
  have hpi : Complex.exp (Real.pi / 2 * Complex.I) = Complex.I := by
    rw [Complex.exp_mul_I]; simp
  rw [h1]
  cases b
  · have hα : (if false = true then -α else α) = α := by simp
    have e : (lam : ℂ) * (Complex.exp (α * Complex.I) - 1) =
        ((-(lam * (1 - Real.cos α)) : ℝ) : ℂ) + Real.pi / 2 * Complex.I := by
      rw [Complex.exp_mul_I]
      push_cast
      linear_combination Complex.I * h2
    rw [hα, e, Complex.exp_add, hpi, Complex.ofReal_exp]
    simp [sgn]
  · have hα : (if true = true then -α else α) = -α := by simp
    have e : (lam : ℂ) * (Complex.exp ((-α : ℝ) * Complex.I) - 1) =
        ((-(lam * (1 - Real.cos α)) : ℝ) : ℂ) + -(Real.pi / 2 * Complex.I) := by
      rw [Complex.exp_mul_I, Complex.ofReal_neg, Complex.cos_neg, Complex.sin_neg]
      push_cast
      linear_combination -Complex.I * h2
    rw [hα, e, Complex.exp_add, Complex.exp_neg (_ * _), hpi, Complex.ofReal_exp]
    simp [sgn]

/-- **Exact channel of the symmetric sketch.** -/
theorem symmetricSketch_output {lam α : ℝ} (hlam : 0 ≤ lam)
    (h : lam * Real.sin α = Real.pi / 2) (f : X → Bool) (ρ : Matrix X X ℂ) :
    (symmetricSketch X lam α hlam).output f ρ =
      (Real.exp (-(2 * lam * (1 - Real.cos α))) : ℂ) • oracle f ρ +
        (1 - Real.exp (-(2 * lam * (1 - Real.cos α))) : ℂ) • dephase ρ := by
  funext x y
  rw [Protocol.output_apply]
  have hsq : (Real.exp (-(lam * (1 - Real.cos α))) : ℂ) * Real.exp (-(lam * (1 - Real.cos α))) =
      Real.exp (-(2 * lam * (1 - Real.cos α))) := by
    rw [← Complex.ofReal_mul, ← Real.exp_add]; congr 2; ring
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, oracle, dephase]
  by_cases hxy : x = y
  · subst hxy
    simp only [ite_true]
    linear_combination (-(Real.exp (-(2 * lam * (1 - Real.cos α))) : ℂ) * ρ x x) *
      sgn_mul_self (f x)
  · simp only [hxy, ite_false, branch_symmetricSketch hlam h, mul_zero, add_zero]
    rw [← hsq]
    simp only [RCLike.inner_apply, map_mul, Complex.conj_ofReal, Complex.conj_I]
    have hs : (starRingEnd ℂ) (sgn (f y)) = sgn (f y) := star_sgn _
    rw [hs]
    linear_combination (-(ρ x y * Real.exp (-(lam * (1 - Real.cos α))) *
      Real.exp (-(lam * (1 - Real.cos α))) * sgn (f x) * sgn (f y)) : ℂ) * Complex.I_mul_I

/-- **The oracle without error.** It is a fixed combination of the sketch and a
measurement, and the combination does not depend on `f`. -/
theorem oracle_eq_of_sketch {lam α : ℝ} (hlam : 0 ≤ lam)
    (h : lam * Real.sin α = Real.pi / 2) (f : X → Bool) (ρ : Matrix X X ℂ) :
    oracle f ρ = (Real.exp (2 * lam * (1 - Real.cos α)) : ℂ) •
        (symmetricSketch X lam α hlam).output f ρ -
      (Real.exp (2 * lam * (1 - Real.cos α)) - 1 : ℂ) • dephase ρ := by
  have e : (Real.exp (2 * lam * (1 - Real.cos α)) : ℂ) *
      Real.exp (-(2 * lam * (1 - Real.cos α))) = 1 := by
    rw [← Complex.ofReal_mul, ← Real.exp_add]; simp
  have e' : (Real.exp (2 * lam * (1 - Real.cos α)) : ℂ) *
      (1 - Real.exp (-(2 * lam * (1 - Real.cos α)))) =
      Real.exp (2 * lam * (1 - Real.cos α)) - 1 := by linear_combination -e
  rw [symmetricSketch_output hlam h, smul_add, smul_smul, smul_smul, e, e', one_smul,
    add_sub_cancel_right]

section Error

variable {R : Type} [Fintype R] [DecidableEq R]

lemma trace_mul_nonneg {n : Type} [Fintype n] [DecidableEq n] {A B : Matrix n n ℂ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : 0 ≤ (A * B).trace.re := by
  obtain ⟨m, v, rfl⟩ := Matrix.posSemidef_iff_eq_sum_vecMulVec.mp hA
  rw [Matrix.sum_mul, Matrix.trace_sum, Complex.re_sum]
  refine Finset.sum_nonneg fun i _ => ?_
  rw [Matrix.vecMulVec_mul, Matrix.trace_vecMulVec, dotProduct_comm, ← Matrix.dotProduct_mulVec]
  exact (Complex.le_def.mp (hB.dotProduct_mulVec_nonneg (v i))).1

lemma extend_oracle_posSemidef (f : X → Bool) {ρ : Matrix (X × R) (X × R) ℂ}
    (hρ : ρ.PosSemidef) : (extend (oracle f) ρ).PosSemidef := by
  have h := hρ.mul_mul_conjTranspose_same (Matrix.diagonal fun p : X × R => sgn (f p.1))
  convert h using 1
  ext p q
  simp [extend, oracle, Matrix.diagonal_mul, Matrix.mul_diagonal, Matrix.diagonal_conjTranspose,
    star_sgn]

lemma extend_dephase_posSemidef {ρ : Matrix (X × R) (X × R) ℂ}
    (hρ : ρ.PosSemidef) : (extend dephase ρ).PosSemidef := by
  have h : extend dephase ρ = ∑ z : X, (Matrix.diagonal fun p : X × R => if p.1 = z then (1:ℂ) else 0)
      * ρ * (Matrix.diagonal fun p : X × R => if p.1 = z then (1:ℂ) else 0)ᴴ := by
    ext p q
    rw [Matrix.sum_apply]
    simp only [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul, Matrix.mul_diagonal, extend,
      dephase, Pi.star_apply]
    by_cases hpq : p.1 = q.1
    · obtain ⟨x, r⟩ := p
      obtain ⟨y, s⟩ := q
      simp only at hpq
      subst hpq
      rw [Finset.sum_eq_single x (by intro b _ hb; simp [hb.symm]) (by simp)]
      simp
    · simp only [hpq, ite_false]
      symm
      refine Finset.sum_eq_zero fun z _ => ?_
      by_cases h1 : p.1 = z
      · have : ¬ q.1 = z := fun h => hpq (h1.trans h.symm)
        simp [this]
      · simp [h1]
  rw [h]
  exact Matrix.posSemidef_sum _ fun z _ => hρ.mul_mul_conjTranspose_same _

/-- A mixture with weight `1 - c` on the wrong channel is off by at most `2 (1 - c)`. -/
lemma diamondLE_of_mixture {Φ : Matrix X X ℂ → Matrix X X ℂ} {f : X → Bool} {c : ℝ}
    (hc : c ≤ 1) (h : ∀ ρ, Φ ρ = (c : ℂ) • oracle f ρ + (1 - c : ℂ) • dephase ρ) :
    DiamondLE Φ (oracle f) (2 * (1 - c)) := by
  intro R _ _ ρ E hρ htr hE hE1
  have e : extend Φ ρ - extend (oracle f) ρ =
      ((1 - c : ℝ) : ℂ) • (extend dephase ρ - extend (oracle f) ρ) := by
    ext p q
    simp only [extend, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have e1 := congrFun (congrFun (h fun x y => ρ (x, p.2) (y, q.2)) p.1) q.1
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul] at e1
    rw [e1]
    push_cast
    ring
  have h1 := trace_mul_nonneg hE (extend_oracle_posSemidef f hρ)
  have h2 := trace_mul_nonneg hE1 (extend_dephase_posSemidef hρ)
  have h3 : (extend dephase ρ).trace = 1 := by
    rw [← htr]; simp [Matrix.trace, extend, dephase]
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.trace_sub, h3, Complex.sub_re, Complex.one_re] at h2
  rw [e, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Complex.re_ofReal_mul, Matrix.mul_sub,
    Matrix.trace_sub, Complex.sub_re]
  nlinarith

end Error

/-- **Upper bound.** `π² / (2 ε) + ε / 8` samples per address are enough for diamond
error `ε`. -/
theorem exists_protocol {ε : ℝ} (hε : 0 < ε) (hε2 : ε ≤ 2) :
    ∃ P : Protocol X ℂ, P.rate = Real.pi ^ 2 / (2 * ε) + ε / 8 ∧
      ∀ f, DiamondLE (P.output f) (oracle f) ε := by
  have hpi := Real.pi_gt_three
  set lam := Real.pi ^ 2 / (2 * ε) + ε / 8 with hlam
  have hlam0 : 0 < lam := by positivity
  have e1 : 2 * ε * lam = Real.pi ^ 2 + ε ^ 2 / 4 := by rw [hlam]; field_simp; ring
  set s := Real.pi / (2 * lam) with hs
  have hs0 : 0 ≤ s := by positivity
  have hs1 : s ≤ 1 := by
    rw [hs, div_le_one (by positivity)]
    nlinarith
  have hsin : Real.sin (Real.arcsin s) = s := Real.sin_arcsin (by linarith) hs1
  have hcos : 2 * lam * (1 - Real.cos (Real.arcsin s)) = ε / 2 := by
    rw [Real.cos_arcsin]
    have : 1 - s ^ 2 = (1 - ε / (4 * lam)) ^ 2 := by
      rw [hs]; field_simp; nlinarith
    rw [this, Real.sqrt_sq]
    · field_simp; ring
    · rw [sub_nonneg, div_le_one (by positivity)]; nlinarith
  refine ⟨symmetricSketch X lam (Real.arcsin s) hlam0.le, symmetricSketch_rate _ _ _, fun f => ?_⟩
  have h := diamondLE_of_mixture (f := f) (c := Real.exp (-(ε / 2)))
    (Φ := (symmetricSketch X lam (Real.arcsin s) hlam0.le).output f)
    (by rw [Real.exp_le_one_iff]; linarith)
    (fun ρ => by
      have h := symmetricSketch_output hlam0.le (α := Real.arcsin s)
        (by rw [hsin, hs]; field_simp) f ρ
      rw [hcos] at h
      exact h)
  intro R _ _ ρ E h1 h2 h3 h4
  refine (h R ρ E h1 h2 h3 h4).trans ?_
  linarith [Real.add_one_le_exp (-(ε / 2))]

end QOS
