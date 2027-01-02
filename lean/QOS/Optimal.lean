/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Sketch

/-!
# The best rate, up to about one sample per address

Write `δ = (ε / 2) / (1 - 1/N)` and `ℓ = log (1 / (1 - δ))`. The symmetric sketch reaches
diamond error `ε` with exactly `π² / (4 ℓ) + ℓ / 4` samples per address, and by
`Protocol.rate_ge` no address-local protocol needs fewer than `π² / (4 ℓ) - 1`.
-/

open Matrix
open scoped ComplexOrder

namespace QOS

variable {X : Type} [Fintype X] [DecidableEq X] {R : Type} [Fintype R] [DecidableEq R]

/-- The projector on address `z`, as a matrix on address ⊗ reference. -/
def onAddress (R : Type) [DecidableEq R] (z : X) : Matrix (X × R) (X × R) ℂ :=
  Matrix.diagonal fun p => if p.1 = z then 1 else 0

/-- **Pinching.** Measuring an address keeps at least the fraction `1 / N` of any state. -/
lemma pinching (ρ : Matrix (X × R) (X × R) ℂ) (hρ : ρ.PosSemidef) :
    ((Fintype.card X : ℂ) • extend dephase ρ - ρ).PosSemidef := by
  have h : ((2⁻¹ : ℝ) • ∑ x : X, ∑ y : X,
      (onAddress R x - onAddress R y) * ρ * (onAddress R x - onAddress R y)ᴴ).PosSemidef := by
    refine PosSemidef.smul (posSemidef_sum _ fun x _ => posSemidef_sum _ fun y _ => ?_)
      (by norm_num)
    exact hρ.mul_mul_conjTranspose_same _
  convert h using 1
  ext p q
  have e : ∀ x y : X, ((onAddress R x - onAddress R y) * ρ *
      (onAddress R x - onAddress R y)ᴴ) p q =
      ((if p.1 = x then 1 else 0) - (if p.1 = y then 1 else 0)) * ρ p q *
        ((if q.1 = x then 1 else 0) - (if q.1 = y then 1 else 0)) := by
    intro x y
    rw [onAddress, onAddress, Matrix.diagonal_sub, Matrix.diagonal_conjTranspose,
      Matrix.mul_diagonal, Matrix.diagonal_mul]
    congr 1
    simp only [Pi.star_apply, star_sub]
    split_ifs <;> simp
  simp only [Matrix.smul_apply, Matrix.sum_apply, e, Matrix.sub_apply]
  by_cases hpq : p.1 = q.1
  · obtain ⟨x, r⟩ := p
    obtain ⟨y, s⟩ := q
    obtain rfl : x = y := hpq
    simp [extend, dephase, mul_sub, sub_mul, Finset.sum_sub_distrib]
    ring
  · simp [extend, dephase, hpq, mul_sub, sub_mul, Finset.sum_sub_distrib]
    ring

/-- The error of a mixture with the measured address, with the exact factor `1 - 1/N`. -/
lemma diamondLE_of_mixture_sharp [Nonempty X] {Φ : Matrix X X ℂ → Matrix X X ℂ} {f : X → Bool}
    {c : ℝ} (hc : c ≤ 1)
    (h : ∀ ρ, Φ ρ = (c : ℂ) • oracle f ρ + (1 - c : ℂ) • dephase ρ) :
    DiamondLE Φ (oracle f) (2 * (1 - c) * (1 - (Fintype.card X : ℝ)⁻¹)) := by
  intro R _ _ ρ E hρ htr hE hE1
  have hN : (0 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.card_pos
  have e : extend Φ ρ - extend (oracle f) ρ =
      ((1 - c : ℝ) : ℂ) • (extend dephase ρ - extend (oracle f) ρ) := by
    ext p q
    have e1 := congrFun (congrFun (h fun x y => ρ (x, p.2) (y, q.2)) p.1) q.1
    simp only [extend, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    rw [e1]
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    push_cast
    ring
  have hO := extend_oracle_posSemidef f hρ
  have hd : extend dephase (extend (oracle f) ρ) = extend dephase ρ := by
    ext p q
    simp only [extend, dephase, oracle]
    split_ifs with hpq
    · rw [hpq, mul_right_comm, sgn_mul_self, one_mul]
    · rfl
  have hP := pinching _ hO
  rw [hd] at hP
  have t1 := trace_mul_nonneg hE1 hP
  have t2 := trace_mul_nonneg hE hO
  have trO : (extend (oracle f) ρ).trace = 1 := by
    rw [← htr]
    refine Finset.sum_congr rfl fun p _ => ?_
    change sgn (f p.1) * ρ (p.1, p.2) (p.1, p.2) * sgn (f p.1) = _
    rw [mul_right_comm, sgn_mul_self, one_mul]; rfl
  have trD : (extend dephase ρ).trace = 1 := by
    rw [← htr]; simp [Matrix.trace, extend, dephase]
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_smul] at t1
  simp only [Matrix.trace_sub, Matrix.trace_smul, trO, trD, Complex.sub_re, smul_eq_mul,
    Complex.mul_re, Complex.natCast_re, Complex.natCast_im, zero_mul, sub_zero, mul_one,
    Complex.one_re] at t1
  rw [e, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Complex.re_ofReal_mul, Matrix.mul_sub,
    Matrix.trace_sub, Complex.sub_re]
  set a := (E * extend dephase ρ).trace.re
  set b := (E * extend (oracle f) ρ).trace.re
  have key : a - b ≤ 1 - (Fintype.card X : ℝ)⁻¹ := by
    have h1 : (1 : ℝ) ≤ Fintype.card X := by exact_mod_cast Fintype.card_pos
    have h2 : (Fintype.card X : ℝ) * (a - b) ≤ Fintype.card X * (1 - (Fintype.card X : ℝ)⁻¹) := by
      rw [mul_sub, mul_sub, mul_inv_cancel₀ hN.ne', mul_one]
      nlinarith
    exact le_of_mul_le_mul_left h2 hN
  nlinarith

/-- **Upper bound, sharp form.** Compare `Protocol.rate_ge`: the two rates differ by
`1 + log (1 / (1 - δ)) / 4`. -/
theorem exists_protocol_sharp [Nonempty X] {ε δ : ℝ}
    (hδ : (1 - (Fintype.card X : ℝ)⁻¹) * δ = ε / 2) (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    ∃ P : Protocol X ℂ,
      P.rate = Real.pi ^ 2 / (4 * Real.log (1 / (1 - δ))) + Real.log (1 / (1 - δ)) / 4 ∧
      ∀ f, DiamondLE (P.output f) (oracle f) ε := by
  set l := Real.log (1 / (1 - δ)) with hl
  have hl0 : 0 < l := Real.log_pos (by rw [lt_div_iff₀ (by linarith)]; linarith)
  have hexp : Real.exp (-l) = 1 - δ := by
    rw [hl, one_div, Real.log_inv, neg_neg, Real.exp_log (by linarith)]
  have hπ := Real.pi_pos
  set τ := l / Real.pi with hτ
  have hτ0 : 0 < τ := by positivity
  have hs : √(1 + τ ^ 2) * √(1 + τ ^ 2) = 1 + τ ^ 2 := Real.mul_self_sqrt (by positivity)
  have hsin : Real.sin (2 * Real.arctan τ) = 2 * τ / (1 + τ ^ 2) := by
    rw [Real.sin_two_mul, Real.sin_arctan, Real.cos_arctan]
    calc 2 * (τ / √(1 + τ ^ 2)) * (1 / √(1 + τ ^ 2))
        = 2 * τ / (√(1 + τ ^ 2) * √(1 + τ ^ 2)) := by field_simp
      _ = _ := by rw [hs]
  have hcos : 1 - Real.cos (2 * Real.arctan τ) = 2 * τ ^ 2 / (1 + τ ^ 2) := by
    rw [Real.cos_two_mul, Real.cos_arctan, div_pow, Real.sq_sqrt (by positivity)]
    field_simp
    ring
  set lam := Real.pi ^ 2 / (4 * l) + l / 4 with hlam
  have hlam0 : 0 ≤ lam := by positivity
  have hlamτ : lam = Real.pi * (1 + τ ^ 2) / (4 * τ) := by
    rw [hlam, hτ]; field_simp
  have h1 : lam * Real.sin (2 * Real.arctan τ) = Real.pi / 2 := by
    rw [hsin, hlamτ]; field_simp; ring
  have h2 : 2 * lam * (1 - Real.cos (2 * Real.arctan τ)) = l := by
    rw [hcos, hlamτ]
    have : l = Real.pi * τ := by rw [hτ]; field_simp
    rw [this]; field_simp; ring
  refine ⟨symmetricSketch X lam (2 * Real.arctan τ) hlam0, symmetricSketch_rate _ _ _, fun f => ?_⟩
  have h3 := diamondLE_of_mixture_sharp (c := 1 - δ)
    (Φ := (symmetricSketch X lam (2 * Real.arctan τ) hlam0).output f) (f := f) (by linarith)
    (fun ρ => by
      have := symmetricSketch_output hlam0 h1 f ρ
      rw [h2, hexp] at this
      exact_mod_cast this)
  have e : 2 * (1 - (1 - δ)) * (1 - (Fintype.card X : ℝ)⁻¹) = ε := by linarith
  rwa [e] at h3

end QOS
