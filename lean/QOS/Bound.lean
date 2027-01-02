/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Protocol

/-!
# No address-local protocol beats `π² / (2 ε)` samples per address (up to a constant)
-/

open InnerProductGeometry Matrix
open scoped ComplexOrder

namespace QOS

attribute [local instance] InnerProductSpace.complexToReal

variable {X : Type} [Fintype X] [DecidableEq X]

/-- `(-1) ^ b`. -/
def sgn (b : Bool) : ℂ := if b then -1 else 1

/-- The phase oracle `ρ ↦ U ρ U†` with `U |x⟩ = (-1) ^ f x |x⟩`. -/
def oracle (f : X → Bool) (ρ : Matrix X X ℂ) : Matrix X X ℂ :=
  fun x y => sgn (f x) * ρ x y * sgn (f y)

/-- A map on the address register, applied to half of a state on address ⊗ reference. -/
def extend {R : Type} (Φ : Matrix X X ℂ → Matrix X X ℂ) (ρ : Matrix (X × R) (X × R) ℂ) :
    Matrix (X × R) (X × R) ℂ :=
  fun p q => Φ (fun x y => ρ (x, p.2) (y, q.2)) p.1 q.1

/-- `Φ` and `Ψ` are within `ε` in diamond distance (without a factor 1/2): for every state
shared with a reference system and every test `0 ≤ E ≤ 1`, twice the difference of the
acceptance probabilities is at most `ε`. -/
def DiamondLE (Φ Ψ : Matrix X X ℂ → Matrix X X ℂ) (ε : ℝ) : Prop :=
  ∀ (R : Type) [Fintype R] [DecidableEq R] (ρ E : Matrix (X × R) (X × R) ℂ),
    ρ.PosSemidef → ρ.trace = 1 → E.PosSemidef → (1 - E).PosSemidef →
      2 * ((E * (extend Φ ρ - extend Ψ ρ)).trace).re ≤ ε

/-- Entrywise multiplication by `C`. -/
def schur (C : X → X → ℂ) (ρ : Matrix X X ℂ) : Matrix X X ℂ := fun x y => ρ x y * C x y

/-- The maximally entangled vector, with signs. -/
noncomputable def omega (f : X → Bool) : X × X → ℂ :=
  fun p => if p.1 = p.2 then sgn (f p.1) * ((Real.sqrt (Fintype.card X))⁻¹ : ℝ) else 0

lemma sgn_mul_self (b : Bool) : sgn b * sgn b = 1 := by cases b <;> simp [sgn]
lemma star_sgn (b : Bool) : star (sgn b) = sgn b := by cases b <;> simp [sgn]

omit [DecidableEq X] in
lemma sqrt_card_mul [Nonempty X] :
    (((Real.sqrt (Fintype.card X))⁻¹ : ℝ) : ℂ) * ((Real.sqrt (Fintype.card X))⁻¹ : ℝ) =
      (Fintype.card X : ℂ)⁻¹ := by
  rw [← Complex.ofReal_mul, ← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  push_cast; rfl

/-- The projector on `omega f`. -/
noncomputable def proj (f : X → Bool) : Matrix (X × X) (X × X) ℂ :=
  vecMulVec (omega f) (star (omega f))

lemma proj_apply [Nonempty X] (f : X → Bool) (p q : X × X) :
    proj f p q = if p.1 = p.2 ∧ q.1 = q.2 then
      sgn (f p.1) * sgn (f q.1) * (Fintype.card X : ℂ)⁻¹ else 0 := by
  rw [proj, vecMulVec_apply, Pi.star_apply, omega, omega]
  by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;> simp only [h1, h2, ite_true, ite_false,
    and_true, and_false, star_zero, mul_zero, zero_mul, star_mul', star_sgn]
  rw [← sqrt_card_mul]
  simp
  ring

/-- The overlap of `proj f` with any matrix. -/
lemma trace_proj_mul [Nonempty X] (f : X → Bool) (A : Matrix (X × X) (X × X) ℂ) :
    (proj f * A).trace =
      (Fintype.card X : ℂ)⁻¹ * ∑ x, ∑ y, sgn (f x) * sgn (f y) * A (y, y) (x, x) := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, proj_apply, Fintype.sum_prod_type]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.sum_eq_single x (by intro b _ hb; simp [hb.symm]) (by simp), Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [Finset.sum_eq_single y (by intro b _ hb; simp [hb.symm]) (by simp)]
  simp
  ring

lemma proj_sq [Nonempty X] (f : X → Bool) : proj f * proj f = proj f := by
  have hN : (Fintype.card X : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have h : star (omega f) ⬝ᵥ omega f = 1 := by
    simp only [dotProduct, Pi.star_apply, omega, Fintype.sum_prod_type]
    have : ∀ x : X, ∑ y, star (if x = y then sgn (f x) *
        (((Real.sqrt (Fintype.card X))⁻¹ : ℝ) : ℂ) else 0) * (if x = y then sgn (f x) *
        (((Real.sqrt (Fintype.card X))⁻¹ : ℝ) : ℂ) else 0) = (Fintype.card X : ℂ)⁻¹ := by
      intro x
      rw [Finset.sum_eq_single x (by intro b _ hb; simp [hb.symm]) (by simp)]
      simp only [ite_true, star_mul', star_sgn]
      rw [mul_mul_mul_comm, sgn_mul_self, one_mul, ← sqrt_card_mul]
      simp
    rw [Finset.sum_congr rfl fun x _ => this x, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hN]
  rw [proj, vecMulVec_mul_vecMulVec, h]
  simp

lemma proj_posSemidef (f : X → Bool) : (proj f).PosSemidef :=
  posSemidef_vecMulVec_self_star _

lemma one_sub_proj_posSemidef [Nonempty X] (f : X → Bool) : (1 - proj f).PosSemidef := by
  have h : (1 - proj f)ᴴ * (1 - proj f) = 1 - proj f := by
    rw [conjTranspose_sub, conjTranspose_one, (proj_posSemidef f).isHermitian.eq, sub_mul,
      one_mul, mul_sub, mul_one, proj_sq]
    abel
  rw [← h]
  exact posSemidef_conjTranspose_mul_self _

/-- Overlap of the output with the ideal output, on a maximally entangled input. -/
noncomputable def fidelity (C : X → X → ℂ) (f : X → Bool) : ℝ :=
  ((Fintype.card X : ℝ) ^ 2)⁻¹ * ∑ x, ∑ y, (sgn (f x) * sgn (f y) * C x y).re

/-- A small diamond distance forces a large overlap. -/
lemma fidelity_of_diamondLE [Nonempty X] {C : X → X → ℂ} (hC : ∀ x, C x x = 1)
    {f : X → Bool} {ε : ℝ} (h : DiamondLE (schur C) (oracle f) ε) :
    2 * (1 - fidelity C f) ≤ ε := by
  have hN : (Fintype.card X : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have htr : (proj (fun _ : X => false)).trace = 1 := by
    simp only [trace, diag_apply, proj_apply, Fintype.sum_prod_type, and_self, sgn_mul_self,
      one_mul]
    simp [hN]
  have h1 := h X (proj fun _ => false) (1 - proj f) (proj_posSemidef _) htr
    (one_sub_proj_posSemidef f) (by simpa using proj_posSemidef f)
  have ta : (extend (schur C) (proj fun _ : X => false)).trace = 1 := by
    rw [← htr]
    simp [trace, extend, schur, hC]
  have tb : (extend (oracle f) (proj fun _ : X => false)).trace = 1 := by
    rw [← htr]
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [diag_apply, extend, oracle]
    rw [mul_right_comm, sgn_mul_self, one_mul]
  have pa : ((proj f * extend (schur C) (proj fun _ : X => false)).trace).re = fidelity C f := by
    rw [trace_proj_mul, Finset.sum_comm]
    have e : ∀ y x : X, sgn (f x) * sgn (f y) *
        extend (schur C) (proj fun _ : X => false) (y, y) (x, x) =
        (Fintype.card X : ℂ)⁻¹ * (sgn (f y) * sgn (f x) * C y x) := by
      intro y x
      have : extend (schur C) (proj fun _ : X => false) (y, y) (x, x) =
          (Fintype.card X : ℂ)⁻¹ * C y x := by simp [extend, schur, proj_apply, sgn]
      rw [this]
      ring
    simp_rw [e, ← Finset.mul_sum]
    rw [← mul_assoc, fidelity]
    have e2 : (Fintype.card X : ℂ)⁻¹ * (Fintype.card X : ℂ)⁻¹ =
        ((((Fintype.card X : ℝ) ^ 2)⁻¹ : ℝ) : ℂ) := by push_cast; rw [sq, mul_inv]
    rw [e2, Complex.re_ofReal_mul]
    simp only [Complex.re_sum]
  have pb : (proj f * extend (oracle f) (proj fun _ : X => false)).trace = 1 := by
    rw [trace_proj_mul]
    have e : ∀ x y : X, sgn (f x) * sgn (f y) *
        extend (oracle f) (proj fun _ : X => false) (y, y) (x, x) = (Fintype.card X : ℂ)⁻¹ := by
      intro x y
      have : extend (oracle f) (proj fun _ : X => false) (y, y) (x, x) =
          sgn (f y) * (Fintype.card X : ℂ)⁻¹ * sgn (f x) := by
        simp [extend, oracle, proj_apply, sgn]
      rw [this]
      linear_combination ((Fintype.card X : ℂ)⁻¹ * (sgn (f y) * sgn (f y))) * sgn_mul_self (f x) +
        (Fintype.card X : ℂ)⁻¹ * sgn_mul_self (f y)
    simp_rw [e]
    simp [Finset.card_univ]
  rw [mul_sub, trace_sub, sub_mul, sub_mul, one_mul, one_mul, trace_sub, trace_sub, ta, tb, pb]
    at h1
  simp only [Complex.sub_re, Complex.one_re, pa] at h1
  linarith

/-- Summing over all functions, two different values are independent. -/
lemma sum_two_values {x y : X} (hxy : x ≠ y) (F : Bool → Bool → ℝ) :
    4 * ∑ f : X → Bool, F (f x) (f y) = (Fintype.card (X → Bool) : ℝ) * ∑ b, ∑ b', F b b' := by
  have flip : ∀ (z : X) (G : (X → Bool) → ℝ),
      ∑ f : X → Bool, G f = ∑ f : X → Bool, G (Function.update f z (!f z)) := by
    intro z G
    let e : (X → Bool) ≃ (X → Bool) := Function.Involutive.toPerm
      (fun f => Function.update f z (!f z)) (by intro f; ext w; by_cases h : w = z <;> simp [h])
    exact (Equiv.sum_comp e G).symm
  have h1 : ∑ f : X → Bool, F (f x) (f y) = ∑ f : X → Bool, F (!f x) (f y) := by
    rw [flip x]; simp [hxy.symm]
  have h2 : ∑ f : X → Bool, F (f x) (f y) = ∑ f : X → Bool, F (f x) (!f y) := by
    rw [flip y]; simp [hxy]
  have h3 : ∑ f : X → Bool, F (f x) (f y) = ∑ f : X → Bool, F (!f x) (!f y) := by
    rw [h1, flip y]; simp [hxy]
  have h4 : ∀ f : X → Bool, F (f x) (f y) + F (!f x) (f y) + F (f x) (!f y) + F (!f x) (!f y) =
      ∑ b, ∑ b', F b b' := by
    intro f
    cases f x <;> cases f y <;> simp <;> ring
  calc 4 * ∑ f : X → Bool, F (f x) (f y)
      = ∑ f : X → Bool, (F (f x) (f y) + F (!f x) (f y) + F (f x) (!f y) + F (!f x) (!f y)) := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, ← h1, ← h2,
          ← h3]
        ring
    _ = _ := by simp_rw [h4]; simp [Finset.card_univ]; ring

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- The entries by which a protocol multiplies. -/
noncomputable def Protocol.coeff (P : Protocol X H) (f : X → Bool) (x y : X) : ℂ :=
  if x = y then 1 else inner ℂ (P.branch y (f y)) (P.branch x (f x))

/-- Half the difference between the two possible ancilla states at address `x`. -/
noncomputable def Protocol.signal (P : Protocol X H) (x : X) : H :=
  (1 / 2 : ℝ) • (P.branch x false - P.branch x true)

omit [Fintype X] [DecidableEq X] in
lemma Protocol.signal_le (P : Protocol X H) (x : X) {L : ℝ} (hL : P.rate ≤ L)
    (hL2 : 3 / 2 ≤ L) : ‖P.signal x‖ ≤ Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) := by
  have h : ∀ b, ∀ q : ℝ, 0 ≤ q → ‖P.branch x b‖ ≤
      Real.exp (-q * angle (P.ref x) (P.branch x b) + q ^ 2 * L / 2) := by
    intro b q hq
    refine (P.branch_bound x b hq).trans (Real.exp_le_exp.mpr ?_)
    nlinarith [mul_le_mul_of_nonneg_left hL (sq_nonneg q)]
  exact half_difference_bound hL2 (h false) (h true)

/-- Averaged over all functions, the overlap is bounded. -/
lemma Protocol.sum_fidelity_le [Nonempty X] (P : Protocol X H) {L : ℝ} (hL : P.rate ≤ L)
    (hL2 : 3 / 2 ≤ L) :
    ∑ f, fidelity (P.coeff f) f ≤ (Fintype.card (X → Bool) : ℝ) *
      (1 - (1 - (Fintype.card X : ℝ)⁻¹) * (1 - Real.exp (-Real.pi ^ 2 / (4 * (L + 1))))) := by
  set B := Real.exp (-Real.pi ^ 2 / (4 * (L + 1))) with hB
  set T := (Fintype.card (X → Bool) : ℝ) with hT
  set N := (Fintype.card X : ℝ) with hN
  have hNpos : 0 < N := by rw [hN]; exact_mod_cast Fintype.card_pos
  have hT0 : 0 ≤ T := Nat.cast_nonneg _
  have pair : ∀ x y : X, ∑ f : X → Bool, (sgn (f x) * sgn (f y) * P.coeff f x y).re ≤
      T * (B + if x = y then 1 - B else 0) := by
    intro x y
    by_cases hxy : x = y
    · subst hxy
      simp [Protocol.coeff, sgn_mul_self, hT]
    · have e := sum_two_values hxy
        (fun b b' => (sgn b * sgn b' * inner ℂ (P.branch y b') (P.branch x b)).re)
      have e1 : ∑ b, ∑ b', (sgn b * sgn b' * inner ℂ (P.branch y b') (P.branch x b)).re =
          4 * (inner ℂ (P.signal y) (P.signal x)).re := by
        simp only [Protocol.signal, ← Complex.coe_smul, inner_smul_left, inner_smul_right,
          inner_sub_left, inner_sub_right, Fintype.sum_bool, sgn]
        simp
        ring
      have e2 : (inner ℂ (P.signal y) (P.signal x)).re ≤ B := by
        calc _ ≤ ‖P.signal y‖ * ‖P.signal x‖ := re_inner_le_norm (𝕜 := ℂ) _ _
          _ ≤ Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) * Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) := by
              gcongr
              · exact P.signal_le y hL hL2
              · exact P.signal_le x hL hL2
          _ = B := by
              rw [hB, ← Real.exp_add]; congr 1
              have : L + 1 ≠ 0 := by linarith
              field_simp; ring
      rw [e1] at e
      simp only [Protocol.coeff, hxy, ite_false, add_zero]
      nlinarith [mul_le_mul_of_nonneg_left e2 hT0]
  calc ∑ f, fidelity (P.coeff f) f
      = (N ^ 2)⁻¹ * ∑ x, ∑ y, ∑ f : X → Bool, (sgn (f x) * sgn (f y) * P.coeff f x y).re := by
        simp only [fidelity, ← Finset.mul_sum]
        rw [Finset.sum_comm]
        congr 1
        exact Finset.sum_congr rfl fun x _ => Finset.sum_comm
    _ ≤ (N ^ 2)⁻¹ * ∑ x, ∑ y, T * (B + if x = y then 1 - B else 0) := by
        gcongr with x _ y _
        exact pair x y
    _ = _ := by
        simp_rw [← Finset.mul_sum, Finset.sum_add_distrib]
        simp [Finset.card_univ, ← hN]
        field_simp
        ring

variable [FiniteDimensional ℂ H]

lemma Protocol.output_eq_schur (P : Protocol X H) (f : X → Bool) :
    P.output f = schur (P.coeff f) := by
  funext ρ x y
  exact P.output_apply f ρ x y

/-- **Lower bound.** If an address-local protocol is within `ε` of the phase oracle for every
function, then `ε / 2 ≥ (1 - 1/N) (1 - exp (-π² / (4 (L + 1))))`, where `L ≥ 3/2` is at
least the mean number of samples per address. -/
theorem Protocol.error_ge [Nonempty X] (P : Protocol X H) {ε L : ℝ} (hL : P.rate ≤ L)
    (hL2 : 3 / 2 ≤ L) (h : ∀ f, DiamondLE (P.output f) (oracle f) ε) :
    (1 - (Fintype.card X : ℝ)⁻¹) * (1 - Real.exp (-Real.pi ^ 2 / (4 * (L + 1)))) ≤ ε / 2 := by
  have h1 : ∀ f, 1 - ε / 2 ≤ fidelity (P.coeff f) f := by
    intro f
    have := fidelity_of_diamondLE (C := P.coeff f) (by intro x; simp [Protocol.coeff])
      (f := f) (ε := ε) (by rw [← P.output_eq_schur]; exact h f)
    linarith
  have h2 := (Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => h1 f).trans
    (P.sum_fidelity_le hL hL2)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h2
  have h3 : (0 : ℝ) < Fintype.card (X → Bool) := by exact_mod_cast Fintype.card_pos
  have h4 := le_of_mul_le_mul_left h2 h3
  linarith

/-- **Lower bound, solved for the number of samples.** Here `δ = (ε / 2) / (1 - 1/N)`. For
small `ε` the bound is `π² / (2 ε)` minus a constant. -/
theorem Protocol.rate_ge [Nontrivial X] (P : Protocol X H) {ε δ : ℝ}
    (hδ : (1 - (Fintype.card X : ℝ)⁻¹) * δ = ε / 2) (hδ0 : 0 < δ) (hδ1 : δ ≤ 3 / 5)
    (h : ∀ f, DiamondLE (P.output f) (oracle f) ε) :
    Real.pi ^ 2 / (4 * Real.log (1 / (1 - δ))) - 1 ≤ P.rate := by
  by_contra hlt
  push Not at hlt
  set T := Real.pi ^ 2 / (4 * Real.log (1 / (1 - δ))) - 1 with hT
  have hpi : (9.8596 : ℝ) < Real.pi ^ 2 := by nlinarith [Real.pi_gt_d2]
  have hlog0 : 0 < Real.log (1 / (1 - δ)) :=
    Real.log_pos (by rw [lt_div_iff₀ (by linarith)]; linarith)
  have hlog1 : Real.log (1 / (1 - δ)) < 0.98 := by
    rw [Real.log_lt_iff_lt_exp (by apply div_pos one_pos; linarith)]
    have h1 : 1 / (1 - δ) ≤ 5 / 2 := by rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith
    have h2 : (2.5 : ℝ) < Real.exp 0.98 := by
      have e : Real.exp 0.98 = Real.exp 1 * Real.exp (-0.02) := by
        rw [← Real.exp_add]; norm_num
      have h3 := Real.exp_one_gt_d9
      have h4 := Real.add_one_le_exp (-0.02 : ℝ)
      rw [e]
      nlinarith
    linarith
  have hT2 : 3 / 2 < T := by
    rw [hT, lt_sub_iff_add_lt, lt_div_iff₀ (by positivity)]
    nlinarith
  have hL : max P.rate (3 / 2) < T := max_lt hlt hT2
  have h1 := P.error_ge (le_max_left _ (3 / 2)) (le_max_right _ _) h
  set L := max P.rate (3 / 2) with hLdef
  have hL2 : 3 / 2 ≤ L := le_max_right _ _
  have hN : 0 < 1 - (Fintype.card X : ℝ)⁻¹ := by
    have : (1 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.one_lt_card
    have := inv_lt_one_of_one_lt₀ this
    linarith
  rw [← hδ] at h1
  have h2 := le_of_mul_le_mul_left h1 hN
  have h3 : Real.exp (-Real.pi ^ 2 / (4 * (L + 1))) < 1 - δ := by
    rw [← Real.exp_log (by linarith : 0 < 1 - δ)]
    refine Real.exp_lt_exp.mpr ?_
    have e : Real.log (1 - δ) = -Real.log (1 / (1 - δ)) := by rw [one_div, Real.log_inv]; ring
    rw [e, neg_div, neg_lt_neg_iff, lt_div_iff₀ (by linarith)]
    have h4 : (L + 1) < Real.pi ^ 2 / (4 * Real.log (1 / (1 - δ))) := by linarith
    rw [lt_div_iff₀ (by positivity)] at h4
    linarith
  linarith

end QOS
