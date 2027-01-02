/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Sketch

/-!
# Real-valued and noisy data

A sample is now a pair `(x, w)` with `w ∈ [-1, 1]`, and `w` may be random for given `x`.
Turn the phase of `x` by `+β` with probability `(1 + w) / 2` and by `-β` otherwise. Only the
mean `v x` of `w` matters. The averaged channel is exactly the phase gate
`|x⟩ ↦ exp (i Φ v x) |x⟩` with probability `c`, and a measurement of the address otherwise.
The probability `c` is the same for every `v`: noise in `w` costs nothing extra.
-/

open InnerProductGeometry Matrix NormedSpace
open scoped ComplexOrder

namespace QOS

variable {X : Type} [Fintype X] [DecidableEq X]

/-- The mean phase factor of one sample with mean value `v`. -/
noncomputable def meanPhase (β v : ℝ) : ℂ := Real.cos β + (v * Real.sin β : ℝ) * Complex.I

lemma meanPhase_eq (β v : ℝ) :
    ((1 + v) / 2 : ℝ) * Complex.exp (β * Complex.I) +
      ((1 - v) / 2 : ℝ) * Complex.exp (-β * Complex.I) = meanPhase β v := by
  rw [meanPhase, Complex.exp_mul_I, Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg]
  push_cast
  ring

lemma norm_meanPhase_le (β : ℝ) {v : ℝ} (hv : |v| ≤ 1) : ‖meanPhase β v‖ ≤ 1 := by
  have h : ‖meanPhase β v‖ ^ 2 ≤ 1 := by
    rw [← Complex.normSq_eq_norm_sq, meanPhase, Complex.normSq_add_mul_I]
    have h1 : v ^ 2 ≤ 1 := by rw [← sq_abs]; nlinarith [abs_nonneg v]
    nlinarith [Real.sin_sq_add_cos_sq β, mul_le_mul_of_nonneg_right h1 (sq_nonneg (Real.sin β))]
  nlinarith [norm_nonneg (meanPhase β v)]

/-- The channel on the sampled address whose mean phase factor is `z`. -/
noncomputable def scalarGate (z : ℂ) (hz : ‖z‖ ≤ 1) : Gate ℂ where
  n := 1
  kraus := ![z • 1, (Real.sqrt (1 - ‖z‖ ^ 2) : ℂ) • 1]
  complete := by
    have h : star z * z = (‖z‖ ^ 2 : ℝ) := by
      change (starRingEnd ℂ) z * z = _
      rw [← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq]
    have h1 : 0 ≤ 1 - ‖z‖ ^ 2 := by nlinarith [norm_nonneg z]
    have h2 : star (Real.sqrt (1 - ‖z‖ ^ 2) : ℂ) * (Real.sqrt (1 - ‖z‖ ^ 2) : ℂ) =
        ((1 - ‖z‖ ^ 2 : ℝ) : ℂ) := by
      change (starRingEnd ℂ) _ * _ = _
      rw [Complex.conj_ofReal, ← Complex.ofReal_mul, Real.mul_self_sqrt h1]
    rw [Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, star_smul, star_one, smul_mul_smul_comm,
      one_mul, h, h2, ← add_smul]
    rw [← Complex.ofReal_add]
    simp

lemma flow_smul_one (lam : ℝ) (z : ℂ) :
    flow lam (z • (1 : ℂ →L[ℂ] ℂ)) = Complex.exp (lam * (z - 1)) • 1 := by
  have h : (lam : ℂ) • (z • (1 : ℂ →L[ℂ] ℂ) - 1) =
      algebraMap ℂ (ℂ →L[ℂ] ℂ) (lam * (z - 1)) := by
    rw [Algebra.algebraMap_eq_smul_one]
    module
  let _ : NormedAlgebra ℚ (ℂ →L[ℂ] ℂ) := NormedAlgebra.restrictScalars ℚ ℂ _
  rw [flow, h, ← algebraMap_exp_comm, Algebra.algebraMap_eq_smul_one, ← Complex.exp_eq_exp_ℂ]

/-- The averaged sketch for data with mean values `v`: a Poisson number of samples with
mean `lam` per address. -/
noncomputable def realSketch (lam β : ℝ) (v : X → ℝ) (hv : ∀ x, |v x| ≤ 1) (ρ : Matrix X X ℂ) :
    Matrix X X ℂ :=
  fun x y => tr (poissonStage lam (fun z => scalarGate (meanPhase β (v z))
    (norm_meanPhase_le β (hv z))) (fun x y => ρ x y • 1) x y)

/-- The phase gate `|x⟩ ↦ exp (i θ x) |x⟩`. -/
noncomputable def phases (θ : X → ℝ) (ρ : Matrix X X ℂ) : Matrix X X ℂ :=
  fun x y => Complex.exp (θ x * Complex.I) * ρ x y * star (Complex.exp (θ y * Complex.I))

lemma tr_smul_one (z : ℂ) : tr (z • (1 : ℂ →L[ℂ] ℂ)) = z := by
  rw [map_smul, tr_apply]
  have : LinearMap.trace ℂ ℂ ((1 : ℂ →L[ℂ] ℂ) : ℂ →ₗ[ℂ] ℂ) = 1 := by
    change LinearMap.trace ℂ ℂ LinearMap.id = 1
    rw [LinearMap.trace_id]; simp
  rw [this, smul_eq_mul, mul_one]

lemma phase_mul_star (t : ℝ) :
    Complex.exp (t * Complex.I) * star (Complex.exp (t * Complex.I)) = 1 := by
  change _ * (starRingEnd ℂ) _ = 1
  rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.norm_exp_ofReal_mul_I]
  simp

/-- **Exact channel for real-valued data.** -/
theorem realSketch_output {lam β Φ : ℝ} (h : lam * Real.sin β = Φ) (v : X → ℝ)
    (hv : ∀ x, |v x| ≤ 1) (ρ : Matrix X X ℂ) :
    realSketch lam β v hv ρ =
      (Real.exp (-(2 * lam * (1 - Real.cos β))) : ℂ) • phases (fun x => Φ * v x) ρ +
        (1 - Real.exp (-(2 * lam * (1 - Real.cos β))) : ℂ) • dephase ρ := by
  have hk : ∀ z, Complex.exp (lam * (meanPhase β (v z) - 1)) =
      Real.exp (-(lam * (1 - Real.cos β))) * Complex.exp ((Φ * v z : ℝ) * Complex.I) := by
    intro z
    rw [Complex.ofReal_exp, ← Complex.exp_add, ← h, meanPhase]
    congr 1
    push_cast
    ring
  have hsq : (Real.exp (-(lam * (1 - Real.cos β))) : ℂ) * Real.exp (-(lam * (1 - Real.cos β))) =
      Real.exp (-(2 * lam * (1 - Real.cos β))) := by
    rw [← Complex.ofReal_mul, ← Real.exp_add]; congr 2; ring
  funext x y
  simp only [realSketch, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, phases, dephase]
  by_cases hxy : x = y
  · subst hxy
    rw [tr_poissonStage, tr_smul_one]
    simp only [ite_true]
    linear_combination (-(Real.exp (-(2 * lam * (1 - Real.cos β))) : ℂ) * ρ x x) *
      phase_mul_star (Φ * v x)
  · have e : ∀ z, (scalarGate (meanPhase β (v z)) (norm_meanPhase_le β (hv z))).kraus 0 =
        meanPhase β (v z) • 1 := fun z => rfl
    rw [poissonStage_off _ _ _ hxy, e, e, flow_smul_one, flow_smul_one, star_smul, star_one,
      smul_mul_smul_comm, one_mul, smul_mul_smul_comm, one_mul, tr_smul_one, hk, hk, star_mul']
    have hr : star ((Real.exp (-(lam * (1 - Real.cos β))) : ℝ) : ℂ) =
        Real.exp (-(lam * (1 - Real.cos β))) := Complex.conj_ofReal _
    simp only [hxy, ite_false, mul_zero, add_zero]
    rw [hr, ← hsq]
    ring

variable {R : Type} [Fintype R] [DecidableEq R]

lemma extend_phases_posSemidef (θ : X → ℝ) {ρ : Matrix (X × R) (X × R) ℂ}
    (hρ : ρ.PosSemidef) : (extend (phases θ) ρ).PosSemidef := by
  have h := hρ.mul_mul_conjTranspose_same
    (Matrix.diagonal fun p : X × R => Complex.exp (θ p.1 * Complex.I))
  convert h using 1
  ext p q
  simp [extend, phases, Matrix.diagonal_mul, Matrix.mul_diagonal, Matrix.diagonal_conjTranspose]

/-- **Error for real-valued data.** The same for all values and all noise. -/
theorem realSketch_error {lam β Φ : ℝ} (hlam : 0 ≤ lam) (h : lam * Real.sin β = Φ) (v : X → ℝ)
    (hv : ∀ x, |v x| ≤ 1) :
    DiamondLE (realSketch lam β v hv) (phases fun x => Φ * v x)
      (2 * (1 - Real.exp (-(2 * lam * (1 - Real.cos β))))) := by
  set c := Real.exp (-(2 * lam * (1 - Real.cos β))) with hc
  have hc1 : c ≤ 1 := by
    rw [hc, Real.exp_le_one_iff, neg_nonpos]
    exact mul_nonneg (by linarith) (by linarith [Real.cos_le_one β])
  intro R _ _ ρ E hρ htr hE hE1
  set θ : X → ℝ := fun x => Φ * v x
  have e : extend (realSketch lam β v hv) ρ - extend (phases θ) ρ =
      ((1 - c : ℝ) : ℂ) • (extend dephase ρ - extend (phases θ) ρ) := by
    ext p q
    simp only [extend, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have e1 := congrFun (congrFun (realSketch_output h v hv
      fun x y => ρ (x, p.2) (y, q.2)) p.1) q.1
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul] at e1
    rw [e1, ← hc]
    push_cast
    ring
  have h1 := trace_mul_nonneg hE (extend_phases_posSemidef θ hρ)
  have h2 := trace_mul_nonneg hE1 (extend_dephase_posSemidef hρ)
  have h3 : (extend dephase ρ).trace = 1 := by
    rw [← htr]; simp [Matrix.trace, extend, dephase]
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.trace_sub, h3, Complex.sub_re, Complex.one_re] at h2
  rw [e, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Complex.re_ofReal_mul, Matrix.mul_sub,
    Matrix.trace_sub, Complex.sub_re]
  nlinarith

section LowerBound

attribute [local instance] InnerProductSpace.complexToReal

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- Multiplication by `exp (i t)` turns a vector by the angle `t`. -/
lemma angle_exp_smul {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] {r : H}
    (hr : ‖r‖ = 1) {Φ : ℝ} (h0 : 0 ≤ Φ) (h1 : Φ ≤ Real.pi / 2) :
    angle (Complex.exp ((-Φ : ℝ) * Complex.I) • r) (Complex.exp (Φ * Complex.I) • r) =
      2 * Φ := by
  have hn : ∀ t : ℝ, ‖Complex.exp (t * Complex.I) • r‖ = 1 := by
    intro t; rw [norm_smul, Complex.norm_exp_ofReal_mul_I, hr, one_mul]
  have hc : (starRingEnd ℂ) (Complex.exp ((-Φ : ℝ) * Complex.I)) = Complex.exp (Φ * Complex.I) := by
    rw [← Complex.exp_conj, map_mul, Complex.conj_ofReal, Complex.conj_I]
    congr 1; push_cast; ring
  have hi : (inner ℂ r r : ℂ) = 1 := by rw [inner_self_eq_norm_sq_to_K, hr]; simp
  rw [angle, hn, hn, one_mul, div_one, real_inner_eq_re_inner ℂ, inner_smul_left,
    inner_smul_right, hi, mul_one, hc, ← Complex.exp_add]
  have e : (Φ : ℂ) * Complex.I + Φ * Complex.I = ((2 * Φ : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [e]
  change Real.arccos (Complex.exp (((2 * Φ : ℝ) : ℂ) * Complex.I)).re = _
  rw [Complex.exp_ofReal_mul_I_re, Real.arccos_cos (by linarith) (by linarith)]

omit [Fintype X] [DecidableEq X] in
/-- **Limit for other phase angles.** To turn the phase by `+Φ` for one label and by `-Φ` for
the other, an address-local protocol has the same kind of limit. For `Φ = π / 2` this is
`Protocol.signal_le`. -/
theorem Protocol.phase_signal_le (P : Protocol X H) (x : X) {L Φ : ℝ} (hL : P.rate ≤ L)
    (hL0 : 0 ≤ L) (h0 : 0 ≤ Φ) (h1 : Φ ≤ Real.pi / 2) (h2 : Φ ^ 2 ≤ L + 1) :
    ‖(1 / 2 : ℝ) • (Complex.exp ((-Φ : ℝ) * Complex.I) • P.branch x false +
        Complex.exp (Φ * Complex.I) • P.branch x true)‖ ≤
      Real.exp (-Φ ^ 2 / (2 * (L + 1))) := by
  have hr : ‖P.ref x‖ = 1 := by
    have : ∀ (l : List (Stage X H)) (r : H), ‖l.foldl (fun ψ S => S.free x ψ) r‖ = ‖r‖ := by
      intro l
      induction l with
      | nil => intro r; rfl
      | cons S l ih => intro r; rw [List.foldl_cons, ih, S.norm_free]
    rw [Protocol.ref, this, P.anc_norm]
  have speed : ∀ b (t : ℝ), ∀ q : ℝ, 0 ≤ q → ‖Complex.exp (t * Complex.I) • P.branch x b‖ ≤
      Real.exp (-q * angle (Complex.exp (t * Complex.I) • P.ref x)
        (Complex.exp (t * Complex.I) • P.branch x b) + q ^ 2 * L / 2) := by
    intro b t q hq
    have hn : ∀ u : H, ‖Complex.exp (t * Complex.I) • u‖ = ‖u‖ := by
      intro u; rw [norm_smul, Complex.norm_exp_ofReal_mul_I, one_mul]
    have ha : angle (Complex.exp (t * Complex.I) • P.ref x)
        (Complex.exp (t * Complex.I) • P.branch x b) = angle (P.ref x) (P.branch x b) := by
      have hi : inner ℝ (Complex.exp (t * Complex.I) • P.ref x)
          (Complex.exp (t * Complex.I) • P.branch x b) = inner ℝ (P.ref x) (P.branch x b) := by
        rw [real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two,
          real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two,
          ← smul_add, hn, hn, hn]
      simp only [angle, hi, hn]
    rw [hn, ha]
    refine (P.branch_bound x b hq).trans (Real.exp_le_exp.mpr ?_)
    nlinarith [mul_le_mul_of_nonneg_left hL (sq_nonneg q)]
  refine two_label_bound hL0 h0 h2 (fun d => ?_) (speed false (-Φ)) (speed true Φ)
  have tri := angle_le_angle_add_angle (Complex.exp ((-Φ : ℝ) * Complex.I) • P.ref x) d
    (Complex.exp (Φ * Complex.I) • P.ref x)
  rw [angle_exp_smul hr h0 h1, angle_comm _ d] at tri
  exact tri

end LowerBound

end QOS
