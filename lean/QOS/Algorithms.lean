/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Sketch
import QOS.Queries

/-!
# Query algorithms that run on the symmetric sketch
-/

open Matrix
open scoped ComplexOrder

namespace QOS

variable {X : Type} [Fintype X] [DecidableEq X] {R : Type} [Fintype R] [DecidableEq R]

/-- Density matrices. -/
def states (n : Type) [Fintype n] [DecidableEq n] : Set (Matrix n n ℂ) :=
  {ρ | ρ.PosSemidef ∧ ρ.trace = 1}

lemma convex_states (n : Type) [Fintype n] [DecidableEq n] : Convex ℝ (states n) := by
  intro ρ hρ σ hσ a b ha hb hab
  refine ⟨(hρ.1.smul ha).add (hσ.1.smul hb), ?_⟩
  rw [Matrix.trace_add, Matrix.trace_smul, Matrix.trace_smul, hρ.2, hσ.2, ← add_smul, hab,
    one_smul]

/-- One query to the phase oracle, next to a workspace `R`. -/
def oracleQuery (f : X → Bool) :
    Matrix (X × R) (X × R) ℂ →ₗ[ℝ] Matrix (X × R) (X × R) ℂ where
  toFun := extend (oracle f)
  map_add' ρ σ := by ext p q; simp [extend, oracle]; ring
  map_smul' a ρ := by ext p q; simp [extend, oracle]; ring

/-- Measuring the address register, next to a workspace `R`. -/
def dephaseQuery : Matrix (X × R) (X × R) ℂ →ₗ[ℝ] Matrix (X × R) (X × R) ℂ where
  toFun := extend dephase
  map_add' ρ σ := by ext p q; by_cases h : p.1 = q.1 <;> simp [extend, dephase, h]
  map_smul' a ρ := by ext p q; by_cases h : p.1 = q.1 <;> simp [extend, dephase, h]

/-- One query to the symmetric sketch, next to a workspace `R`. -/
noncomputable def sketchQuery (lam α : ℝ) (hlam : 0 ≤ lam) (f : X → Bool) :
    Matrix (X × R) (X × R) ℂ →ₗ[ℝ] Matrix (X × R) (X × R) ℂ where
  toFun := extend ((symmetricSketch X lam α hlam).output f)
  map_add' ρ σ := by
    ext p q
    have e := fun τ : Matrix X X ℂ =>
      (symmetricSketch X lam α hlam).output_apply f τ p.1 q.1
    exact (e _).trans ((add_mul _ _ _).trans (congrArg₂ _
      (e fun x y => ρ (x, p.2) (y, q.2)).symm (e fun x y => σ (x, p.2) (y, q.2)).symm))
  map_smul' a ρ := by
    ext p q
    have e := fun τ : Matrix X X ℂ =>
      (symmetricSketch X lam α hlam).output_apply f τ p.1 q.1
    exact (e _).trans ((smul_mul_assoc a _ _).trans
      (congrArg (a • ·) (e fun x y => ρ (x, p.2) (y, q.2)).symm))

/-- **Algorithms with `Q` queries.** Replace every oracle query by a fresh symmetric sketch.
For every test `0 ≤ E ≤ 1` the acceptance probability changes by at most `1 - c ^ Q`. -/
theorem sketch_algorithm {lam α : ℝ} (hlam : 0 ≤ lam)
    (h : lam * Real.sin α = Real.pi / 2) (f : X → Bool)
    (steps : List (Matrix (X × R) (X × R) ℂ →ₗ[ℝ] Matrix (X × R) (X × R) ℂ))
    (hs : ∀ A ∈ steps, ∀ ρ ∈ states (X × R), A ρ ∈ states (X × R))
    {ρ : Matrix (X × R) (X × R) ℂ} (hρ : ρ ∈ states (X × R))
    {E : Matrix (X × R) (X × R) ℂ} (hE : E.PosSemidef) (hE1 : (1 - E).PosSemidef) :
    |(E * runQueries (sketchQuery lam α hlam f) steps ρ).trace.re -
      (E * runQueries (oracleQuery f) steps ρ).trace.re| ≤
      1 - Real.exp (-(2 * lam * (1 - Real.cos α))) ^ steps.length := by
  have htrO : ∀ ρ : Matrix (X × R) (X × R) ℂ, (oracleQuery f ρ).trace = ρ.trace := by
    intro ρ
    refine Finset.sum_congr rfl fun p _ => ?_
    change sgn (f p.1) * ρ (p.1, p.2) (p.1, p.2) * sgn (f p.1) = _
    rw [mul_right_comm, sgn_mul_self, one_mul]; rfl
  have hU : ∀ ρ ∈ states (X × R), oracleQuery f ρ ∈ states (X × R) := fun ρ hρ =>
    ⟨extend_oracle_posSemidef f hρ.1, (htrO ρ).trans hρ.2⟩
  have hD : ∀ ρ ∈ states (X × R), dephaseQuery ρ ∈ states (X × R) := fun ρ hρ =>
    ⟨extend_dephase_posSemidef hρ.1, by
      rw [← hρ.2]; simp [Matrix.trace, dephaseQuery, extend, dephase]⟩
  set c := Real.exp (-(2 * lam * (1 - Real.cos α))) with hc
  have hc0 : 0 ≤ c := (Real.exp_pos _).le
  have hc1 : c ≤ 1 := by
    rw [hc, Real.exp_le_one_iff]
    nlinarith [mul_nonneg hlam (sub_nonneg.mpr (Real.cos_le_one α))]
  have hmix : ∀ ρ : Matrix (X × R) (X × R) ℂ, sketchQuery lam α hlam f ρ =
      c • oracleQuery f ρ + (1 - c) • dephaseQuery ρ := by
    intro ρ
    ext p q
    have e := congrFun (congrFun (symmetricSketch_output hlam h f
      fun x y => ρ (x, p.2) (y, q.2)) p.1) q.1
    change (symmetricSketch X lam α hlam).output f _ p.1 q.1 = _
    rw [e]
    simp [oracleQuery, dephaseQuery, extend, hc]
  obtain ⟨σ, hσ, e⟩ := runQueries_mixture (convex_states (X × R)) hc0 hc1 hU hD hmix steps hs hρ
  have hτ := runQueries_mem hU steps hs hρ
  have bound : ∀ τ ∈ states (X × R), 0 ≤ (E * τ).trace.re ∧ (E * τ).trace.re ≤ 1 := by
    intro τ hτ
    refine ⟨trace_mul_nonneg hE hτ.1, ?_⟩
    have h2 := trace_mul_nonneg hE1 hτ.1
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.trace_sub, hτ.2, Complex.sub_re,
      Complex.one_re] at h2
    linarith
  have hp : c ^ steps.length ≤ 1 := pow_le_one₀ hc0 hc1
  have b1 := bound _ hτ
  have b2 := bound _ hσ
  rw [e, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, Matrix.trace_add, Matrix.trace_smul,
    Matrix.trace_smul, Complex.add_re, Complex.smul_re, Complex.smul_re, smul_eq_mul, smul_eq_mul,
    abs_le]
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.mpr hp) b1.1,
    mul_nonneg (sub_nonneg.mpr hp) b2.1,
    mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr b1.2),
    mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr b2.2)]

end QOS
