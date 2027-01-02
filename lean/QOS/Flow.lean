/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Speed

/-!
# The speed limit for Poisson-averaged contractions

`exp (t • (T - 1))` is what remains on average of a vector when a Poisson number (mean
`t`) of copies of the contraction `T` is applied to it.
-/

open InnerProductGeometry NormedSpace

namespace QOS

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

attribute [local instance] InnerProductSpace.complexToReal

lemma exp_neg_lt_one {t : ℝ} (ht : 0 < t) : Real.exp (-t) < 1 := by
  rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by linarith)

/-- The averaged effect of a Poisson number of copies of `T` with mean `t`. -/
noncomputable def flow (t : ℝ) (T : H →L[ℂ] H) : H →L[ℂ] H := exp ((t : ℂ) • (T - 1))

lemma flow_eq (t : ℝ) (T : H →L[ℂ] H) :
    flow t T = (Real.exp (-t) : ℂ) • exp ((t : ℂ) • T) := by
  have h : (t : ℂ) • (T - 1) = (t : ℂ) • T + algebraMap ℂ (H →L[ℂ] H) (-t) := by
    rw [Algebra.algebraMap_eq_smul_one, smul_sub, neg_smul, sub_eq_add_neg]
  have hc : Commute ((t : ℂ) • T) (algebraMap ℂ (H →L[ℂ] H) (-t)) :=
    (Algebra.commutes _ _).symm
  let _ : NormedAlgebra ℚ (H →L[ℂ] H) := NormedAlgebra.restrictScalars ℚ ℂ _
  rw [flow, h, exp_add_of_commute hc, ← algebraMap_exp_comm, ← Algebra.commutes,
    ← Algebra.smul_def, ← Complex.exp_eq_exp_ℂ]
  push_cast
  rfl

lemma norm_exp_sub_one_le' (T : H →L[ℂ] H) : ‖exp T - 1‖ ≤ Real.exp ‖T‖ - 1 := by
  have h1 : HasSum (fun n : ℕ => ((n + 1).factorial⁻¹ : ℂ) • T ^ (n + 1)) (exp T - 1) := by
    have := (hasSum_nat_add_iff' 1).mpr (exp_series_hasSum_exp' (𝕂 := ℂ) T)
    simpa using this
  have h2 : HasSum (fun n : ℕ => ‖T‖ ^ (n + 1) / (n + 1).factorial) (Real.exp ‖T‖ - 1) := by
    have h := expSeries_div_hasSum_exp ‖T‖
    rw [← Real.exp_eq_exp_ℝ] at h
    simpa using (hasSum_nat_add_iff' 1).mpr h
  rw [← h1.tsum_eq]
  refine tsum_of_norm_bounded h2 fun n => ?_
  rw [norm_smul, norm_inv, Complex.norm_natCast, div_eq_inv_mul]
  gcongr
  exact norm_pow_le' T n.succ_pos

/-- A short flow is a small step in the sense of `step_bound`. -/
lemma flow_step {T : H →L[ℂ] H} (hT : ‖T‖ ≤ 1) {t : ℝ} (ht : 0 < t) (ψ : H) :
    ∃ v : H, ‖v‖ ≤ ‖ψ‖ ∧
      flow t T ψ = (1 - (1 - Real.exp (-t))) • ψ + (1 - Real.exp (-t)) • v := by
  have he : Real.exp (-t) < 1 := exp_neg_lt_one ht
  have hpos : 0 < 1 - Real.exp (-t) := by linarith
  refine ⟨(1 - Real.exp (-t))⁻¹ • (Real.exp (-t) • ((exp ((t : ℂ) • T) - 1) ψ)), ?_, ?_⟩
  · have h1 : ‖(exp ((t : ℂ) • T) - 1) ψ‖ ≤ (Real.exp t - 1) * ‖ψ‖ := by
      refine (ContinuousLinearMap.le_opNorm _ _).trans ?_
      gcongr
      refine (norm_exp_sub_one_le' _).trans ?_
      gcongr
      rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg ht.le]
      nlinarith
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (by positivity),
      Real.norm_of_nonneg (Real.exp_pos _).le, inv_mul_le_iff₀ hpos]
    calc _ ≤ Real.exp (-t) * ((Real.exp t - 1) * ‖ψ‖) := by gcongr
      _ = (1 - Real.exp (-t)) * ‖ψ‖ := by
        have : Real.exp (-t) * Real.exp t = 1 := by rw [← Real.exp_add]; simp
        linear_combination ‖ψ‖ * this
  · rw [smul_smul, mul_inv_cancel₀ hpos.ne', one_smul, flow_eq]
    change (Real.exp (-t) : ℂ) • (exp ((t : ℂ) • T) ψ) =
      (1 - (1 - Real.exp (-t))) • ψ + Real.exp (-t) • (exp ((t : ℂ) • T) ψ - ψ)
    rw [Complex.coe_smul]
    module

lemma flow_pow (T : H →L[ℂ] H) (t : ℝ) {n : ℕ} (hn : n ≠ 0) (ψ : H) :
    (flow (t / n) T)^[n] ψ = flow t T ψ := by
  let _ : NormedAlgebra ℚ (H →L[ℂ] H) := NormedAlgebra.restrictScalars ℚ ℂ _
  rw [← FunLike.coe_pow_eq_iterate, flow, ← exp_nsmul, flow]
  congr 2
  rw [← Nat.cast_smul_eq_nsmul ℂ, smul_smul]
  congr 1
  push_cast
  field_simp

/-- **Speed limit.** -/
theorem flow_bound {T : H →L[ℂ] H} (hT : ‖T‖ ≤ 1) {t : ℝ} (ht : 0 ≤ t) {q : ℝ} (hq : 0 ≤ q)
    {ψ : H} (hψ : ψ ≠ 0) :
    ‖flow t T ψ‖ ≤ ‖ψ‖ * Real.exp (-q * angle ψ (flow t T ψ) + q ^ 2 * t / 2) := by
  rcases ht.eq_or_lt with rfl | ht
  · simp [flow, angle_self hψ]
  -- cut the flow into `n` equal pieces and let `n` grow
  have lim : Filter.Tendsto (fun n : ℕ => ‖ψ‖ * Real.exp (-q * angle ψ (flow t T ψ) +
      q ^ 2 * t / (2 * (1 - 4 * (t / n))))) Filter.atTop
      (nhds (‖ψ‖ * Real.exp (-q * angle ψ (flow t T ψ) + q ^ 2 * t / 2))) := by
    have h0 : Filter.Tendsto (fun n : ℕ => t / (n : ℝ)) Filter.atTop (nhds 0) :=
      tendsto_const_div_atTop_nhds_zero_nat t
    have h1 : Filter.Tendsto (fun n : ℕ => 2 * (1 - 4 * (t / (n : ℝ)))) Filter.atTop
        (nhds 2) := by
      simpa using ((h0.const_mul 4).const_sub 1).const_mul 2
    exact ((Real.continuous_exp.tendsto _).comp
      (tendsto_const_nhds.add (tendsto_const_nhds.div h1 two_ne_zero))).const_mul _
  refine ge_of_tendsto lim ?_
  filter_upwards [Filter.eventually_ge_atTop (⌈8 * t⌉₊ + 1)] with n hn
  have hn0 : n ≠ 0 := by omega
  have hnpos : (0 : ℝ) < n := by positivity
  have hn8 : 8 * t ≤ n := by
    have h1 := Nat.le_ceil (8 * t)
    have h2 : ((⌈8 * t⌉₊ : ℕ) : ℝ) + 1 ≤ n := by exact_mod_cast hn
    linarith
  have hs : t / n ≤ 1 / 8 := by rw [div_le_div_iff₀ hnpos (by norm_num)]; linarith
  have hspos : 0 < t / n := by positivity
  set μ := 1 - Real.exp (-(t / n)) with hμ
  have hμ0 : 0 < μ := by
    have : Real.exp (-(t / n)) < 1 := exp_neg_lt_one hspos
    linarith
  have hμs : μ ≤ t / n := by linarith [Real.add_one_le_exp (-(t / n))]
  have h := steps_bound (flow (t / n) T) hμ0 (hμs.trans hs) (flow_step hT hspos) hq hψ n
  rw [flow_pow T t hn0] at h
  refine h.trans ?_
  gcongr
  have h1 : μ / (2 * (1 - 4 * μ)) ≤ (t / n) / (2 * (1 - 4 * (t / n))) := by
    gcongr
    linarith
  calc (n : ℝ) * (q ^ 2 * μ / (2 * (1 - 4 * μ))) = n * q ^ 2 * (μ / (2 * (1 - 4 * μ))) := by ring
    _ ≤ n * q ^ 2 * ((t / n) / (2 * (1 - 4 * (t / n)))) := by gcongr
    _ = _ := by field_simp

lemma flow_ne_zero (t : ℝ) (T : H →L[ℂ] H) {ψ : H} (hψ : ψ ≠ 0) : flow t T ψ ≠ 0 := by
  intro h
  let _ : NormedAlgebra ℚ (H →L[ℂ] H) := NormedAlgebra.restrictScalars ℚ ℂ _
  apply hψ
  have : (exp (-((t : ℂ) • (T - 1))) * exp ((t : ℂ) • (T - 1))) ψ = 0 := by
    change (exp (-((t : ℂ) • (T - 1)))) (flow t T ψ) = 0
    rw [h, map_zero]
  rwa [← exp_add_of_commute ((Commute.refl _).neg_left), neg_add_cancel, exp_zero] at this

end QOS
