/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import Mathlib

/-!
# A speed limit for random processes

If each event of a Poisson process moves a vector by some contraction, the averaged
vector can only turn by an angle `θ` if it also gets shorter: after `lam` events on
average its length is at most `exp (-θ ^ 2 / (2 * lam))`. We state this in the form
`‖ψ‖ ≤ exp (-q * θ + q ^ 2 * lam / 2)` for all `q ≥ 0`, which adds up over time.
-/

open InnerProductGeometry Real

namespace QOS

section RealSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

private lemma square_identity {q μ φ h k : ℝ} (hμ : μ ≠ 0) (hk : k ≠ 0) :
    -q * φ + q ^ 2 * μ / (2 * k) + h
      = ((q * μ - k * φ) ^ 2 + k * (2 * μ * h - k * φ ^ 2)) / (2 * μ * k) := by
  field_simp
  ring

/-- One small step: with weight `μ` the vector `ψ` is replaced by some `v` that is no
longer than `ψ`. -/
lemma step_bound {ψ v : V} {μ : ℝ} (hμ0 : 0 < μ) (hμ : μ ≤ 1 / 8) (hv : ‖v‖ ≤ ‖ψ‖) {q : ℝ} :
    ‖(1 - μ) • ψ + μ • v‖ ≤
      ‖ψ‖ * exp (-q * angle ψ ((1 - μ) • ψ + μ • v) + q ^ 2 * μ / (2 * (1 - 4 * μ))) := by
  rcases eq_or_ne ψ 0 with rfl | hψ
  · have : v = 0 := by simpa using hv
    simp [this]
  have hp : 0 < ‖ψ‖ := norm_pos_iff.mpr hψ
  set w := (1 - μ) • ψ + μ • v with hw
  set φ := angle ψ w with hφ
  have hφ0 : 0 ≤ φ := angle_nonneg _ _
  have hφπ : φ ≤ π := angle_le_pi _ _
  -- the relative length `r`
  set r := ‖w‖ / ‖ψ‖ with hr
  have hwr : ‖w‖ = r * ‖ψ‖ := by rw [hr]; field_simp
  have hr0 : 0 ≤ r := by positivity
  have hr1 : r ≤ 1 := by
    rw [hr, div_le_one hp]
    calc ‖w‖ ≤ ‖(1 - μ) • ψ‖ + ‖μ • v‖ := norm_add_le _ _
      _ = (1 - μ) * ‖ψ‖ + μ * ‖v‖ := by
          rw [norm_smul, norm_smul, norm_of_nonneg (by linarith : (0:ℝ) ≤ 1 - μ),
            norm_of_nonneg hμ0.le]
      _ ≤ ‖ψ‖ := by nlinarith
  -- the triangle with sides `r`, `1 - μ` and at most `μ`
  have key : r ^ 2 - 2 * (1 - μ) * (r * cos φ) + (1 - μ) ^ 2 ≤ μ ^ 2 := by
    have h1 : ‖w - (1 - μ) • ψ‖ ^ 2 ≤ (μ * ‖ψ‖) ^ 2 := by
      have : w - (1 - μ) • ψ = μ • v := by rw [hw]; abel
      rw [this, norm_smul, norm_of_nonneg hμ0.le]
      gcongr
    rw [norm_sub_sq_real, inner_smul_right, real_inner_comm,
      ← cos_angle_mul_norm_mul_norm ψ w, norm_smul,
      norm_of_nonneg (by linarith : (0:ℝ) ≤ 1 - μ), hwr] at h1
    have h2 : ‖ψ‖ ^ 2 * (r ^ 2 - 2 * (1 - μ) * (r * cos φ) + (1 - μ) ^ 2) ≤ ‖ψ‖ ^ 2 * μ ^ 2 := by
      rw [← hφ] at h1; nlinarith
    exact le_of_mul_le_mul_left h2 (by positivity)
  have hcos1 : cos φ ≤ 1 := cos_le_one _
  have hrl : 1 - 2 * μ ≤ r := by nlinarith [mul_nonneg hr0 (sub_nonneg.mpr hcos1)]
  -- `1 - cos φ` is small compared with the loss `h = 1 - r`
  set h := 1 - r with hh
  have hh0 : 0 ≤ h := by linarith
  have hh2 : h ≤ 2 * μ := by linarith
  have hc : (1 - cos φ) * ((1 - μ) * (1 - 2 * μ)) ≤ μ * h := by
    have : (1 - cos φ) * ((1 - μ) * r) ≤ μ * h := by nlinarith [sq_nonneg h]
    have h3 : 0 ≤ (1 - cos φ) * (1 - μ) := mul_nonneg (by linarith) (by linarith)
    nlinarith
  have hcos : 1 - cos φ ≤ 2 * (μ * h) := by
    have : (1:ℝ) / 2 ≤ (1 - μ) * (1 - 2 * μ) := by nlinarith
    nlinarith
  have hjordan : 2 / π ^ 2 * φ ^ 2 ≤ 1 - cos φ := by
    have := cos_le_one_sub_mul_cos_sq (x := φ) (by rwa [abs_of_nonneg hφ0])
    linarith
  have hπ2 : π ^ 2 ≤ 10 := by nlinarith [pi_lt_d2, pi_pos]
  have hφ2 : φ ^ 2 ≤ 20 * μ ^ 2 := by
    have h4 : 2 * φ ^ 2 ≤ π ^ 2 * (1 - cos φ) := by
      have := mul_le_mul_of_nonneg_left hjordan (sq_nonneg π)
      have e : π ^ 2 * (2 / π ^ 2 * φ ^ 2) = 2 * φ ^ 2 := by field_simp
      linarith
    nlinarith [mul_nonneg hμ0.le hh0]
  have hφ1 : φ ≤ 1 := by nlinarith
  have hq : φ ^ 2 / 2 * (1 - 3 * μ ^ 2) ≤ 1 - cos φ := by
    have hb := (abs_le.mp (cos_bound (x := φ) (by rwa [abs_of_nonneg hφ0]))).2
    rw [abs_of_nonneg hφ0] at hb
    have h4 : φ ^ 4 ≤ φ ^ 2 * (20 * μ ^ 2) := by
      calc φ ^ 4 = φ ^ 2 * φ ^ 2 := by ring
        _ ≤ _ := by gcongr
    have h5 : 0 ≤ φ ^ 2 * μ ^ 2 := by positivity
    linarith
  have hloss : (1 - 4 * μ) * φ ^ 2 ≤ 2 * μ * h := by
    have h5 : (1 - 4 * μ) ≤ (1 - 3 * μ ^ 2) * ((1 - μ) * (1 - 2 * μ)) := by
      have e : (1 - 3 * μ ^ 2) * ((1 - μ) * (1 - 2 * μ)) - (1 - 4 * μ)
          = μ * (1 - μ) + 3 * μ ^ 3 * (3 - 2 * μ) := by ring
      have : 0 ≤ μ * (1 - μ) + 3 * μ ^ 3 * (3 - 2 * μ) :=
        add_nonneg (mul_nonneg hμ0.le (by linarith)) (mul_nonneg (by positivity) (by linarith))
      linarith
    have h6 : 0 ≤ (1 - μ) * (1 - 2 * μ) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_right hq h6, mul_le_mul_of_nonneg_right h5 (sq_nonneg φ)]
  -- complete the square
  have hk : 0 < 1 - 4 * μ := by linarith
  have hfin : -h ≤ -q * φ + q ^ 2 * μ / (2 * (1 - 4 * μ)) := by
    have : 0 ≤ -q * φ + q ^ 2 * μ / (2 * (1 - 4 * μ)) + h := by
      rw [square_identity hμ0.ne' hk.ne']
      exact div_nonneg (add_nonneg (sq_nonneg _) (mul_nonneg hk.le (by linarith))) (by positivity)
    linarith
  calc ‖w‖ = ‖ψ‖ * (1 - h) := by rw [hwr, hh]; ring
    _ ≤ ‖ψ‖ * exp (-h) := by gcongr; linarith [add_one_le_exp (-h)]
    _ ≤ _ := by gcongr

/-- Many small steps in a row. -/
lemma steps_bound (S : V → V) {μ : ℝ} (hμ0 : 0 < μ) (hμ : μ ≤ 1 / 8)
    (hS : ∀ ψ, ∃ v, ‖v‖ ≤ ‖ψ‖ ∧ S ψ = (1 - μ) • ψ + μ • v) {q : ℝ} (hq : 0 ≤ q)
    {ψ : V} (hψ : ψ ≠ 0) (n : ℕ) :
    ‖S^[n] ψ‖ ≤ ‖ψ‖ * exp (-q * angle ψ (S^[n] ψ) + n * (q ^ 2 * μ / (2 * (1 - 4 * μ)))) := by
  induction n with
  | zero => simp [angle_self hψ]
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    obtain ⟨v, hv, hSv⟩ := hS (S^[n] ψ)
    have h1 := step_bound hμ0 hμ hv (q := q)
    rw [← hSv] at h1
    have tri := angle_le_angle_add_angle ψ (S^[n] ψ) (S (S^[n] ψ))
    calc _ ≤ _ := h1
      _ ≤ (‖ψ‖ * exp (-q * angle ψ (S^[n] ψ) + n * (q ^ 2 * μ / (2 * (1 - 4 * μ))))) * _ := by
          gcongr
      _ ≤ _ := by
          rw [mul_assoc, ← exp_add]
          refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (norm_nonneg _)
          push_cast
          nlinarith [mul_le_mul_of_nonneg_left tri hq]

/-- `cos x ≤ exp (-x ^ 2 / 2)` for angles. -/
lemma cos_le_exp {x : ℝ} (h0 : 0 ≤ x) (hπ : x ≤ π) : cos x ≤ exp (-x ^ 2 / 2) := by
  rcases le_or_gt x (π / 2) with h | h
  · -- compare `log cos` through the derivative of `cos x * exp (x ^ 2 / 2)`
    have anti : AntitoneOn (fun y : ℝ => cos y * exp (y ^ 2 / 2)) (Set.Icc 0 (π / 2)) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc _ _) (by fun_prop) (by fun_prop)
      intro y hy
      rw [interior_Icc] at hy
      have hd : HasDerivAt (fun y : ℝ => cos y * exp (y ^ 2 / 2))
          (-sin y * exp (y ^ 2 / 2) + cos y * (exp (y ^ 2 / 2) * y)) y := by
        have h1 : HasDerivAt (fun y : ℝ => y ^ 2 / 2) y y := by
          simpa using ((hasDerivAt_pow 2 y).div_const 2)
        exact (hasDerivAt_cos y).mul h1.exp
      rw [hd.deriv]
      have hc : 0 < cos y := cos_pos_of_mem_Ioo ⟨by linarith [hy.1, pi_pos], hy.2⟩
      have ht : y * cos y ≤ sin y := by
        have := (lt_tan hy.1 hy.2).le
        rw [tan_eq_sin_div_cos, le_div_iff₀ hc] at this
        exact this
      nlinarith [exp_pos (y ^ 2 / 2)]
    have := anti (Set.left_mem_Icc.mpr (by positivity)) ⟨h0, h⟩ h0
    simp only [cos_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div,
      exp_zero, mul_one] at this
    rw [neg_div, exp_neg, ← one_div, le_div_iff₀ (exp_pos _)]
    exact this
  · exact (cos_nonpos_of_pi_div_two_le_of_le h.le (by linarith)).trans (exp_pos _).le

/-- A vector that obeys the speed limit from `a` has a bounded component along any `d`. -/
lemma component_bound {lam : ℝ} (hlam : 0 ≤ lam) {d a ψ : V}
    (hψ : ∀ q : ℝ, 0 ≤ q → ‖ψ‖ ≤ exp (-q * angle a ψ + q ^ 2 * lam / 2)) :
    inner ℝ d ψ ≤ ‖d‖ * exp (-(angle d a) ^ 2 / (2 * (lam + 1))) := by
  set s := lam + 1 with hs
  have hs0 : 0 < s := by linarith
  rw [← cos_angle_mul_norm_mul_norm]
  rcases le_or_gt (cos (angle d ψ)) 0 with hc | hc
  · have : cos (angle d ψ) * (‖d‖ * ‖ψ‖) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hc (by positivity)
    exact this.trans (by positivity)
  set q := angle d a / s with hq
  have hq0 : 0 ≤ q := div_nonneg (angle_nonneg _ _) hs0.le
  have tri := angle_le_angle_add_angle d ψ a
  rw [angle_comm ψ a] at tri
  have hcos := cos_le_exp (angle_nonneg d ψ) (angle_le_pi d ψ)
  calc cos (angle d ψ) * (‖d‖ * ‖ψ‖) = ‖d‖ * (cos (angle d ψ) * ‖ψ‖) := by ring
    _ ≤ ‖d‖ * (exp (-(angle d ψ) ^ 2 / 2) * exp (-q * angle a ψ + q ^ 2 * lam / 2)) := by
        gcongr; exact hψ q hq0
    _ ≤ ‖d‖ * exp (-(angle d a) ^ 2 / (2 * s)) := by
        rw [← exp_add]
        gcongr
        have e : -(angle d a) ^ 2 / (2 * s) = -q * angle d a + q ^ 2 * s / 2 := by
          rw [hq]; field_simp; ring
        rw [e, hs]
        nlinarith [sq_nonneg (q - angle d ψ), mul_le_mul_of_nonneg_left tri hq0]

/-- The mean of two bell curves is largest halfway. -/
lemma bell_sum_le {s Φ g₀ g₁ : ℝ} (hΦ : 0 ≤ Φ) (hs : Φ ^ 2 ≤ s) (hs0 : 0 < s) (h1 : 0 ≤ g₁)
    (h : 2 * Φ ≤ g₀ + g₁) :
    (exp (-g₀ ^ 2 / (2 * s)) + exp (-g₁ ^ 2 / (2 * s))) / 2 ≤ exp (-Φ ^ 2 / (2 * s)) := by
  -- it is enough to treat `g₁ = 2 * Φ - g₀`
  have mono : ∀ a b : ℝ, 0 ≤ a → a ≤ b → exp (-b ^ 2 / (2 * s)) ≤ exp (-a ^ 2 / (2 * s)) := by
    intro a b ha hab
    gcongr
  have main : ∀ u : ℝ, (exp (-(Φ + u) ^ 2 / (2 * s)) + exp (-(Φ - u) ^ 2 / (2 * s))) / 2 ≤
      exp (-Φ ^ 2 / (2 * s)) := by
    intro u
    have e0 : exp (-(Φ + u) ^ 2 / (2 * s)) = exp (-Φ ^ 2 / (2 * s)) * exp (-u ^ 2 / (2 * s)) *
        exp (-(Φ * u / s)) := by
      rw [← exp_add, ← exp_add]; congr 1; field_simp; ring
    have e1 : exp (-(Φ - u) ^ 2 / (2 * s)) = exp (-Φ ^ 2 / (2 * s)) * exp (-u ^ 2 / (2 * s)) *
        exp (Φ * u / s) := by
      rw [← exp_add, ← exp_add]; congr 1; field_simp; ring
    have hch : cosh (Φ * u / s) ≤ exp (u ^ 2 / (2 * s)) := by
      refine (cosh_le_exp_half_sq _).trans (exp_le_exp.mpr ?_)
      rw [div_pow, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [mul_nonneg (mul_nonneg (sq_nonneg u) hs0.le) (sub_nonneg.mpr hs)]
    rw [e0, e1]
    have one : exp (-u ^ 2 / (2 * s)) * exp (u ^ 2 / (2 * s)) = 1 := by
      rw [← exp_add]; simp [neg_div]
    rw [cosh_eq] at hch
    have := mul_le_mul_of_nonneg_left hch
      (mul_pos (exp_pos (-Φ ^ 2 / (2 * s))) (exp_pos (-u ^ 2 / (2 * s)))).le
    rw [mul_assoc _ _ (exp (u ^ 2 / (2 * s))), one, mul_one] at this
    linarith
  rcases le_total g₀ (2 * Φ) with hg | hg
  · have m := main (g₀ - Φ)
    rw [show Φ + (g₀ - Φ) = g₀ by ring, show Φ - (g₀ - Φ) = 2 * Φ - g₀ by ring] at m
    have := mono (2 * Φ - g₀) g₁ (by linarith) (by linarith)
    linarith
  · have m := main Φ
    rw [show Φ + Φ = 2 * Φ by ring, sub_self] at m
    have a := mono (2 * Φ) g₀ (by linarith) hg
    have b := mono 0 g₁ le_rfl h1
    linarith

/-- Two vectors that obey the speed limit from two directions which are `2 * Φ` apart cannot
have a long mean. -/
lemma two_label_bound {r₀ r₁ ψ₀ ψ₁ : V} {lam Φ : ℝ} (hlam : 0 ≤ lam) (hΦ : 0 ≤ Φ)
    (hΦ2 : Φ ^ 2 ≤ lam + 1) (hang : ∀ d : V, 2 * Φ ≤ angle d r₀ + angle d r₁)
    (h0 : ∀ q : ℝ, 0 ≤ q → ‖ψ₀‖ ≤ exp (-q * angle r₀ ψ₀ + q ^ 2 * lam / 2))
    (h1 : ∀ q : ℝ, 0 ≤ q → ‖ψ₁‖ ≤ exp (-q * angle r₁ ψ₁ + q ^ 2 * lam / 2)) :
    ‖(1 / 2 : ℝ) • (ψ₀ + ψ₁)‖ ≤ exp (-Φ ^ 2 / (2 * (lam + 1))) := by
  set d := (1 / 2 : ℝ) • (ψ₀ + ψ₁) with hd
  rcases eq_or_ne d 0 with hz | hne
  · rw [hz, norm_zero]; exact (exp_pos _).le
  have c0 := component_bound hlam (d := d) h0
  have c1 := component_bound hlam (d := d) h1
  have hsum : ‖d‖ ^ 2 = (inner ℝ d ψ₀ + inner ℝ d ψ₁) / 2 := by
    rw [← inner_add_right, ← real_inner_self_eq_norm_sq]
    conv_lhs => rw [hd, inner_smul_right, ← hd]
    ring
  have hdpos : 0 < ‖d‖ := norm_pos_iff.mpr hne
  have hbell := bell_sum_le hΦ hΦ2 (by linarith) (angle_nonneg d r₁) (hang d)
  refine le_trans ?_ hbell
  refine le_of_mul_le_mul_left ?_ hdpos
  nlinarith

/-- Two vectors that start together and obey the speed limit cannot both point away from
each other and stay long. -/
lemma half_difference_bound {ref ψ₀ ψ₁ : V} {lam : ℝ} (hlam : 3 / 2 ≤ lam)
    (h0 : ∀ q : ℝ, 0 ≤ q → ‖ψ₀‖ ≤ exp (-q * angle ref ψ₀ + q ^ 2 * lam / 2))
    (h1 : ∀ q : ℝ, 0 ≤ q → ‖ψ₁‖ ≤ exp (-q * angle ref ψ₁ + q ^ 2 * lam / 2)) :
    ‖(1 / 2 : ℝ) • (ψ₀ - ψ₁)‖ ≤ exp (-π ^ 2 / (8 * (lam + 1))) := by
  have hπ2 : π ^ 2 ≤ 10 := by nlinarith [pi_lt_d2, pi_pos]
  have h := two_label_bound (r₀ := ref) (r₁ := -ref) (ψ₀ := ψ₀) (ψ₁ := -ψ₁) (lam := lam)
    (Φ := π / 2) (by linarith) (by positivity) (by nlinarith)
    (fun d => by rw [angle_neg_right]; linarith) h0
    (by intro q hq; rw [norm_neg, angle_neg_neg]; exact h1 q hq)
  rw [← sub_eq_add_neg] at h
  refine h.trans (le_of_eq ?_)
  congr 1
  have : lam + 1 ≠ 0 := by linarith
  field_simp
  ring

end RealSpace

end QOS
