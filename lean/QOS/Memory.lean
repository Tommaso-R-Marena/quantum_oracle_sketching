/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Bound

/-!
# Devices with memory

A device may now keep everything it likes, as long as its memory is small. Cut the data
into `n` batches, each of which contains a given address `x` with probability `p`. Fix `x`
and the labels of the other addresses. In a batch without `x` the device together with its
environment undergoes an isometry `V`, which does not depend on the label of `x`. In a
batch with `x` it undergoes some contraction `T b`, where `b` is the label.

If the memory is small, a typical batch cannot tell whether it contained `x`. Then the state
after a batch with `x` is close to the state after the same batch without `x`. The
theorem `memory_bound` turns this closeness into a limit on the fidelity. That a small memory
implies the closeness (the information inequality and Uhlmann's theorem) is proved in
`docs/theory.md`, not here; it enters as the hypotheses `hδ` and `he`.
-/

open InnerProductGeometry

namespace QOS

attribute [local instance] InnerProductSpace.complexToReal

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/-- The state after `n` batches that do not contain the address. -/
def unseen (V : ℕ → H →L[ℂ] H) (ψ : H) : ℕ → H
  | 0 => ψ
  | n + 1 => V n (unseen V ψ n)

/-- The average over the `n` batches, each of which contains the address with probability `p`. -/
noncomputable def meanRun (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : H) : ℕ → H
  | 0 => ψ
  | n + 1 => (1 - p) • V n (meanRun p V T ψ n) + p • T n (meanRun p V T ψ n)

lemma angle_isometry {V : H →L[ℂ] H} (hV : ∀ u, ‖V u‖ = ‖u‖) (u v : H) :
    angle (V u) (V v) = angle u v := by
  have h : inner ℝ (V u) (V v) = inner ℝ u v := by
    rw [real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two,
      real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two, ← map_add,
      hV, hV, hV]
  simp only [angle, h, hV]

/-- **Speed limit for batches.** -/
theorem meanRun_bound {p : ℝ} (hp0 : 0 < p) (hp : p ≤ 1 / 8) {V T : ℕ → H →L[ℂ] H}
    (hV : ∀ j u, ‖V j u‖ = ‖u‖) (hT : ∀ j u, ‖T j u‖ ≤ ‖u‖) {q : ℝ} (hq : 0 ≤ q) {ψ : H}
    (hψ : ‖ψ‖ = 1) (n : ℕ) :
    ‖meanRun p V T ψ n‖ ≤ Real.exp (-q * angle (unseen V ψ n) (meanRun p V T ψ n) +
      q ^ 2 * (n * (p / (1 - 4 * p))) / 2) := by
  induction n with
  | zero =>
    have : ψ ≠ 0 := by rw [← norm_ne_zero_iff, hψ]; exact one_ne_zero
    simp [unseen, meanRun, angle_self this, hψ]
  | succ n ih =>
    set m := meanRun p V T ψ n with hm
    set r := unseen V ψ n with hr
    have h1 := step_bound (ψ := V n m) (v := T n m) hp0 hp
      (by rw [hV]; exact hT n m) (q := q)
    have tri := angle_le_angle_add_angle (V n r) (V n m) ((1 - p) • V n m + p • T n m)
    rw [angle_isometry (hV n)] at tri
    set w := (1 - p) • V n m + p • T n m with hw
    have e1 : meanRun p V T ψ (n + 1) = w := rfl
    have e2 : unseen V ψ (n + 1) = V n r := rfl
    rw [e1, e2]
    refine h1.trans ?_
    rw [hV]
    refine (mul_le_mul_of_nonneg_right ih (Real.exp_pos _).le).trans ?_
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have hk : (1 - 4 * p) ≠ 0 := by linarith
    have e : q ^ 2 * (((n + 1 : ℕ) : ℝ) * (p / (1 - 4 * p))) / 2 =
        q ^ 2 * (n * (p / (1 - 4 * p))) / 2 + q ^ 2 * p / (2 * (1 - 4 * p)) := by
      push_cast; field_simp
    rw [e]
    nlinarith [mul_le_mul_of_nonneg_left tri hq]

/-- Two labels that agree without samples stay hard to tell apart on average. -/
theorem meanRun_half_difference {p : ℝ} (hp0 : 0 < p) (hp : p ≤ 1 / 8) {V : ℕ → H →L[ℂ] H}
    {T : Bool → ℕ → H →L[ℂ] H} (hV : ∀ j u, ‖V j u‖ = ‖u‖) (hT : ∀ b j u, ‖T b j u‖ ≤ ‖u‖)
    {ψ : H} (hψ : ‖ψ‖ = 1) {n : ℕ} {L : ℝ} (hL : n * (p / (1 - 4 * p)) ≤ L) (hL2 : 3 / 2 ≤ L) :
    ‖(1 / 2 : ℝ) • (meanRun p V (T false) ψ n - meanRun p V (T true) ψ n)‖ ≤
      Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) := by
  have h : ∀ b, ∀ q : ℝ, 0 ≤ q → ‖meanRun p V (T b) ψ n‖ ≤
      Real.exp (-q * angle (unseen V ψ n) (meanRun p V (T b) ψ n) + q ^ 2 * L / 2) := by
    intro b q hq
    refine (meanRun_bound hp0 hp hV (hT b) hq hψ n).trans (Real.exp_le_exp.mpr ?_)
    nlinarith [mul_le_mul_of_nonneg_left hL (sq_nonneg q)]
  exact half_difference_bound hL2 (h false) (h true)

section States

variable {X : Type} [Fintype X] [DecidableEq X]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]

/-- The mean of `F` at the end of the run. The state is a family of vectors, one for
each value of the reference register. -/
noncomputable def expect (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : X → H) :
    ℕ → ((X → H) → ℝ) → ℝ
  | 0, F => F ψ
  | n + 1, F => expect p V T ψ n
      (fun φ => (1 - p) * F (fun z => V n (φ z)) + p * F (fun z => T n (φ z)))

omit [Fintype X] [DecidableEq X] in
lemma expect_mono {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (V T : ℕ → H →L[ℂ] H) (ψ : X → H)
    (P : (X → H) → Prop) (hψ : P ψ) (hVP : ∀ j φ, P φ → P fun z => V j (φ z))
    (hTP : ∀ j φ, P φ → P fun z => T j (φ z)) (n : ℕ) {F G : (X → H) → ℝ}
    (h : ∀ φ, P φ → F φ ≤ G φ) : expect p V T ψ n F ≤ expect p V T ψ n G := by
  induction n generalizing F G with
  | zero => exact h ψ hψ
  | succ n ih =>
    refine ih fun φ hφ => ?_
    have h1 := h _ (hVP n φ hφ)
    have h2 := h _ (hTP n φ hφ)
    have := sub_nonneg.mpr hp1
    gcongr

omit [Fintype X] [DecidableEq X] in
lemma expect_add (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : X → H) (n : ℕ) (F G : (X → H) → ℝ) :
    expect p V T ψ n (fun φ => F φ + G φ) = expect p V T ψ n F + expect p V T ψ n G := by
  induction n generalizing F G with
  | zero => rfl
  | succ n ih =>
    simp only [expect]
    rw [← ih]
    congr 1
    funext φ
    ring

omit [Fintype X] [DecidableEq X] in
lemma expect_const (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : X → H) (n : ℕ) (a : ℝ) :
    expect p V T ψ n (fun _ => a) = a := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [expect]
    rw [← ih]
    congr 1
    funext φ
    rw [ih]
    ring

omit [Fintype X] [DecidableEq X] in
lemma expect_mul (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : X → H) (n : ℕ) (a : ℝ) (F : (X → H) → ℝ) :
    expect p V T ψ n (fun φ => a * F φ) = a * expect p V T ψ n F := by
  induction n generalizing F with
  | zero => rfl
  | succ n ih =>
    simp only [expect]
    rw [← ih]
    congr 1
    funext φ
    ring

omit [Fintype X] [DecidableEq X] in
/-- The mean of a linear function of the state at `x` is its value at the mean state. -/
lemma expect_linear (p : ℝ) (V T : ℕ → H →L[ℂ] H) (ψ : X → H) (x : X) (n : ℕ) (ℓ : H →L[ℝ] ℝ) :
    expect p V T ψ n (fun φ => ℓ (φ x)) = ℓ (meanRun p V T (ψ x) n) := by
  induction n generalizing ℓ with
  | zero => rfl
  | succ n ih =>
    have := ih ((1 - p) • ℓ.comp ((V n).restrictScalars ℝ) + p • ℓ.comp ((T n).restrictScalars ℝ))
    simp only [expect, meanRun, map_add, map_smul, smul_eq_mul]
    simpa using this

/-- How far a batch with the address ends from the same batch without it. -/
noncomputable def jump (V T : ℕ → H →L[ℂ] H) (ψ : X → H) (j : ℕ) : ℝ :=
  (Fintype.card X : ℝ)⁻¹ * ∑ z, ‖T j (unseen V (ψ z) j) - unseen V (ψ z) (j + 1)‖

omit [DecidableEq X] in
/-- Errors add up at most linearly, and only batches with the address contribute. -/
lemma expect_distance_le {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) {V T : ℕ → H →L[ℂ] H}
    (hV : ∀ j u, ‖V j u‖ = ‖u‖) (hT : ∀ j u, ‖T j u‖ ≤ ‖u‖) (ψ : X → H) (n : ℕ) :
    expect p V T ψ n (fun φ => (Fintype.card X : ℝ)⁻¹ * ∑ z, ‖φ z - unseen V (ψ z) n‖) ≤
      ∑ j ∈ Finset.range n, p * jump V T ψ j := by
  induction n with
  | zero => simp [expect, unseen]
  | succ n ih =>
    rw [Finset.sum_range_succ]
    refine le_trans ?_ (add_le_add_left ih _)
    rw [← expect_const p V T ψ n (p * jump V T ψ n), ← expect_add]
    refine expect_mono hp0 hp1 V T ψ (fun _ => True) trivial (fun _ _ _ => trivial)
      (fun _ _ _ => trivial) n fun φ _ => ?_
    have hN : (0 : ℝ) ≤ (Fintype.card X : ℝ)⁻¹ := by positivity
    have h1 : ∑ z, ‖V n (φ z) - unseen V (ψ z) (n + 1)‖ = ∑ z, ‖φ z - unseen V (ψ z) n‖ :=
      Finset.sum_congr rfl fun z _ => by rw [unseen, ← map_sub, hV]
    have h2 : ∑ z, ‖T n (φ z) - unseen V (ψ z) (n + 1)‖ ≤ ∑ z, ‖φ z - unseen V (ψ z) n‖ +
        ∑ z, ‖T n (unseen V (ψ z) n) - unseen V (ψ z) (n + 1)‖ := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun z _ => ?_
      have e : T n (φ z) - unseen V (ψ z) (n + 1) = T n (φ z - unseen V (ψ z) n) +
          (T n (unseen V (ψ z) n) - unseen V (ψ z) (n + 1)) := by rw [map_sub]; abel
      rw [e]
      exact (norm_add_le _ _).trans (by gcongr; exact hT _ _)
    have h3 := mul_le_mul_of_nonneg_left h2 (mul_nonneg hp0 hN)
    beta_reduce
    rw [h1, jump]
    linarith

/-- The amplitude of the ideal output, for signs `s`. `O z` reads the address `z` from the
output register and keeps the environment. -/
noncomputable def amp (O : X → H →L[ℂ] E) (s : X → ℂ) (φ : X → H) : E :=
  (Fintype.card X : ℂ)⁻¹ • ∑ z, s z • O z (φ z)

/-- The part of the fidelity `‖amp O s φ‖ ^ 2` that belongs to the address `x`. -/
noncomputable def share (O : X → H →L[ℂ] E) (s : X → ℂ) (x : X) (φ : X → H) : ℝ :=
  (inner ℂ (amp O s φ) ((Fintype.card X : ℂ)⁻¹ • s x • O x (φ x))).re

omit [DecidableEq X] in
/-- The shares add up to the fidelity. -/
lemma sum_share (O : X → H →L[ℂ] E) (s : X → ℂ) (φ : X → H) :
    ∑ x, share O s x φ = ‖amp O s φ‖ ^ 2 := by
  simp only [share]
  rw [← Complex.re_sum, ← inner_sum, ← Finset.smul_sum, ← amp]
  exact inner_self_eq_norm_sq (𝕜 := ℂ) _

omit [DecidableEq X] in
lemma norm_amp_sub_le {O : X → H →L[ℂ] E} (hO : ∀ z u, ‖O z u‖ ≤ ‖u‖) {s : X → ℂ}
    (hs : ∀ z, ‖s z‖ = 1) (φ χ : X → H) :
    ‖amp O s φ - amp O s χ‖ ≤ (Fintype.card X : ℝ)⁻¹ * ∑ z, ‖φ z - χ z‖ := by
  rw [amp, amp, ← smul_sub, ← Finset.sum_sub_distrib, norm_smul, norm_inv, Complex.norm_natCast]
  gcongr
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun z _ => ?_)
  rw [← smul_sub, ← map_sub, norm_smul, hs, one_mul]
  exact hO _ _

lemma norm_sgn (b : Bool) : ‖sgn b‖ = 1 := by cases b <;> simp [sgn]

/-- The signs of the function that has the value `b` at `x` and agrees with `f` elsewhere. -/
noncomputable def signs (f : X → Bool) (x : X) (b : Bool) : X → ℂ :=
  fun z => sgn (Function.update f x b z)

/-- The amplitude without the address `x`. -/
noncomputable def ampRest (O : X → H →L[ℂ] E) (f : X → Bool) (x : X) (φ : X → H) : E :=
  (Fintype.card X : ℂ)⁻¹ • ∑ z ∈ Finset.univ.erase x, sgn (f z) • O z (φ z)

lemma amp_eq_rest (O : X → H →L[ℂ] E) (f : X → Bool) (x : X) (b : Bool) (φ : X → H) :
    amp O (signs f x b) φ =
      ampRest O f x φ + (Fintype.card X : ℂ)⁻¹ • sgn b • O x (φ x) := by
  rw [amp, ampRest, ← smul_add, ← Finset.sum_erase_add _ _ (Finset.mem_univ x)]
  congr 2
  · refine Finset.sum_congr rfl fun z hz => ?_
    rw [signs, Function.update_of_ne (Finset.ne_of_mem_erase hz)]
  · rw [signs, Function.update_self]

lemma norm_amp_sub_rest {O : X → H →L[ℂ] E} (hO : ∀ z u, ‖O z u‖ ≤ ‖u‖) (f : X → Bool) (x : X)
    (b : Bool) {φ : X → H} (hφ : ‖φ x‖ ≤ 1) :
    ‖amp O (signs f x b) φ - ampRest O f x φ‖ ≤ (Fintype.card X : ℝ)⁻¹ := by
  rw [amp_eq_rest, add_sub_cancel_left, norm_smul, norm_smul, norm_sgn, one_mul, norm_inv,
    Complex.norm_natCast]
  exact mul_le_of_le_one_right (by positivity) ((hO _ _).trans hφ)

/-- One address, one label. `c` stands for the amplitude without the address. -/
lemma share_le {O : X → H →L[ℂ] E} (hO : ∀ z u, ‖O z u‖ ≤ ‖u‖) (f : X → Bool) (x : X) (b : Bool)
    {φ χ : X → H} (hφ : ‖φ x‖ ≤ 1) (hχ : ‖χ x‖ ≤ 1) :
    share O (signs f x b) x φ ≤
      (inner ℂ (ampRest O f x χ) ((Fintype.card X : ℂ)⁻¹ • sgn b • O x (φ x))).re +
        (Fintype.card X : ℝ)⁻¹ * ((Fintype.card X : ℝ)⁻¹ * ∑ z, ‖φ z - χ z‖ +
          (Fintype.card X : ℝ)⁻¹) := by
  set w := (Fintype.card X : ℂ)⁻¹ • sgn b • O x (φ x) with hw
  have e : signs f x b x = sgn b := by rw [signs, Function.update_self]
  have hwn : ‖w‖ ≤ (Fintype.card X : ℝ)⁻¹ := by
    rw [hw, norm_smul, norm_smul, norm_sgn, one_mul, norm_inv, Complex.norm_natCast]
    exact mul_le_of_le_one_right (by positivity) ((hO _ _).trans hφ)
  have h1 : ‖amp O (signs f x b) φ - ampRest O f x χ‖ ≤
      (Fintype.card X : ℝ)⁻¹ * ∑ z, ‖φ z - χ z‖ + (Fintype.card X : ℝ)⁻¹ := by
    have := norm_add_le (amp O (signs f x b) φ - amp O (signs f x b) χ)
      (amp O (signs f x b) χ - ampRest O f x χ)
    rw [sub_add_sub_cancel] at this
    exact this.trans (add_le_add (norm_amp_sub_le hO (fun z => norm_sgn _) φ χ)
      (norm_amp_sub_rest hO f x b hχ))
  have h2 : share O (signs f x b) x φ = (inner ℂ (ampRest O f x χ) w).re +
      (inner ℂ (amp O (signs f x b) φ - ampRest O f x χ) w).re := by
    rw [share, e, inner_sub_left, Complex.sub_re]
    ring
  rw [h2]
  gcongr
  calc _ ≤ ‖amp O (signs f x b) φ - ampRest O f x χ‖ * ‖w‖ := re_inner_le_norm (𝕜 := ℂ) _ _
    _ ≤ _ := by rw [mul_comm]; gcongr

/-- **One address.** Averaged over its label, its share of the fidelity is small. -/
theorem address_bound {p : ℝ} (hp0 : 0 < p) (hp : p ≤ 1 / 8) {V : ℕ → H →L[ℂ] H}
    {T : Bool → ℕ → H →L[ℂ] H} (hV : ∀ j u, ‖V j u‖ = ‖u‖) (hT : ∀ b j u, ‖T b j u‖ ≤ ‖u‖)
    {ψ : X → H} (hψ : ∀ z, ‖ψ z‖ = 1) {O : X → H →L[ℂ] E} (hO : ∀ z u, ‖O z u‖ ≤ ‖u‖)
    {n : ℕ} {L : ℝ} (hL : n * (p / (1 - 4 * p)) ≤ L) (hL2 : 3 / 2 ≤ L) (f : X → Bool) (x : X) :
    expect p V (T false) ψ n (share O (signs f x false) x) +
        expect p V (T true) ψ n (share O (signs f x true) x) ≤
      (Fintype.card X : ℝ)⁻¹ * (2 * ‖ampRest O f x (fun z => unseen V (ψ z) n)‖ *
          Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) +
        ∑ b, ∑ j ∈ Finset.range n, p * jump V (T b) ψ j + 2 * (Fintype.card X : ℝ)⁻¹) := by
  have hp1 : p ≤ 1 := by linarith
  set χ : X → H := fun z => unseen V (ψ z) n with hχ
  set c := ampRest O f x χ with hc
  set N := (Fintype.card X : ℝ) with hN
  have hχx : ‖χ x‖ ≤ 1 := by
    have : ∀ k, ‖unseen V (ψ x) k‖ = 1 := by
      intro k
      induction k with
      | zero => exact hψ x
      | succ k ih => rw [unseen, hV, ih]
    exact (this n).le
  -- the linear part
  let ℓ : H →L[ℝ] ℝ := N⁻¹ • (Complex.reCLM.comp
    (((innerSL ℂ c).comp (O x)).restrictScalars ℝ))
  have hℓ : ∀ u, ℓ u = N⁻¹ * (inner ℂ c (O x u)).re := fun u => rfl
  have hℓs : ∀ (a : ℝ) u, (a • ℓ) u = a * ℓ u := fun _ _ => rfl
  have hsgn : ∀ b u, (inner ℂ c ((Fintype.card X : ℂ)⁻¹ • sgn b • O x u)).re =
      ((if b then -1 else 1 : ℝ) • ℓ) u := by
    intro b u
    rw [hℓs, hℓ, inner_smul_right, inner_smul_right]
    have : (Fintype.card X : ℂ)⁻¹ = ((N⁻¹ : ℝ) : ℂ) := by rw [hN]; push_cast; rfl
    rw [this, Complex.re_ofReal_mul]
    cases b <;> simp [sgn]
  have one : ∀ b, expect p V (T b) ψ n (share O (signs f x b) x) ≤
      (if b then -1 else 1 : ℝ) * ℓ (meanRun p V (T b) (ψ x) n) +
        N⁻¹ * (∑ j ∈ Finset.range n, p * jump V (T b) ψ j + N⁻¹) := by
    intro b
    have h1 := expect_mono hp0.le hp1 V (T b) ψ (fun φ => ‖φ x‖ ≤ 1) (hψ x).le
      (fun j φ h => by rw [hV]; exact h) (fun j φ h => (hT b j _).trans h) n
      (fun φ hφ => share_le hO f x b hφ hχx)
    refine h1.trans ?_
    rw [expect_add]
    simp_rw [← hc, hsgn b]
    rw [expect_linear, expect_mul, expect_add, expect_const, hℓs]
    have hN0 : 0 ≤ N⁻¹ := by positivity
    have := expect_distance_le hp0.le hp1 hV (hT b) ψ n
    gcongr
  have hdiff : ℓ (meanRun p V (T false) (ψ x) n) - ℓ (meanRun p V (T true) (ψ x) n) ≤
      N⁻¹ * (2 * ‖c‖ * Real.exp (-Real.pi ^ 2 / (8 * (L + 1)))) := by
    have h1 := meanRun_half_difference hp0 hp hV hT (hψ x) hL hL2
    set d := (1 / 2 : ℝ) • (meanRun p V (T false) (ψ x) n - meanRun p V (T true) (ψ x) n) with hd
    have e : ℓ (meanRun p V (T false) (ψ x) n) - ℓ (meanRun p V (T true) (ψ x) n) = 2 * ℓ d := by
      rw [hd, map_smul, map_sub, smul_eq_mul]; ring
    have h2 : (inner ℂ c (O x d)).re ≤ ‖c‖ * Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) := by
      refine (re_inner_le_norm (𝕜 := ℂ) _ _).trans ?_
      gcongr
      exact (hO _ _).trans h1
    have hN0 : 0 ≤ N⁻¹ := by positivity
    rw [e, hℓ]
    nlinarith [mul_le_mul_of_nonneg_left h2 hN0]
  have h0 := one false
  have h1 := one true
  simp only [Bool.false_eq_true, ite_true, ite_false] at h0 h1
  rw [Fintype.sum_bool]
  linarith

/-- Pairing each function with the one that differs at `x`. -/
lemma sum_pair (x : X) (G : (X → Bool) → ℝ) :
    2 * ∑ f, G f = ∑ f, (G (Function.update f x false) + G (Function.update f x true)) := by
  let e : (X → Bool) ≃ (X → Bool) := Function.Involutive.toPerm
    (fun f => Function.update f x (!f x)) (by intro f; ext w; by_cases h : w = x <;> simp [h])
  have h1 : ∑ f, G f = ∑ f, G (Function.update f x (!f x)) := (Equiv.sum_comp e G).symm
  rw [two_mul]
  nth_rw 2 [h1]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun f _ => ?_
  cases h : f x
  · rw [← h, Function.update_eq_self, h]; rfl
  · rw [← h, Function.update_eq_self, h, add_comm]; rfl

/-- **Small memories do not help.** `F f` is the fidelity with which the device produces
the ideal output for `f`. For each `f` and each address `x`, the run is described by the
operators `V f x` (batches without `x`, independent of the label of `x`) and `T f x` (batches
with `x`). If the batches with `x` end close to the batches without it (`hδ`), and
the run without `x` has nearly the same overlap with the ideal output as the real one (`he`),
then the average fidelity is at most `exp (-π² / (4 (L + 1))) + 2 κ`. -/
theorem memory_bound [Nonempty X] {p : ℝ} (hp0 : 0 < p) (hp : p ≤ 1 / 8) {n : ℕ} {L : ℝ}
    (hL : n * (p / (1 - 4 * p)) ≤ L) (hL2 : 3 / 2 ≤ L)
    {V T : (X → Bool) → X → ℕ → H →L[ℂ] H}
    (hV : ∀ f x j u, ‖V f x j u‖ = ‖u‖) (hT : ∀ f x j u, ‖T f x j u‖ ≤ ‖u‖)
    (hlabel : ∀ f x b, V (Function.update f x b) x = V f x)
    {ψ : X → H} (hψ : ∀ z, ‖ψ z‖ = 1) {O : X → H →L[ℂ] E} (hO : ∀ z u, ‖O z u‖ ≤ ‖u‖)
    {F : (X → Bool) → ℝ} (hF0 : ∀ f, 0 ≤ F f)
    (hF : ∀ f, F f = ∑ x, expect p (V f x) (T f x) ψ n (share O (fun z => sgn (f z)) x))
    {δ e : (X → Bool) → X → ℝ} (he0 : ∀ f x, 0 ≤ e f x)
    (hδ : ∀ f x, ∑ j ∈ Finset.range n, p * jump (V f x) (T f x) ψ j ≤ δ f x)
    (he : ∀ f x, ‖amp O (fun z => sgn (f z)) (fun z => unseen (V f x) (ψ z) n)‖ ≤
      Real.sqrt (F f) + e f x)
    {κ : ℝ} (hκ : ∑ f, ∑ x, (δ f x + e f x) ≤
      Fintype.card (X → Bool) * (Fintype.card X * (κ - 2 * (Fintype.card X : ℝ)⁻¹))) :
    ∑ f, F f ≤ Fintype.card (X → Bool) *
      (Real.exp (-Real.pi ^ 2 / (4 * (L + 1))) + 2 * κ) := by
  set N := (Fintype.card X : ℝ) with hN
  have hNpos : 0 < N := by rw [hN]; exact_mod_cast Fintype.card_pos
  have hN0 : 0 ≤ N⁻¹ := by positivity
  set B := Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) with hB
  have hB0 : 0 < B := Real.exp_pos _
  have hB1 : B ≤ 1 := by
    rw [hB, Real.exp_le_one_iff, neg_div, neg_nonpos]
    have : 0 < L + 1 := by linarith
    positivity
  have hBB : B ^ 2 = Real.exp (-Real.pi ^ 2 / (4 * (L + 1))) := by
    rw [hB, ← Real.exp_natCast_mul]
    congr 1
    have : L + 1 ≠ 0 := by linarith
    push_cast; field_simp; ring
  set G : (X → Bool) → X → ℝ :=
    fun f x => expect p (V f x) (T f x) ψ n (share O (fun z => sgn (f z)) x) with hG
  have unseen_norm : ∀ f x z k, ‖unseen (V f x) (ψ z) k‖ = 1 := by
    intro f x z k
    induction k with
    | zero => exact hψ z
    | succ k ih => rw [unseen, hV, ih]
  -- one address, summed over all functions
  have key : ∀ x, 2 * ∑ f, G f x ≤
      2 * ∑ f, N⁻¹ * (Real.sqrt (F f) * B + e f x + δ f x + 2 * N⁻¹) := by
    intro x
    rw [sum_pair x (fun f => G f x)]
    have h1 : ∀ f, G (Function.update f x false) x + G (Function.update f x true) x ≤
        N⁻¹ * (2 * ‖ampRest O f x (fun z => unseen (V f x) (ψ z) n)‖ * B +
          (δ (Function.update f x false) x + δ (Function.update f x true) x) + 2 * N⁻¹) := by
      intro f
      have h := address_bound (T := fun b => T (Function.update f x b) x) hp0 hp (hV f x)
        (fun b => hT _ x) hψ hO hL hL2 f x
      have d0 := hδ (Function.update f x false) x
      have d1 := hδ (Function.update f x true) x
      rw [hlabel] at d0 d1
      have eG : ∀ b, G (Function.update f x b) x =
          expect p (V f x) (T (Function.update f x b) x) ψ n (share O (signs f x b) x) := by
        intro b
        simp only [hG, hlabel]
        rfl
      rw [eG, eG]
      refine h.trans ?_
      rw [Fintype.sum_bool]
      refine mul_le_mul_of_nonneg_left ?_ hN0
      linarith
    refine (Finset.sum_le_sum fun f _ => h1 f).trans ?_
    have h2 : ∀ f, ‖ampRest O f x (fun z => unseen (V f x) (ψ z) n)‖ * B ≤
        Real.sqrt (F f) * B + e f x + N⁻¹ := by
      intro f
      have a1 := norm_amp_sub_rest hO f x (f x) (φ := fun z => unseen (V f x) (ψ z) n)
        (unseen_norm f x x n).le
      have a2 : signs f x (f x) = fun z => sgn (f z) := by
        funext z; rw [signs, Function.update_eq_self]
      rw [a2] at a1
      have a3 := norm_le_norm_add_norm_sub' (ampRest O f x fun z => unseen (V f x) (ψ z) n)
        (amp O (fun z => sgn (f z)) fun z => unseen (V f x) (ψ z) n)
      have a4 := he f x
      have a5 : ‖ampRest O f x (fun z => unseen (V f x) (ψ z) n)‖ ≤
          Real.sqrt (F f) + (e f x + N⁻¹) := by
        rw [norm_sub_rev] at a3; linarith
      have a6 : 0 ≤ e f x + N⁻¹ := add_nonneg (he0 f x) hN0
      nlinarith [mul_le_mul_of_nonneg_right a5 hB0.le, mul_le_mul_of_nonneg_left hB1 a6]
    have h3 := sum_pair x (fun f => δ f x)
    calc _ ≤ ∑ f, N⁻¹ * (2 * (Real.sqrt (F f) * B + e f x + N⁻¹) +
          (δ (Function.update f x false) x + δ (Function.update f x true) x) + 2 * N⁻¹) := by
          refine Finset.sum_le_sum fun f _ => ?_
          have := h2 f
          refine mul_le_mul_of_nonneg_left ?_ hN0
          linarith
      _ = _ := by
          simp only [← Finset.mul_sum, Finset.sum_add_distrib] at h3 ⊢
          rw [← h3]
          ring
  have total : ∑ f, F f ≤ ∑ f, (Real.sqrt (F f) * B + 2 * N⁻¹ + N⁻¹ * ∑ x, (δ f x + e f x)) := by
    have h1 : ∑ f, F f = ∑ x, ∑ f, G f x := by
      rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun f _ => hF f
    rw [h1]
    refine (Finset.sum_le_sum fun x _ => le_of_mul_le_mul_left (key x) two_pos).trans ?_
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun f _ => le_of_eq ?_
    rw [← Finset.mul_sum]
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hN]
    field_simp
    ring
  have amgm : ∀ f, Real.sqrt (F f) * B ≤ F f / 2 + B ^ 2 / 2 := by
    intro f
    nlinarith [sq_nonneg (Real.sqrt (F f) - B), Real.sq_sqrt (hF0 f)]
  have h4 : ∑ f, F f ≤ (∑ f, F f) / 2 + Fintype.card (X → Bool) * (B ^ 2 / 2 + 2 * N⁻¹) +
      N⁻¹ * ∑ f, ∑ x, (δ f x + e f x) := by
    refine total.trans ((Finset.sum_le_sum fun f _ => add_le_add_left (add_le_add_left
      (amgm f) _) _).trans (le_of_eq ?_))
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      ← Finset.mul_sum, ← Finset.sum_div]
    ring
  have h5 := mul_le_mul_of_nonneg_left hκ hN0
  have h6 : N⁻¹ * (Fintype.card (X → Bool) * (N * (κ - 2 * N⁻¹))) =
      (Fintype.card (X → Bool) : ℝ) * (κ - 2 * N⁻¹) := by field_simp
  rw [h6] at h5
  rw [← hBB]
  linarith

end States

end QOS
