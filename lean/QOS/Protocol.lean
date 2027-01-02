/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Model

/-!
# The channel of an address-local protocol, and how fast its branches can move
-/

open NormedSpace InnerProductSpace InnerProductGeometry

namespace QOS

attribute [local instance] InnerProductSpace.complexToReal

variable {X : Type*} [Fintype X] [DecidableEq X]
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- One stage of a protocol: a Poisson number of samples, then an address-controlled
unitary on the ancilla. -/
structure Stage (X H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [CompleteSpace H] where
  /-- mean number of samples per address -/
  rate : ℝ
  rate_nonneg : 0 ≤ rate
  /-- the channel applied for a sample with this address and label -/
  gate : X → Bool → Gate H
  /-- applied after the samples, for this address -/
  free : X → H →L[ℂ] H
  free_isometry : ∀ x, star (free x) * free x = 1

/-- A protocol: the initial ancilla state and a list of stages. -/
structure Protocol (X H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [CompleteSpace H] where
  /-- the initial state of the ancilla -/
  anc : H
  anc_norm : ‖anc‖ = 1
  /-- the stages, in order -/
  stages : List (Stage X H)

/-- The averaged effect of a stage when the data come from the function `f`. -/
noncomputable def Stage.run (S : Stage X H) (f : X → Bool) (R : Blocks X H) : Blocks X H :=
  fun x y => S.free x * poissonStage S.rate (fun z => S.gate z (f z)) R x y * star (S.free y)

/-- Mean number of samples per address. -/
noncomputable def Protocol.rate (P : Protocol X H) : ℝ := (P.stages.map Stage.rate).sum

/-- The state of address ⊗ ancilla at the end, for input `ρ`. -/
noncomputable def Protocol.final (P : Protocol X H) (f : X → Bool) (ρ : Matrix X X ℂ) :
    Blocks X H :=
  P.stages.foldl (fun R S => S.run f R) (fun x y => ρ x y • rankOne ℂ P.anc P.anc)

/-- The output: the ancilla is discarded (partial trace). -/
noncomputable def Protocol.output (P : Protocol X H) (f : X → Bool) (ρ : Matrix X X ℂ) :
    Matrix X X ℂ :=
  fun x y => LinearMap.trace ℂ H (P.final f ρ x y)

/-- What is left on average of the ancilla state at address `x` if its label is `b`. -/
noncomputable def Protocol.branch (P : Protocol X H) (x : X) (b : Bool) : H :=
  P.stages.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x b).kraus 0) ψ)) P.anc

/-- The same without any samples. -/
noncomputable def Protocol.ref (P : Protocol X H) (x : X) : H :=
  P.stages.foldl (fun ψ S => S.free x ψ) P.anc

lemma mul_rankOne_mul_star (A B : H →L[ℂ] H) (u v : H) :
    A * (rankOne ℂ u v) * star B = rankOne ℂ (A u) (B v) := by
  ext w
  change A (rankOne ℂ u v (ContinuousLinearMap.adjoint B w)) = _
  simp [rankOne_apply, ContinuousLinearMap.adjoint_inner_right]

lemma foldl_off (f : X → Bool) {x y : X} (hxy : x ≠ y) (c : ℂ) (l : List (Stage X H))
    (R : Blocks X H) (u v : H) (hR : R x y = c • rankOne ℂ u v) :
    l.foldl (fun R S => S.run f R) R x y = c • rankOne ℂ
      (l.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x (f x)).kraus 0) ψ)) u)
      (l.foldl (fun ψ S => S.free y (flow S.rate ((S.gate y (f y)).kraus 0) ψ)) v) := by
  induction l generalizing R u v with
  | nil => simpa using hR
  | cons S l ih =>
    refine ih _ _ _ ?_
    change S.free x * poissonStage S.rate (fun z => S.gate z (f z)) R x y * star (S.free y) = _
    rw [poissonStage_off _ _ _ hxy, hR, mul_smul_comm, smul_mul_assoc,
      mul_rankOne_mul_star, mul_smul_comm, smul_mul_assoc, mul_rankOne_mul_star]

variable [FiniteDimensional ℂ H]

/-- The trace, as a continuous linear functional. -/
noncomputable def tr : (H →L[ℂ] H) →L[ℂ] ℂ :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.trace ℂ H).comp (ContinuousLinearMap.coeLM ℂ))

omit [CompleteSpace H] in
lemma tr_apply (A : H →L[ℂ] H) : tr A = LinearMap.trace ℂ H A := rfl

omit [CompleteSpace H] in
lemma tr_mul_comm (A B : H →L[ℂ] H) : tr (A * B) = tr (B * A) :=
  LinearMap.trace_mul_comm ℂ (A : H →ₗ[ℂ] H) (B : H →ₗ[ℂ] H)

lemma tr_average (g : X → Gate H) (R : Blocks X H) (x : X) :
    tr (average g R x x) = tr (R x x) := by
  have hN : (Fintype.card X : ℂ) ≠ 0 := by
    have : Nonempty X := ⟨x⟩
    exact_mod_cast Fintype.card_ne_zero
  have hz : ∀ z, tr (sample (g z) z R x x) = tr (R x x) := by
    intro z
    have h1 : ∑ i, star ((g z).block z x i) * (g z).block z x i = 1 := by
      by_cases h : x = z
      · simpa [Gate.block, h] using (g z).complete
      · simp only [Gate.block, h, ite_false]
        rw [Finset.sum_eq_single 0 (by intro i _ hi; simp [hi]) (by simp)]
        simp
    calc tr (sample (g z) z R x x)
        = ∑ i, tr ((g z).block z x i * R x x * star ((g z).block z x i)) := by
          rw [sample, map_sum]
      _ = ∑ i, tr (star ((g z).block z x i) * (g z).block z x i * R x x) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [tr_mul_comm, mul_assoc]
      _ = tr (R x x) := by rw [← map_sum, ← Finset.sum_mul, h1, one_mul]
  rw [average, map_smul, map_sum, Finset.sum_congr rfl fun z _ => hz z, Finset.sum_const,
    Finset.card_univ, ← Nat.cast_smul_eq_nsmul ℂ, smul_smul, inv_mul_cancel₀ hN, one_smul]

lemma tr_poissonStage (lam : ℝ) (g : X → Gate H) (R : Blocks X H) (x : X) :
    tr (poissonStage lam g R x x) = tr (R x x) := by
  have h1 := (poissonStage_hasSum lam g R x x).mapL tr
  have h2 : ∀ m, tr (((average g)^[m] R) x x) = tr (R x x) := by
    intro m
    induction m generalizing R with
    | zero => rfl
    | succ m ih =>
      rw [Function.iterate_succ_apply, ih _ (poissonStage_hasSum lam g _ x x |>.mapL tr),
        tr_average]
  simp_rw [map_smul, h2] at h1
  have h3 : HasSum (fun m : ℕ => ((Real.exp (-(lam * Fintype.card X)) *
      (lam * Fintype.card X) ^ m / m.factorial : ℝ) : ℂ)) 1 := by
    have h := (expSeries_div_hasSum_exp (lam * Fintype.card X)).mul_left
      (Real.exp (-(lam * Fintype.card X)))
    rw [← Real.exp_eq_exp_ℝ, ← Real.exp_add, neg_add_cancel, Real.exp_zero] at h
    have := Complex.hasSum_ofReal.mpr h
    simpa [mul_div_assoc] using this
  have h4 := h3.smul_const (tr (R x x))
  rw [one_smul] at h4
  exact h1.unique h4

lemma tr_final (f : X → Bool) (x : X) (l : List (Stage X H)) (R : Blocks X H) :
    tr (l.foldl (fun R S => S.run f R) R x x) = tr (R x x) := by
  induction l generalizing R with
  | nil => rfl
  | cons S l ih =>
    rw [List.foldl_cons, ih, Stage.run, tr_mul_comm, ← mul_assoc, S.free_isometry, one_mul,
      tr_poissonStage]

/-- **The channel of a protocol.** It multiplies each matrix entry by an overlap. -/
theorem Protocol.output_apply (P : Protocol X H) (f : X → Bool) (ρ : Matrix X X ℂ) (x y : X) :
    P.output f ρ x y =
      ρ x y * if x = y then 1 else inner ℂ (P.branch y (f y)) (P.branch x (f x)) := by
  rw [Protocol.output, ← tr_apply, Protocol.final]
  split_ifs with h
  · subst h
    rw [tr_final, map_smul, tr_apply, trace_rankOne, inner_self_eq_norm_sq_to_K, P.anc_norm]
    simp
  · rw [foldl_off f h (ρ x y) _ _ P.anc P.anc rfl, map_smul, tr_apply, trace_rankOne]
    rfl

omit [FiniteDimensional ℂ H]

lemma Gate.norm_kraus_le (G : Gate H) (i : Fin (G.n + 1)) : ‖G.kraus i‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun ψ => ?_
  have h1 : ∑ j, ‖G.kraus j ψ‖ ^ 2 = ‖ψ‖ ^ 2 := by
    have h := congrArg (fun A : H →L[ℂ] H => (inner ℂ ψ (A ψ)).re) G.complete
    simp only [sum_apply, inner_sum, Complex.re_sum] at h
    have e : ∀ j, (inner ℂ ψ ((star (G.kraus j) * G.kraus j) ψ)).re = ‖G.kraus j ψ‖ ^ 2 := by
      intro j
      change (inner ℂ ψ (ContinuousLinearMap.adjoint (G.kraus j) (G.kraus j ψ))).re = _
      rw [ContinuousLinearMap.adjoint_inner_right]
      exact inner_self_eq_norm_sq (𝕜 := ℂ) _
    simp_rw [e] at h
    rw [h]
    exact inner_self_eq_norm_sq (𝕜 := ℂ) _
  have h2 : ‖G.kraus i ψ‖ ^ 2 ≤ ‖ψ‖ ^ 2 := by
    rw [← h1]
    exact Finset.single_le_sum (f := fun j => ‖G.kraus j ψ‖ ^ 2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  rw [one_mul]
  exact le_of_sq_le_sq h2 (norm_nonneg _)

omit [Fintype X] [DecidableEq X] in
lemma Stage.inner_free (S : Stage X H) (x : X) (u v : H) :
    inner ℂ (S.free x u) (S.free x v) = inner ℂ u v := by
  rw [← ContinuousLinearMap.adjoint_inner_right]
  change inner ℂ u ((star (S.free x) * S.free x) v) = _
  rw [S.free_isometry]
  rfl

omit [Fintype X] [DecidableEq X] in
lemma Stage.norm_free (S : Stage X H) (x : X) (u : H) : ‖S.free x u‖ = ‖u‖ := by
  have h := S.inner_free x u u
  rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h
  have h' : ‖S.free x u‖ ^ 2 = ‖u‖ ^ 2 := by exact_mod_cast h
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h'

omit [Fintype X] [DecidableEq X] in
lemma Stage.angle_free (S : Stage X H) (x : X) (u v : H) :
    angle (S.free x u) (S.free x v) = angle u v := by
  simp only [angle, S.norm_free, real_inner_eq_re_inner ℂ, S.inner_free]

omit [Fintype X] [DecidableEq X] in
/-- Every branch obeys the speed limit. -/
theorem Protocol.branch_bound (P : Protocol X H) (x : X) (b : Bool) {q : ℝ} (hq : 0 ≤ q) :
    ‖P.branch x b‖ ≤ Real.exp (-q * angle (P.ref x) (P.branch x b) + q ^ 2 * P.rate / 2) := by
  have main : ∀ (l : List (Stage X H)) (r ψ : H) (c : ℝ), ψ ≠ 0 →
      ‖ψ‖ ≤ Real.exp (-q * angle r ψ + q ^ 2 * c / 2) →
      ‖l.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x b).kraus 0) ψ)) ψ‖ ≤
        Real.exp (-q * angle (l.foldl (fun ψ S => S.free x ψ) r)
          (l.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x b).kraus 0) ψ)) ψ) +
          q ^ 2 * (c + (l.map Stage.rate).sum) / 2) := by
    intro l
    induction l with
    | nil => intro r ψ c _ h; simpa using h
    | cons S l ih =>
      intro r ψ c hψ h
      have hφ := flow_bound ((S.gate x b).norm_kraus_le 0) S.rate_nonneg hq hψ
      set φ := flow S.rate ((S.gate x b).kraus 0) ψ with hφdef
      have hφ0 : φ ≠ 0 := flow_ne_zero _ _ hψ
      have step := ih (S.free x r) (S.free x φ) (c + S.rate)
        (by rw [← norm_ne_zero_iff, S.norm_free, norm_ne_zero_iff]; exact hφ0) (by
          rw [S.norm_free, S.angle_free]
          refine hφ.trans ?_
          calc _ ≤ Real.exp (-q * angle r ψ + q ^ 2 * c / 2) *
                Real.exp (-q * angle ψ φ + q ^ 2 * S.rate / 2) := by gcongr
            _ ≤ _ := by
              rw [← Real.exp_add]
              refine Real.exp_le_exp.mpr ?_
              nlinarith [mul_le_mul_of_nonneg_left (angle_le_angle_add_angle r ψ φ) hq])
      simpa [add_assoc] using step
  have hne : P.anc ≠ 0 := by rw [← norm_ne_zero_iff, P.anc_norm]; exact one_ne_zero
  have h := main P.stages P.anc P.anc 0 hne (by rw [angle_self hne, P.anc_norm]; simp)
  simpa [Protocol.rate, Protocol.branch, Protocol.ref] using h

end QOS
