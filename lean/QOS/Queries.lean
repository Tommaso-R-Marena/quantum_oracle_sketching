/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import Mathlib

/-!
# Algorithms that query the sketch many times

If one query is the right channel `U` with probability `c` and some other channel `D`
otherwise, an algorithm with `Q` queries is right with probability `c ^ Q`. The statement
is about any convex set `K` of states that all the maps preserve.
-/

namespace QOS

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- Apply `Φ`, then the next step of the algorithm, and so on. -/
def runQueries (Φ : V →ₗ[ℝ] V) (steps : List (V →ₗ[ℝ] V)) : V →ₗ[ℝ] V :=
  steps.foldl (fun acc A => (A ∘ₗ Φ) ∘ₗ acc) LinearMap.id

lemma runQueries_cons (Φ A : V →ₗ[ℝ] V) (steps : List (V →ₗ[ℝ] V)) (v : V) :
    runQueries Φ (A :: steps) v = runQueries Φ steps (A (Φ v)) := by
  have h : ∀ (l : List (V →ₗ[ℝ] V)) (B : V →ₗ[ℝ] V),
      l.foldl (fun acc A => (A ∘ₗ Φ) ∘ₗ acc) B = (runQueries Φ l) ∘ₗ B := by
    intro l
    induction l with
    | nil => intro B; rfl
    | cons C l ih =>
      intro B
      rw [runQueries, List.foldl_cons, List.foldl_cons, ih, ih]
      rfl
  rw [runQueries, List.foldl_cons, h]
  rfl

lemma runQueries_mem {K : Set V} {Φ : V →ₗ[ℝ] V} (hΦ : ∀ v ∈ K, Φ v ∈ K)
    (steps : List (V →ₗ[ℝ] V)) (hs : ∀ A ∈ steps, ∀ v ∈ K, A v ∈ K) {v : V} (hv : v ∈ K) :
    runQueries Φ steps v ∈ K := by
  induction steps generalizing v with
  | nil => exact hv
  | cons A l ih =>
    rw [runQueries_cons]
    exact ih (fun B hB => hs B (List.mem_cons_of_mem _ hB))
      (hs A List.mem_cons_self _ (hΦ v hv))

/-- **Many queries.** With probability `c ^ Q` the whole algorithm runs on the ideal
oracle. -/
theorem runQueries_mixture {K : Set V} (hK : Convex ℝ K) {U D Φ : V →ₗ[ℝ] V} {c : ℝ}
    (h0 : 0 ≤ c) (h1 : c ≤ 1) (hU : ∀ v ∈ K, U v ∈ K) (hD : ∀ v ∈ K, D v ∈ K)
    (hΦ : ∀ v, Φ v = c • U v + (1 - c) • D v)
    (steps : List (V →ₗ[ℝ] V)) (hs : ∀ A ∈ steps, ∀ v ∈ K, A v ∈ K) {v : V} (hv : v ∈ K) :
    ∃ w ∈ K, runQueries Φ steps v =
      c ^ steps.length • runQueries U steps v + (1 - c ^ steps.length) • w := by
  have hΦK : ∀ v ∈ K, Φ v ∈ K := by
    intro v hv
    rw [hΦ]
    exact hK (hU v hv) (hD v hv) h0 (by linarith) (by ring)
  induction steps generalizing v with
  | nil => exact ⟨v, hv, by simp [runQueries]⟩
  | cons A l ih =>
    have hA := hs A List.mem_cons_self
    have hl : ∀ B ∈ l, ∀ v ∈ K, B v ∈ K := fun B hB => hs B (List.mem_cons_of_mem _ hB)
    obtain ⟨w, hw, e⟩ := ih hl (hA _ (hU v hv))
    have hw' : runQueries Φ l (A (D v)) ∈ K := runQueries_mem hΦK l hl (hA _ (hD v hv))
    have hpow0 : 0 ≤ c ^ l.length := pow_nonneg h0 _
    have hpow1 : c ^ l.length ≤ 1 := pow_le_one₀ h0 h1
    have expand : runQueries Φ (A :: l) v =
        c ^ (l.length + 1) • runQueries U (A :: l) v +
          ((c * (1 - c ^ l.length)) • w + (1 - c) • runQueries Φ l (A (D v))) := by
      rw [runQueries_cons, runQueries_cons, hΦ, map_add, map_smul, map_smul, map_add, map_smul,
        map_smul, e]
      module
    rcases h1.eq_or_lt with rfl | hc
    · exact ⟨w, hw, by rw [expand]; simp⟩
    have hden : 0 < 1 - c ^ (l.length + 1) := by
      have : c ^ (l.length + 1) ≤ c := by
        rw [pow_succ]; exact mul_le_of_le_one_left h0 hpow1
      linarith
    refine ⟨(1 - c ^ (l.length + 1))⁻¹ •
      ((c * (1 - c ^ l.length)) • w + (1 - c) • runQueries Φ l (A (D v))), ?_, ?_⟩
    · rw [smul_add, smul_smul, smul_smul]
      refine hK hw hw' ?_ ?_ ?_
      · exact mul_nonneg (inv_nonneg.mpr hden.le) (mul_nonneg h0 (by linarith))
      · exact mul_nonneg (inv_nonneg.mpr hden.le) (by linarith)
      · field_simp; ring
    · rw [expand, List.length_cons, smul_smul (1 - c ^ (l.length + 1)), mul_inv_cancel₀ hden.ne',
        one_smul]

end QOS
