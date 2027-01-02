/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS.Bound

/-!
# Several queries in a row, with an ancilla that survives between them

An algorithm with `Q` queries gives the device `Q` addresses one after the other. The
device may keep its ancilla. Averaging over the labels of the `Q` addresses (with signs)
turns window `j` into the linear map `windowSignal`, and the whole run into their product.
Each factor shrinks every vector by at least `exp (-π² / (8 (L + 1)))`.
-/

open InnerProductGeometry

namespace QOS

attribute [local instance] InnerProductSpace.complexToReal

variable {X : Type} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- The averaged effect of the stages `l` on the ancilla at address `x` with label `b`. -/
noncomputable def windowMap (l : List (Stage X H)) (x : X) (b : Bool) : H →L[ℂ] H :=
  l.foldl (fun A S => S.free x * flow S.rate ((S.gate x b).kraus 0) * A) 1

/-- Half the difference between the two labels. -/
noncomputable def windowSignal (l : List (Stage X H)) (x : X) : H →L[ℂ] H :=
  ((1 / 2 : ℝ) : ℂ) • (windowMap l x false - windowMap l x true)

lemma windowMap_apply (l : List (Stage X H)) (x : X) (b : Bool) (v : H) :
    windowMap l x b v =
      l.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x b).kraus 0) ψ)) v := by
  have h : ∀ (l : List (Stage X H)) (A : H →L[ℂ] H),
      l.foldl (fun A S => S.free x * flow S.rate ((S.gate x b).kraus 0) * A) A v =
        l.foldl (fun ψ S => S.free x (flow S.rate ((S.gate x b).kraus 0) ψ)) (A v) := by
    intro l
    induction l with
    | nil => intro A; rfl
    | cons S l ih => intro A; rw [List.foldl_cons, List.foldl_cons, ih]; rfl
  exact h l 1

/-- One window shrinks every vector. -/
theorem windowSignal_le (l : List (Stage X H)) (x : X) {L : ℝ}
    (hL : (l.map Stage.rate).sum ≤ L) (hL2 : 3 / 2 ≤ L) (v : H) :
    ‖windowSignal l x v‖ ≤ Real.exp (-Real.pi ^ 2 / (8 * (L + 1))) * ‖v‖ := by
  rcases eq_or_ne v 0 with rfl | hv
  · simp
  have hv0 : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv
  let P : Protocol X H :=
    { anc := ((‖v‖⁻¹ : ℝ) : ℂ) • v
      anc_norm := by
        rw [norm_smul, Complex.norm_real, norm_inv, norm_norm, inv_mul_cancel₀ hv0]
      stages := l }
  have h := P.signal_le x (L := L) hL hL2
  have e : P.signal x = ((‖v‖⁻¹ : ℝ) : ℂ) • windowSignal l x v := by
    have e1 : ∀ b, P.branch x b = ((‖v‖⁻¹ : ℝ) : ℂ) • windowMap l x b v := by
      intro b
      rw [← map_smul, windowMap_apply]
      rfl
    rw [Protocol.signal, e1, e1, ← smul_sub, ← Complex.coe_smul, smul_comm]
    rfl
  rw [e, norm_smul, Complex.norm_real, norm_inv, norm_norm, inv_mul_le_iff₀ (by positivity)] at h
  linarith

/-- **Many windows.** The signals multiply, whatever the ancilla carries over. -/
theorem windows_le (w : List (List (Stage X H) × X × ℝ))
    (hw : ∀ p ∈ w, (p.1.map Stage.rate).sum ≤ p.2.2 ∧ 3 / 2 ≤ p.2.2) (v : H) :
    ‖w.foldl (fun u p => windowSignal p.1 p.2.1 u) v‖ ≤
      Real.exp (-(w.map fun p => Real.pi ^ 2 / (8 * (p.2.2 + 1))).sum) * ‖v‖ := by
  induction w generalizing v with
  | nil => simp
  | cons p w ih =>
    have hp := hw p List.mem_cons_self
    refine (ih (fun q hq => hw q (List.mem_cons_of_mem _ hq)) _).trans ?_
    calc _ ≤ Real.exp (-(w.map fun p => Real.pi ^ 2 / (8 * (p.2.2 + 1))).sum) *
          (Real.exp (-Real.pi ^ 2 / (8 * (p.2.2 + 1))) * ‖v‖) := by
          gcongr; exact windowSignal_le p.1 p.2.1 hp.1 hp.2 v
      _ = _ := by
          rw [← mul_assoc, ← Real.exp_add, List.map_cons, List.sum_cons]
          congr 2
          ring

end QOS
