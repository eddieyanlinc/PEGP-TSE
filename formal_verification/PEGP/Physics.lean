import Mathlib

noncomputable section
namespace PEGP

abbrev Site := ℝ × ℝ
abbrev Field := Site → ℝ
abbrev Vec := Fin 2 → ℝ
abbrev Mat := Matrix (Fin 2) (Fin 2) ℝ
abbrev State := Site → Vec

def dx (f : Field) (s : Site) := deriv (fun x => f (x,s.2)) s.1
def dt (f : Field) (s : Site) := deriv (fun t => f (s.1,t)) s.2
def wOne (P : ℝ → ℝ) (ρ v : Field) : Field := fun s => v s + P (ρ s)
def wTwo (v : Field) := v
def speedOne (_ρ v : ℝ) := v
def speedTwo (P : ℝ → ℝ) (ρ v : ℝ) := v - ρ * deriv P ρ
def source (V : ℝ → ℝ) (ρ v τ : ℝ) := (V ρ - v) / τ
def ARZ (P V : ℝ → ℝ) (ρ v : Field) (τ : ℝ) (s : Site) : Prop :=
  dt ρ s + dx (ρ * v) s = 0 ∧
  dt (wOne P ρ v) s + v s * dx (wOne P ρ v) s = source V (ρ s) (v s) τ

theorem eq01 (P V : ℝ → ℝ) (ρ v : Field) (τ : ℝ) (s : Site) :
    ARZ P V ρ v τ s ↔ dt ρ s + dx (ρ * v) s = 0 ∧
    dt (v + P ∘ ρ) s + v s * dx (v + P ∘ ρ) s = (V (ρ s) - v s) / τ := Iff.rfl
theorem eq02 (P : ℝ → ℝ) (ρ v : Field) (s : Site) : wOne P ρ v s = v s + P (ρ s) := rfl
theorem eq03 (v : Field) (s : Site) : wTwo v s = v s := rfl
theorem eq04 (ρ v : ℝ) : speedOne ρ v = v := rfl
theorem eq05 (P : ℝ → ℝ) (ρ v : ℝ) : speedTwo P ρ v = v - ρ * deriv P ρ := rfl

variable {P V : ℝ → ℝ} {ρ v : Field} {τ : ℝ} {s : Site}
theorem eq06 (h : ARZ P V ρ v τ s) :
    dt (wOne P ρ v) s + v s * dx (wOne P ρ v) s = source V (ρ s) (v s) τ := h.2

theorem eq07 (h : ARZ P V ρ v τ s)
    (hrx : DifferentiableAt ℝ (fun x => ρ (x,s.2)) s.1)
    (hrt : DifferentiableAt ℝ (fun t => ρ (s.1,t)) s.2)
    (hvx : DifferentiableAt ℝ (fun x => v (x,s.2)) s.1)
    (hvt : DifferentiableAt ℝ (fun t => v (s.1,t)) s.2)
    (hp : DifferentiableAt ℝ P (ρ s)) :
    dt (wTwo v) s + speedTwo P (ρ s) (v s) * dx (wTwo v) s = source V (ρ s) (v s) τ := by
  have prod : dx (ρ * v) s = dx ρ s * v s + ρ s * dx v s :=
    (hrx.hasDerivAt.mul hvx.hasDerivAt).deriv
  have x : dx (wOne P ρ v) s = dx v s + deriv P (ρ s) * dx ρ s :=
    (hvx.hasDerivAt.add (hp.hasDerivAt.comp s.1 hrx.hasDerivAt)).deriv
  have t : dt (wOne P ρ v) s = dt v s + deriv P (ρ s) * dt ρ s :=
    (hvt.hasDerivAt.add (hp.hasDerivAt.comp s.2 hrt.hasDerivAt)).deriv
  obtain ⟨mass, momentum⟩ := h
  rw [prod] at mass
  rw [t, x] at momentum
  unfold wTwo speedTwo
  linear_combination momentum - deriv P (ρ s) * mass

def perturb (u : Field) (u₀ : ℝ) : Field := fun s => u s - u₀
theorem eq08 (w : Field) (w₀ : ℝ) (s : Site) : perturb w w₀ s = w s - w₀ := rfl
theorem eq09 (ρ : Field) (ρ₀ : ℝ) (s : Site) : perturb ρ ρ₀ s = ρ s - ρ₀ := rfl
theorem eq10 (v : Field) (v₀ : ℝ) (s : Site) : perturb v v₀ s = v s - v₀ := rfl

-- First variations along a smooth amplitude path through the reference state.
theorem eq11 {r u : ℝ → ℝ} {dr dv : ℝ} (hp : DifferentiableAt ℝ P (r 0))
    (hr : HasDerivAt r dr 0) (hv : HasDerivAt u dv 0) :
    HasDerivAt (fun e => u e + P (r e)) (dv + deriv P (r 0) * dr) 0 :=
  hv.add (hp.hasDerivAt.comp 0 hr)
theorem eq12 {u : ℝ → ℝ} {dv : ℝ} (h : HasDerivAt u dv 0) :
    deriv u 0 = dv := h.deriv
theorem eq13 (p dr dv : ℝ) (hp : p ≠ 0) : dr = ((dv+p*dr)-dv)/p := by
  field_simp
  ring
theorem eq15 (p dr dv : ℝ) (hp : p ≠ 0) : dr = ((dv+p*dr)-dv)/p := eq13 p dr dv hp

def alpha (V P : ℝ → ℝ) (r : ℝ) := deriv V r / deriv P r
def beta (α : ℝ) := 1 + α
theorem eq16 (V P : ℝ → ℝ) (r : ℝ) : alpha V P r = deriv V r / deriv P r := rfl
theorem eq17 (α : ℝ) : beta α = 1 + α := rfl

theorem eq18 {r u : ℝ → ℝ} {dr dv : ℝ} (hr : HasDerivAt r dr 0) (hv : HasDerivAt u dv 0)
    (hV : DifferentiableAt ℝ V (r 0)) (hp : deriv P (r 0) ≠ 0) (τ : ℝ) :
    HasDerivAt (fun e => source V (r e) (u e) τ)
      ((1/τ) * (alpha V P (r 0) * (dv + deriv P (r 0)*dr) - beta (alpha V P (r 0))*dv)) 0 := by
  convert (((hV.hasDerivAt.comp 0 hr).sub hv).div_const τ) using 1
  unfold alpha beta
  field_simp
  ring

def pair (p q : Field) : State := fun s => ![p s, q s]
theorem eq20 (p q : Field) (s : Site) : pair p q s = ![p s,q s] := rfl
theorem eq21 (u : Field) (c : ℝ) (s : Site) : u s = c + perturb u c s := by simp [perturb]
theorem eq22 (u : Field) (c : ℝ) (s : Site) : dt u s = dt (perturb u c) s := by
  simp [dt, perturb, deriv_sub_const]
theorem eq23 (u : Field) (c : ℝ) (s : Site) : dx u s = dx (perturb u c) s := by
  simp [dx, perturb, deriv_sub_const]
def adv (l : ℝ) (u : Field) (s : Site) := dt u s + l * dx u s
theorem eq24 (l : ℝ) (u : Field) (s : Site) : adv l u s = dt u s + l * dx u s := rfl
theorem eq25 (u : Field) (c : ℝ) (s : Site) : u s = c + perturb u c s := eq21 _ _ _
theorem eq26 (u : Field) (c : ℝ) (s : Site) : dt u s = dt (perturb u c) s := eq22 _ _ _
theorem eq27 (u : Field) (c : ℝ) (s : Site) : dx u s = dx (perturb u c) s := eq23 _ _ _
theorem eq28 (r u u₀ : ℝ) : speedOne r u = u₀ + (u-u₀) := by simp [speedOne]
theorem eq30 (r₀ v₀ : ℝ) : speedOne r₀ v₀ = v₀ := rfl
theorem eq31 (r₀ v₀ : ℝ) (P : ℝ → ℝ) : speedTwo P r₀ v₀ = v₀ - r₀*deriv P r₀ := rfl
theorem slower (r₀ v₀ : ℝ) (P : ℝ → ℝ) (hr : 0 < r₀) (hp : 0 < deriv P r₀) :
    speedTwo P r₀ v₀ < speedOne r₀ v₀ := sub_lt_self _ (mul_pos hr hp)

theorem eq34 (P : ℝ → ℝ) (ρ v : Field) (c : ℝ) (s : Site) :
    wOne P ρ v s = c + perturb (wOne P ρ v) c s := eq21 _ _ _

def speeds (l₁ l₂ : ℝ) : Mat := !![l₁,0;0,l₂]
def coupling (α β : ℝ) : Mat := !![α,-β;α,-β]
def operator (l₁ l₂ α β τ : ℝ) (W : State) : State := fun s =>
  (fun i => dt (fun z => W z i) s) +
  (speeds l₁ l₂).mulVec (fun i => dx (fun z => W z i) s) -
  (1/τ) • (coupling α β).mulVec (W s)

theorem eq37 (p q : Field) (s : Site) : pair p q s = ![p s,q s] := rfl
theorem eq38 (l₁ l₂ : ℝ) : speeds l₁ l₂ = !![l₁,0;0,l₂] := rfl
theorem eq39 (α β : ℝ) : coupling α β = !![α,-β;α,-β] := rfl
theorem eq40 (l₁ l₂ α β τ : ℝ) (W : State) (s : Site) :
    operator l₁ l₂ α β τ W s = 0 ↔
    adv l₁ (fun z => W z 0) s = (1/τ)*(α*W s 0 - β*W s 1) ∧
    adv l₂ (fun z => W z 1) s = (1/τ)*(α*W s 0 - β*W s 1) := by
  simp [operator, speeds, coupling, funext_iff, Fin.forall_fin_two, Matrix.vecHead, Matrix.vecTail,
    dotProduct, Fin.sum_univ_two, adv, sub_eq_zero, ← sub_eq_add_neg]
theorem eq41 (l₁ l₂ α β τ : ℝ) (W : State) (s : Site) :
    operator l₁ l₂ α β τ W s =
      (fun i => dt (fun z => W z i) s) +
      (speeds l₁ l₂).mulVec (fun i => dx (fun z => W z i) s) -
      (1/τ) • (coupling α β).mulVec (W s) := rfl

end PEGP
