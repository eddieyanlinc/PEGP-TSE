import PEGP.GPPrior
import PEGP.Linearization
import PEGP.Delta

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Filter Asymptotics
open scoped Topology Matrix

/-! Appendix C: LWR linearization, LWR operator-induced covariance, PEGP--LWR moments. -/

def flux (V : ℝ → ℝ) (r : ℝ) := r * V r
def LWR (V : ℝ → ℝ) (ρ : Field) (s : Site) : Prop := dt ρ s + dx (fun y => flux V (ρ y)) s = 0
theorem eqC1 (V : ℝ → ℝ) (ρ : Field) (s : Site) :
    LWR V ρ s ↔ dt ρ s + dx (fun y => flux V (ρ y)) s = 0 := Iff.rfl
theorem eqC2 (V : ℝ → ℝ) (r : ℝ) : flux V r = r * V r := rfl

def lwrSpeed (V : ℝ → ℝ) (r₀ : ℝ) := V r₀
theorem eqC3 (V : ℝ → ℝ) (r₀ : ℝ) : lwrSpeed V r₀ = V r₀ := rfl
theorem eqC4 (ρ : Field) (r₀ : ℝ) (s : Site) : ρ s = r₀ + perturb ρ r₀ s := eq21 ρ r₀ s

/-- (C.5): v = V(ρ) splits exactly as v₀ + δv, and δv = V'(ρ₀) δρ up to O(δρ²). -/
theorem eqC5 {V : ℝ → ℝ} {r₀ : ℝ} (hV : ContDiffAt ℝ 2 V r₀) (ρ : Field) (s : Site) :
    V (ρ s) = lwrSpeed V r₀ + perturb (fun y => V (ρ y)) (V r₀) s ∧
    ∃ C ≥ 0, ∀ᶠ r in 𝓝 r₀, |(V r - V r₀) - deriv V r₀ * (r - r₀)| ≤ C * (r - r₀)^2 := by
  refine ⟨by simp [lwrSpeed, perturb], ?_⟩
  obtain ⟨C, hC, h⟩ := localQuadratic hV
  exact ⟨C, hC, h⟩

theorem eqC6 {V : ℝ → ℝ} {r₀ : ℝ} (hV : ContDiffAt ℝ 2 V r₀) :
    ∃ C ≥ 0, ∀ᶠ r in 𝓝 r₀,
      |flux V r - (flux V r₀ + deriv (flux V) r₀ * (r - r₀))| ≤ C * (r - r₀)^2 := by
  obtain ⟨C, hC, h⟩ := localQuadratic (show ContDiffAt ℝ 2 (flux V) r₀ from contDiffAt_id.mul hV)
  refine ⟨C, hC, ?_⟩
  filter_upwards [h] with r hr
  convert hr using 2
  ring

def lam0 (V : ℝ → ℝ) (r₀ : ℝ) := V r₀ + r₀ * deriv V r₀
theorem eqC7 {V : ℝ → ℝ} {r₀ : ℝ} (hV : DifferentiableAt ℝ V r₀) :
    deriv (flux V) r₀ = V r₀ + r₀ * deriv V r₀ ∧ lam0 V r₀ = V r₀ + r₀ * deriv V r₀ := by
  refine ⟨?_, rfl⟩
  have h : HasDerivAt (fun r => r * V r) (1 * V r₀ + r₀ * deriv V r₀) r₀ :=
    (hasDerivAt_id' r₀).mul hV.hasDerivAt
  show deriv (fun r => r * V r) r₀ = _
  rw [h.deriv]
  ring

/-- Flux after the first-order expansion (C.6), with q'(ρ₀) = λ₀ from (C.7). -/
def linFlux (V : ℝ → ℝ) (r₀ r : ℝ) := flux V r₀ + lam0 V r₀ * (r - r₀)

private theorem dxLinFlux (V : ℝ → ℝ) (r₀ : ℝ) (ρ : Field) (s : Site)
    (hx : DifferentiableAt ℝ (fun x => ρ (x, s.2)) s.1) :
    dx (fun y => linFlux V r₀ (ρ y)) s = lam0 V r₀ * dx ρ s := by
  have h := ((hx.hasDerivAt.sub_const r₀).const_mul (lam0 V r₀)).const_add (flux V r₀)
  exact h.deriv

/-- (C.8): substituting the linearized flux into (C.1) gives the advection equation for δρ. -/
theorem eqC8 (V : ℝ → ℝ) (r₀ : ℝ) (ρ : Field) (s : Site)
    (hx : DifferentiableAt ℝ (fun x => ρ (x, s.2)) s.1) :
    dt ρ s + dx (fun y => linFlux V r₀ (ρ y)) s =
      dt (perturb ρ r₀) s + lam0 V r₀ * dx (perturb ρ r₀) s := by
  rw [dxLinFlux V r₀ ρ s hx, ← eq22, ← eq23]

/-- The terms discarded in (C.8): the exact flux divergence differs from the linearized one by
(q'(ρ) - λ₀) ∂ₓδρ. -/
theorem lwrRemainder (V : ℝ → ℝ) (r₀ : ℝ) (ρ : Field) (s : Site)
    (hq : DifferentiableAt ℝ (flux V) (ρ s)) (hx : DifferentiableAt ℝ (fun x => ρ (x, s.2)) s.1) :
    dt ρ s + dx (fun y => flux V (ρ y)) s =
      (dt (perturb ρ r₀) s + lam0 V r₀ * dx (perturb ρ r₀) s) +
      (deriv (flux V) (ρ s) - lam0 V r₀) * dx (perturb ρ r₀) s := by
  have hc0 := hq.hasDerivAt.comp s.1 hx.hasDerivAt
  have hc : HasDerivAt (fun x => flux V (ρ (x, s.2)))
      (deriv (flux V) (ρ s) * deriv (fun x => ρ (x, s.2)) s.1) s.1 := hc0
  have h : dx (fun y => flux V (ρ y)) s = deriv (flux V) (ρ s) * dx ρ s := hc.deriv
  rw [h, ← eq22, ← eq23]
  ring

theorem lwrRemainderBound (V : ℝ → ℝ) (r₀ ε : ℝ) (ρ : Field) (s : Site)
    (hq : DifferentiableAt ℝ (flux V) (ρ s)) (hx : DifferentiableAt ℝ (fun x => ρ (x, s.2)) s.1)
    (hc : |deriv (flux V) (ρ s) - lam0 V r₀| ≤ ε) (hd : |dx (perturb ρ r₀) s| ≤ ε) :
    |(dt ρ s + dx (fun y => flux V (ρ y)) s) -
      (dt (perturb ρ r₀) s + lam0 V r₀ * dx (perturb ρ r₀) s)| ≤ ε^2 := by
  rw [lwrRemainder V r₀ ρ s hq hx, add_sub_cancel_left, abs_mul, pow_two]
  exact mul_le_mul hc hd (abs_nonneg _) ((abs_nonneg _).trans hc)

theorem eqC9 (V : ℝ → ℝ) (r₀ : ℝ) (ρ : Field) (s : Site)
    (hx : DifferentiableAt ℝ (fun x => ρ (x, s.2)) s.1) :
    adv (lam0 V r₀) (perturb ρ r₀) s =
      dt (perturb ρ r₀) s + lam0 V r₀ * dx (perturb ρ r₀) s ∧
    (dt ρ s + dx (fun y => linFlux V r₀ (ρ y)) s = 0 ↔ adv (lam0 V r₀) (perturb ρ r₀) s = 0) := by
  refine ⟨rfl, ?_⟩
  rw [eqC8 V r₀ ρ s hx]
  rfl

theorem eqC10 (σ lx lt : ℝ) (s z : Site) : se σ lx lt s z =
    σ^2 * Real.exp (-((s.1-z.1)^2)/(2*lx^2) - (s.2-z.2)^2/(2*lt^2)) := rfl
theorem eqC11 (s : Site) : s = (s.1, s.2) := rfl

/-! Operator-induced covariance. Coordinates: `s.1` is space and `s.2` is time. -/

/-- L_s k L_{s'}ᵀ for L = ∂ₜ + c ∂ₓ, with the operator acting on each argument. -/
def lwrKernel (c : ℝ) (k : ScalarKernel) : ScalarKernel := fun s z =>
  mixed k s z 1 1 + c * mixed k s z 1 2 + c * mixed k s z 2 1 + c^2 * mixed k s z 2 2

theorem eqC12 (c : ℝ) (k : ScalarKernel) (s z : Site) :
    lwrKernel c k s z = dt (fun y => dt (k y) z) s + c * dt (fun y => dx (k y) z) s +
      c * dx (fun y => dt (k y) z) s + c^2 * dx (fun y => dx (k y) z) s := rfl

/-- With a = b = 0 the ARZ operator of (41) is diag(∂ₜ + l₁∂ₓ, ∂ₜ + l₂∂ₓ). -/
theorem transformedLWR {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (l₁ l₂ : ℝ) (F : Fin 2 → Site → H) (s : Site) :
    transformed l₁ l₂ 0 0 F s 0 = jet (F 0) s 1 + l₁ • jet (F 0) s 2 ∧
    transformed l₁ l₂ 0 0 F s 1 = jet (F 1) s 1 + l₂ • jet (F 1) s 2 := by
  constructor <;> simp [transformed, entries, Fin.sum_univ_two, Fin.sum_univ_three]

theorem structuredLWR (l₁ l₂ : ℝ) (k : ScalarKernel) (s z : Site) :
    structured l₁ l₂ 0 0 k s z 0 0 = lwrKernel l₁ k s z ∧
    structured l₁ l₂ 0 0 k s z 1 1 = lwrKernel l₂ k s z ∧
    structured l₁ l₂ 0 0 k s z 0 1 = 0 ∧ structured l₁ l₂ 0 0 k s z 1 0 = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [eq50a]; unfold lwrKernel; ring
  · rw [eq50d]; unfold lwrKernel; ring
  · rw [eq50b]; ring
  · rw [eq50c]; ring

private theorem seT1 (σ lx lt : ℝ) (s z : Site) :
    HasDerivAt (fun t => se σ lx lt (s.1, t) z) (-(s.2 - z.2)/lt^2 * se σ lx lt s z) s.2 := by
  have h := ((((hasDerivAt_id' s.2).sub_const z.2).pow 2).div_const (2*lt^2)).const_sub
    (-((s.1-z.1)^2)/(2*lx^2)) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun t => σ^2 * Real.exp (-((s.1-z.1)^2)/(2*lx^2) - (t-z.2)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Nat.cast_ofNat]
  ring

private theorem seX1 (σ lx lt : ℝ) (s z : Site) :
    HasDerivAt (fun x => se σ lx lt (x, s.2) z) (-(s.1 - z.1)/lx^2 * se σ lx lt s z) s.1 := by
  have h := ((((((hasDerivAt_id' s.1).sub_const z.1).pow 2).neg).div_const (2*lx^2)).sub_const
    ((s.2-z.2)^2/(2*lt^2))) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun x => σ^2 * Real.exp (-((x-z.1)^2)/(2*lx^2) - (s.2-z.2)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Pi.neg_apply, Nat.cast_ofNat]
  ring

private theorem seT2 (σ lx lt : ℝ) (y z : Site) :
    HasDerivAt (fun t => se σ lx lt y (z.1, t)) ((y.2 - z.2)/lt^2 * se σ lx lt y z) z.2 := by
  have h := ((((hasDerivAt_id' z.2).const_sub y.2).pow 2).div_const (2*lt^2)).const_sub
    (-((y.1-z.1)^2)/(2*lx^2)) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun t => σ^2 * Real.exp (-((y.1-z.1)^2)/(2*lx^2) - (y.2-t)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Nat.cast_ofNat]
  ring

private theorem seX2 (σ lx lt : ℝ) (y z : Site) :
    HasDerivAt (fun x => se σ lx lt y (x, z.2)) ((y.1 - z.1)/lx^2 * se σ lx lt y z) z.1 := by
  have h := ((((((hasDerivAt_id' z.1).const_sub y.1).pow 2).neg).div_const (2*lx^2)).sub_const
    ((y.2-z.2)^2/(2*lt^2))) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun x => σ^2 * Real.exp (-((y.1-x)^2)/(2*lx^2) - (y.2-z.2)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Pi.neg_apply, Nat.cast_ofNat]
  ring

private theorem dtRight (σ lx lt : ℝ) (y z : Site) :
    dt (se σ lx lt y) z = (y.2 - z.2)/lt^2 * se σ lx lt y z := (seT2 σ lx lt y z).deriv
private theorem dxRight (σ lx lt : ℝ) (y z : Site) :
    dx (se σ lx lt y) z = (y.1 - z.1)/lx^2 * se σ lx lt y z := (seX2 σ lx lt y z).deriv

private theorem mixedSE (σ lx lt : ℝ) (s z : Site) :
    mixed (se σ lx lt) s z 1 1 = (1/lt^2 - ((s.2-z.2)/lt^2)^2) * se σ lx lt s z ∧
    mixed (se σ lx lt) s z 1 2 = -((s.2-z.2)/lt^2) * ((s.1-z.1)/lx^2) * se σ lx lt s z ∧
    mixed (se σ lx lt) s z 2 1 = -((s.1-z.1)/lx^2) * ((s.2-z.2)/lt^2) * se σ lx lt s z ∧
    mixed (se σ lx lt) s z 2 2 = (1/lx^2 - ((s.1-z.1)/lx^2)^2) * se σ lx lt s z := by
  have e11 : mixed (se σ lx lt) s z 1 1 = dt (fun y => (y.2 - z.2)/lt^2 * se σ lx lt y z) s := by
    show dt (fun y => dt (se σ lx lt y) z) s = _
    simp_rw [dtRight]
  have e12 : mixed (se σ lx lt) s z 1 2 = dt (fun y => (y.1 - z.1)/lx^2 * se σ lx lt y z) s := by
    show dt (fun y => dx (se σ lx lt y) z) s = _
    simp_rw [dxRight]
  have e21 : mixed (se σ lx lt) s z 2 1 = dx (fun y => (y.2 - z.2)/lt^2 * se σ lx lt y z) s := by
    show dx (fun y => dt (se σ lx lt y) z) s = _
    simp_rw [dtRight]
  have e22 : mixed (se σ lx lt) s z 2 2 = dx (fun y => (y.1 - z.1)/lx^2 * se σ lx lt y z) s := by
    show dx (fun y => dx (se σ lx lt y) z) s = _
    simp_rw [dxRight]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [e11]
    have h : HasDerivAt (fun t => (t - z.2)/lt^2 * se σ lx lt (s.1, t) z)
        (1/lt^2 * se σ lx lt (s.1, s.2) z + (s.2 - z.2)/lt^2 * (-(s.2 - z.2)/lt^2 * se σ lx lt s z)) s.2 :=
      (((hasDerivAt_id' s.2).sub_const z.2).div_const (lt^2)).mul (seT1 σ lx lt s z)
    rw [show dt (fun y => (y.2 - z.2)/lt^2 * se σ lx lt y z) s =
      deriv (fun t => (t - z.2)/lt^2 * se σ lx lt (s.1, t) z) s.2 from rfl, h.deriv]
    ring
  · rw [e12]
    have h := (seT1 σ lx lt s z).const_mul ((s.1 - z.1)/lx^2)
    rw [show dt (fun y => (y.1 - z.1)/lx^2 * se σ lx lt y z) s =
      deriv (fun t => (s.1 - z.1)/lx^2 * se σ lx lt (s.1, t) z) s.2 from rfl, h.deriv]
    ring
  · rw [e21]
    have h := (seX1 σ lx lt s z).const_mul ((s.2 - z.2)/lt^2)
    rw [show dx (fun y => (y.2 - z.2)/lt^2 * se σ lx lt y z) s =
      deriv (fun x => (s.2 - z.2)/lt^2 * se σ lx lt (x, s.2) z) s.1 from rfl, h.deriv]
    ring
  · rw [e22]
    have h : HasDerivAt (fun x => (x - z.1)/lx^2 * se σ lx lt (x, s.2) z)
        (1/lx^2 * se σ lx lt (s.1, s.2) z + (s.1 - z.1)/lx^2 * (-(s.1 - z.1)/lx^2 * se σ lx lt s z)) s.1 :=
      (((hasDerivAt_id' s.1).sub_const z.1).div_const (lx^2)).mul (seX1 σ lx lt s z)
    rw [show dx (fun y => (y.1 - z.1)/lx^2 * se σ lx lt y z) s =
      deriv (fun x => (x - z.1)/lx^2 * se σ lx lt (x, s.2) z) s.1 from rfl, h.deriv]
    ring

/-- (C.13), the closed form of (C.12) for the SE base kernel (C.10). -/
theorem eqC13 (c σ lx lt : ℝ) (s z : Site) :
    lwrKernel c (se σ lx lt) s z =
      (1/lt^2 + c^2/lx^2 - ((s.2-z.2)/lt^2 + c*(s.1-z.1)/lx^2)^2) * se σ lx lt s z := by
  obtain ⟨h11, h12, h21, h22⟩ := mixedSE σ lx lt s z
  unfold lwrKernel
  rw [h11, h12, h21, h22]
  ring

/-! Covariance of the LWR components, for two independent auxiliary SE processes. -/

section Covariance
variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
variable (σ lx lt : ℝ) (U : Set Site) (hu : IsOpen U) (F : Fin 2 → Site → RV μ)
    (h0 : ∀ i s, s ∈ U → (∫ w, (F i s) w ∂μ) = 0)
    (hK : ∀ i j s, s ∈ U → ∀ z ∈ U, covariance (F i s) (F j z) μ =
      if i=j then se σ lx lt s z else 0)
include h0 hK hu

/-- (C.12) is the covariance of L f for f with covariance k₀ (first component, wave speed l₁). -/
theorem lwrCovariance (l₁ l₂ : ℝ) (s z : Site) (hs : s ∈ U) (hz : z ∈ U) :
    covariance (transformed (H := RV μ) l₁ l₂ 0 0 F s 0)
      (transformed (H := RV μ) l₁ l₂ 0 0 F z 0) μ = lwrKernel l₁ (se σ lx lt) s z ∧
    covariance (transformed (H := RV μ) l₁ l₂ 0 0 F s 1)
      (transformed (H := RV μ) l₁ l₂ 0 0 F z 1) μ = lwrKernel l₂ (se σ lx lt) s z := by
  obtain ⟨a, b, -, -⟩ := structuredLWR l₁ l₂ (se σ lx lt) s z
  exact ⟨(eq48 μ l₁ l₂ 0 0 σ lx lt U hu F h0 hK s z hs hz 0 0).trans a,
    (eq48 μ l₁ l₂ 0 0 σ lx lt U hu F h0 hK s z hs hz 1 1).trans b⟩

/-- (C.12) is positive semidefinite: every Gram quadratic form is a variance. -/
theorem lwrKernelPSD (l₁ l₂ : ℝ) {n : ℕ} (p : Fin n → Site) (hp : ∀ i, p i ∈ U) (a : Fin n → ℝ) :
    0 ≤ ∑ i, ∑ j, a i * a j * lwrKernel l₁ (se σ lx lt) (p i) (p j) := by
  have h := (eq49 μ (fun i => (transformed (H := RV μ) l₁ l₂ 0 0 F (p i) 0 : Ω → ℝ)) a
    (fun i => Lp.memLp _)).2
  rw [← (eq49 μ (fun i => (transformed (H := RV μ) l₁ l₂ 0 0 F (p i) 0 : Ω → ℝ)) a
    (fun i => Lp.memLp _)).1] at h
  convert h using 4 with i _ j _
  exact ((lwrCovariance μ σ lx lt U hu F h0 hK l₁ l₂ (p i) (p j) (hp i) (hp j)).1).symm

/-- (C.14) The structured density component. -/
def zRho (wf cf cb : ℝ) (G : Fin 2 → Site → RV μ) (s : Site) : RV μ :=
  Real.sqrt wf • transformed cf (-cb) 0 0 G s 0 + Real.sqrt (1 - wf) • transformed cf (-cb) 0 0 G s 1

omit h0 hK hu [IsProbabilityMeasure μ] in
theorem eqC14 (wf cf cb : ℝ) (s : Site) :
    zRho μ wf cf cb F s = Real.sqrt wf • (jet (F 0) s 1 + cf • jet (F 0) s 2) +
      Real.sqrt (1 - wf) • (jet (F 1) s 1 + (-cb) • jet (F 1) s 2) := by
  obtain ⟨a, b⟩ := transformedLWR cf (-cb) F s
  rw [zRho, a, b]

def kMix (wf cf cb : ℝ) (k : ScalarKernel) : ScalarKernel := fun s z =>
  wf * lwrKernel cf k s z + (1 - wf) * lwrKernel (-cb) k s z

theorem eqC15 (wf cf cb : ℝ) (hw0 : 0 ≤ wf) (hw1 : wf ≤ 1) (s z : Site) (hs : s ∈ U) (hz : z ∈ U) :
    covariance (zRho μ wf cf cb F s) (zRho μ wf cf cb F z) μ =
      kMix wf cf cb (se σ lx lt) s z ∧
    kMix wf cf cb (se σ lx lt) s z =
      wf * lwrKernel cf (se σ lx lt) s z + (1 - wf) * lwrKernel (-cb) (se σ lx lt) s z := by
  refine ⟨?_, rfl⟩
  have pair (i j : Fin 2) : covForm μ (transformed cf (-cb) 0 0 F s i) (transformed cf (-cb) 0 0 F z j) =
      structured cf (-cb) 0 0 (se σ lx lt) s z i j :=
    (covForm_apply μ _ _).trans (eq48 μ cf (-cb) 0 0 σ lx lt U hu F h0 hK s z hs hz i j)
  obtain ⟨a, b, c, d⟩ := structuredLWR cf (-cb) (se σ lx lt) s z
  rw [← covForm_apply]
  simp only [zRho, map_add, map_smul, ContinuousLinearMap.add_apply, ContinuousLinearMap.coe_smul',
    Pi.smul_apply, smul_eq_mul, pair, a, b, c, d]
  have e1 := Real.mul_self_sqrt hw0
  have e2 := Real.mul_self_sqrt (sub_nonneg.mpr hw1)
  unfold kMix
  linear_combination lwrKernel cf (se σ lx lt) s z * e1 + lwrKernel (-cb) (se σ lx lt) s z * e2

theorem kMixPSD (wf cf cb : ℝ) (hw0 : 0 ≤ wf) (hw1 : wf ≤ 1) {n : ℕ} (p : Fin n → Site)
    (hp : ∀ i, p i ∈ U) (a : Fin n → ℝ) :
    0 ≤ ∑ i, ∑ j, a i * a j * kMix wf cf cb (se σ lx lt) (p i) (p j) := by
  have h := (eq49 μ (fun i => (zRho μ wf cf cb F (p i) : Ω → ℝ)) a (fun i => Lp.memLp _)).2
  rw [← (eq49 μ (fun i => (zRho μ wf cf cb F (p i) : Ω → ℝ)) a (fun i => Lp.memLp _)).1] at h
  convert h using 4 with i _ j _
  exact ((eqC15 μ σ lx lt U hu F h0 hK wf cf cb hw0 hw1 (p i) (p j) (hp i) (hp j)).1).symm
end Covariance

/-! (C.16): structured component b Z_ρ plus uncorrelated output-specific residuals. -/

def bVec (γ : ℝ) : Vec := ![1, γ]
def kTotLWR (kmix : ScalarKernel) (γ : ℝ) (kr kv : ScalarKernel) : BlockKernel := fun s z =>
  kmix s z • Matrix.vecMulVec (bVec γ) (bVec γ) + !![kr s z, 0; 0, kv s z]

theorem eqC16 (kmix : ScalarKernel) (γ : ℝ) (kr kv : ScalarKernel) (s z : Site) :
    kTotLWR kmix γ kr kv s z =
      kmix s z • Matrix.vecMulVec (bVec γ) (bVec γ) + !![kr s z, 0; 0, kv s z] := rfl

section Total
variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

/-- Outputs (density, speed) = b Z_ρ + R. -/
def lwrOutput (γ : ℝ) (Z : Site → RV μ) (R : Fin 2 → Site → RV μ) (s : Site) (i : Fin 2) : RV μ :=
  bVec γ i • Z s + R i s

omit [IsProbabilityMeasure μ] in
theorem lwrStructuredCoupling (γ : ℝ) (Z : Site → RV μ) (s : Site) :
    bVec γ 1 • Z s = γ • (bVec γ 0 • Z s) := by simp [bVec]

theorem lwrTotalCovariance (γ : ℝ) (Z : Site → RV μ) (R : Fin 2 → Site → RV μ)
    (kmix kr kv : ScalarKernel) (s z : Site)
    (hZ : covariance (Z s) (Z z) μ = kmix s z)
    (hR : ∀ i j, covariance (R i s) (R j z) μ = !![kr s z, 0; 0, kv s z] i j)
    (hZR : ∀ j, covariance (Z s) (R j z) μ = 0) (hRZ : ∀ i, covariance (R i s) (Z z) μ = 0)
    (i j : Fin 2) :
    covariance (lwrOutput μ γ Z R s i) (lwrOutput μ γ Z R z j) μ = kTotLWR kmix γ kr kv s z i j := by
  rw [← covForm_apply]
  simp only [lwrOutput, map_add, map_smul, ContinuousLinearMap.add_apply, ContinuousLinearMap.coe_smul',
    Pi.smul_apply, smul_eq_mul, covForm_apply, hZ, hR, hZR, hRZ]
  simp [kTotLWR, Matrix.vecMulVec_apply]
  ring

/-- Standardized coordinates: D⁻¹ b = s_ρ⁻¹ (1, γ s_ρ / s_v). -/
theorem standardizedCoupling (γ sr sv : ℝ) (hr : sr ≠ 0) (hv : sv ≠ 0) :
    (Matrix.diagonal ![sr, sv])⁻¹ = Matrix.diagonal ![sr⁻¹, sv⁻¹] ∧
    Matrix.diagonal ![sr⁻¹, sv⁻¹] *ᵥ bVec γ = sr⁻¹ • ![1, γ * sr / sv] := by
  refine ⟨Matrix.inv_eq_left_inv ?_, ?_⟩
  · rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
    congr 1
    funext i
    fin_cases i <;> simp [hr, hv]
  · funext i
    fin_cases i <;> simp [bVec, Matrix.mulVec_diagonal]
    all_goals field_simp
end Total

/-! (C.17)-(C.19): physical-space moments from the standardized latent law. -/

private theorem diracMeanC (c : Vec) : mean (Measure.dirac c) = c := by
  funext i; simp [mean]
private theorem diracCovC (c : Vec) : cov (Measure.dirac c) = 0 := by
  ext i j; simp [cov, covariance]

theorem eqC17 (D : Mat) (m : Vec) (q : Measure Vec) [IsGaussian q] :
    mean (marginal D q (Measure.dirac m)) = m + D *ᵥ mean q := by
  rw [affineMeanWithOffset, diracMeanC, add_comm]

theorem eqC18 (D : Mat) (m : Vec) (q : Measure Vec) [IsGaussian q] :
    cov (marginal D q (Measure.dirac m)) = D * cov q * Dᵀ := by
  rw [affineCov, diracCovC, zero_add]

/-- The observation law adds independent standardized likelihood noise ν before rescaling. -/
theorem eqC19 (D : Mat) (m : Vec) (q ν : Measure Vec) [IsGaussian q] [IsGaussian ν] :
    haveI : IsGaussian (marginal 1 q ν) := inferInstanceAs (IsGaussian ((q.prod ν).map (affineMap 1)))
    cov (marginal D (marginal 1 q ν) (Measure.dirac m)) = D * (cov q + cov ν) * Dᵀ := by
  haveI : IsGaussian (marginal 1 q ν) := inferInstanceAs (IsGaussian ((q.prod ν).map (affineMap 1)))
  rw [eqC18, affineCov]
  simp [add_comm]
end PEGP
