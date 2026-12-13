import PEGP.AppendixC

noncomputable section
namespace PEGP
open scoped Matrix BigOperators

/-! Appendix A: additive decomposition of the posterior mean and the share statistics. -/

section Mean
variable {X Z : Type*} [Fintype X] [Fintype Z] [DecidableEq Z]

/-- Inducing-point predictive mean K_XZ K_ZZ⁻¹ m. -/
def inducingMean (Kxz : Matrix X Z ℝ) (Kzz : Matrix Z Z ℝ) (m : Z → ℝ) : X → ℝ := Kxz *ᵥ (Kzz⁻¹ *ᵥ m)

theorem eqA2 (Kzz : Matrix Z Z ℝ) (m : Z → ℝ) (h : IsUnit Kzz.det) :
    inducingMean Kzz Kzz m = m ∧ Kzz⁻¹ *ᵥ inducingMean Kzz Kzz m = Kzz⁻¹ *ᵥ m := by
  have e : inducingMean Kzz Kzz m = m := by
    rw [inducingMean, Matrix.mulVec_mulVec, Kzz.mul_nonsing_inv h, Matrix.one_mulVec]
  exact ⟨e, by rw [e]⟩
theorem eqA1 (Kxz : Matrix X Z ℝ) (Kzz : Matrix Z Z ℝ) (m : Z → ℝ) (h : IsUnit Kzz.det) :
    inducingMean Kxz Kzz m = Kxz *ᵥ (Kzz⁻¹ *ᵥ inducingMean Kzz Kzz m) := by
  rw [(eqA2 Kzz m h).2]; rfl

theorem eqA3 {n m : ℕ} (Kp Kr : BlockKernel) (s : Fin n → Site) (z : Fin m → Site) :
    gram (total Kp Kr) s z = gram Kp s z + gram Kr s z := by
  ext i j; rfl
theorem eqA4 (Kp : Matrix X Z ℝ) (α : Z → ℝ) : Kp *ᵥ α = fun x => ∑ z, Kp x z * α z := rfl
theorem eqA5 (Kr : Matrix X Z ℝ) (α : Z → ℝ) : Kr *ᵥ α = fun x => ∑ z, Kr x z * α z := rfl
/-- μ = μ_phys + μ_res elementwise. -/
theorem meanAdditive (Kp Kr : Matrix X Z ℝ) (α : Z → ℝ) : (Kp + Kr) *ᵥ α = Kp *ᵥ α + Kr *ᵥ α :=
  Matrix.add_mulVec _ _ _
end Mean

/-- (A.6)-(A.7): PEGP--LWR structured block with L_b = ∂ₜ - c_b ∂ₓ. -/
def physLWR (wf cf cb γ : ℝ) (k : ScalarKernel) : BlockKernel := fun s z =>
  kMix wf cf cb k s z • Matrix.vecMulVec (bVec γ) (bVec γ)
theorem eqA6 (wf cf cb : ℝ) (k : ScalarKernel) (s z : Site) :
    kMix wf cf cb k s z = wf * lwrKernel cf k s z + (1 - wf) * lwrKernel (-cb) k s z := rfl
theorem eqA7 {n m : ℕ} (wf cf cb γ : ℝ) (k : ScalarKernel) (s : Fin n → Site) (z : Fin m → Site)
    (i : Outputs n) (j : Outputs m) :
    gram (physLWR wf cf cb γ k) s z i j =
      kMix wf cf cb k (s i.1) (z j.1) * (bVec γ i.2 * bVec γ j.2) := by
  simp [gram, physLWR, Matrix.vecMulVec_apply]
/-- (A.8): the PEGP--ARZ structured block is the Gram matrix of the operator-induced kernel (48). -/
theorem eqA8 {n m : ℕ} (l₁ l₂ a b : ℝ) (k : ScalarKernel) (s : Fin n → Site) (z : Fin m → Site)
    (i : Outputs n) (j : Outputs m) :
    gram (structured l₁ l₂ a b k) s z i j = structured l₁ l₂ a b k (s i.1) (z j.1) i.2 j.2 := rfl

/-! Stacked contributions on sampled points. -/

def stack {m : ℕ} (f : State) (pts : Fin m → Site × Fin 2) : Fin m → ℝ := fun j => f (pts j).1 (pts j).2
theorem eqA9 {m : ℕ} (f g : State) (pts : Fin m → Site × Fin 2) :
    stack (f + g) pts = stack f pts + stack g pts := rfl
theorem eqA10 {m : ℕ} (μ μp μr : State) (pts : Fin m → Site × Fin 2) (h : ∀ s, μ s = μp s + μr s) :
    stack μ pts = stack μp pts + stack μr pts := by
  funext j; simp [stack, h]

section Shares
variable {ι : Type*} [Fintype ι]
def alignedShareVec (μ c : ι → ℝ) := dotProduct μ c / dotProduct μ μ
def energyShareVec (μ c : ι → ℝ) := dotProduct c c / dotProduct μ μ
theorem eqA11 (μ μp : ι → ℝ) : alignedShareVec μ μp = dotProduct μ μp / dotProduct μ μ := rfl
theorem eqA12 (μ μr : ι → ℝ) : alignedShareVec μ μr = dotProduct μ μr / dotProduct μ μ := rfl

private theorem dot_pos {μ : ι → ℝ} (h : μ ≠ 0) : 0 < dotProduct μ μ := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp h
  have : 0 < μ i * μ i := mul_self_pos.mpr hi
  exact lt_of_lt_of_le this (Finset.single_le_sum (f := fun j => μ j * μ j)
    (fun j _ => mul_self_nonneg _) (Finset.mem_univ i))

theorem eqA13 (μ μp μr : ι → ℝ) (h : μ = μp + μr) (h0 : μ ≠ 0) :
    alignedShareVec μ μp + alignedShareVec μ μr = 1 := by
  unfold alignedShareVec
  rw [← add_div, ← dotProduct_add, ← h]
  exact div_self (dot_pos h0).ne'
theorem eqA14 (μ μp : ι → ℝ) : energyShareVec μ μp = dotProduct μp μp / dotProduct μ μ := rfl
theorem eqA15 (μ μr : ι → ℝ) : energyShareVec μ μr = dotProduct μr μr / dotProduct μ μ := rfl
theorem eqA16 (μ μp μr : ι → ℝ) (h : μ = μp + μr) :
    dotProduct μ μ = dotProduct μp μp + dotProduct μr μr + 2 * dotProduct μp μr := by
  subst h
  simp only [dotProduct_add, add_dotProduct, dotProduct_comm μr μp]
  ring
theorem alignedNegative (μ c : ι → ℝ) (h0 : μ ≠ 0) :
    alignedShareVec μ c < 0 ↔ dotProduct μ c < 0 := by
  unfold alignedShareVec
  constructor
  · intro h; by_contra h'; push_neg at h'
    exact absurd h (not_lt.mpr (div_nonneg h' (dot_pos h0).le))
  · intro h; exact div_neg_of_neg_of_pos h (dot_pos h0)
theorem eqA17 (μ μp μr : ι → ℝ) (h0 : μ ≠ 0) :
    alignedShareVec μ μr / alignedShareVec μ μp = dotProduct μ μr / dotProduct μ μp := by
  unfold alignedShareVec
  rw [div_div_div_cancel_right₀ (dot_pos h0).ne']
end Shares

section Joint
variable {D m : ℕ}
/-- Stacking the outputs d of the blocks μ d into one vector indexed by (d, j). -/
def stacked (μ : Fin D → Fin m → ℝ) : Fin D × Fin m → ℝ := fun p => μ p.1 p.2

private theorem stackedDot (μ c : Fin D → Fin m → ℝ) :
    dotProduct (stacked μ) (stacked c) = ∑ d, dotProduct (μ d) (c d) := by
  simp [dotProduct, stacked, Fintype.sum_prod_type]

private theorem weighted (μ c : Fin m → ℝ) :
    dotProduct μ μ * alignedShareVec μ c = dotProduct μ c := by
  unfold alignedShareVec
  rcases eq_or_ne μ 0 with h | h
  · subst h; simp
  · field_simp [(dot_pos h).ne']

theorem eqA18 (μ μp μr : Fin D → Fin m → ℝ) :
    dotProduct (stacked μ) (stacked μr) / dotProduct (stacked μ) (stacked μp) =
      (∑ d, dotProduct (μ d) (μ d) * alignedShareVec (μ d) (μr d)) /
      (∑ d, dotProduct (μ d) (μ d) * alignedShareVec (μ d) (μp d)) := by
  simp only [weighted, stackedDot]

/-- With positive aligned structured shares the stacked ratio lies between the output ratios. -/
theorem jointBetween [NeZero D] (μ μp μr : Fin D → Fin m → ℝ)
    (hp : ∀ d, 0 < dotProduct (μ d) (μ d) * alignedShareVec (μ d) (μp d)) :
    let a := fun d => dotProduct (μ d) (μ d) * alignedShareVec (μ d) (μr d)
    let b := fun d => dotProduct (μ d) (μ d) * alignedShareVec (μ d) (μp d)
    let R := (∑ d, a d) / (∑ d, b d)
    (∃ d, alignedShareVec (μ d) (μr d) / alignedShareVec (μ d) (μp d) ≤ R) ∧
    (∃ d, R ≤ alignedShareVec (μ d) (μr d) / alignedShareVec (μ d) (μp d)) := by
  intro a b R
  have hb : 0 < ∑ d, b d := Finset.sum_pos (fun d _ => hp d) Finset.univ_nonempty
  have ratio (d : Fin D) : a d / b d = alignedShareVec (μ d) (μr d) / alignedShareVec (μ d) (μp d) := by
    have hA : dotProduct (μ d) (μ d) ≠ 0 := by
      intro h0; have := hp d; rw [h0, zero_mul] at this; exact lt_irrefl _ this
    simp only [a, b]; rw [mul_div_mul_left _ _ hA]
  have key : ∑ d, a d = R * ∑ d, b d := by simp only [R]; field_simp
  constructor
  · by_contra hc
    push_neg at hc
    have : ∑ d, a d > ∑ d, R * b d := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun d _ => by
      have := hc d; rw [← ratio, lt_div_iff₀ (hp d)] at this; linarith
    rw [← Finset.mul_sum, ← key] at this; exact lt_irrefl _ this
  · by_contra hc
    push_neg at hc
    have : ∑ d, a d < ∑ d, R * b d := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun d _ => by
      have := hc d; rw [← ratio, div_lt_iff₀ (hp d)] at this; linarith
    rw [← Finset.mul_sum, ← key] at this; exact lt_irrefl _ this
end Joint

/-- De-standardized components are additive exactly when the offsets add up to m_y. -/
theorem offsetAllocation {ι : Type*} [Fintype ι] (Dy : Matrix ι ι ℝ) (μp μr bp br my : ι → ℝ) :
    (Dy *ᵥ μp + bp) + (Dy *ᵥ μr + br) = Dy *ᵥ (μp + μr) + my ↔ bp + br = my := by
  rw [Matrix.mulVec_add]
  constructor
  · intro h; funext i; have := congrFun h i; simp only [Pi.add_apply] at this ⊢; linarith
  · intro h; rw [← h]; abel

/-- The inverse pressure map of P(ρ) = κρ²/2 is not additive. -/
theorem densityNotAdditive (κ : ℝ) (hκ : 0 < κ) :
    let Pinv := fun z : ℝ => Real.sqrt (2 * z / κ)
    ∃ a b, 0 ≤ a ∧ 0 ≤ b ∧ Pinv (a + b) ≠ Pinv a + Pinv b := by
  intro Pinv
  refine ⟨κ/2, κ/2, by positivity, by positivity, ?_⟩
  simp only [Pinv]
  have e1 : 2 * (κ/2) / κ = 1 := by field_simp
  have e2 : 2 * (κ/2 + κ/2) / κ = 2 := by field_simp; ring
  rw [e1, e2, Real.sqrt_one]
  intro h
  have := Real.sq_sqrt (show (0:ℝ) ≤ 2 by norm_num)
  rw [h] at this; norm_num at this
end PEGP
