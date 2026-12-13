import PEGP.AppendixC

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix

/-! Appendix B: predictive moments of PEGP--LWR and PEGP--ARZ. -/

def standardize (m s y : ℝ) := (y - m) / s
theorem eqB1 (mr sr ρ : ℝ) : standardize mr sr ρ = (ρ - mr) / sr := rfl
theorem eqB2 (mu su u : ℝ) : standardize mu su u = (u - mu) / su := rfl
theorem destandardize (m s y : ℝ) (hs : s ≠ 0) : m + s * standardize m s y = y := by
  unfold standardize; field_simp; ring

section Scalar
variable {Ω : Type*} [MeasurableSpace Ω] (q : Measure Ω) [IsProbabilityMeasure q]

/-- (B.3), (B.4): the physical mean is the de-standardized standardized mean. -/
theorem eqB3 (m s : ℝ) (X : Ω → ℝ) (hX : Integrable X q) :
    ∫ ω, m + s * X ω ∂q = m + s * ∫ ω, X ω ∂q := by
  rw [integral_add (integrable_const m) (hX.const_mul s), integral_const, integral_const_mul]
  simp
theorem eqB4 (m s : ℝ) (X : Ω → ℝ) (hX : Integrable X q) :
    ∫ ω, m + s * X ω ∂q = m + s * ∫ ω, X ω ∂q := eqB3 q m s X hX

/-- (B.5), (B.6): latent variances scale with s². -/
theorem eqB5 (m s : ℝ) (X : Ω → ℝ) (hX : MemLp X 2 q) :
    variance (fun ω => m + s * X ω) q = s^2 * variance X q := by
  rw [variance_const_add ((hX.const_mul s).aestronglyMeasurable) m]
  exact variance_mul s X q
theorem eqB6 (m s : ℝ) (X : Ω → ℝ) (hX : MemLp X 2 q) :
    variance (fun ω => m + s * X ω) q = s^2 * variance X q := eqB5 q m s X hX

/-- (B.7), (B.8): independent standardized likelihood noise adds its variance before rescaling. -/
theorem eqB7 (m s : ℝ) (X E : Ω → ℝ) (hx : MemLp X 2 q) (he : MemLp E 2 q) (hi : IndepFun X E q) :
    variance (fun ω => m + s * (X ω + E ω)) q = s^2 * (variance X q + variance E q) :=
  eq93 q m s X E hx he hi
theorem eqB8 (m s : ℝ) (X E : Ω → ℝ) (hx : MemLp X 2 q) (he : MemLp E 2 q) (hi : IndepFun X E q) :
    variance (fun ω => m + s * (X ω + E ω)) q = s^2 * (variance X q + variance E q) :=
  eq93 q m s X E hx he hi
end Scalar

/-! PEGP--ARZ in the invariants (w₁, w₂). -/

theorem eqB9 (q : Measure Vec) [IsGaussian q] : normalLaw q (mean q) (cov q) :=
  ⟨inferInstance, rfl, rfl⟩
theorem eqB10 (q : Measure Vec) : mean q = ![mean q 0, mean q 1] := by
  funext i; fin_cases i <;> rfl
theorem eqB11 (q : Measure Vec) : cov q = !![cov q 0 0, cov q 0 1; cov q 0 1, cov q 1 1] := by
  ext i j
  fin_cases i <;> fin_cases j
  · rfl
  · rfl
  · exact covariance_comm _ _
  · rfl

theorem eqB12 (s : Vec) (m : Vec) (q : Measure Vec) [IsGaussian q] :
    mean (marginal (Matrix.diagonal s) q (Measure.dirac m)) = m + Matrix.diagonal s *ᵥ mean q :=
  eqC17 _ m q
theorem eqB13 (s : Vec) (m : Vec) (q : Measure Vec) [IsGaussian q] :
    cov (marginal (Matrix.diagonal s) q (Measure.dirac m)) =
      Matrix.diagonal s * cov q * Matrix.diagonal s := by
  rw [eqC18, Matrix.diagonal_transpose]
/-- (B.14): the noise law in physical units is the rescaled standardized noise law. -/
theorem eqB14 (s : Vec) (ν : Measure Vec) [IsGaussian ν] :
    cov (marginal (Matrix.diagonal s) ν (Measure.dirac 0)) =
      Matrix.diagonal s * cov ν * Matrix.diagonal s := eqB13 s 0 ν

/-- (B.15): latent law plus independent likelihood noise. -/
theorem eqB15 (q ν : Measure Vec) [IsGaussian q] [IsGaussian ν] :
    cov (marginal 1 q ν) = plusNoise (cov q) (cov ν) := by
  rw [affineCov, Matrix.one_mul, Matrix.transpose_one, Matrix.mul_one, plusNoise, add_comm]

theorem eqB16 (P : OpenPartialHomeomorph ℝ ℝ) (w : Vec) :
    inverseState P.symm w = ![P.symm (w 0 - w 1), w 1] := eq75 P w
theorem eqB17 (P : OpenPartialHomeomorph ℝ ℝ) (m : Vec) :
    inverseState P.symm m 0 = P.symm (m 0 - m 1) := eq89 P m

/-- (B.18): Jacobian of g at μ_w by the inverse-function rule. -/
theorem eqB18 (P : OpenPartialHomeomorph ℝ ℝ) (w h : Vec)
    (ht : w 0 - w 1 ∈ P.target) (hd : DifferentiableAt ℝ P (P.symm (w 0 - w 1)))
    (hn : deriv P (P.symm (w 0 - w 1)) ≠ 0) :
    jac (deriv P (P.symm (w 0 - w 1))) =
      !![1/deriv P (P.symm (w 0 - w 1)), -(1/deriv P (P.symm (w 0 - w 1))); 0, 1] ∧
    ∀ i, deriv (fun e : ℝ => inverseState P.symm (w + e • h) i) 0 =
      (jac (deriv P (P.symm (w 0 - w 1))) *ᵥ h) i :=
  ⟨rfl, eq92 P w h ht hd hn⟩

/-- The speed mean is exact: u = w₂. -/
theorem speedMeanExact (P : OpenPartialHomeomorph ℝ ℝ) (q : Measure Vec) :
    ∫ w, inverseState P.symm w 1 ∂q = mean q 1 := rfl

/-- (B.19): first-order Gaussian law of g(W) for W = latent + independent noise. -/
theorem eqB19 (P : OpenPartialHomeomorph ℝ ℝ) (q ν : Measure Vec) [IsGaussian q] [IsGaussian ν] :
    haveI : IsGaussian (marginal 1 q ν) := inferInstanceAs (IsGaussian ((q.prod ν).map (affineMap 1)))
    let g := inverseState P.symm
    let J := jac (deriv P (g (mean (marginal 1 q ν)) 0))
    normalLaw (deltaLaw g J (marginal 1 q ν)) (g (mean (marginal 1 q ν))) (J * (cov q + cov ν) * Jᵀ) := by
  haveI : IsGaussian (marginal 1 q ν) := inferInstanceAs (IsGaussian ((q.prod ν).map (affineMap 1)))
  have h := eq76 P (marginal 1 q ν)
  simp only at h ⊢
  rw [eqB15, plusNoise] at h
  exact h

/-- (B.20): speed variance under the noise-inclusive law. -/
theorem eqB20 (q : Measure Vec) [IsGaussian q] :
    variance (fun w => w 1) q = cov q 1 1 ∧
    dotProduct (![0, 1] : Vec) ((cov q) *ᵥ ![0, 1]) = cov q 1 1 := eq90 q

/-- (B.21): density variance of the first-order law, with j_ρ = [1/P'(ρ̂), -1/P'(ρ̂)]. -/
theorem eqB21 (P : OpenPartialHomeomorph ℝ ℝ) (q : Measure Vec) [IsGaussian q] :
    let g := inverseState P.symm
    let p := deriv P (g (mean q) 0)
    variance (fun v : Vec => v 0) (deltaLaw g (jac p) q) =
      dotProduct (![1/p, -(1/p)] : Vec) ((cov q) *ᵥ ![1/p, -(1/p)]) := by
  have h := eq91 P q
  have hj (p : ℝ) : jac p 0 = ![1/p, -(1/p)] := by
    funext i; fin_cases i <;> rfl
  simp only at h ⊢
  rw [h, hj]
end PEGP
