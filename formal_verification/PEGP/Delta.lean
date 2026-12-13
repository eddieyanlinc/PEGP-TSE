import PEGP.Evaluation

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix
/-- Distribution of g(m) + J (w-m) when w has the total (noise-inclusive) Gaussian law. -/
def deltaLaw (g : Vec → Vec) (J : Mat) (q : Measure Vec) :=
  marginal J q (Measure.dirac (g (mean q)-J *ᵥ mean q))
private theorem diracMean (c : Vec) : mean (Measure.dirac c) = c := by
  funext i; simp [mean]
private theorem diracCov (c : Vec) : cov (Measure.dirac c) = 0 := by
  ext i j; simp [cov,covariance]

theorem eq76 (P : OpenPartialHomeomorph ℝ ℝ) (q : Measure Vec) [IsGaussian q] :
    let g := inverseState P.symm
    let J := jac (deriv P (g (mean q) 0))
    normalLaw (deltaLaw g J q) (g (mean q)) (J*cov q*Jᵀ) := by
  dsimp only
  unfold normalLaw deltaLaw
  refine ⟨inferInstanceAs (IsGaussian ((q.prod _).map (affineMap _))), ?_, ?_⟩
  · rw [affineMeanWithOffset, diracMean]; abel
  · rw [affineCov,diracCov,zero_add]
theorem eq91 (P : OpenPartialHomeomorph ℝ ℝ) (q : Measure Vec) [IsGaussian q] :
    let g := inverseState P.symm
    let J := jac (deriv P (g (mean q) 0))
    variance (fun v : Vec => v 0) (deltaLaw g J q) =
      dotProduct (J 0) ((cov q) *ᵥ J 0) := by
  dsimp only
  let J := jac (deriv P (inverseState P.symm (mean q) 0))
  have h := (eq76 P q).2.2
  rw [← covariance_self (measurable_pi_apply (0:Fin 2)).aemeasurable]
  change cov _ 0 0 = _
  rw [h]
  change ((J*cov q)*Jᵀ) 0 0 = _
  simp [Matrix.mul_apply,Matrix.mulVec,dotProduct,Fin.sum_univ_two]
  ring
end PEGP
