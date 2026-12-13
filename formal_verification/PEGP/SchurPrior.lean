import PEGP.GaussianRegression

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix
variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
variable (q : Measure E) [IsGaussian q]

theorem regressionOrthogonal (X : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J)
    (hu : IsUnit (crossGram q X X).det) :
    let A := crossGram q Y X * (crossGram q X X)⁻¹
    crossGram q (Y-(matMap A).comp X) X = 0 := by
  dsimp only
  rw [crossSub,crossMat, Matrix.nonsing_inv_mul_cancel_right _ _ hu,sub_self]

theorem mappedCov (Y : E →L[ℝ] Space J) : cov (q.map Y) = crossGram q Y Y := by
  ext i j
  exact covariance_map (measurable_pi_apply i).aestronglyMeasurable
    (measurable_pi_apply j).aestronglyMeasurable Y.measurable.aemeasurable

theorem eq64 : Pending.eq64 := by
  intro m n q hq hx hy U F B hu
  let X := ContinuousLinearMap.fst ℝ (Space (Outputs m)) (Space (Outputs n))
  let Y := ContinuousLinearMap.snd ℝ (Space (Outputs m)) (Space (Outputs n))
  let A := B*U⁻¹
  let Z := Y-(matMap A).comp X
  have orth : crossGram q Z X = 0 := regressionOrthogonal q X Y hu
  have orth' : crossGram q X Z = 0 := by rw [← crossTranspose q Z X,orth,Matrix.transpose_zero]
  have ind := gaussianCoordinatesIndependent q X Z orth'
  refine ⟨q.map Z, ⟨inferInstance, ?_, ?_⟩, ?_⟩
  · funext i
    change (∫ z, z i ∂q.map Z) = 0
    rw [integral_map Z.measurable.aemeasurable (measurable_pi_apply i).aestronglyMeasurable]
    change (∫ z, coord Y i z - coord ((matMap A).comp X) i z ∂q) = 0
    rw [integral_sub (IsGaussian.integrable_dual q _) (IsGaussian.integrable_dual q _)]
    change (∫ x, x.2 i ∂q) - (∫ x, ∑ j, A i j*x.1 j ∂q) = 0
    rw [hy]
    change 0 - (∫ x, ∑ j, A i j * coord X j x ∂q) = 0
    rw [integral_finset_sum _ (fun j _ => ((IsGaussian.integrable_dual q (coord X j)).const_mul (A i j)))]
    have hz j : (∫ x, coord X j x ∂q) = 0 := hx j
    simp_rw [integral_const_mul,hz,mul_zero,Finset.sum_const_zero,sub_zero]
  · rw [mappedCov]
    calc crossGram q Z Z = crossGram q Z Y := by
           conv_lhs => rw [← crossTranspose q Z Z]
           rw [show crossGram q Z Z = crossGram q Y Z - A*crossGram q X Z by
             exact (crossSub q Y ((matMap A).comp X) Z).trans (by rw [crossMat])]
           rw [orth',Matrix.mul_zero,sub_zero,crossTranspose]
         _ = F - A*Bᵀ := by
           rw [show crossGram q Z Y = _ from crossSub q Y _ Y,crossMat, ← crossTranspose q Y X]
           rfl
               -- Cov(X,Y) is the transpose of Cov(Y,X).
  · have ident := (indepFun_iff_map_prod_eq_prod_map_map X.measurable.aemeasurable Z.measurable.aemeasurable).mp ind
    change ((q.map X).prod (q.map Z)).map _ = q
    rw [← ident,Measure.map_map (by fun_prop) (X.measurable.prodMk Z.measurable)]
    convert Measure.map_id (μ := q) using 2
    funext z
    change (z.1, A *ᵥ z.1 + (z.2 - A *ᵥ z.1)) = z
    simp
end PEGP
