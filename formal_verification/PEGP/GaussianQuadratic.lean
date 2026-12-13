import PEGP.Inference

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix

/-- Trace and mean terms in the Gaussian log density ratio, integrated in q. -/
theorem expectedQuadratic {I : Type} [Fintype I] (q : Measure (Space I)) [IsGaussian q]
    (K : Matrix I I ℝ) :
    (∫ u, dotProduct u (K *ᵥ u) ∂q) =
      (K*cov q).trace + dotProduct (mean q) (K *ᵥ mean q) := by
  have h (i : I) : MemLp (fun u : Space I => u i) 2 q :=
    IsGaussian.memLp_dual q (ContinuousLinearMap.proj i) 2 (by simp)
  have pair (i j : I) : (∫ u : Space I, u i * u j ∂q) = cov q j i + mean q i * mean q j := by
    rw [cov, covariance_comm, covariance_eq_sub (h i) (h j)]
    dsimp [mean]
    ring
  have expand (u : Space I) : dotProduct u (K *ᵥ u) = ∑ i, ∑ j, K i j*(u i*u j) := by
    simp only [Matrix.mulVec,dotProduct,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hj i j : Integrable (fun u : Space I => K i j*(u i*u j)) q :=
    ((h i).integrable_mul (h j)).const_mul _
  simp_rw [expand]
  rw [integral_finset_sum _ fun i _ => integrable_finset_sum _ fun j _ => hj i j]
  simp_rw [integral_finset_sum _ fun j _ => hj _ j,integral_const_mul,pair,mul_add,
    Finset.sum_add_distrib]
  rfl
end PEGP
