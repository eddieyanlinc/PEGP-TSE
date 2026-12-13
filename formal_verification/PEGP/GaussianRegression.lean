import PEGP.Pending

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]

def coord (X : E →L[ℝ] Space I) (i : I) : E →L[ℝ] ℝ := (ContinuousLinearMap.proj i).comp X
def crossGram (q : Measure E) (Y : E →L[ℝ] Space J) (X : E →L[ℝ] Space I) : Matrix J I ℝ :=
  fun i j => covariance (coord Y i) (coord X j) q
def matMap (A : Matrix J I ℝ) : Space I →L[ℝ] Space J := (Matrix.toLin' A).toContinuousLinearMap

variable (q : Measure E) [IsGaussian q]
theorem dualExpansion (L : Space I →L[ℝ] ℝ) (x : Space I) :
    L x = ∑ i, L (Pi.single i 1) * x i := by
  classical
  calc
    L x = L (∑ i, x i • (Pi.single i 1 : Space I)) := by
      congr 1
      ext j
      simp [Finset.sum_apply, Pi.single_apply]
    _ = _ := by simp [map_sum,mul_comm]

theorem gaussianIndependent {F G : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] [MeasurableSpace F]
    [BorelSpace F] [SecondCountableTopology F] [CompleteSpace F]
    [NormedAddCommGroup G] [NormedSpace ℝ G] [MeasurableSpace G]
    [BorelSpace G] [SecondCountableTopology G] [CompleteSpace G]
    (X : E →L[ℝ] F) (Y : E →L[ℝ] G)
    (orth : ∀ (f : F →L[ℝ] ℝ) (g : G →L[ℝ] ℝ), covariance (f.comp X) (g.comp Y) q = 0) :
    IndepFun X Y q := by
  apply (indepFun_iff_charFunDual_prod X.measurable.aemeasurable Y.measurable.aemeasurable).2
  intro L
  let f := L.comp (.inl ℝ F G)
  let g := L.comp (.inr ℝ F G)
  change charFunDual (q.map (X.prod Y)) L = charFunDual (q.map X) f * charFunDual (q.map Y) g
  rw [charFunDual_map,charFunDual_map,charFunDual_map]
  simp only [IsGaussian.charFunDual_eq, ← Complex.exp_add, integral_complex_ofReal]
  have split : L.comp (X.prod Y) = f.comp X + g.comp Y := by
    ext x
    exact (L.comp_inl_add_comp_inr (X x,Y x)).symm
  rw [split]
  have h₁ := IsGaussian.memLp_dual q (f.comp X) 2 (by simp)
  have h₂ := IsGaussian.memLp_dual q (g.comp Y) 2 (by simp)
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.coe_add',
    integral_add (h₁.integrable one_le_two) (h₂.integrable one_le_two),
    variance_add h₁ h₂, orth, mul_zero, add_zero, Complex.ofReal_add]
  congr 1
  ring

theorem gaussianCoordinatesIndependent (X : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J)
    (orth : crossGram q X Y = 0) : IndepFun X Y q := by
  apply gaussianIndependent q X Y
  intro f g
  have hx (i : I) := IsGaussian.memLp_dual q (coord X i) 2 (by simp)
  have hy (j : J) := IsGaussian.memLp_dual q (coord Y j) 2 (by simp)
  change covariance (fun z => f (X z)) (fun z => g (Y z)) q = 0
  rw [show (fun z => f (X z)) = _ from funext (fun z => dualExpansion f (X z)),
      show (fun z => g (Y z)) = _ from funext (fun z => dualExpansion g (Y z))]
  change covariance (fun z => ∑ i, f (Pi.single i 1)*coord X i z) (fun z => ∑ j, g (Pi.single j 1)*coord Y j z) q = 0
  rw [covariance_fun_sum_fun_sum (fun i => (hx i).const_mul (f (Pi.single i 1))) (fun j => (hy j).const_mul (g (Pi.single j 1)))]
  have h i j : covariance (coord X i) (coord Y j) q = 0 := congrFun (congrFun orth i) j
  change (∑ i, ∑ j, covariance (fun z => _ * coord X i z) (fun z => _ * coord Y j z) q) = 0
  simp only [covariance_mul_left,covariance_mul_right,h,mul_zero,Finset.sum_const_zero]

theorem crossTranspose (X : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J) :
    (crossGram q X Y)ᵀ = crossGram q Y X := by ext i j; exact covariance_comm _ _

theorem crossMat (X : E →L[ℝ] Space I) {T : Type} [Fintype T] (Y : E →L[ℝ] Space T)
    (A : Matrix J I ℝ) : crossGram q ((matMap A).comp X) Y = A * crossGram q X Y := by
  ext i j
  change covariance (fun z => ∑ k, A i k * coord X k z) (coord Y j) q = _
  rw [covariance_fun_sum_left (fun k => (IsGaussian.memLp_dual q (coord X k) 2 (by simp)).const_mul _)
    (IsGaussian.memLp_dual q (coord Y j) 2 (by simp))]
  simp only [covariance_mul_left]
  rfl

theorem crossSub (X Z : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J) :
    crossGram q (X-Z) Y = crossGram q X Y - crossGram q Z Y := by
  ext i j
  exact covariance_sub_left (IsGaussian.memLp_dual q (coord X i) 2 (by simp))
    (IsGaussian.memLp_dual q (coord Z i) 2 (by simp)) (IsGaussian.memLp_dual q (coord Y j) 2 (by simp))
end PEGP
