import PEGP.SchurPrior

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Set
open scoped Matrix
variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [MeasurableSpace F] [BorelSpace F]

private theorem dualCovProd [SecondCountableTopology E] [SecondCountableTopology F] (p : Measure E) (r : Measure F) [IsGaussian p] [IsGaussian r]
    (L M : (E × F) →L[ℝ] ℝ) :
    covariance L M (p.prod r) = covariance (L.comp (.inl ℝ E F)) (M.comp (.inl ℝ E F)) p
      + covariance (L.comp (.inr ℝ E F)) (M.comp (.inr ℝ E F)) r := by
  have var (T : (E × F) →L[ℝ] ℝ) := variance_dual_prod' (L := T)
    (IsGaussian.memLp_dual p _ 2 (by simp)) (IsGaussian.memLp_dual r _ 2 (by simp))
  have add := var (L+M)
  change variance ((L : _ → ℝ) + (M : _ → ℝ)) (p.prod r) =
    variance (((L.comp (.inl ℝ E F)) : E → ℝ) + ((M.comp (.inl ℝ E F)) : E → ℝ)) p +
    variance (((L.comp (.inr ℝ E F)) : F → ℝ) + ((M.comp (.inr ℝ E F)) : F → ℝ)) r at add
  rw [variance_add (IsGaussian.memLp_dual (p.prod r) L 2 (by simp)) (IsGaussian.memLp_dual _ M _ (by simp)),
    variance_add (IsGaussian.memLp_dual p _ 2 (by simp)) (IsGaussian.memLp_dual p _ 2 (by simp)),
    variance_add (IsGaussian.memLp_dual r _ 2 (by simp)) (IsGaussian.memLp_dual r _ 2 (by simp)),var L,var M] at add
  linarith

variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]

private theorem gramPSD (q : Measure E) [IsGaussian q] (X : E →L[ℝ] Space I) :
    (crossGram q X X).PosSemidef := by
  constructor
  · ext i j
    exact covariance_comm _ _
  · intro c
    have h := eq49 q (coord X ·) c (fun i => IsGaussian.memLp_dual q _ 2 (by simp))
    simpa [dotProduct,Matrix.mulVec,Finset.mul_sum,crossGram,mul_assoc,mul_left_comm,mul_comm] using (h.2.trans_eq h.1.symm)

private theorem regressionEvents (q : Measure E) [IsGaussian q]
    (X : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J) (hu : IsUnit (crossGram q X X).det)
    (hx : ∀ i, (∫ z, coord X i z ∂q) = 0) (hy : ∀ i, (∫ z, coord Y i z ∂q) = 0)
    (i : J) (B : Set (Space I)) (hB : MeasurableSet B) :
    (∫ z in X ⁻¹' B, Y z i ∂q) =
    ∫ z in X ⁻¹' B, ((crossGram q Y X * (crossGram q X X)⁻¹) *ᵥ X z) i ∂q := by
  let A := crossGram q Y X * (crossGram q X X)⁻¹
  let T := (matMap A).comp X
  let Z := Y - T
  have orth : crossGram q Z X = 0 := regressionOrthogonal q X Y hu
  have ind := gaussianCoordinatesIndependent q Z X orth
  have zero : (∫ z, coord Z i z ∂q) = 0 := by
    change (∫ z, coord Y i z - coord T i z ∂q) = 0
    rw [integral_sub (IsGaussian.integrable_dual q _) (IsGaussian.integrable_dual q _),hy]
    change 0 - (∫ z, ∑ k, A i k*coord X k z ∂q) = 0
    rw [integral_finset_sum Finset.univ (fun k _ => (IsGaussian.integrable_dual q (coord X k)).const_mul (A i k))]
    simp_rw [integral_const_mul,hx,mul_zero,Finset.sum_const_zero,sub_zero]
  let b := B.indicator (fun _ => (1:ℝ))
  have hb : Measurable b := measurable_const.indicator hB
  have hi := (ind.comp (measurable_pi_apply i) hb).integral_fun_mul_eq_mul_integral
    (coord Z i).measurable.aestronglyMeasurable (hb.comp X.measurable).aestronglyMeasurable
  change (∫ z, coord Z i z * b (X z) ∂q) = (∫ z, coord Z i z ∂q) * _ at hi
  rw [zero,zero_mul] at hi
  have zi : ∫ z in X ⁻¹' B, coord Z i z ∂q = 0 := by
    rw [← integral_indicator (X.measurable hB), ← hi]
    apply integral_congr_ae
    filter_upwards with z
    by_cases hz : X z ∈ B <;> simp [b,Set.indicator,hz]
  change (∫ z in X ⁻¹' B, coord Y i z ∂q) = ∫ z in X ⁻¹' B, coord T i z ∂q
  apply sub_eq_zero.mp
  rw [← integral_sub (IsGaussian.integrable_dual q _).integrableOn (IsGaussian.integrable_dual q _).integrableOn]
  exact zi

theorem posteriorIdentification : Pending.posteriorIdentification := by
  intro n p r noise d hp hr hd hn hpm hrm hpo hro gram row ν obs coeff
  letI := hn.1
  let S := Space (Fin n)
  let P := ℝ × S
  let D := (P × P) × S
  let a := ContinuousLinearMap.fst ℝ P P
  let b := ContinuousLinearMap.snd ℝ P P
  let u := ContinuousLinearMap.fst ℝ (P × P) S
  let e := ContinuousLinearMap.snd ℝ (P × P) S
  let s := ContinuousLinearMap.snd ℝ ℝ S
  let t := ContinuousLinearMap.fst ℝ ℝ S
  let X := ((s.comp a + s.comp b).comp u) + e
  let Y (k : (P × P) →L[ℝ] P) : D →L[ℝ] Space Unit :=
    ContinuousLinearMap.pi (fun _ => (t.comp k).comp u)
  have G : crossGram ν X X = gram p + gram r + Matrix.diagonal d := by
    ext i j
    change covariance (coord X i) (coord X j) ((p.prod r).prod noise) = _
    rw [dualCovProd,dualCovProd]
    change covariance (fun x : P => x.2 i+0+0) (fun x : P => x.2 j+0+0) p +
      covariance (fun x : P => 0+x.2 i+0) (fun x : P => 0+x.2 j+0) r +
      covariance (fun x : S => 0+0+x i) (fun x : S => 0+0+x j) noise = _
    simp only [zero_add,add_zero]
    exact congrArg (fun v : ℝ => gram p i j + gram r i j + v) (congrFun (congrFun hn.2.2 i) j)
  have pd : (gram p + gram r + Matrix.diagonal d).PosDef :=
    Matrix.PosDef.posSemidef_add ((gramPSD p s).add (gramPSD r s)) (Matrix.posDef_diagonal_iff.mpr hd)
  have hu : IsUnit (crossGram ν X X).det := G ▸ isUnit_iff_ne_zero.mpr pd.det_pos.ne'
  have ex (i : Fin n) : (∫ z, coord X i z ∂ν) = 0 := by
    change (∫ z, coord X i z ∂(p.prod r).prod noise) = 0
    rw [integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _),
        integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _)]
    change (∫ x : P, x.2 i+0+0 ∂p) + (∫ x : P, 0+x.2 i+0 ∂r) +
      (∫ x : S, 0+0+x i ∂noise) = 0
    simpa [P,S,hpo,hro,mean] using congrFun hn.2.1 i
  have block (k : (P × P) →L[ℝ] P) (R : S) (ey : (∫ z, coord (Y k) () z ∂ν) = 0)
      (hR : ∀ j, crossGram ν (Y k) X () j = R j)
      (B : Set S) (hB : MeasurableSet B) :
      (∫ z in X ⁻¹' B, Y k z () ∂ν) = ∫ z in X ⁻¹' B, dotProduct R (coeff (X z)) ∂ν := by
    rw [regressionEvents ν X (Y k) hu ex (fun _ => ey) () B hB,G]
    apply integral_congr_ae
    filter_upwards with z
    rw [← Matrix.mulVec_mulVec]
    change (∑ j, crossGram ν (Y k) X () j * _) = _
    simp_rw [hR]
    rfl
  intro B hB
  constructor
  · apply block a (row p) _ _ B hB
    · change (∫ z, coord (Y a) () z ∂(p.prod r).prod noise) = 0
      rw [integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _),
          integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _)]
      change (∫ x : P, x.1 ∂p) + (∫ _ : P, (0:ℝ) ∂r) + (∫ _ : S, (0:ℝ) ∂noise) = 0
      simp [P,S,hpm]
    · intro j
      change covariance (coord (Y a) ()) (coord X j) ((p.prod r).prod noise) = _
      rw [dualCovProd,dualCovProd]
      change covariance (fun x : P => x.1) (fun x : P => x.2 j+0+0) p +
        covariance (fun x : P => (0:ℝ)) (fun x : P => 0+x.2 j+0) r +
        covariance (fun _ : S => (0:ℝ)) (fun x : S => 0+0+x j) noise = _
      simp [P,S,row,covariance]
  · apply block b (row r) _ _ B hB
    · change (∫ z, coord (Y b) () z ∂(p.prod r).prod noise) = 0
      rw [integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _),
          integral_continuousLinearMap_prod' (IsGaussian.integrable_dual _ _) (IsGaussian.integrable_dual _ _)]
      change (∫ _ : P, (0:ℝ) ∂p) + (∫ x : P, x.1 ∂r) + (∫ _ : S, (0:ℝ) ∂noise) = 0
      simp [P,S,hrm]
    · intro j
      change covariance (coord (Y b) ()) (coord X j) ((p.prod r).prod noise) = _
      rw [dualCovProd,dualCovProd]
      change covariance (fun x : P => (0:ℝ)) (fun x : P => x.2 j+0+0) p +
        covariance (fun x : P => x.1) (fun x : P => 0+x.2 j+0) r +
        covariance (fun _ : S => (0:ℝ)) (fun x : S => 0+0+x j) noise = _
      simp [P,S,row,covariance]
end PEGP
