import PEGP.SchurPrior
import PEGP.GaussianQuadratic

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Set
open scoped Matrix MatrixOrder ENNReal
variable {I : Type} [Fintype I] [DecidableEq I]

private theorem evalInt (q : Measure (Space I)) [IsGaussian q] (i : I) : Integrable (fun x => x i) q :=
  IsGaussian.integrable_dual q (ContinuousLinearMap.proj i)

private theorem standardGaussianLaw (q : Measure (Space I)) (h : normalLaw q 0 1) :
    q = Measure.pi (fun _ : I => gaussianReal 0 1) := by
  letI := h.1
  apply charFunDual_eq_pi_iff.mp
  intro L
  let c := fun i => L (Pi.single i 1)
  have l : (L : Space I → ℝ) = fun x => ∑ i, c i*x i := funext (dualExpansion L)
  have hi (i : I) : MemLp (fun x => x i) 2 q := IsGaussian.memLp_dual q (ContinuousLinearMap.proj (R := ℝ) i : Space I →L[ℝ] ℝ) 2 (by simp)
  have avg : (∫ x, L x ∂q) = 0 := by
    rw [show (fun x => L x) = _ from l, integral_finset_sum Finset.univ (fun i _ => ((hi i).const_mul (c i)).integrable one_le_two)]
    have h0 i : (∫ x, x i ∂q) = 0 := congrFun h.2.1 i
    simp_rw [integral_const_mul,h0,mul_zero,Finset.sum_const_zero]
  have vr : variance L q = ∑ i, (c i)^2 := by
    rw [l, ← (eq49 q (fun i x => x i) c hi).1]
    have e i j : covariance (fun x => x i) (fun x => x j) q = (1 : Matrix I I ℝ) i j :=
      congrFun (congrFun h.2.2 i) j
    simp [e,Matrix.one_apply,pow_two]
  rw [IsGaussian.charFunDual_eq,integral_complex_ofReal,avg,vr]
  simp_rw [IsGaussian.charFunDual_eq, integral_complex_ofReal,
    integral_continuousLinearMap_gaussianReal,variance_continuousLinearMap_gaussianReal]
  rw [← Complex.exp_sum]
  simp [c,Complex.ofReal_sum,Real.coe_toNNReal',sq_nonneg,Finset.sum_div,Finset.sum_neg_distrib]

private def standardPdf (z : Space I) := ∏ i, gaussianPDFReal 0 1 (z i)

private theorem standardDensity :
    Measure.pi (fun _ : I => gaussianReal 0 1) =
      volume.withDensity (fun z : Space I => ENNReal.ofReal (standardPdf z)) := by
  apply Measure.pi_eq
  intro s hs
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs)]
  change (∫⁻ z, ENNReal.ofReal (standardPdf z) ∂(Measure.pi fun _ : I => (volume : Measure ℝ)).restrict _) = _
  rw [Measure.restrict_pi_pi]
  unfold standardPdf
  have hi (i : I) := (integrable_gaussianPDFReal 0 1).integrableOn (s := s i)
  rw [← ofReal_integral_eq_lintegral_ofReal (Integrable.fintype_prod hi)
    (ae_of_all _ (fun z => Finset.prod_nonneg (fun i _ => gaussianPDFReal_nonneg 0 1 (z i)))),
    integral_fintype_prod_eq_prod, ENNReal.ofReal_prod_of_nonneg (fun i _ => integral_nonneg fun _ => gaussianPDFReal_nonneg _ _ _)]
  apply Finset.prod_congr rfl
  intro i _
  exact (gaussianReal_apply_eq_integral 0 one_ne_zero (s i)).symm

theorem centerLaw (q : Measure (Space I)) (v : Space I) (S : Matrix I I ℝ) (h : normalLaw q v S) :
    normalLaw (q.map (fun x => x-v)) 0 S := by
  letI := h.1
  refine ⟨inferInstance,?_,?_⟩
  · funext i
    rw [mean,integral_map (φ := fun x : Space I => x-v) (by fun_prop) (measurable_pi_apply i).aestronglyMeasurable]
    change (∫ x, x i - v i ∂q) = 0
    rw [integral_sub (evalInt q i) (integrable_const _)]
    change mean q i - _ = 0
    simp [h.2.1]
  · ext i j
    rw [cov,covariance_map (measurable_pi_apply i).aestronglyMeasurable (measurable_pi_apply j).aestronglyMeasurable (by fun_prop)]
    change covariance (fun x => x i - v i) (fun x => x j - v j) q = _
    rw [covariance_sub_const_left (evalInt q i),
      covariance_sub_const_right (evalInt q j)]
    exact congrFun (congrFun h.2.2 i) j

private theorem matrixLaw (q : Measure (Space I)) (S A : Matrix I I ℝ) (h : normalLaw q 0 S) :
    normalLaw (q.map (matMap A)) 0 (A*S*Aᵀ) := by
  letI := h.1
  refine ⟨inferInstance,?_,?_⟩
  · funext i
    rw [mean,integral_map (matMap A).measurable.aemeasurable (measurable_pi_apply i).aestronglyMeasurable]
    change (∫ x, ∑ j, A i j*x j ∂q) = 0
    rw [integral_finset_sum Finset.univ (fun j _ => (evalInt q j).const_mul (A i j))]
    have hz j : (∫ x, x j ∂q) = 0 := congrFun h.2.1 j
    simp_rw [integral_const_mul,hz,mul_zero,Finset.sum_const_zero]
  · let X := ContinuousLinearMap.id ℝ (Space I)
    change cov (q.map ((matMap A).comp X)) = _
    rw [mappedCov,crossMat,← crossTranspose q _ X,crossMat,Matrix.transpose_mul,crossTranspose]
    change A*(cov q*Aᵀ) = _
    rw [h.2.2, Matrix.mul_assoc]

def normalLogPdf (v : Space I) (S : Matrix I I ℝ) (x : Space I) : ℝ :=
  Fintype.card I * Real.log (Real.sqrt (2*Real.pi))⁻¹ - Real.log S.det / 2 -
    dotProduct (x-v) (S⁻¹ *ᵥ (x-v))/2

theorem normalLogPdf_measurable (v : Space I) (S : Matrix I I ℝ) : Measurable (normalLogPdf v S) := by
  unfold normalLogPdf Matrix.mulVec dotProduct
  fun_prop

private theorem standardLog (z : Space I) : Real.log (standardPdf z) =
    Fintype.card I * Real.log (Real.sqrt (2*Real.pi))⁻¹ - dotProduct z z / 2 := by
  rw [standardPdf,Real.log_prod Finset.univ _ (fun i _ => (gaussianPDFReal_pos 0 1 _ one_ne_zero).ne')]
  have term (x : ℝ) : Real.log (gaussianPDFReal 0 1 x) =
      Real.log (Real.sqrt (2*Real.pi))⁻¹ - x*x/2 := by
    simp only [gaussianPDFReal,NNReal.coe_one,mul_one,sub_zero]
    rw [Real.log_mul (by positivity) (Real.exp_pos _).ne',Real.log_exp]
    ring
  simp_rw [term,Finset.sum_sub_distrib,← Finset.sum_div]
  simp [dotProduct]

theorem gaussianDensity (q : Measure (Space I)) (v : Space I) (S : Matrix I I ℝ)
    (h : normalLaw q v S) (hs : S.PosDef) :
    q = volume.withDensity (fun x => ENNReal.ofReal (Real.exp (normalLogPdf v S x))) := by
  let C := CFC.sqrt S
  have hc : C.PosSemidef := by
    have h := CFC.sqrt_nonneg S
    change (C - 0).PosSemidef at h
    simpa using h
  have sq : C*C = S := CFC.sqrt_mul_sqrt_self S hs.posSemidef.nonneg
  have hc₀ : C.det ≠ 0 := by
    have eq := congrArg Matrix.det sq
    rw [Matrix.det_mul] at eq
    intro he
    rw [he,zero_mul] at eq
    exact hs.det_pos.ne' eq.symm
  have hcpos := lt_of_le_of_ne hc.det_nonneg hc₀.symm
  have unit := isUnit_iff_ne_zero.mpr hc₀
  have tr : Cᵀ = C := hc.isHermitian
  have itr : C⁻¹ᵀ = C⁻¹ := by rw [Matrix.transpose_nonsing_inv,tr]
  let T := fun z : Space I => C *ᵥ z + v
  let W := fun x : Space I => C⁻¹ *ᵥ (x-v)
  have mt : Measurable T := (matMap C).measurable.add measurable_const
  have mw : Measurable W := (matMap C⁻¹).measurable.comp (measurable_id.sub measurable_const)
  have tw x : T (W x) = x := by simp [T,W,Matrix.mulVec_mulVec,C.mul_nonsing_inv unit]
  have wt z : W (T z) = z := by simp [T,W,Matrix.mulVec_mulVec,C.nonsing_inv_mul unit]
  have white : normalLaw (q.map W) 0 1 := by
    have eq := matrixLaw _ S C⁻¹ (centerLaw q v S h)
    rw [Measure.map_map (matMap C⁻¹).measurable (show Measurable (fun x : Space I => x-v) by fun_prop),
      itr,← sq, C.nonsing_inv_mul_cancel_left _ unit,C.mul_nonsing_inv unit] at eq
    exact eq
  have law : (Measure.pi (fun _ : I => gaussianReal 0 1)).map T = q := by
    rw [← standardGaussianLaw _ white,Measure.map_map mt mw]
    simpa [Function.comp_def,tw] using (Measure.map_id (μ := q))
  have vol : (volume : Measure (Space I)).map T = ENNReal.ofReal |C.det⁻¹| • volume := by
    change Measure.map ((fun y => y+v) ∘ (Matrix.toLin' C)) volume = _
    have hlin : Measurable (Matrix.toLin' C) := (matMap C).measurable
    rw [← Measure.map_map (show Measurable (fun x : Space I => x+v) by fun_prop) hlin,
      Real.map_matrix_volume_pi_eq_smul_volume_pi hc₀,Measure.map_smul, map_add_right_eq_self]
  let f := fun x => ENNReal.ofReal (standardPdf (W x))
  have mf : Measurable f := by
    unfold f standardPdf
    exact (Finset.measurable_prod _ fun i _ => (measurable_gaussianPDFReal 0 1).comp ((measurable_pi_apply i).comp mw)).ennreal_ofReal
  have transported : q = ((volume : Measure (Space I)).map T).withDensity f := by
    rw [← law, standardDensity]
    ext B hB
    rw [Measure.map_apply mt hB,withDensity_apply _ (mt hB),withDensity_apply _ hB,setLIntegral_map hB mf mt]
    simp [f,wt]
  rw [transported,vol,withDensity_smul_measure,← withDensity_smul _ mf]
  apply withDensity_congr_ae
  filter_upwards with x
  change ENNReal.ofReal |C.det⁻¹| * ENNReal.ofReal (standardPdf (W x)) = _
  rw [← ENNReal.ofReal_mul (abs_nonneg _),abs_of_pos (inv_pos.mpr hcpos)]
  congr 1
  have ppos : 0 < standardPdf (W x) := Finset.prod_pos (fun _ _ => gaussianPDFReal_pos 0 1 _ one_ne_zero)
  rw [← Real.exp_log (mul_pos (inv_pos.mpr hcpos) ppos),Real.log_mul (inv_ne_zero hc₀) ppos.ne',
      Real.log_inv,standardLog]
  congr 1
  have quad : dotProduct (W x) (W x) = dotProduct (x-v) (S⁻¹ *ᵥ (x-v)) := by
    rw [← sq,Matrix.mul_inv_rev,← Matrix.mulVec_mulVec,Matrix.dotProduct_mulVec,← Matrix.mulVec_transpose,itr]
    exact dotProduct_comm _ _
  have dlog : Real.log S.det = Real.log C.det + Real.log C.det := by
    rw [← sq,Matrix.det_mul,Real.log_mul hc₀ hc₀]
  unfold normalLogPdf
  rw [quad,dlog]
  ring
end PEGP
