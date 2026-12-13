import PEGP.GaussianDensity

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory InformationTheory Set
open scoped Matrix ENNReal
variable {I : Type} [Fintype I] [DecidableEq I]

private theorem quadIntegrable (q : Measure (Space I)) [IsGaussian q] (A : Matrix I I ℝ) :
    Integrable (fun x => dotProduct x (A *ᵥ x)) q := by
  have h i : MemLp (fun x : Space I => x i) 2 q := IsGaussian.memLp_dual q (ContinuousLinearMap.proj i) 2 (by simp)
  apply integrable_finset_sum
  intro i _
  exact (h i).integrable_mul (IsGaussian.memLp_dual q (coord (matMap A) i) 2 (by simp))

private theorem logPdfInt (q : Measure (Space I)) [IsGaussian q] (v : Space I) (S : Matrix I I ℝ) :
    Integrable (normalLogPdf v S) q := by
  let T := fun x : Space I => x-v
  have mt : Measurable T := measurable_id.sub measurable_const
  haveI : IsGaussian (q.map T) := inferInstanceAs (IsGaussian (q.map (fun x => x-v)))
  have hi := (quadIntegrable (q.map T) S⁻¹).comp_aemeasurable mt.aemeasurable
  exact (integrable_const _).sub (hi.div_const 2)

private theorem logRatio (q p : Measure (Space I)) [IsGaussian q] [IsGaussian p]
    (f g : Space I → ℝ) (hf : Measurable f) (hg : Measurable g)
    (hq : q = volume.withDensity (fun x => ENNReal.ofReal (Real.exp (f x))))
    (hp : p = volume.withDensity (fun x => ENNReal.ofReal (Real.exp (g x)))) :
    q ≪ p ∧ llr q p =ᵐ[q] (fun x => f x-g x) := by
  let R := fun x => ENNReal.ofReal (Real.exp (f x-g x))
  have mr : Measurable R := (Real.measurable_exp.comp (hf.sub hg)).ennreal_ofReal
  have e : q = p.withDensity R := by
    have mg : Measurable (fun x => ENNReal.ofReal (Real.exp (g x))) := (Real.measurable_exp.comp hg).ennreal_ofReal
    rw [hp,← withDensity_mul volume mg mr,hq]
    apply withDensity_congr_ae
    filter_upwards with x
    change ENNReal.ofReal _ = ENNReal.ofReal (Real.exp (g x)) * ENNReal.ofReal (Real.exp (f x-g x))
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le,← Real.exp_add]
    congr 2
    ring
  have ac : q ≪ p := e ▸ withDensity_absolutelyContinuous p R
  refine ⟨ac,?_⟩
  have der : q.rnDeriv p =ᵐ[p] R := e ▸ p.rnDeriv_withDensity mr
  filter_upwards [ac.ae_le der] with x hx
  simp [llr,hx,R,ENNReal.toReal_ofReal, (Real.exp_pos _).le]

theorem eq71 : Pending.eq71 := by
  intro m q p v S K hq hp hk
  letI := hq.2.1
  letI := hp.1
  have hkd := hk.det_pos
  have hsd := hq.1.det_pos
  obtain ⟨ac,logeq⟩ := logRatio q p _ _ (normalLogPdf_measurable v S) (normalLogPdf_measurable 0 K)
    (gaussianDensity q v S hq.2 hq.1) (gaussianDensity p 0 K hp hk)
  have iLog : Integrable (llr q p) q := ((logPdfInt q v S).sub (logPdfInt q 0 K)).congr logeq.symm
  rw [← EReal.coe_ennreal_toReal (klDiv_ne_top_iff.mpr ⟨ac,iLog⟩),
    toReal_klDiv_of_measure_eq ac (by simp),integral_congr_ae logeq]
  apply congrArg (fun x : ℝ => (x:EReal))
  have noncenter := expectedQuadratic q K⁻¹
  rw [hq.2.2.1,hq.2.2.2] at noncenter
  let T := fun x : Space (Outputs m) => x-v
  have mt : Measurable T := measurable_id.sub measurable_const
  have cen := centerLaw q v S hq.2
  letI : IsGaussian (q.map T) := cen.1
  have cent := expectedQuadratic (q.map T) S⁻¹
  have ez : mean (q.map T) = 0 := cen.2.1
  have es : cov (q.map T) = S := cen.2.2
  rw [ez,es,S.nonsing_inv_mul (isUnit_iff_ne_zero.mpr hsd.ne'),integral_map mt.aemeasurable
    (quadIntegrable (q.map T) S⁻¹).aestronglyMeasurable] at cent
  simp [Outputs] at cent
  let constant := (Fintype.card (Outputs m) : ℝ) * Real.log (Real.sqrt (2*Real.pi))⁻¹
  change (∫ x, (constant - Real.log S.det/2 - dotProduct (T x) (S⁻¹ *ᵥ T x)/2) -
    (constant - Real.log K.det/2 - dotProduct (x-0) (K⁻¹ *ᵥ (x-0))/2) ∂q) = _
  simp only [sub_zero]
  have ic : Integrable (fun x => dotProduct (T x) (S⁻¹ *ᵥ T x)) q := (quadIntegrable (q.map T) S⁻¹).comp_aemeasurable mt.aemeasurable
  have ik := quadIntegrable q K⁻¹
  have isq : Integrable (fun x => constant - Real.log S.det/2 - dotProduct (T x) (S⁻¹ *ᵥ T x)/2) q :=
    (integrable_const _).sub (ic.div_const 2)
  have ikq : Integrable (fun x => constant - Real.log K.det/2 - dotProduct x (K⁻¹ *ᵥ x)/2) q :=
    (integrable_const _).sub (ik.div_const 2)
  rw [integral_sub isq ikq,
    integral_sub (integrable_const (constant - Real.log S.det/2)) (ic.div_const 2),
    integral_sub (integrable_const (constant - Real.log K.det/2)) (ik.div_const 2)]
  simp only [integral_const,measureReal_univ_eq_one,one_smul,integral_div,cent,noncenter]
  rw [Real.log_div hkd.ne' hsd.ne']
  ring
end PEGP
