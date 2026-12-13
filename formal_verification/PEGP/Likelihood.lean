import PEGP.Inference

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped NNReal
private theorem gaussianLog (y f : ℝ) (v : ℝ≥0) (hv : 0 < v) :
    Real.log (gaussianPDFReal f v y) =
    -(1/2)*(Real.log (2*Real.pi*v) + (y-f)^2/v) := by
  have hv' : 0 < (v : ℝ) := hv
  rw [gaussianPDFReal, Real.log_mul (by positivity) (by positivity), Real.log_inv,
    Real.log_exp, Real.log_sqrt (by positivity)]
  ring

theorem eq70 {Ω I : Type} [MeasurableSpace Ω] [Fintype I] (q : Measure Ω) [IsProbabilityMeasure q]
    (y : I → ℝ) (f : I → Ω → ℝ) (v : I → ℝ≥0) (hv : ∀ i, 0 < v i)
    (hf : ∀ i, MemLp (f i) 2 q) :
    (∫ ω, Real.log (∏ i, gaussianPDFReal (f i ω) (v i) (y i)) ∂q) =
    -(1/2)*∑ i, (Real.log (2*Real.pi*v i) +
      ((y i - ∫ ω, f i ω ∂q)^2 + variance (f i) q)/v i) := by
  let d := fun i ω => y i - f i ω
  have hd i : MemLp (d i) 2 q := (memLp_const (y i)).sub (hf i)
  have mom i : (∫ ω, (d i ω)^2 ∂q) = (y i - ∫ ω, f i ω ∂q)^2 + variance (f i) q := by
    have var : variance (d i) q = variance (f i) q := by
      change variance (fun ω => y i - f i ω) q = _
      simp_rw [sub_eq_add_neg]
      exact (variance_const_add (hf i).neg.aestronglyMeasurable (y i)).trans variance_neg
    have meanD : (∫ ω, d i ω ∂q) = y i - ∫ ω, f i ω ∂q := by
      simp [d, integral_sub (integrable_const _) ((hf i).integrable one_le_two)]
    have h := variance_eq_sub (hd i)
    change variance (d i) q = (∫ ω, (d i ω)^2 ∂q) - (∫ ω, d i ω ∂q)^2 at h
    rw [var,meanD] at h
    linarith
  have hint i : Integrable (fun ω => Real.log (2*Real.pi*v i) + (d i ω)^2/(v i : ℝ)) q :=
    (integrable_const _).add ((hd i).integrable_sq.div_const _)
  have logs (ω : Ω) := Real.log_prod Finset.univ (fun i => gaussianPDFReal (f i ω) (v i) (y i))
    (fun i _ => (gaussianPDFReal_pos _ _ _ (hv i).ne').ne')
  simp_rw [logs,
    gaussianLog _ _ _ (hv _), ← Finset.mul_sum]
  rw [integral_const_mul, integral_finset_sum _ (fun i _ => hint i)]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  change (∫ ω, Real.log (2*Real.pi*v i) + (d i ω)^2/(v i : ℝ) ∂q) = _
  rw [integral_add (integrable_const _) ((hd i).integrable_sq.div_const _), integral_div, mom]
  simp
end PEGP
