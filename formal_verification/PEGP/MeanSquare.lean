import PEGP.Kernel

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
def jet (F : Site → H) (s : Site) : Fin 3 → H :=
  ![F s, deriv (fun t => F (s.1,t)) s.2, deriv (fun x => F (x,s.2)) s.1]
def partialsExist (F : Site → H) (s : Site) := DifferentiableAt ℝ (fun t => F (s.1,t)) s.2 ∧
  DifferentiableAt ℝ (fun x => F (x,s.2)) s.1

theorem mapJet (T : H →L[ℝ] ℝ) (F : Site → H) (s : Site) (p : Fin 3) (hf : partialsExist F s) :
    partialOp p (fun t => T (F t)) s = T (jet F s p) := by
  fin_cases p
  · rfl
  · exact (T.hasFDerivAt.comp_hasDerivAt _ hf.1.hasDerivAt).deriv
  · exact (T.hasFDerivAt.comp_hasDerivAt _ hf.2.hasDerivAt).deriv

private theorem mixedBilin (T : H →L[ℝ] H →L[ℝ] ℝ) (F G : Site → H) (s z : Site) (p q : Fin 3)
    (hf : partialsExist F s) (hg : partialsExist G z) :
    mixed (fun y y' => T (F y) (G y')) s z p q = T (jet F s p) (jet G z q) := by
  unfold mixed
  simp_rw [mapJet _ G z q hg]
  exact mapJet (T.flip (jet G z q)) F s p hf

def transformed (l₁ l₂ a b : ℝ) (F : Fin 2 → Site → H) (s : Site) (i : Fin 2) : H :=
  ∑ r, ∑ p, entries l₁ l₂ a b i r p • jet (F r) s p

private theorem mixedZero (s z : Site) (p q : Fin 3) :
    mixed (fun _ _ => 0) s z p q = 0 := by
  fin_cases p <;> fin_cases q <;> simp [mixed,partialOp,dx,dt]

theorem partialCongr {f g : Field} {s : Site} {U : Set Site}
    (hU : IsOpen U) (hs : s ∈ U) (h : Set.EqOn f g U) (i : Fin 3) :
    partialOp i f s = partialOp i g s := by
  fin_cases i
  · exact h hs
  · apply Filter.EventuallyEq.deriv_eq
    filter_upwards [(continuous_const.prodMk continuous_id).continuousAt.preimage_mem_nhds
      (hU.mem_nhds hs)] with t ht
    exact h ht
  · apply Filter.EventuallyEq.deriv_eq
    filter_upwards [(continuous_id.prodMk continuous_const).continuousAt.preimage_mem_nhds
      (hU.mem_nhds hs)] with x hx
    exact h hx

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
abbrev RV := Lp ℝ 2 μ
def expectationL : RV μ →L[ℝ] ℝ :=
  innerSL ℝ ((memLp_const (μ := μ) (p := 2) (1:ℝ)).toLp _)
theorem expectationL_apply (X : RV μ) : expectationL μ X = ∫ ω, X ω ∂μ := by
  change inner ℝ ((memLp_const (μ := μ) (p := 2) (1:ℝ)).toLp _) X = _
  rw [L2.inner_def]
  apply integral_congr_ae
  filter_upwards [(memLp_const (μ := μ) (p := 2) (1:ℝ)).coeFn_toLp] with ω h
  change X ω * _ = _
  simp [h]
private def realPair : RV μ →L[ℝ] RV μ →L[ℝ] ℝ := innerSL ℝ
def covForm : RV μ →L[ℝ] RV μ →L[ℝ] ℝ :=
  realPair μ - (expectationL μ).smulRight (expectationL μ)
theorem covForm_apply (X Y : RV μ) : covForm μ X Y = covariance X Y μ := by
  rw [covariance_eq_sub (Lp.memLp X) (Lp.memLp Y)]
  change inner ℝ X Y - expectationL μ X * expectationL μ Y = _
  rw [L2.inner_def,expectationL_apply,expectationL_apply]
  congr 1
  apply integral_congr_ae
  exact Filter.Eventually.of_forall (fun ω => mul_comm (Y ω) (X ω))

/-- F is an actual square-integrable random field. Both derivatives are derivatives
in the L² norm. The diagonal base covariance is the independent-component prior. -/
theorem covarianceOfDerivatives (l₁ l₂ a b : ℝ) (F : Fin 2 → Site → RV μ) (k : ScalarKernel)
    (U : Set Site) (hU : IsOpen U) (hK : ∀ i j s, s ∈ U → ∀ z ∈ U, covariance (F i s) (F j z) μ = if i=j then k s z else 0)
    (s z : Site) (su : s ∈ U) (zu : z ∈ U) (hs : ∀ r, partialsExist (F r) s) (hz : ∀ r, partialsExist (F r) z)
    (i j : Fin 2) :
    covariance (transformed (H := RV μ) l₁ l₂ a b F s i) (transformed (H := RV μ) l₁ l₂ a b F z j) μ =
      structured l₁ l₂ a b k s z i j := by
  have pairCov (r t : Fin 2) (p q : Fin 3) :
      covForm μ (jet (F r) s p) (jet (F t) z q) = if r=t then mixed k s z p q else 0 := by
    rw [← mixedBilin _ _ _ _ _ _ _ (hs r) (hz t)]
    have loc : mixed (fun y y' => covForm μ (F r y) (F t y')) s z p q =
        mixed (fun y y' => if r=t then k y y' else 0) s z p q := by
      apply partialCongr hU su
      intro y hy
      apply partialCongr hU zu
      intro y' hy'
      exact (covForm_apply μ _ _).trans (hK r t y hy y' hy')
    rw [loc]
    split_ifs with h
    · rfl
    · exact mixedZero _ _ _ _
  rw [← covForm_apply]
  unfold transformed structured
  simp only [map_sum, map_smul, ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
    smul_eq_mul, pairCov, Finset.mul_sum]
  simp [Fin.sum_univ_two,Fin.sum_univ_three]
  <;> ring
end PEGP
