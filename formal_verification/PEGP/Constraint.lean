import PEGP.MeanSquare
import PEGP.Remainder

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology
private def gx (l : ℝ) (z s : Site) := (z.1-s.1)/l^2
private def gt (l : ℝ) (z s : Site) := (z.2-s.2)/l^2
private def slope (lx lt l c : ℝ) (z s : Site) := c + gt lt z s + l*gx lx z s
private theorem gaussFactor (l z x : ℝ) (hl : l ≠ 0) :
    HasDerivAt (fun x : ℝ => Real.exp (-((x-z)^2)/(2*l^2)))
      (((z-x)/l^2)*Real.exp (-((x-z)^2)/(2*l^2))) x := by
  convert (((((hasDerivAt_id x).sub_const z).pow 2).neg.div_const (2*l^2)).exp) using 1
  dsimp
  ring
private theorem se_split (σ lx lt : ℝ) (s z : Site) : se σ lx lt s z =
    σ^2*(Real.exp (-((s.1-z.1)^2)/(2*lx^2))*Real.exp (-((s.2-z.2)^2)/(2*lt^2))) := by
  rw [← Real.exp_add]
  simp [se,sub_eq_add_neg,neg_div]
private theorem seJet (σ lx lt : ℝ) (s z : Site) (hx : lx ≠ 0) (ht : lt ≠ 0) :
    HasDerivAt (fun x => se σ lx lt (x,s.2) z) (gx lx z s * se σ lx lt s z) s.1 ∧
    HasDerivAt (fun t => se σ lx lt (s.1,t) z) (gt lt z s * se σ lx lt s z) s.2 := by
  simp_rw [se_split]
  constructor
  · convert ((gaussFactor lx z.1 s.1 hx).mul_const _).const_mul (σ^2) using 1
    unfold gx; ring
  · convert ((gaussFactor lt z.2 s.2 ht).const_mul _).const_mul (σ^2) using 1
    unfold gt; ring

private theorem slopeJet (lx lt l c : ℝ) (z s : Site) :
    HasDerivAt (fun x => slope lx lt l c z (x,s.2)) (-l/lx^2) s.1 ∧
    HasDerivAt (fun t => slope lx lt l c z (s.1,t)) (-1/lt^2) s.2 := by
  constructor
  · convert ((((hasDerivAt_id s.1).const_sub z.1).div_const (lx^2)).const_mul l).const_add
      (c+gt lt z s) using 1
    ring
  · convert ((((hasDerivAt_id s.2).const_sub z.2).div_const (lt^2)).const_add c).add_const
      (l*gx lx z s) using 1

-- A fixed covariance functional commutes with each of the L² partial derivatives.
theorem transformedMap {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (T : H →L[ℝ] ℝ) (l m a b : ℝ) (F : Fin 2 → Site → H) (f : Fin 2 → Field)
    (U : Set Site) (hU : IsOpen U) (h : ∀ r s, s ∈ U → T (F r s) = f r s)
    (s : Site) (hs : s ∈ U) (hd : ∀ r, partialsExist (F r) s) (i : Fin 2) :
    T (transformed l m a b F s i) =
      ∑ r, applyEntry (entries l m a b i r) (f r) s := by
  unfold transformed
  simp only [map_sum,map_smul,smul_eq_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hp (p : Fin 3) : T (jet (F r) s p) = partialOp p (f r) s := by
    rw [← mapJet T _ _ _ (hd r)]
    exact partialCongr hU hs (fun y hy => h r y hy) p
  simp_rw [hp]
  rw [Fin.sum_univ_three]
  rfl

private def column (σ lx lt l m a b : ℝ) (z : Site) (i j : Fin 2) (s : Site) : ℝ :=
  let k := se σ lx lt s z
  let c := (!![-a,b;-a,b] : Mat) j i
  if j=i then slope lx lt (branch l m i) c z s*k else c*k

private theorem firstColumn (σ lx lt l m a b : ℝ) (hx : lx ≠ 0) (ht : lt ≠ 0) (z s : Site)
    (i j : Fin 2) :
    (∑ r, applyEntry (entries l m a b j r) (fun s => if r=i then se σ lx lt s z else 0) s) =
      column σ lx lt l m a b z i j s := by
  have ⟨kx,kt⟩ := seJet σ lx lt s z hx ht
  fin_cases i <;> fin_cases j <;>
    simp [applyEntry,entries,Fin.sum_univ_two,column,branch,slope,dt,dx,kx.deriv,kt.deriv] <;> ring

private theorem secondColumn (σ lx lt l m a b : ℝ) (hx : lx ≠ 0) (ht : lt ≠ 0)
    (z s : Site) (i : Fin 2) :
    (∑ r, applyEntry (entries l m a b i r) (column σ lx lt l m a b z i r) s) =
      (slope lx lt (branch l m i) (branch (-a) b i) z s ^ 2 -
        1/lt^2 - (branch l m i)^2/lx^2 - a*b)*se σ lx lt s z := by
  have ⟨kx,kt⟩ := seJet σ lx lt s z hx ht
  have x u c : deriv (fun x => slope lx lt u c z (x,s.2) * se σ lx lt (x,s.2) z) s.1 =
      (-u/lx^2)*se σ lx lt s z + slope lx lt u c z s*(gx lx z s*se σ lx lt s z) :=
    ((slopeJet lx lt u c z s).1.mul kx).deriv
  have t u c : deriv (fun t => slope lx lt u c z (s.1,t) * se σ lx lt (s.1,t) z) s.2 =
      (-1/lt^2)*se σ lx lt s z + slope lx lt u c z s*(gt lt z s*se σ lx lt s z) :=
    ((slopeJet lx lt u c z s).2.mul kt).deriv
  fin_cases i <;>
    simp [Fin.sum_univ_two,applyEntry,entries,column,branch,dt,dx,x,t,
      deriv_const_mul_field,kx.deriv,kt.deriv] <;>
    unfold slope <;> ring

-- If variance vanishes, covariance against every square-integrable test variable is zero.
private theorem covZero {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X Y : RV μ) (hv : variance X μ = 0) : covariance X Y μ = 0 := by
  have he := (ofReal_variance (Lp.memLp X)).symm
  rw [hv,ENNReal.ofReal_zero] at he
  have hc := (evariance_eq_zero_iff (Lp.memLp X).aemeasurable).mp he
  rw [covariance]
  apply integral_eq_zero_of_ae
  filter_upwards [hc] with ω hω
  simp [hω]

theorem positiveVarianceOfDerivatives {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (σ lx lt l m a b : ℝ) (ha : 0 < σ^2) (hlx : 0 < lx) (hlt : 0 < lt)
    (U : Set Site) (hU : IsOpen U) (F : Fin 2 → Site → RV μ)
    (hK : ∀ r i s, s ∈ U → ∀ z ∈ U, covariance (F r s) (F i z) μ =
      if r=i then se σ lx lt s z else 0)
    (hF : ∀ s ∈ U, ∀ r, partialsExist (F r) s)
    (s : Site) (hs : s ∈ U) (i : Fin 2)
    (hZ : ∀ r, partialsExist (fun z => transformed l m a b F z r) s) :
    0 < variance (transformed (H := RV μ) l m a b (fun r z => transformed l m a b F z r) s i) μ := by
  let Z := fun r z => transformed l m a b F z r
  let Y := transformed l m a b Z s i
  by_contra! h
  have hv : variance Y μ = 0 := le_antisymm h (variance_nonneg _ _)
  have vanish (z : Site) (hz : z ∈ U) :
      (slope lx lt (branch l m i) (branch (-a) b i) z s)^2 -
      1/lt^2 - (branch l m i)^2/lx^2 - a*b = 0 := by
    let T := (covForm μ).flip (F i z)
    have base (r : Fin 2) (y : Site) (hy : y ∈ U) : T (F r y) =
        (if r=i then se σ lx lt y z else 0) := (covForm_apply μ _ _).trans (hK r i y hy z hz)
    have fst (r : Fin 2) (y : Site) (hy : y ∈ U) : T (Z r y) = column σ lx lt l m a b z i r y :=
      (transformedMap T l m a b F _ U hU base y hy (hF y hy) r).trans
        (firstColumn _ _ _ _ _ _ _ hlx.ne' hlt.ne' _ _ _ _)
    have hz' : T Y = 0 := (covForm_apply μ Y (F i z)).trans (covZero μ Y (F i z) hv)
    have e := (transformedMap T l m a b Z _ U hU fst s hs hZ i).trans
      (secondColumn _ _ _ _ _ _ _ hlx.ne' hlt.ne' _ _ _)
    have hk : 0 < se σ lx lt s z := mul_pos ha (Real.exp_pos _)
    exact (mul_eq_zero.mp (e.symm.trans hz')).resolve_right hk.ne'
  obtain ⟨d,hd,hball⟩ := Metric.mem_nhds_iff.mp (hU.mem_nhds hs)
  have plus : (s.1,s.2+d/2) ∈ U := hball (by
    simp [Metric.mem_ball,Prod.dist_eq,Real.dist_eq,abs_of_pos hd]; linarith)
  have minus : (s.1,s.2-d/2) ∈ U := hball (by
    simp [Metric.mem_ball,Prod.dist_eq,Real.dist_eq,abs_of_pos hd]; linarith)
  have mid := vanish s hs
  have high := vanish _ plus
  have low := vanish _ minus
  simp only [slope,gx,gt,sub_self,zero_div,mul_zero,add_zero] at mid high low
  have hne : d^2 / (2*lt^4) ≠ 0 := by positivity
  apply hne
  linear_combination high + low - 2*mid
end PEGP
