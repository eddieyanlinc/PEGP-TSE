import PEGP.MeanSquareExistence
import PEGP.Constraint

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Set
open scoped ContDiff Topology

private theorem seSmooth (σ lx lt : ℝ) : ContDiff ℝ ∞ (fun p : Site × Site => se σ lx lt p.1 p.2) := by
  unfold se
  fun_prop

private theorem smoothRight {k : ScalarKernel} (hk : ContDiff ℝ ∞ (fun p : Site × Site => k p.1 p.2))
    (j : Fin 3) : ContDiff ℝ ∞ (fun p : Site × Site => partialOp j (k p.1) p.2) := by
  have dir (d : Site × Site) : ContDiff ℝ ∞ (fun p => fderiv ℝ (fun q : Site × Site => k q.1 q.2) p d) :=
    (hk.contDiff_fderiv_apply (by simp)).comp (contDiff_id.prodMk contDiff_const)
  have hd (p : Site × Site) := (hk.differentiable (by simp) p).hasFDerivAt
  fin_cases j
  · exact hk
  · convert dir (0,(0,1)) using 1
    funext p
    have path : HasDerivAt (fun t : ℝ => (p.1,(p.2.1,t))) (0,(0,1)) p.2.2 :=
      (hasDerivAt_const p.2.2 p.1).prodMk ((hasDerivAt_const p.2.2 p.2.1).prodMk (hasDerivAt_id _))
    exact ((hd p).comp_hasDerivAt p.2.2 path).deriv
  · convert dir (0,(1,0)) using 1
    funext p
    have path : HasDerivAt (fun x : ℝ => (p.1,(x,p.2.2))) (0,(1,0)) p.2.1 :=
      (hasDerivAt_const p.2.1 p.1).prodMk ((hasDerivAt_id _).prodMk (hasDerivAt_const p.2.1 p.2.2))
    exact ((hd p).comp_hasDerivAt p.2.1 path).deriv

private theorem mixedSmooth {k : ScalarKernel} (hk : ContDiff ℝ ∞ (fun p : Site × Site => k p.1 p.2))
    (i j : Fin 3) : ContDiff ℝ ∞ (fun p : Site × Site => mixed k p.1 p.2 i j) := by
  have hr := smoothRight hk j
  let kr := fun z s => partialOp j (k s) z
  have hs : ContDiff ℝ ∞ (fun p : Site × Site => kr p.1 p.2) :=
    hr.comp (contDiff_snd.prodMk contDiff_fst)
  exact (smoothRight hs i).comp (contDiff_snd.prodMk contDiff_fst)

private theorem structuredSmooth (l m a b σ lx lt : ℝ) (i j : Fin 2) :
    ContDiff ℝ ∞ (fun p : Site × Site => structured l m a b (se σ lx lt) p.1 p.2 i j) := by
  unfold structured
  repeat apply ContDiff.sum; intro _ _
  exact contDiff_const.mul (mixedSmooth (seSmooth σ lx lt) _ _)

private theorem fieldPartials {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (F : Site → H) (K : ScalarKernel) (hK : ContDiff ℝ ∞ (fun p : Site × Site => K p.1 p.2))
    (U : Set Site) (hu : IsOpen U) (hg : ∀ s ∈ U, ∀ z ∈ U, inner ℝ (F s) (F z) = K s z)
    (s : Site) (hs : s ∈ U) : partialsExist F s := by
  have along (f : ℝ → Site) (hf : ContDiff ℝ ∞ f) (r : ℝ) (hr : f r ∈ U) :
      DifferentiableAt ℝ (F ∘ f) r := by
    apply gramCurveDifferentiable _ _ (fun p => K (f p.1) (f p.2))
      (contDiff_infty.mp (hK.comp ((hf.comp contDiff_fst).prodMk (hf.comp contDiff_snd))) 2)
      (f ⁻¹' U) ((hu.preimage hf.continuous).mem_nhds hr)
    exact fun _ hx _ hy => hg _ hx _ hy
  exact ⟨along (fun t => (s.1,t)) (contDiff_const.prodMk contDiff_id) s.2 hs,
    along (fun x => (x,s.2)) (contDiff_id.prodMk contDiff_const) s.1 hs⟩

/-- For a feature realization of a diagonal SE kernel, differentiability of
the representing vectors follows from the Gram function on the open domain. -/
theorem seFeaturePartials {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (φ : Fin 2 → Site → H) (σ lx lt : ℝ) (U : Set Site) (hu : IsOpen U)
    (h : ∀ i s, s ∈ U → ∀ z ∈ U, inner ℝ (φ i s) (φ i z) = se σ lx lt s z)
    (s : Site) (hs : s ∈ U) (i : Fin 2) : partialsExist (φ i) s :=
  fieldPartials _ _ (seSmooth σ lx lt) U hu (h i) s hs

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
private theorem centeredCov (F G : RV μ) (h : (∫ w, F w ∂μ) = 0) :
    inner ℝ F G = covariance F G μ := by
  rw [covariance_eq_sub (Lp.memLp F) (Lp.memLp G),h,zero_mul,sub_zero,L2.inner_def]
  exact integral_congr_ae (Filter.Eventually.of_forall (fun w => mul_comm (G w) (F w)))

variable (l m a b σ lx lt : ℝ) (U : Set Site) (hu : IsOpen U) (F : Fin 2 → Site → RV μ)
    (h0 : ∀ i s, s ∈ U → (∫ w, (F i s) w ∂μ) = 0)
    (hK : ∀ i j s, s ∈ U → ∀ z ∈ U, covariance (F i s) (F j z) μ =
      if i=j then se σ lx lt s z else 0)
include h0 hK hu
theorem seProcessPartials (s : Site) (hs : s ∈ U) (i : Fin 2) : partialsExist (F i) s := by
  apply fieldPartials _ _ (seSmooth σ lx lt) U hu _ _ hs
  intro t ht z hz
  rw [centeredCov μ _ _ (h0 i t ht),hK _ _ _ ht _ hz,if_pos rfl]

theorem eq48 (s z : Site) (hs : s ∈ U) (hz : z ∈ U) (i j : Fin 2) :
    covariance (transformed (H := RV μ) l m a b F s i) (transformed (H := RV μ) l m a b F z j) μ =
      structured l m a b (se σ lx lt) s z i j :=
  covarianceOfDerivatives μ l m a b F _ U hu hK s z hs hz
    (seProcessPartials μ σ lx lt U hu F h0 hK s hs) (seProcessPartials μ σ lx lt U hu F h0 hK z hz) i j

theorem eq57 (ha : 0 < σ^2) (hlx : 0 < lx) (hlt : 0 < lt) (s : Site) (hs : s ∈ U) (i : Fin 2) :
    0 < variance (transformed (H := RV μ) l m a b (fun r z => transformed l m a b F z r) s i) μ := by
  let Z := fun r z => transformed l m a b F z r
  have hF := seProcessPartials μ σ lx lt U hu F h0 hK
  have hZ0 (r : Fin 2) (t : Site) (ht : t ∈ U) : (∫ w, (Z r t) w ∂μ) = 0 := by
    rw [← expectationL_apply]
    have base : ∀ r t, t ∈ U → expectationL μ (F r t) = (fun _ _ => (0:ℝ)) r t :=
      fun r t ht => (expectationL_apply μ _).trans (h0 r t ht)
    rw [show expectationL μ (Z r t) = _ from transformedMap _ l m a b F _ U hu base t ht (hF t ht) r]
    simp [applyEntry,dx,dt]
  apply positiveVarianceOfDerivatives μ _ _ _ _ _ _ _ ha hlx hlt U hu F hK hF s hs i
  intro j
  apply fieldPartials (Z j) (fun y z => structured l m a b (se σ lx lt) y z j j) (structuredSmooth l m a b σ lx lt j j) U hu _ _ hs
  intro y hy z hz
  exact (centeredCov μ _ _ (hZ0 j y hy)).trans (eq48 μ l m a b σ lx lt U hu F h0 hK y z hy hz j j)
end PEGP
