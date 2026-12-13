import PEGP.Regularization

noncomputable section
namespace PEGP
open Set Filter
open scoped Topology
private def coordX (X : Set Site) : C(X,ℝ) := ⟨fun s => s.val.1,continuous_fst.comp continuous_subtype_val⟩
private def coordT (X : Set Site) : C(X,ℝ) := ⟨fun s => s.val.2,continuous_snd.comp continuous_subtype_val⟩
private def wave (X : Set Site) [CompactSpace X] (lx lt : ℝ) (z : Site) : C(X,ℝ) :=
  NormedSpace.exp ℝ ((z.1/lx^2) • coordX X + (z.2/lt^2) • coordT X)
private theorem wave_apply (X : Set Site) [CompactSpace X] (lx lt : ℝ) (z : Site) (s : X) :
    wave X lx lt z s = Real.exp (z.1/lx^2*s.val.1 + z.2/lt^2*s.val.2) := by
  rw [Real.exp_eq_exp_ℝ]
  exact NormedSpace.map_exp ℝ (ContinuousMap.evalAlgHom ℝ ℝ s) (continuous_eval_const s) _
private def weight (X : Set Site) (lx lt : ℝ) : C(X,ℝ) :=
  ⟨fun s => Real.exp (-(s.val.1^2)/(2*lx^2) - s.val.2^2/(2*lt^2)),by fun_prop⟩
def sectionSE (X : Set Site) (σ lx lt : ℝ) (z : Site) : C(X,ℝ) :=
  ⟨fun s => se σ lx lt s z,by unfold se; fun_prop⟩
private theorem seFactor (X : Set Site) [CompactSpace X] (σ lx lt : ℝ) (z : Site) :
    sectionSE X σ lx lt z =
      (σ^2*Real.exp (-(z.1^2)/(2*lx^2)-z.2^2/(2*lt^2))) • (weight X lx lt * wave X lx lt z) := by
  ext s
  change se σ lx lt s z = _ * (weight X lx lt s * wave X lx lt z s)
  rw [wave_apply]
  simp only [se,weight,ContinuousMap.coe_mk]
  rw [mul_assoc,← Real.exp_add,← Real.exp_add]
  congr 2
  ring

/-- On a compact domain with nonempty interior the actual Gaussian sections
centered inside X span a dense subspace for the uniform norm. -/
theorem residualSectionsDense (X : Set Site) [CompactSpace X] (hi : (interior X).Nonempty)
    (σ lx lt : ℝ) (ha : 0 < σ^2) (hlx : 0 < lx) (hlt : 0 < lt) :
    Dense (Submodule.span ℝ (sectionSE X σ lx lt '' X) : Set C(X,ℝ)) := by
  let S := (Submodule.span ℝ (sectionSE X σ lx lt '' X)).topologicalClosure
  letI : IsClosed (S : Set C(X,ℝ)) := Submodule.isClosed_topologicalClosure _
  let Q : C(X,ℝ) →L[ℝ] (C(X,ℝ) ⧸ S) :=
    ⟨S.mkQ, S.isOpenQuotientMap_mkQ.continuous⟩
  let w := weight X lx lt
  let char := wave X lx lt
  have localMem (z : Site) (hz : z ∈ X) : w * char z ∈ S := by
    have h : sectionSE X σ lx lt z ∈ S := (Submodule.span ℝ (sectionSE X σ lx lt '' X)).le_topologicalClosure (Submodule.subset_span
      (show sectionSE X σ lx lt z ∈ sectionSE X σ lx lt '' X from ⟨z,hz,rfl⟩))
    rw [seFactor] at h
    let c := σ^2*Real.exp (-(z.1^2)/(2*lx^2)-z.2^2/(2*lt^2))
    have hpos : 0 < c := mul_pos ha (Real.exp_pos _)
    change c • (w*char z) ∈ S at h
    have h' := S.smul_mem c⁻¹ h
    simpa only [← smul_assoc,smul_eq_mul,inv_mul_cancel₀ hpos.ne',one_smul] using h'
  have van (z : Site) : Q (w*char z) = 0 := by
    let f := fun z : Site => Q (w * char z)
    have an : AnalyticOnNhd ℝ f univ := by
      intro z _
      dsimp only [f,char,wave]
      apply (ContinuousLinearMap.analyticAt (𝕜 := ℝ) (E := C(X,ℝ)) (F := C(X,ℝ) ⧸ S) Q _).comp'
      apply analyticAt_const.mul
      apply (NormedSpace.exp_analytic _).comp'
      simp only [div_eq_mul_inv]
      apply AnalyticAt.add
      · exact ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt z |>.mul analyticAt_const).smul analyticAt_const
      · exact ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt z |>.mul analyticAt_const).smul analyticAt_const
    obtain ⟨c,hc⟩ := hi
    have hloc : f =ᶠ[𝓝 c] 0 := by
      filter_upwards [mem_interior_iff_mem_nhds.mp hc] with z hz
      exact (Submodule.Quotient.mk_eq_zero S).mpr (localMem z hz)
    exact congrFun (an.eq_of_eventuallyEq analyticOnNhd_const hloc) z
  let M : Submonoid C(X,ℝ) := {
    carrier := range char
    one_mem' := ⟨0, by ext s; simp [char,wave_apply]⟩
    mul_mem' := by
      rintro f g ⟨a,rfl⟩ ⟨b,rfl⟩
      refine ⟨a+b,?_⟩
      ext s
      simp only [char,wave_apply,ContinuousMap.mul_apply,Prod.fst_add,Prod.snd_add,← Real.exp_add]
      congr 1
      ring }
  let A := Algebra.adjoin ℝ (M : Set C(X,ℝ))
  have sep : A.SeparatesPoints := by
    intro s t hst
    have pick (z : Site) : char z ∈ A := Algebra.subset_adjoin (show char z ∈ M from ⟨z,rfl⟩)
    by_cases hx : s.val.1 = t.val.1
    · have h : s.val.2 ≠ t.val.2 := fun e => hst (Subtype.ext (Prod.ext hx e))
      refine ⟨_,⟨_,pick (0,lt^2),rfl⟩,?_⟩
      simpa [char,wave_apply,hlt.ne'] using h
    · refine ⟨_,⟨_,pick (lx^2,0),rfl⟩,?_⟩
      simpa [char,wave_apply,hlx.ne'] using hx
  let B := S.comap (Algebra.lmul ℝ C(X,ℝ) w)
  have incl : A.toSubmodule ≤ B := by
    rw [show A.toSubmodule = _ from Algebra.adjoin_eq_span ℝ (M : Set C(X,ℝ)), M.closure_eq]
    apply Submodule.span_le.mpr
    rintro f ⟨z,rfl⟩
    exact (Submodule.Quotient.mk_eq_zero S).mp (van z)
  have closedB : IsClosed (B : Set C(X,ℝ)) :=
    (show IsClosed (S : Set C(X,ℝ)) from inferInstance).preimage (continuous_const.mul continuous_id)
  have allMem (f : C(X,ℝ)) : w*f ∈ S := by
    have hd := ContinuousMap.continuousMap_mem_subalgebra_closure_of_separatesPoints A sep f
    exact (closure_minimal (show (A : Set C(X,ℝ)) ⊆ B from incl) closedB) hd
  apply Submodule.dense_iff_topologicalClosure_eq_top.mpr
  apply top_unique
  intro f _
  let invw : C(X,ℝ) := ⟨fun s => (w s)⁻¹, w.continuous.inv₀ (fun s => (Real.exp_pos _).ne')⟩
  have hw : w * (invw*f) = f := by
    ext s
    change w s * ((w s)⁻¹ * f s) = f s
    exact mul_inv_cancel_left₀ (Real.exp_pos _).ne' _
  exact hw ▸ allMem (invw*f)
/-- The product of two scalar sup-norm spaces is C(X; ℝ²) with the max norm.
The two embeddings below are the residual kernel sections for each observed task. -/
theorem vectorResidualDense (X : Set Site) [CompactSpace X] (hi : (interior X).Nonempty)
    (σ lx lt : ℝ) (ha : 0 < σ^2) (hlx : 0 < lx) (hlt : 0 < lt)
    (S : Submodule ℝ (C(X,ℝ) × C(X,ℝ)))
    (h₁ : ∀ z ∈ X, (sectionSE X σ lx lt z,0) ∈ S)
    (h₂ : ∀ z ∈ X, (0,sectionSE X σ lx lt z) ∈ S) : Dense (S : Set (C(X,ℝ) × C(X,ℝ))) := by
  let T := Submodule.span ℝ (sectionSE X σ lx lt '' X)
  have left : T ≤ S.comap (LinearMap.inl ℝ _ _) := by
    apply Submodule.span_le.mpr
    rintro f ⟨z,hz,rfl⟩; exact h₁ z hz
  have right : T ≤ S.comap (LinearMap.inr ℝ _ _) := by
    apply Submodule.span_le.mpr
    rintro f ⟨z,hz,rfl⟩; exact h₂ z hz
  have hd := residualSectionsDense X hi σ lx lt ha hlx hlt
  apply (hd.prod hd).mono
  rintro ⟨f,g⟩ ⟨hf,hg⟩
  simpa using S.add_mem (show (f,0) ∈ S from left hf) (show (0,g) ∈ S from right hg)
/-- Continuous members of the feature space, identified with their two coordinates. -/
def continuousFeatures {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (X : Set Site) (φ : Fin 2 → Site → H) : Submodule ℝ (C(X,ℝ) × C(X,ℝ)) where
  carrier := {f | ∃ h : H, ∀ s : X, f.1 s = inner ℝ h (φ 0 s) ∧ f.2 s = inner ℝ h (φ 1 s)}
  zero_mem' := ⟨0,fun s => by simp⟩
  add_mem' := by
    rintro f g ⟨u,hu⟩ ⟨v,hv⟩
    refine ⟨u+v,fun s => ?_⟩
    simp [inner_add_left, (hu s).1,(hu s).2,(hv s).1,(hv s).2]
  smul_mem' := by
    rintro c f ⟨u,hu⟩
    refine ⟨c • u, fun s => ?_⟩
    simp [real_inner_smul_left,(hu s).1,(hu s).2]

theorem totalFeatureDense {H G : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [NormedAddCommGroup G] [InnerProductSpace ℝ G] (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G)
    (X : Set Site) [CompactSpace X] (hi : (interior X).Nonempty)
    (σ lx lt : ℝ) (ha : 0 < σ^2) (hlx : 0 < lx) (hlt : 0 < lt)
    (hK : ∀ z ∈ X, ∀ s ∈ X, ∀ i j, inner ℝ (ψ i z) (ψ j s) =
      if i=j then se σ lx lt s z else 0) :
    Dense (continuousFeatures X (sumFeature φ ψ) : Set (C(X,ℝ) × C(X,ℝ))) := by
  apply vectorResidualDense X hi σ lx lt ha hlx hlt
  · intro z hz
    refine ⟨WithLp.toLp 2 (0,ψ 0 z), fun s => ?_⟩
    simp [sumFeature,sectionSE, WithLp.prod_inner_apply,hK z hz s s.property]
  · intro z hz
    refine ⟨WithLp.toLp 2 (0,ψ 1 z), fun s => ?_⟩
    simp [sumFeature,sectionSE, WithLp.prod_inner_apply,hK z hz s s.property]
end PEGP
