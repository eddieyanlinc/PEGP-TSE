import PEGP.MeanSquare

noncomputable section
namespace PEGP
open Filter Set
open scoped Topology RealInnerProductSpace

private theorem unitMVT {f df : ℝ → ℝ} (h : ∀ x, HasDerivAt f (df x) x) :
    ∃ t ∈ Ioo (0:ℝ) 1, f 1 - f 0 = df t := by
  obtain ⟨t,ht,e⟩ := exists_hasDerivAt_eq_slope f df zero_lt_one
    ((continuous_iff_continuousAt.mpr (fun x => (h x).continuousAt)).continuousOn)
    (fun x _ => h x)
  exact ⟨t,ht,by simpa using e.symm⟩

-- Scalar mixed divided differences evaluated at an intermediate point of the rectangle.
private theorem rectangleMVT (K Kx Kxy : ℝ → ℝ → ℝ)
    (h₁ : ∀ x y, HasDerivAt (fun a => K a y) (Kx x y) x)
    (h₂ : ∀ x y, HasDerivAt (Kx x) (Kxy x y) y) (r h k : ℝ) :
    ∃ u ∈ Ioo (0:ℝ) 1, ∃ v ∈ Ioo (0:ℝ) 1,
    K (r+h) (r+k) - K r (r+k) - K (r+h) r + K r r =
      h*k*Kxy (r+u*h) (r+v*k) := by
  have path (d t : ℝ) : HasDerivAt (fun a => r+a*d) d t := by
    simpa using ((hasDerivAt_id t).mul_const d).const_add r
  have d₁ (t : ℝ) := ((h₁ (r+t*h) (r+k)).comp t (path h t)).sub
    ((h₁ (r+t*h) r).comp t (path h t))
  obtain ⟨u,hu,eu⟩ := unitMVT d₁
  have d₂ (t : ℝ) := (h₂ (r+u*h) (r+t*k)).comp t (path k t)
  obtain ⟨v,hv,ev⟩ := unitMVT d₂
  refine ⟨u,hu,v,hv,?_⟩
  simp only [Pi.sub_apply,Function.comp_apply,zero_mul,one_mul,add_zero] at eu ev
  linear_combination eu + h*ev

/-- Differentiability in the Hilbert norm follows from a smooth local Gram kernel.
No pathwise derivative is used. -/
theorem gramCurveDifferentiable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] (F : ℝ → H) (r : ℝ) (K : ℝ × ℝ → ℝ) (hK : ContDiff ℝ 2 K)
    (U : Set ℝ) (hu : U ∈ 𝓝 r)
    (gram : ∀ a ∈ U, ∀ b ∈ U, inner ℝ (F a) (F b) = K (a,b)) :
    DifferentiableAt ℝ F r := by
  let Kx := fun p : ℝ × ℝ => fderiv ℝ K p (1,0)
  let Kxy := fun p : ℝ × ℝ => fderiv ℝ Kx p (0,1)
  have hx : ContDiff ℝ 1 Kx :=
    (hK.contDiff_fderiv_apply (by decide : (1:WithTop ℕ∞)+1 ≤ 2)).comp (contDiff_id.prodMk contDiff_const)
  have hxy : Continuous Kxy :=
    ((hx.contDiff_fderiv_apply (by decide : (0:WithTop ℕ∞)+1 ≤ 1)).comp
      (contDiff_id.prodMk contDiff_const)).continuous
  have d₁ (a b : ℝ) : HasDerivAt (fun x => K (x,b)) (Kx (a,b)) a :=
    ((hK.differentiable (by decide) (a,b)).hasFDerivAt).comp_hasDerivAt a
      ((hasDerivAt_id a).prodMk (hasDerivAt_const a b))
  have d₂ (a b : ℝ) : HasDerivAt (fun y => Kx (a,y)) (Kxy (a,b)) b :=
    ((hx.differentiable le_rfl (a,b)).hasFDerivAt).comp_hasDerivAt b
      ((hasDerivAt_const b a).prodMk (hasDerivAt_id b))
  let D := fun h : ℝ => h⁻¹ • (F (r+h)-F r)
  suffices hc : Cauchy (Filter.map D (𝓝[≠] 0)) by
    obtain ⟨v,hv⟩ := cauchy_map_iff_exists_tendsto.mp hc
    exact (hasDerivAt_iff_tendsto_slope_zero.mpr hv).differentiableAt
  apply Metric.cauchy_iff.mpr
  refine ⟨inferInstance,fun ε hε => ?_⟩
  let η := ε^2/8
  have hη : 0 < η := by dsimp [η]; positivity
  obtain ⟨b,hb,hcont⟩ := Metric.continuousAt_iff.mp (hxy.continuousAt (x := (r,r))) η hη
  obtain ⟨a,ha,hU⟩ := Metric.mem_nhds_iff.mp hu
  let δ := min a b
  let B := {h : ℝ | |h| < δ ∧ h ≠ 0}
  have hδ : 0 < δ := lt_min ha hb
  have hB : B ∈ 𝓝[≠] (0:ℝ) := by
    apply Filter.inter_mem (s := {h : ℝ | |h| < δ}) (t := {h : ℝ | h ≠ 0})
    · apply nhdsWithin_le_nhds
      simpa [Metric.ball,Real.dist_eq] using Metric.ball_mem_nhds (0:ℝ) hδ
    · exact self_mem_nhdsWithin
  have close (h k : ℝ) (hh : h ∈ B) (hk : k ∈ B) :
      |inner ℝ (D h) (D k) - Kxy (r,r)| < η := by
    have inside (d : ℝ) (hd : d ∈ B) : r+d ∈ U := hU (by
      simpa [Metric.mem_ball,Real.dist_eq] using hd.1.trans_le (min_le_left a b))
    obtain ⟨u,hu',v,hv',he⟩ := rectangleMVT (fun x y => K (x,y)) (fun x y => Kx (x,y))
      (fun x y => Kxy (x,y)) d₁ d₂ r h k
    have ip : inner ℝ (D h) (D k) = Kxy (r+u*h,r+v*k) := by
      simp only [D,real_inner_smul_left,real_inner_smul_right,inner_sub_left,inner_sub_right,
        gram _ (inside h hh) _ (inside k hk),gram r (mem_of_mem_nhds hu) _ (inside k hk),
        gram _ (inside h hh) r (mem_of_mem_nhds hu),gram r (mem_of_mem_nhds hu) r (mem_of_mem_nhds hu)]
      field_simp [hh.2,hk.2]
      rw [mul_comm u h,mul_comm v k] at he
      linear_combination he
    rw [ip]
    apply hcont
    simp only [Prod.dist_eq,Real.dist_eq,add_sub_cancel_left,max_lt_iff,abs_mul]
    exact ⟨(mul_le_of_le_one_left (abs_nonneg _) (by simpa [abs_of_pos hu'.1] using hu'.2.le)).trans_lt
      (hh.1.trans_le (min_le_right a b)),
      (mul_le_of_le_one_left (abs_nonneg _) (by simpa [abs_of_pos hv'.1] using hv'.2.le)).trans_lt
      (hk.1.trans_le (min_le_right a b))⟩
  refine ⟨D '' B, Filter.image_mem_map hB, ?_⟩
  rintro _ ⟨h,hh,rfl⟩ _ ⟨k,hk,rfl⟩
  have hh' := abs_lt.mp (close h h hh hh)
  have hk' := abs_lt.mp (close h k hh hk)
  have kk' := abs_lt.mp (close k k hk hk)
  rw [dist_eq_norm]
  have normEq := norm_sub_sq_real (D h) (D k)
  rw [← real_inner_self_eq_norm_sq (D h),← real_inner_self_eq_norm_sq (D k)] at normEq
  dsimp [η] at hh' hk' kk'
  have sq : ‖D h-D k‖^2 < ε^2 := by linarith [hh'.2,hk'.1,kk'.2,sq_pos_of_pos hε]
  by_contra! hle
  nlinarith [mul_self_le_mul_self hε.le hle]
end PEGP
