import PEGP.Remainder

noncomputable section
namespace PEGP
/-- Both components of the differential of the original residual at equilibrium. -/
theorem firstVariation {P V : ℝ → ℝ} {r τ : ℝ} (hP : ContDiffAt ℝ 2 P r) (hV : ContDiffAt ℝ 2 V r)
    (hp : 0 < deriv P r) (W : State) (s : Site) (i : Fin 2) :
    HasDerivAt (fun e : ℝ => nonlinear P (pressureChart hP hp).symm V τ
      (fun z => equilibrium P V r + e • W z) s i) (linearAt P V r τ W s i) 0 := by
  let p := pressureChart hP hp
  let z := fun e : ℝ => P r + e*(W s 0-W s 1)
  let v := fun e : ℝ => V r + e*W s 1
  have hm : r ∈ p.source := hP.mem_toOpenPartialHomeomorph_source _ _
  have hg : p.symm (z 0) = r := by simpa [z] using p.left_inv hm
  have hdp : HasDerivAt p (deriv P r) (p.symm (z 0)) := by
    rw [hg]; exact (hP.differentiableAt (by decide)).hasDerivAt
  have ht : z 0 ∈ p.target := by simpa [z] using p.map_source hm
  have hz : HasDerivAt z (W s 0-W s 1) 0 := by
    simpa [z] using ((hasDerivAt_id (0:ℝ)).mul_const (W s 0-W s 1)).const_add (P r)
  have hr := (p.hasDerivAt_symm ht hp.ne' hdp).comp 0 hz
  have hv : HasDerivAt v (W s 1) 0 := by
    simpa [v] using ((hasDerivAt_id (0:ℝ)).mul_const (W s 1)).const_add (V r)
  have hV' : HasDerivAt V (deriv V r) (p.symm (z 0)) := by
    rw [hg]; exact (hV.differentiableAt (by decide)).hasDerivAt
  have hsource := (((hV'.comp 0 hr).sub hv).div_const τ)
  obtain ⟨u,hu,hPu⟩ := hP.contDiffOn (m := 2) le_rfl (by simp)
  obtain ⟨d,hd,hsub⟩ := Metric.mem_nhds_iff.mp hu
  have hPd : DifferentiableAt ℝ (deriv P) (p.symm (z 0)) := by
    rw [hg]
    exact (((hPu.mono hsub).deriv_of_isOpen Metric.isOpen_ball (m := 1) (by decide)).contDiffAt
      (Metric.ball_mem_nhds r hd)).differentiableAt le_rfl
  let l := fun e => branch (v e) (speedTwo P (p.symm (z e)) (v e)) i
  have hl : DifferentiableAt ℝ l 0 := by
    fin_cases i
    · exact hv.differentiableAt
    · have hd : DifferentiableAt ℝ (deriv P ∘ (p.symm ∘ z)) 0 := hPd.comp 0 hr.differentiableAt
      exact hv.differentiableAt.sub (hr.differentiableAt.mul hd)
  let tx := dt (fun z => W z i) s
  let xx := dx (fun z => W z i) s
  have h := (((hasDerivAt_id (0:ℝ)).mul_const tx).add
    (hl.hasDerivAt.mul ((hasDerivAt_id (0:ℝ)).mul_const xx))).sub hsource
  convert h using 1
  · funext e
    have ze : (equilibrium P V r + e • W s) 0 - (equilibrium P V r + e • W s) 1 = z e := by
      simp [equilibrium,z,Matrix.vecHead,Matrix.vecTail]; ring
    simp only [nonlinear, ze, source, l, Function.comp_apply,tx,xx, Pi.add_apply,Pi.smul_apply,
      smul_eq_mul,dt,dx,deriv_const_add,deriv_const_mul_field,id_eq]
    change equilibrium P V r 0 + e*W s 0 - (equilibrium P V r 1 + e*W s 1) = z e at ze
    rw [ze]
    rfl
  · have hl₀ : l 0 = branch (V r) (speedTwo P r (V r)) i := by simp [l,v,hg]
    fin_cases i <;> simp [linearAt,operator,speeds,coupling,alpha,beta,hl₀,tx,xx,branch,
      dotProduct,Fin.sum_univ_two,Matrix.vecHead,Matrix.vecTail] <;> ring

theorem eq36 {P V : ℝ → ℝ} {r τ : ℝ} (hP : ContDiffAt ℝ 2 P r) (hV : ContDiffAt ℝ 2 V r)
    (hp : 0 < deriv P r) (W : State) (s : Site) :
    (∀ i, deriv (fun e : ℝ => nonlinear P (pressureChart hP hp).symm V τ
      (fun z => equilibrium P V r + e • W z) s i) 0 = 0) ↔
    (adv (V r) (fun z => W z 0) s = (1/τ)*(alpha V P r*W s 0 - beta (alpha V P r)*W s 1) ∧
    adv (speedTwo P r (V r)) (fun z => W z 1) s = (1/τ)*(alpha V P r*W s 0 - beta (alpha V P r)*W s 1)) := by
  simp_rw [(firstVariation hP hV hp W s _).deriv]
  exact (show (∀ i, linearAt P V r τ W s i = 0) ↔ linearAt P V r τ W s = 0 from
    ⟨fun h => funext h,fun h i => congrFun h i⟩).trans (eq40 ..)
end PEGP
