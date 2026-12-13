import PEGP.Physics

noncomputable section
namespace PEGP
open Asymptotics Filter Set
open scoped Topology
/-- Scalar local Taylor bound, with the second-order coefficient absorbed into C. -/
theorem localQuadratic {f : ℝ → ℝ} {x : ℝ} (h : ContDiffAt ℝ 2 f x) :
    ∃ C ≥ 0, ∀ᶠ y in 𝓝 x, |f y - f x - deriv f x * (y-x)| ≤ C * (y-x)^2 := by
  obtain ⟨u, hu, hfu⟩ := h.contDiffOn le_rfl (by simp)
  obtain ⟨r, hr, hsub⟩ := Metric.mem_nhds_iff.mp hu
  let B := Metric.ball x r
  have hx : x ∈ B := Metric.mem_ball_self hr
  have hb : B ∈ 𝓝 x := Metric.ball_mem_nhds x hr
  have ht := taylor_isLittleO (convex_ball x r) hx (hfu.mono hsub)
  rw [nhdsWithin_eq_nhds.mpr hb] at ht
  have bound := ht.bound (show (0:ℝ) < 1 by norm_num)
  let c := (2:ℝ)⁻¹ * iteratedDerivWithin 2 f B x
  refine ⟨1 + |c|, by positivity, ?_⟩
  filter_upwards [bound] with y hy
  have htay : taylorWithinEval f 2 B x y =
      f x + deriv f x * (y-x) + c*(y-x)^2 := by
    simp [show 2 = 1+1 by rfl, taylorWithinEval_succ, taylor_within_zero_eval, c,
      iteratedDerivWithin_one, derivWithin_of_mem_nhds hb, smul_eq_mul]
    <;> ring
  rw [htay] at hy
  simp only [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (y-x)), one_mul] at hy
  calc
    _ = |(f y - (f x + deriv f x*(y-x) + c*(y-x)^2)) + c*(y-x)^2| := by congr 1; ring
    _ ≤ _ := abs_add_le _ _
    _ ≤ (1+|c|)*(y-x)^2 := by rw [abs_mul, abs_of_nonneg (sq_nonneg (y-x))]; linarith

theorem eq14 {V : ℝ → ℝ} {r₀ : ℝ} (hV : ContDiffAt ℝ 2 V r₀) :
    ∃ C ≥ 0, ∀ᶠ r in 𝓝 r₀, ∀ dv : ℝ,
    |(V r - (V r₀+dv)) - (deriv V r₀*(r-r₀)-dv)| ≤ C*(r-r₀)^2 := by
  obtain ⟨C,hC,h⟩ := localQuadratic hV
  refine ⟨C,hC,?_⟩
  filter_upwards [h] with r hr dv
  convert hr using 2 <;> ring

theorem eq19 {V P : ℝ → ℝ} {r₀ τ : ℝ} (hV : ContDiffAt ℝ 2 V r₀)
    (hp : deriv P r₀ ≠ 0) (ht : 0 < τ) :
    ∃ C ≥ 0, ∀ᶠ r in 𝓝 r₀, ∀ dv : ℝ,
    |source V r (V r₀+dv) τ -
      (1/τ)*(alpha V P r₀*(dv+deriv P r₀*(r-r₀))-beta (alpha V P r₀)*dv)| ≤ C*(r-r₀)^2 := by
  obtain ⟨C,hC,h⟩ := eq14 hV
  refine ⟨C/τ, by positivity, ?_⟩
  filter_upwards [h] with r hr dv
  have e : source V r (V r₀+dv) τ -
      (1/τ)*(alpha V P r₀*(dv+deriv P r₀*(r-r₀))-beta (alpha V P r₀)*dv) =
      ((V r - (V r₀+dv)) - (deriv V r₀*(r-r₀)-dv))/τ := by
    unfold source alpha beta
    field_simp
    <;> ring
  rw [e,abs_div,abs_of_pos ht]
  convert div_le_div_of_nonneg_right (hr dv) ht.le using 1 <;> ring

theorem eq35 {r v : ℝ → ℝ} (hv : DifferentiableAt ℝ v 0) :
    (fun e => speedOne (r e) (v e) - speedOne (r 0) (v 0)) =O[𝓝 0] (fun e : ℝ => e) := by
  simpa [speedOne] using hv.hasDerivAt.isBigO_sub

-- In branch one, the error of freezing is exactly δv times the spatial perturbation derivative.
theorem advRemainder (v₀ w₀ : ℝ) (dv w : Field) (s : Site) :
    adv (v₀+dv s) (fun z => w₀ + w z) s =
    adv v₀ w s + dv s * dx w s := by
  simp [adv, dx, dt, deriv_const_add]
  ring
theorem eq32 (v₀ w₀ : ℝ) (dv w : Field) (s : Site) :
    adv (v₀+dv s) (fun z => w₀+w z) s - adv v₀ w s = dv s * dx w s := by
  rw [advRemainder]; ring
theorem eq33 (v₀ w₀ ε : ℝ) (dv w : Field) (s : Site)
    (hv : |dv s| ≤ ε) (hw : |dx w s| ≤ ε) :
    |adv (v₀+dv s) (fun z => w₀+w z) s - adv v₀ w s| ≤ ε^2 := by
  rw [eq32,abs_mul,pow_two]
  exact mul_le_mul hv hw (abs_nonneg _) ((abs_nonneg _).trans hv)
end PEGP
