import PEGP.BodyRemarks
import PEGP.Pending

noncomputable section
namespace PEGP
open Asymptotics Filter
open scoped Topology

theorem eq29 (P : ℝ → ℝ) (r v : ℝ) (hP : ContDiffAt ℝ 2 P r) (_hp : 0 < deriv P r) :
    (fun d : ℝ × ℝ => speedTwo P (r+d.1) (v+d.2) -
      (v-r*deriv P r + d.2 - (deriv P r+r*deriv (deriv P) r)*d.1))
      =o[𝓝 0] (fun d : ℝ × ℝ => |d.1|) := by
  obtain ⟨u,hu,hpu⟩ := hP.contDiffOn (m := 2) le_rfl (by simp)
  obtain ⟨a,ha,hball⟩ := Metric.mem_nhds_iff.mp hu
  have hp := ((hpu.mono hball).deriv_of_isOpen Metric.isOpen_ball (m := 1) (by decide)).contDiffAt
    (Metric.ball_mem_nhds r ha)
  have hd := (hasDerivAt_id r).mul (hp.differentiableAt le_rfl).hasDerivAt
  have little := (hasDerivAt_iff_isLittleO_nhds_zero.mp hd).neg_left.comp_tendsto
    (continuous_fst.tendsto (0 : ℝ × ℝ))
  apply little.congr' _ _ |>.trans_isBigO (g := fun d : ℝ × ℝ => d.1) ?_
  · filter_upwards with d
    simp [speedTwo, Function.comp_apply, smul_eq_mul]
    ring
  · rfl
  · exact (isBigO_refl _ _).norm_right
end PEGP
