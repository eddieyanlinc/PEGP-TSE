import PEGP.Linearization

noncomputable section
namespace PEGP
open Filter Set Asymptotics
open scoped Topology

def pressureChart {P : ℝ → ℝ} {r : ℝ} (hP : ContDiffAt ℝ 2 P r) (hp : 0 < deriv P r) :=
  hP.toOpenPartialHomeomorph P
    ((hP.differentiableAt (by decide)).hasDerivAt.hasFDerivAt_equiv hp.ne') (by decide)
def equilibrium (P V : ℝ → ℝ) (r : ℝ) : Vec := ![V r + P r, V r]
def branch (l₁ l₂ : ℝ) (i : Fin 2) := (![l₁,l₂] : Vec) i
def nonlinear (P Pinv V : ℝ → ℝ) (τ : ℝ) (w : State) : State := fun s i =>
  let v := w s 1
  let r := Pinv (w s 0 - v)
  dt (fun z => w z i) s + branch v (speedTwo P r v) i * dx (fun z => w z i) s - source V r v τ
def linearAt (P V : ℝ → ℝ) (r τ : ℝ) :=
  operator (V r) (speedTwo P r (V r)) (alpha V P r) (beta (alpha V P r)) τ

private theorem linearComponent (l₁ l₂ α β τ : ℝ) (W : State) (s : Site) (i : Fin 2) :
    operator l₁ l₂ α β τ W s i = dt (fun z => W z i) s +
    branch l₁ l₂ i * dx (fun z => W z i) s - (α*W s 0-β*W s 1)/τ := by
  fin_cases i <;> simp [operator,branch,speeds,coupling,Matrix.vecHead,Matrix.vecTail,
    dotProduct,Fin.sum_univ_two] <;> ring

/-- The bound holds uniformly for all sites of X and both coordinates. -/
theorem eq58 {P V : ℝ → ℝ} {r τ : ℝ} (hP : ContDiffAt ℝ 2 P r) (hV : ContDiffAt ℝ 2 V r)
    (hp : 0 < deriv P r) (ht : 0 < τ) (X : Set Site) :
    ∃ C ≥ 0, ∃ δ > 0, ∀ ε : ℝ, 0 ≤ ε → ε < δ → ∀ W : State,
    (∀ s ∈ X, ∀ i, |W s i| ≤ ε) → (∀ s ∈ X, ∀ i, |dx (fun z => W z i) s| ≤ ε) →
    ∃ R : State, nonlinear P (pressureChart hP hp).symm V τ (fun s => equilibrium P V r + W s) =
      linearAt P V r τ W + R ∧ ∀ s ∈ X, ∀ i, |R s i| ≤ C*ε^2 := by
  let p := pressureChart hP hp
  let z₀ := P r
  have hm : r ∈ p.source := hP.mem_toOpenPartialHomeomorph_source _ _
  have hm' : z₀ ∈ p.target := p.map_source hm
  have hinv : p.symm z₀ = r := p.left_inv hm
  have hdp : HasDerivAt p (deriv P r) (p.symm z₀) := by
    rw [hinv]; exact (hP.differentiableAt (by decide)).hasDerivAt
  have hgi := p.hasDerivAt_symm hm' hp.ne' hdp
  have hg : ContDiffAt ℝ 2 p.symm z₀ :=
    p.contDiffAt_symm_deriv hp.ne' hm' hdp (by rw [hinv]; exact hP)
  let ψ := V ∘ p.symm
  let H := fun z => p.symm z * deriv P (p.symm z)
  have hψ : ContDiffAt ℝ 2 ψ z₀ := (hinv ▸ hV : ContDiffAt ℝ 2 V (p.symm z₀)).comp _ hg
  have hψ₀ : ψ z₀ = V r := by simp [ψ,hinv]
  have hψ' : deriv ψ z₀ = alpha V P r := by
    have hdV : HasDerivAt V (deriv V r) (p.symm z₀) := by
      rw [hinv]; exact (hV.differentiableAt (by decide)).hasDerivAt
    simpa [ψ, alpha, div_eq_mul_inv] using (hdV.comp z₀ hgi).deriv
  have hderivP : DifferentiableAt ℝ (deriv P) r := by
    have h := hP.contDiffOn (m := 2) le_rfl (by simp)
    obtain ⟨u,hu,hpu⟩ := h
    obtain ⟨d,hd,hs⟩ := Metric.mem_nhds_iff.mp hu
    have hpball := hpu.mono hs
    have hdOn := hpball.deriv_of_isOpen Metric.isOpen_ball (m := 1) (by decide)
    exact (hdOn.contDiffAt (Metric.ball_mem_nhds r hd)).differentiableAt le_rfl
  have hH : DifferentiableAt ℝ H z₀ :=
    hgi.differentiableAt.mul ((hinv ▸ hderivP : DifferentiableAt ℝ (deriv P) (p.symm z₀)).comp _ hgi.differentiableAt)
  obtain ⟨K,hK,hquad⟩ := localQuadratic hψ
  obtain ⟨L,hL,hLip⟩ := hH.hasDerivAt.isBigO_sub.exists_nonneg
  have near : ∀ᶠ z in 𝓝 z₀, |ψ z - V r - alpha V P r*(z-z₀)| ≤ K*(z-z₀)^2 ∧
      |H z - H z₀| ≤ L*|z-z₀| := by
    filter_upwards [hquad,hLip.bound] with z hz h
    exact ⟨by simpa [hψ₀,hψ'] using hz, h⟩
  obtain ⟨d,hd,hd'⟩ := Metric.mem_nhds_iff.mp near
  refine ⟨(1+2*L)+4*K/τ, by positivity, d/2, by positivity, ?_⟩
  intro ε hε he W hW hx
  let w := fun s => equilibrium P V r + W s
  let N := nonlinear P p.symm V τ w
  let lin := linearAt P V r τ W
  refine ⟨N-lin, by change N = lin + (N-lin); abel, ?_⟩
  intro s hs i
  let z := w s 0 - w s 1
  have dz : z-z₀ = W s 0 - W s 1 := by simp [z,w,equilibrium,z₀,Matrix.vecHead,Matrix.vecTail]; ring
  have hdz : |z-z₀| ≤ 2*ε := by
    rw [dz]; calc
      _ ≤ |W s 0| + |W s 1| := abs_sub _ _
      _ ≤ 2*ε := by linarith [hW s hs 0,hW s hs 1]
  have hzball : z ∈ Metric.ball z₀ d := by rw [Metric.mem_ball,Real.dist_eq]; linarith
  obtain ⟨hsr,hsp⟩ := hd' hzball
  let dl := branch (w s 1) (speedTwo P (p.symm z) (w s 1)) i -
    branch (V r) (speedTwo P r (V r)) i
  have hdl : |dl| ≤ (1+2*L)*ε := by
    fin_cases i
    · simp [dl,branch,w,equilibrium,Matrix.vecHead,Matrix.vecTail]
      nlinarith [hW s hs 1,mul_nonneg hL hε]
    · have e : branch (w s 1) (speedTwo P (p.symm z) (w s 1)) 1 -
          branch (V r) (speedTwo P r (V r)) 1 = W s 1 - (H z-H z₀) := by
        simp [branch,speedTwo,w,equilibrium,H,hinv,Matrix.vecHead,Matrix.vecTail]; ring
      change |branch _ _ 1 - branch _ _ 1| ≤ _
      rw [e]
      calc
        _ ≤ |W s 1| + |H z-H z₀| := abs_sub _ _
        _ ≤ _ := by nlinarith [hW s hs 1,mul_le_mul_of_nonneg_left hdz hL]
  have exactR : (N-lin) s i = dl*dx (fun z => W z i) s - (ψ z-V r-alpha V P r*(z-z₀))/τ := by
    change nonlinear P p.symm V τ w s i - linearAt P V r τ W s i = _
    unfold linearAt
    rw [linearComponent]
    simp only [nonlinear, source, dl, w, Pi.add_apply, dt, dx, deriv_const_add]
    rw [dz]
    simp [w,equilibrium,ψ,z,beta,Matrix.vecHead,Matrix.vecTail]
    ring
  rw [exactR]
  calc
    _ ≤ |dl*dx (fun z => W z i) s| + |(ψ z-V r-alpha V P r*(z-z₀))/τ| := abs_sub _ _
    _ ≤ ((1+2*L)*ε)*ε + (K*(2*ε)^2)/τ := by
      rw [abs_mul,abs_div,abs_of_pos ht]
      apply add_le_add (mul_le_mul hdl (hx s hs i) (abs_nonneg _) (by positivity))
      apply div_le_div_of_nonneg_right _ ht.le
      apply hsr.trans (mul_le_mul_of_nonneg_left _ hK)
      nlinarith [sq_abs (z-z₀), mul_self_le_mul_self (abs_nonneg (z-z₀)) hdz]
    _ = _ := by ring
/-- Corollary 3.1, with the PDE and the nonvanishing remainder restricted to X. -/
theorem eq59 {P V : ℝ → ℝ} {r τ : ℝ} {Pinv : ℝ → ℝ} {W R : State} (X : Set Site)
    (decomp : ∀ s ∈ X, nonlinear P Pinv V τ (fun z => equilibrium P V r + W z) s =
      linearAt P V r τ W s + R s)
    (sol : ∀ s ∈ X, nonlinear P Pinv V τ (fun z => equilibrium P V r + W z) s = 0) :
    (∀ s ∈ X, linearAt P V r τ W s = -R s) ∧
    ((∃ s ∈ X, R s ≠ 0) → ∀ μ, (∀ s ∈ X, linearAt P V r τ μ s = 0) → W ≠ μ) := by
  have h s (hs : s ∈ X) := eq_neg_of_add_eq_zero_left ((decomp s hs).symm.trans (sol s hs))
  refine ⟨h, ?_⟩
  rintro ⟨s,hs,hn⟩ μ hm rfl
  exact hn (neg_eq_zero.mp ((h s hs).symm.trans (hm s hs)))
end PEGP
