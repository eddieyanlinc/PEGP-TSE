import PEGP.Physics

noncomputable section
namespace PEGP
open Filter Set
open scoped Topology

theorem relaxationLimit (V : ℝ → ℝ) (ρ v : ℝ) :
    Tendsto (source V ρ v) atTop (𝓝 0) := by
  simpa [source,div_eq_mul_inv] using
    (tendsto_inv_atTop_zero.const_mul (V ρ-v) : Tendsto _ atTop _)

theorem derivativeAlongCharacteristic (w : Field) (x : ℝ → ℝ) (speed t : ℝ)
    (hx : HasDerivAt x speed t) (hw : DifferentiableAt ℝ w (x t,t)) :
    HasDerivAt (fun u => w (x u,u)) (dt w (x t,t) + speed * dx w (x t,t)) t := by
  let D := fderiv ℝ w (x t,t)
  have ht : dt w (x t,t) = D (0,1) :=
    (hw.hasFDerivAt.comp_hasDerivAt t ((hasDerivAt_const t (x t)).prodMk (hasDerivAt_id t))).deriv
  have hs : dx w (x t,t) = D (1,0) :=
    (hw.hasFDerivAt.comp_hasDerivAt (x t) ((hasDerivAt_id (x t)).prodMk (hasDerivAt_const (x t) t))).deriv
  rw [ht,hs, ← smul_eq_mul, ← D.map_smul, ← map_add]
  simpa [D] using (hw.hasFDerivAt.comp_hasDerivAt (f := fun a => (x a,a)) t (hx.prodMk (hasDerivAt_id t)))

theorem characteristicConstant (w speed : Field) (x : ℝ → ℝ) (I : Set ℝ)
    (hI : IsOpen I) (hc : IsPreconnected I)
    (hx : ∀ t ∈ I, HasDerivAt x (speed (x t,t)) t)
    (hw : ∀ t ∈ I, DifferentiableAt ℝ w (x t,t))
    (transport : ∀ t ∈ I, dt w (x t,t) + speed (x t,t) * dx w (x t,t) = 0)
    (t u : ℝ) (ht : t ∈ I) (hu : u ∈ I) : w (x t,t) = w (x u,u) := by
  have h (s : ℝ) (hs : s ∈ I) : HasDerivAt (fun a => w (x a,a)) 0 s :=
    transport s hs ▸ derivativeAlongCharacteristic w x _ s (hx s hs) (hw s hs)
  exact hI.is_const_of_deriv_eq_zero hc (fun s hs => (h s hs).differentiableAt.differentiableWithinAt)
    (fun {s} hs => (h s hs).deriv) ht hu

theorem branchTwoSlope {P : ℝ → ℝ} {ρ v : ℝ → ℝ} {dr dv : ℝ}
    (hρ : HasDerivAt ρ dr 0) (hv : HasDerivAt v dv 0) (hp : DifferentiableAt ℝ (deriv P) (ρ 0)) :
    HasDerivAt (fun e => speedTwo P (ρ e) (v e))
      (dv - (deriv P (ρ 0) + ρ 0 * deriv (deriv P) (ρ 0)) * dr) 0 := by
  convert hv.sub (hρ.mul (hp.hasDerivAt.comp 0 hρ)) using 1
  simp only [Function.comp_apply]
  ring

def alignedShare {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] (μ component : H) :=
  inner ℝ μ component / ‖μ‖^2

def energyShare {H : Type*} [NormedAddCommGroup H] (μ component : H) := ‖component‖^2 / ‖μ‖^2

theorem alignedSharesSum {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (phys residual : H) (h : phys+residual ≠ 0) :
    alignedShare (phys+residual) phys + alignedShare (phys+residual) residual = 1 := by
  rw [alignedShare,alignedShare, ← add_div, ← inner_add_right, real_inner_self_eq_norm_sq]
  exact div_self (pow_ne_zero _ (norm_ne_zero_iff.mpr h))


-- Identify Hilbert weights giving the same section evaluations. The closed span
-- is the canonical feature realization, with the ambient Hilbert norm.
theorem featureProjectionCriterion {A H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] [CompleteSpace H] (φ : A → H) (h g : H) :
    let M := (Submodule.span ℝ (Set.range φ)).topologicalClosure
    letI : CompleteSpace M := (Submodule.isClosed_topologicalClosure _).completeSpace_coe
    (∀ a, inner ℝ h (φ a) = inner ℝ g (φ a)) ↔ M.orthogonalProjection h = M.orthogonalProjection g := by
  intro M
  letI : CompleteSpace M := (Submodule.isClosed_topologicalClosure _).completeSpace_coe
  have member (a : A) : φ a ∈ M :=
    (Submodule.le_topologicalClosure _) (Submodule.subset_span (Set.mem_range_self a))
  constructor
  · intro same
    let T : H →L[ℝ] ℝ := innerSL ℝ (h-g)
    have contains : Submodule.span ℝ (Set.range φ) ≤ LinearMap.ker T.toLinearMap := by
      apply Submodule.span_le.mpr
      rintro _ ⟨a,rfl⟩
      change inner ℝ (h-g) (φ a) = 0
      rw [inner_sub_left,same,sub_self]
    have allmem : M ≤ LinearMap.ker T.toLinearMap := Submodule.topologicalClosure_minimal _ contains (ContinuousLinearMap.isClosed_ker T)
    apply ext_inner_right ℝ
    intro v
    rw [M.inner_orthogonalProjection_eq_of_mem_right,M.inner_orthogonalProjection_eq_of_mem_right]
    have e : inner ℝ (h-g) (v:H) = 0 := allmem v.property
    rwa [inner_sub_left,sub_eq_zero] at e
  · intro same a
    let v : M := ⟨φ a,member a⟩
    exact (M.inner_orthogonalProjection_eq_of_mem_right v h).symm.trans
      ((congrArg (fun u : M => inner ℝ u v) same).trans (M.inner_orthogonalProjection_eq_of_mem_right v g))

end PEGP
