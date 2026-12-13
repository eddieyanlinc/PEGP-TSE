import PEGP.MeanSquare

noncomputable section
namespace PEGP
open scoped Matrix RealInnerProductSpace
variable {I : Type*} [Fintype I] [DecidableEq I]
variable {H G : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G]

-- In each RKHS k i is the Riesz representer of the i-th observed scalar evaluation.
def objective (k : I → H) (l : I → G) (y d : I → ℝ) (f : H) (g : G) :=
  (∑ i, (y i - inner ℝ (k i) f - inner ℝ (l i) g)^2 / d i) + ‖f‖^2 + ‖g‖^2

theorem eq56 (k : I → H) (l : I → G) (y d : I → ℝ) (hd : ∀ i, 0 < d i) :
    let M := Matrix.gram ℝ k + Matrix.gram ℝ l + Matrix.diagonal d
    let c := M⁻¹ *ᵥ y
    let f := ∑ i, c i • k i
    let g := ∑ i, c i • l i
    ∀ f' g', objective k l y d f g ≤ objective k l y d f' g' ∧
      (objective k l y d f g = objective k l y d f' g' ↔ f'=f ∧ g'=g) := by
  intro M c f g f' g'
  have pd : M.PosDef := Matrix.PosDef.posSemidef_add
    ((Matrix.posSemidef_gram ℝ k).add (Matrix.posSemidef_gram ℝ l)) (Matrix.posDef_diagonal_iff.mpr hd)
  have normal : M *ᵥ c = y := by
    dsimp only [c]; rw [Matrix.mulVec_mulVec, M.mul_nonsing_inv (isUnit_iff_ne_zero.mpr pd.det_pos.ne'),Matrix.one_mulVec]
  have res (i : I) : y i - inner ℝ (k i) f - inner ℝ (l i) g = d i*c i := by
    have hi := congrFun normal i
    dsimp only [M] at hi
    rw [Matrix.add_mulVec,Matrix.add_mulVec] at hi
    simp only [Pi.add_apply,Matrix.mulVec_diagonal] at hi
    simp only [Matrix.mulVec,dotProduct,Matrix.gram_apply] at hi
    simp only [f,g,inner_sum,real_inner_smul_right]
    simpa only [mul_comm] using (show y i - ∑ j, inner ℝ (k i) (k j)*c j -
        ∑ j, inner ℝ (l i) (l j)*c j = d i*c i by linarith)
  let u := f'-f
  let v := g'-g
  let e := fun i => inner ℝ (k i) u + inner ℝ (l i) v
  have hrow (i : I) :
      (y i-inner ℝ (k i) (f+u)-inner ℝ (l i) (g+v))^2/d i =
      (y i-inner ℝ (k i) f-inner ℝ (l i) g)^2/d i + (e i)^2/d i - 2*c i*e i := by
    rw [inner_add_right, inner_add_right]
    have h := res i
    unfold e
    field_simp [(hd i).ne']
    linear_combination (-2 * (inner ℝ (k i) u + inner ℝ (l i) v)) * h
  have cross : ∑ i, 2*c i*e i = 2*inner ℝ f u + 2*inner ℝ g v := by
    simp only [f,g,sum_inner,real_inner_smul_left, e, mul_add, Finset.sum_add_distrib,
      Finset.mul_sum, mul_assoc]
  have hdiff : objective k l y d f' g' =
      objective k l y d f g + (∑ i, (e i)^2/d i) + ‖u‖^2 + ‖v‖^2 := by
    nth_rw 1 [show f'=f+u by dsimp [u]; abel,show g'=g+v by dsimp [v]; abel]
    simp only [objective,hrow,Finset.sum_sub_distrib,Finset.sum_add_distrib,cross,norm_add_sq_real]
    ring
  have hsum : 0 ≤ ∑ i, (e i)^2/d i := Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hd i).le
  constructor
  · linarith [sq_nonneg ‖u‖,sq_nonneg ‖v‖]
  · constructor
    · intro h
      have hu : ‖u‖ = 0 := by nlinarith [sq_nonneg ‖v‖]
      have hv : ‖v‖ = 0 := by nlinarith [sq_nonneg ‖u‖]
      exact ⟨sub_eq_zero.mp (norm_eq_zero.mp hu),sub_eq_zero.mp (norm_eq_zero.mp hv)⟩
    · rintro ⟨rfl,rfl⟩; rfl

/-- Feature-map realization. The closed span of the representers is the Hilbert
space of minimum-norm weights. Restriction to X takes place after differentiation. -/
def featureField (φ : Fin 2 → Site → H) (h : H) : State := fun s i => inner ℝ h (φ i s)
def featureFields (X : Set Site) (φ : Fin 2 → Site → H) : Set (X → Vec) :=
  Set.range fun h : H => fun s : X => featureField φ h s
def sumFeature (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G) (i : Fin 2) (s : Site) :=
  WithLp.toLp 2 (φ i s,ψ i s)

theorem sumFeatureGram (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G) (i j : Fin 2) (s t : Site) :
    inner ℝ (sumFeature φ ψ i s) (sumFeature φ ψ j t) =
    inner ℝ (φ i s) (φ j t) + inner ℝ (ψ i s) (ψ j t) := rfl

theorem eq55 (X : Set Site) (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G)
    (l₁ l₂ α β τ : ℝ) (hd : ∀ s ∈ X, ∀ r, partialsExist (φ r) s) :
    let Φ := fun i s => transformed l₁ l₂ (α/τ) (β/τ) φ s i
    featureFields X (sumFeature Φ ψ) = {f | ∃ u ∈ featureFields X Φ,
      ∃ v ∈ featureFields X ψ, f = u + v} ∧
    featureFields X Φ = Set.range (fun h : H => fun s : X =>
      operator l₁ l₂ α β τ (featureField φ h) s) := by
  intro Φ
  constructor
  · ext f
    constructor
    · rintro ⟨h,rfl⟩
      exact ⟨_,⟨h.ofLp.1,rfl⟩,_,⟨h.ofLp.2,rfl⟩,rfl⟩
    · rintro ⟨_,⟨a,rfl⟩,_,⟨b,rfl⟩,rfl⟩
      exact ⟨WithLp.toLp 2 (a,b),rfl⟩
  · unfold featureFields
    congr 1
    funext h s i
    rw [eq46]
    have part (r : Fin 2) (p : Fin 3) : partialOp p (fun t => inner ℝ h (φ r t)) s =
        inner ℝ h (jet (φ r) s p) := by
      fin_cases p
      · rfl
      · exact ((innerSL ℝ h).hasFDerivAt.comp_hasDerivAt _ (hd s s.property r).1.hasDerivAt).deriv
      · exact ((innerSL ℝ h).hasFDerivAt.comp_hasDerivAt _ (hd s s.property r).2.hasDerivAt).deriv
    change inner ℝ h (∑ r, ∑ p, entries _ _ _ _ i r p • jet (φ r) s p) = _
    simp only [inner_sum,real_inner_smul_right]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp only [Fin.sum_univ_three,applyEntry,featureField]
    rw [← part r 0, ← part r 1, ← part r 2]
    rfl
end PEGP
