import PEGP.Evaluation

noncomputable section
namespace PEGP
open InnerProductSpace
open scoped Matrix RealInnerProductSpace
private abbrev Euc (n : ℕ) := EuclideanSpace ℝ (Fin n)
private def cols {p q : ℕ} (f : Fin q → Euc p) : Matrix (Fin p) (Fin q) ℝ :=
  fun i j => f j i
private theorem orthoCols {p q : ℕ} (f : Fin q → Euc p) (hf : Orthonormal ℝ f) :
    (cols f)ᵀ * cols f = 1 := by
  ext i j
  simpa [cols,Matrix.mul_apply,Matrix.one_apply,EuclideanSpace.inner_eq_star_dotProduct,
    dotProduct,eq_comm] using (orthonormal_iff_ite.mp hf j i)

private theorem tallSVD {p q : ℕ} (hp : q ≤ p) (A : Matrix (Fin p) (Fin q) ℝ) :
    ∃ (U : Matrix (Fin p) (Fin q) ℝ) (V : Matrix (Fin q) (Fin q) ℝ) (σ : Fin q → ℝ),
      Uᵀ*U = 1 ∧ Vᵀ*V = 1 ∧ (∀ i, 0 ≤ σ i) ∧ Antitone σ ∧ A = U * Matrix.diagonal σ * Vᵀ := by
  classical
  let T := A.toEuclideanLin
  have symm : (T.adjoint.comp T).IsSymmetric := by
    intro x y
    simp [LinearMap.adjoint_inner_left,LinearMap.adjoint_inner_right]
  have dim : Module.finrank ℝ (Euc q) = q := finrank_euclideanSpace_fin
  let b := symm.eigenvectorBasis dim
  let e := symm.eigenvalues dim
  let σ := fun i => ‖T (b i)‖
  have gram (i j) : inner ℝ (T (b i)) (T (b j)) = e j * (if i=j then 1 else 0) := by
    rw [← T.adjoint_inner_right, ← LinearMap.comp_apply]
    change inner ℝ (b i) ((T.adjoint.comp T) (b j)) = _
    rw [symm.apply_eigenvectorBasis dim j,real_inner_smul_right,b.inner_eq_ite]
    rfl
  have normSq (i) : σ i ^ 2 = e i := by simpa [σ,real_inner_self_eq_norm_sq] using gram i i
  have sorted : Antitone σ := by
    intro i j hij
    have h := symm.eigenvalues_antitone dim hij
    change e j ≤ e i at h
    rw [← normSq,← normSq] at h
    exact le_of_sq_le_sq h (norm_nonneg _)
  let img : Fin p → Euc p := fun j => if h : j.val < q then T (b ⟨j.val,h⟩) else 0
  have orth : Pairwise (fun i j => inner ℝ (img i) (img j) = 0) := by
    intro i j hij
    dsimp only [img]
    split_ifs with hi hj hj <;> try simp
    have ne : (⟨i.val,hi⟩ : Fin q) ≠ ⟨j.val,hj⟩ := fun h => hij (Fin.ext (congrArg (fun x : Fin q => x.val) h))
    simp [gram,ne]
  have pdim : Module.finrank ℝ (Euc p) = Fintype.card (Fin p) := finrank_euclideanSpace
  let u := gramSchmidtOrthonormalBasis pdim img
  let u' := fun j : Fin q => u (Fin.castLE hp j)
  have hu : Orthonormal ℝ u' := u.orthonormal.comp _ (Fin.castLE_injective hp)
  have sing (j : Fin q) : T (b j) = σ j • u' j := by
    by_cases h : T (b j) = 0
    · simp [σ,h]
    · have himg : img (Fin.castLE hp j) = T (b j) := by simp [img,j.isLt]
      have ueq := gramSchmidtOrthonormalBasis_apply_of_orthogonal pdim orth (show img (Fin.castLE hp j) ≠ 0 by simpa [himg] using h)
      rw [himg] at ueq
      change T (b j) = σ j • u (Fin.castLE hp j)
      rw [show u (Fin.castLE hp j) = _ from ueq, smul_smul]
      simp [σ,h]
  refine ⟨cols u',cols b,σ,orthoCols _ hu,orthoCols _ b.orthonormal,fun _ => norm_nonneg _,sorted,?_⟩
  have hprod : A * cols b = cols u' * Matrix.diagonal σ := by
    ext i j
    rw [Matrix.mul_diagonal]
    change (A *ᵥ (b j).ofLp) i = u' j i * σ j
    rw [mul_comm]
    exact congrArg (fun x : Euc p => x i) (sing j)
  rw [← hprod,Matrix.mul_assoc, Matrix.mul_eq_one_comm.mp (orthoCols _ b.orthonormal), Matrix.mul_one]

/-- Singular value decomposition of Q_Xᵀ Q_Y, used in Eq. (85). -/
theorem principalSVD (n p q : ℕ) (QX : Matrix (Fin n) (Fin p) ℝ) (QY : Matrix (Fin n) (Fin q) ℝ) :
    ∃ (U : Matrix (Fin p) (Fin (min p q)) ℝ) (V : Matrix (Fin q) (Fin (min p q)) ℝ)
      (σ : Fin (min p q) → ℝ), Uᵀ*U = 1 ∧ Vᵀ*V = 1 ∧ (∀ i, 0 ≤ σ i) ∧
      Antitone σ ∧ QXᵀ*QY = U * Matrix.diagonal σ * Vᵀ := by
  rcases le_total p q with h|h
  · rw [min_eq_left h]
    obtain ⟨V,U,σ,hV,hU,hn,hs,he⟩ := tallSVD h ((QXᵀ*QY)ᵀ)
    refine ⟨U,V,σ,hU,hV,hn,hs,?_⟩
    simpa [Matrix.transpose_mul, Matrix.mul_assoc] using congrArg Matrix.transpose he
  · rw [min_eq_right h]
    exact tallSVD h _
end PEGP
