import PEGP.Section4
import PEGP.GaussianDensity
import PEGP.AppendixC

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Filter
open scoped Matrix MatrixOrder Kronecker Topology

/-! Appendix E: hard-constrained Gaussian process baselines. -/

/-! ## E.1 Discretized linearized ARZ operator -/

/-- (E.1) Central-difference discretization of ∂ₜI₂ + Λ∂ₓ - C/τ at an interior cell (i, j). -/
def Lh (Δt Δx τ : ℝ) (Λ C : Mat) (W : ℕ → ℕ → Vec) (i j : ℕ) : Vec :=
  (2*Δt)⁻¹ • (W (i+1) j - W (i-1) j) + Λ *ᵥ ((2*Δx)⁻¹ • (W i (j+1) - W i (j-1))) - τ⁻¹ • (C *ᵥ W i j)
theorem eqE1 (Δt Δx τ : ℝ) (Λ C : Mat) (W : ℕ → ℕ → Vec) (i j : ℕ) :
    Lh Δt Δx τ Λ C W i j = (2*Δt)⁻¹ • (W (i+1) j - W (i-1) j) +
      Λ *ᵥ ((2*Δx)⁻¹ • (W i (j+1) - W i (j-1))) - τ⁻¹ • (C *ᵥ W i j) := rfl

/-- The central difference quotient converges to the derivative. -/
theorem centralDifference {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDerivAt f f' x) :
    Tendsto (fun h => (f (x+h) - f (x-h)) / (2*h)) (𝓝[≠] 0) (𝓝 f') := by
  have h1 := hasDerivAt_iff_tendsto_slope_zero.mp hf
  have hg : HasDerivAt (fun h => f (x - h)) (-f') 0 := by
    have := (show HasDerivAt f f' (x - 0) by simpa using hf).comp (0:ℝ) ((hasDerivAt_id (0:ℝ)).const_sub x)
    simpa using this
  have h2 := hasDerivAt_iff_tendsto_slope_zero.mp hg
  have key := (h1.sub h2).div_const 2
  rw [show (f' - -f')/2 = f' by ring] at key
  apply key.congr'
  filter_upwards [self_mem_nhdsWithin] with t ht
  have ht' : t ≠ 0 := ht
  simp only [smul_eq_mul, zero_add, sub_zero]
  field_simp
  ring

/-! ## E.2–E.3 Constraint and null-space dimension -/

section Constraint
variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- (E.2) Rescaling the rows by Δt·s_ref ≠ 0 does not change the null space. -/
theorem eqE2 (c : ℝ) (hc : c ≠ 0) (L : Matrix ι κ ℝ) (z : κ → ℝ) :
    (c • L) *ᵥ z = 0 ↔ L *ᵥ z = 0 := by
  rw [Matrix.smul_mulVec, smul_eq_zero]
  simp [hc]

/-- Scaling the state by 1/s_ref ≠ 0 does not change whether the constraint holds. -/
theorem scaledState (s : ℝ) (hs : s ≠ 0) (L : Matrix ι κ ℝ) (W : κ → ℝ) :
    L *ᵥ (s⁻¹ • W) = 0 ↔ L *ᵥ W = 0 := by
  rw [Matrix.mulVec_smul, smul_eq_zero]
  simp [hs]

/-- m = 2(nₜ-2)(nₓ-2) interior rows, two per interior cell. -/
theorem rowCount (nt nx : ℕ) :
    Fintype.card (Fin (nt-2) × Fin (nx-2) × Fin 2) = 2*(nt-2)*(nx-2) := by
  simp [Fintype.card_prod]; ring

/-- (E.3) Rank–nullity: with full row rank, dim ker A = 2n - m. -/
theorem eqE3 [DecidableEq κ] (A : Matrix ι κ ℝ) (h : A.rank = Fintype.card ι) :
    Module.finrank ℝ (LinearMap.ker A.mulVecLin) = Fintype.card κ - Fintype.card ι := by
  have rn := LinearMap.finrank_range_add_finrank_ker A.mulVecLin
  rw [Module.finrank_fintype_fun_eq_card] at rn
  change A.rank + _ = _ at rn
  omega

/-- 2nₜnₓ - 2(nₜ-2)(nₓ-2) = 4(nₜ+nₓ-2), twice the number of boundary cells. -/
theorem nullDimension (nt nx : ℕ) (ht : 2 ≤ nt) (hx : 2 ≤ nx) :
    2*(nt*nx) - 2*((nt-2)*(nx-2)) = 4*(nt+nx-2) ∧
    nt*nx - (nt-2)*(nx-2) = 2*(nt+nx) - 4 ∧
    4*(nt+nx-2) = 2*(nt*nx - (nt-2)*(nx-2)) := by
  obtain ⟨a, rfl⟩ : ∃ a, nt = a + 2 := ⟨nt - 2, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, nx = b + 2 := ⟨nx - 2, by omega⟩
  simp only [Nat.add_sub_cancel]
  have e1 : (a+2)*(b+2) = a*b + (2*a+2*b+4) := by ring
  rw [e1]
  refine ⟨?_, ?_, ?_⟩ <;> omega

/-- The grid sizes of the study. -/
theorem nullDimensions :
    2*(118*20) - 2*(116*18) = 544 ∧ 2*(262*30) - 2*(260*28) = 1160 ∧ 2*(90*44) - 2*(88*42) = 528 ∧
    4*(118+20-2) = 544 ∧ 4*(262+30-2) = 1160 ∧ 4*(90+44-2) = 528 ∧
    118*20 - 116*18 = 272 ∧ 262*30 - 260*28 = 580 ∧ 90*44 - 88*42 = 264 ∧
    2*(118+20) - 4 = 272 ∧ 2*(262+30) - 4 = 580 ∧ 2*(90+44) - 4 = 264 := by
  norm_num

/-- A right singular vector with zero singular value lies in ker A. -/
theorem zeroSingular (A : Matrix ι κ ℝ) (v : κ → ℝ) (h : (Aᵀ * A) *ᵥ v = 0) : A *ᵥ v = 0 := by
  have e := congrArg (dotProduct v) h
  rwa [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, dotProduct_zero, Matrix.vecMul_transpose,
    dotProduct_self_eq_zero] at e
end Constraint

/-! ## E.4 Prior covariance -/

section Prior
variable {T X : Type*} [Fintype T] [Fintype X] [DecidableEq T] [DecidableEq X]

/-- Squared-exponential correlation matrix of the cell indices. -/
def seCorr (n : ℕ) (l : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => Real.exp (-(((i:ℝ) - j)^2) / (2*l^2))

/-- (E.4) Block-diagonal Kronecker prior with nugget η, stacked component by component. -/
def priorK (Kt : Matrix T T ℝ) (Kx : Matrix X X ℝ) (η : ℝ) :
    Matrix ((T × X) ⊕ (T × X)) ((T × X) ⊕ (T × X)) ℝ :=
  Matrix.fromBlocks (Kt ⊗ₖ Kx) 0 0 (Kt ⊗ₖ Kx) + η • 1
theorem eqE4 (Kt : Matrix T T ℝ) (Kx : Matrix X X ℝ) (η : ℝ) :
    priorK Kt Kx η = Matrix.fromBlocks (Kt ⊗ₖ Kx) 0 0 (Kt ⊗ₖ Kx) + η • 1 := rfl

theorem priorBlocks (Kt : Matrix T T ℝ) (Kx : Matrix X X ℝ) (η : ℝ) :
    priorK Kt Kx η = Matrix.fromBlocks (Kt ⊗ₖ Kx + η • 1) 0 0 (Kt ⊗ₖ Kx + η • 1) := by
  rw [priorK, ← Matrix.fromBlocks_one, Matrix.fromBlocks_smul, Matrix.fromBlocks_add]
  simp

private theorem kron_transpose {l m n p : Type*} (A : Matrix l m ℝ) (B : Matrix n p ℝ) :
    (A ⊗ₖ B)ᵀ = Aᵀ ⊗ₖ Bᵀ := Matrix.ext fun _ _ => rfl

/-- Each diagonal block of K⁻¹ is (Qₜ⊗Qₓ) diag(1/(eₜ⊗eₓ+η)) (Qₜ⊗Qₓ)ᵀ. -/
theorem priorInverse (Qt : Matrix T T ℝ) (Qx : Matrix X X ℝ) (et : T → ℝ) (ex : X → ℝ) (η : ℝ)
    (ht : Qtᵀ * Qt = 1) (hx : Qxᵀ * Qx = 1) (ht' : Qt * Qtᵀ = 1) (hx' : Qx * Qxᵀ = 1)
    (hne : ∀ a b, et a * ex b + η ≠ 0) :
    let Kt := Qt * Matrix.diagonal et * Qtᵀ
    let Kx := Qx * Matrix.diagonal ex * Qxᵀ
    let N := (Qt ⊗ₖ Qx) * Matrix.diagonal (fun p => 1 / (et p.1 * ex p.2 + η)) * (Qt ⊗ₖ Qx)ᵀ
    (priorK Kt Kx η)⁻¹ = Matrix.fromBlocks N 0 0 N := by
  intro Kt Kx N
  let Q := Qt ⊗ₖ Qx
  let D := Matrix.diagonal (fun p : T × X => et p.1 * ex p.2 + η)
  have hQ : Qᵀ * Q = 1 := by
    simp only [Q, kron_transpose, ← Matrix.mul_kronecker_mul, ht, hx, Matrix.one_kronecker_one]
  have hQ' : Q * Qᵀ = 1 := by
    simp only [Q, kron_transpose, ← Matrix.mul_kronecker_mul, ht', hx', Matrix.one_kronecker_one]
  have hM : Kt ⊗ₖ Kx + η • 1 = Q * D * Qᵀ := by
    have e1 : Kt ⊗ₖ Kx = Q * Matrix.diagonal (fun p : T × X => et p.1 * ex p.2) * Qᵀ := by
      simp only [Kt, Kx, Q, kron_transpose, Matrix.mul_kronecker_mul, Matrix.diagonal_kronecker_diagonal]
    have e2 : D = Matrix.diagonal (fun p : T × X => et p.1 * ex p.2) + η • 1 := by
      ext i j; by_cases h : i = j <;> simp [D, h]
    rw [e1, e2, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hQ']
  have hN : N * (Q * D * Qᵀ) = 1 := by
    have hd : Matrix.diagonal (fun p : T × X => 1 / (et p.1 * ex p.2 + η)) * D = 1 := by
      rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
      congr 1; funext p; exact one_div_mul_cancel (hne p.1 p.2)
    calc N * (Q * D * Qᵀ)
        = Q * (Matrix.diagonal (fun p => 1 / (et p.1 * ex p.2 + η)) * ((Qᵀ * Q) * D)) * Qᵀ := by
          simp only [N, Q, Matrix.mul_assoc]
      _ = 1 := by rw [hQ, Matrix.one_mul, hd, Matrix.mul_one, hQ']
  apply Matrix.inv_eq_left_inv
  rw [priorBlocks, hM, Matrix.fromBlocks_multiply]
  simp [hN, Matrix.fromBlocks_one]

/-- With positive semidefinite factors and η > 0 the prior covariance is positive definite. -/
theorem priorPosDef (Kt : Matrix T T ℝ) (Kx : Matrix X X ℝ) (η : ℝ)
    (ht : Kt.PosSemidef) (hx : Kx.PosSemidef) (hη : 0 < η) : (priorK Kt Kx η).PosDef := by
  obtain ⟨Ct, rfl⟩ := Matrix.posSemidef_iff_eq_conjTranspose_mul_self.mp ht
  obtain ⟨Cx, rfl⟩ := Matrix.posSemidef_iff_eq_conjTranspose_mul_self.mp hx
  let C := Matrix.fromBlocks (Ct ⊗ₖ Cx) 0 0 (Ct ⊗ₖ Cx)
  have e : Matrix.fromBlocks ((Ctᴴ * Ct) ⊗ₖ (Cxᴴ * Cx)) 0 0 ((Ctᴴ * Ct) ⊗ₖ (Cxᴴ * Cx)) = Cᴴ * C := by
    show _ = (Matrix.fromBlocks (Ct ⊗ₖ Cx) 0 0 (Ct ⊗ₖ Cx))ᴴ * Matrix.fromBlocks (Ct ⊗ₖ Cx) 0 0 (Ct ⊗ₖ Cx)
    rw [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply, Matrix.conjTranspose_kronecker,
      ← Matrix.mul_kronecker_mul]
    simp
  rw [priorK, e]
  apply Matrix.PosDef.posSemidef_add (Matrix.posSemidef_conjTranspose_mul_self C)
  rw [Matrix.smul_one_eq_diagonal]
  exact Matrix.posDef_diagonal_iff.mpr fun _ => hη
end Prior
/-! ## E.5–E.6 Prior restricted to the null space -/

section Conditioning
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]

/-- Gaussian conditioning for arbitrary coordinates X and Y (the form of (64)): the joint law of
(X, Y) is that of (X, A X + η) with η ~ N(0, Σ_YY - A Σ_XYᵀ) independent of X, A = Σ_YX Σ_XX⁻¹. -/
theorem conditionalLaw (q : Measure E) [IsGaussian q] (X : E →L[ℝ] Space I) (Y : E →L[ℝ] Space J)
    (hx : ∀ i, (∫ z, coord X i z ∂q) = 0) (hy : ∀ j, (∫ z, coord Y j z ∂q) = 0)
    (hu : IsUnit (crossGram q X X).det) :
    let A := crossGram q Y X * (crossGram q X X)⁻¹
    ∃ ν : Measure (Space J), normalLaw ν 0 (crossGram q Y Y - A * (crossGram q Y X)ᵀ) ∧
      ((q.map X).prod ν).map (fun x => (x.1, A *ᵥ x.1 + x.2)) = q.map (fun z => (X z, Y z)) := by
  intro A
  let Z := Y - (matMap A).comp X
  have orth : crossGram q Z X = 0 := regressionOrthogonal q X Y hu
  have orth' : crossGram q X Z = 0 := by rw [← crossTranspose q Z X, orth, Matrix.transpose_zero]
  have ind := gaussianCoordinatesIndependent q X Z orth'
  refine ⟨q.map Z, ⟨inferInstance, ?_, ?_⟩, ?_⟩
  · funext i
    change (∫ z, z i ∂q.map Z) = 0
    rw [integral_map Z.measurable.aemeasurable (measurable_pi_apply i).aestronglyMeasurable]
    change (∫ z, coord Y i z - coord ((matMap A).comp X) i z ∂q) = 0
    rw [integral_sub (IsGaussian.integrable_dual q _) (IsGaussian.integrable_dual q _), hy]
    change 0 - (∫ x, ∑ j, A i j * coord X j x ∂q) = 0
    rw [integral_finset_sum _ (fun j _ => ((IsGaussian.integrable_dual q (coord X j)).const_mul (A i j)))]
    simp_rw [integral_const_mul, hx, mul_zero, Finset.sum_const_zero, sub_zero]
  · rw [mappedCov]
    calc crossGram q Z Z = crossGram q Z Y := by
           conv_lhs => rw [← crossTranspose q Z Z]
           rw [show crossGram q Z Z = crossGram q Y Z - A*crossGram q X Z by
             exact (crossSub q Y ((matMap A).comp X) Z).trans (by rw [crossMat])]
           rw [orth', Matrix.mul_zero, sub_zero, crossTranspose]
         _ = _ := by
           rw [show crossGram q Z Y = _ from crossSub q Y _ Y, crossMat, ← crossTranspose q Y X]
  · have ident := (indepFun_iff_map_prod_eq_prod_map_map X.measurable.aemeasurable
      Z.measurable.aemeasurable).mp ind
    rw [← ident, Measure.map_map (by fun_prop) (X.measurable.prodMk Z.measurable)]
    congr 1
    funext z
    change (X z, A *ᵥ X z + (Y z - A *ᵥ X z)) = (X z, Y z)
    simp
end Conditioning

section Linear
variable {ι α β : Type} [Fintype ι] [DecidableEq ι] [Fintype α] [DecidableEq α] [Fintype β] [DecidableEq β]

theorem crossLin (q : Measure (Space ι)) [IsGaussian q] (A : Matrix α ι ℝ) (C : Matrix β ι ℝ) :
    crossGram q (matMap A) (matMap C) = A * cov q * Cᵀ := by
  have h1 := crossMat q (ContinuousLinearMap.id ℝ (Space ι)) (matMap C) A
  have h2 := crossMat q (ContinuousLinearMap.id ℝ (Space ι)) (ContinuousLinearMap.id ℝ (Space ι)) C
  rw [ContinuousLinearMap.comp_id] at h1 h2
  have hc : crossGram q (ContinuousLinearMap.id ℝ (Space ι)) (ContinuousLinearMap.id ℝ (Space ι)) = cov q := by
    ext i j; rfl
  rw [h1, ← crossTranspose q (matMap C), h2, Matrix.transpose_mul, crossTranspose, hc, Matrix.mul_assoc]

theorem crossIdLin (q : Measure (Space ι)) [IsGaussian q] (C : Matrix β ι ℝ) :
    crossGram q (ContinuousLinearMap.id ℝ (Space ι)) (matMap C) = cov q * Cᵀ := by
  have h2 := crossMat q (ContinuousLinearMap.id ℝ (Space ι)) (ContinuousLinearMap.id ℝ (Space ι)) C
  rw [ContinuousLinearMap.comp_id] at h2
  have hc : crossGram q (ContinuousLinearMap.id ℝ (Space ι)) (ContinuousLinearMap.id ℝ (Space ι)) = cov q := by
    ext i j; rfl
  rw [← crossTranspose q (matMap C), h2, Matrix.transpose_mul, crossTranspose, hc]

theorem linMean (q : Measure (Space ι)) [IsGaussian q] (A : Matrix α ι ℝ) (hq : mean q = 0) (i : α) :
    (∫ z, coord (matMap A) i z ∂q) = 0 := by
  change (∫ z, ∑ k, A i k * z k ∂q) = 0
  have hint (k : ι) : Integrable (fun z : Space ι => z k) q :=
    IsGaussian.integrable_dual q (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) k)
  rw [integral_finset_sum _ (fun k _ => (hint k).const_mul (A i k))]
  have h k : (∫ z, z k ∂q) = 0 := congrFun hq k
  simp_rw [integral_const_mul, h, mul_zero, Finset.sum_const_zero]

/-- The image of N(0, S) under A is N(0, A S Aᵀ). -/
theorem linearLaw (q : Measure (Space ι)) (S : Matrix ι ι ℝ) (h : normalLaw q 0 S) (A : Matrix α ι ℝ) :
    normalLaw (q.map (matMap A)) 0 (A * S * Aᵀ) := by
  letI := h.1
  refine ⟨inferInstance, ?_, ?_⟩
  · funext i
    change (∫ x, x i ∂(q.map (matMap A))) = 0
    rw [integral_map (matMap A).measurable.aemeasurable (measurable_pi_apply i).aestronglyMeasurable]
    exact linMean q A h.2.1 i
  · rw [mappedCov, crossLin, h.2.2]
end Linear

section NullSpace
variable {ι δ ε : Type} [Fintype ι] [DecidableEq ι] [Fintype δ] [DecidableEq δ] [Fintype ε] [DecidableEq ε]

private theorem injOfOrtho {κ : Type} [Fintype κ] [DecidableEq κ] (B : Matrix ι κ ℝ) (hB : Bᵀ * B = 1) :
    Function.Injective B.mulVec := by
  intro x y h
  have := congrArg (fun v => Bᵀ *ᵥ v) h
  simpa [Matrix.mulVec_mulVec, hB] using this

/-- Block-inverse identity: the Schur complement of the e-block of [B B⊥]ᵀK[B B⊥] is (BᵀK⁻¹B)⁻¹. -/
theorem nullSchur (K : Matrix ι ι ℝ) (hK : IsUnit K.det) (B : Matrix ι δ ℝ) (P : Matrix ι ε ℝ)
    (hBB : Bᵀ * B = 1) (hPB : Pᵀ * B = 0) (hC : B * Bᵀ + P * Pᵀ = 1) (hU : IsUnit (Pᵀ * K * P).det) :
    (Bᵀ * K * B - Bᵀ * K * P * (Pᵀ * K * P)⁻¹ * (Pᵀ * K * B)) * (Bᵀ * K⁻¹ * B) = 1 := by
  have e1 : Bᵀ*K*B*(Bᵀ*K⁻¹*B) + Bᵀ*K*P*(Pᵀ*K⁻¹*B) = 1 := by
    calc _ = Bᵀ*K*(B*Bᵀ + P*Pᵀ)*K⁻¹*B := by simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
      _ = 1 := by rw [hC, Matrix.mul_one, Matrix.mul_nonsing_inv_cancel_right _ _ hK, hBB]
  have e2 : Pᵀ*K*B*(Bᵀ*K⁻¹*B) + Pᵀ*K*P*(Pᵀ*K⁻¹*B) = 0 := by
    calc _ = Pᵀ*K*(B*Bᵀ + P*Pᵀ)*K⁻¹*B := by simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
      _ = 0 := by rw [hC, Matrix.mul_one, Matrix.mul_nonsing_inv_cancel_right _ _ hK, hPB]
  have h3 : Pᵀ*K*P*(Pᵀ*K⁻¹*B) = -(Pᵀ*K*B*(Bᵀ*K⁻¹*B)) :=
    eq_neg_iff_add_eq_zero.mpr (by rw [add_comm]; exact e2)
  have hW : Pᵀ*K⁻¹*B = -((Pᵀ*K*P)⁻¹ * (Pᵀ*K*B*(Bᵀ*K⁻¹*B))) := by
    calc Pᵀ*K⁻¹*B = (Pᵀ*K*P)⁻¹ * (Pᵀ*K*P*(Pᵀ*K⁻¹*B)) := (Matrix.nonsing_inv_mul_cancel_left _ _ hU).symm
      _ = _ := by rw [h3, Matrix.mul_neg]
  have h4 : Bᵀ*K*P*(Pᵀ*K*P)⁻¹*(Pᵀ*K*B)*(Bᵀ*K⁻¹*B) = -(Bᵀ*K*P*(Pᵀ*K⁻¹*B)) := by
    rw [hW, Matrix.mul_neg, neg_neg]; simp only [Matrix.mul_assoc]
  rw [Matrix.sub_mul, h4, sub_neg_eq_add, e1]

/-- (E.5) Writing z = Bc + B⊥e and conditioning on e = 0: the conditional law of c given e is
N(M e, G⁻¹), and N(0, G⁻¹) has density proportional to exp(-cᵀGc/2), G = BᵀK⁻¹B. -/
theorem eqE5 (K : Matrix ι ι ℝ) (hK : K.PosDef) (B : Matrix ι δ ℝ) (P : Matrix ι ε ℝ)
    (hBB : Bᵀ * B = 1) (hPP : Pᵀ * P = 1) (hPB : Pᵀ * B = 0) (hC : B * Bᵀ + P * Pᵀ = 1)
    (q : Measure (Space ι)) (hq : normalLaw q 0 K) :
    let G := Bᵀ * K⁻¹ * B
    let M := Bᵀ * K * P * (Pᵀ * K * P)⁻¹
    (∀ z, B *ᵥ (Bᵀ *ᵥ z) + P *ᵥ (Pᵀ *ᵥ z) = z) ∧
    ∃ ν : Measure (Space δ), normalLaw ν 0 G⁻¹ ∧
      ((q.map (matMap Pᵀ)).prod ν).map (fun x => (x.1, M *ᵥ x.1 + x.2)) =
        q.map (fun z => (Pᵀ *ᵥ z, Bᵀ *ᵥ z)) ∧
      ∃ c₀ : ℝ, ν = volume.withDensity
        (fun c => ENNReal.ofReal (Real.exp (c₀ - dotProduct c (G *ᵥ c) / 2))) := by
  intro G M
  letI := hq.1
  have hs : Kᵀ = K := hK.1
  have hKu : IsUnit K.det := isUnit_iff_ne_zero.mpr hK.det_pos.ne'
  have hUpd : (Pᵀ * K * P).PosDef := hK.conjTranspose_mul_mul_same (injOfOrtho P hPP)
  have hU : IsUnit (Pᵀ * K * P).det := isUnit_iff_ne_zero.mpr hUpd.det_pos.ne'
  have hGpd : G.PosDef := hK.inv.conjTranspose_mul_mul_same (injOfOrtho B hBB)
  have hGu : IsUnit G.det := isUnit_iff_ne_zero.mpr hGpd.det_pos.ne'
  refine ⟨fun z => ?_, ?_⟩
  · rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← Matrix.add_mulVec, hC, Matrix.one_mulVec]
  have cXX : crossGram q (matMap Pᵀ) (matMap Pᵀ) = Pᵀ * K * P := by
    rw [crossLin, hq.2.2, Matrix.transpose_transpose]
  have cYX : crossGram q (matMap Bᵀ) (matMap Pᵀ) = Bᵀ * K * P := by
    rw [crossLin, hq.2.2, Matrix.transpose_transpose]
  have cYY : crossGram q (matMap Bᵀ) (matMap Bᵀ) = Bᵀ * K * B := by
    rw [crossLin, hq.2.2, Matrix.transpose_transpose]
  have h := conditionalLaw q (matMap Pᵀ) (matMap Bᵀ) (linMean q _ hq.2.1) (linMean q _ hq.2.1)
    (by rw [cXX]; exact hU)
  obtain ⟨ν, hν, hj⟩ := h
  rw [cXX, cYX] at hj
  rw [cXX, cYX, cYY] at hν
  have ht : (Bᵀ*K*P)ᵀ = Pᵀ*K*B := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hs, Matrix.mul_assoc]
  have hS : Bᵀ * K * B - Bᵀ * K * P * (Pᵀ * K * P)⁻¹ * (Bᵀ * K * P)ᵀ = G⁻¹ := by
    rw [ht, Matrix.inv_eq_left_inv (nullSchur K hKu B P hBB hPB hC hU)]
  rw [hS] at hν
  refine ⟨ν, hν, hj, ?_⟩
  refine ⟨Fintype.card δ * Real.log (Real.sqrt (2*Real.pi))⁻¹ - Real.log G⁻¹.det / 2, ?_⟩
  rw [gaussianDensity ν 0 G⁻¹ hν hGpd.inv]
  congr 1
  funext c
  rw [normalLogPdf, sub_zero, Matrix.nonsing_inv_nonsing_inv G hGu]

/-- (E.6) z = Bc ~ N(0, BG⁻¹Bᵀ), and every sample satisfies the constraint. -/
theorem eqE6 {α : Type} [Fintype α] [DecidableEq α] (G : Matrix δ δ ℝ) (B : Matrix ι δ ℝ)
    (A : Matrix α ι ℝ) (hAB : A * B = 0) (ν : Measure (Space δ)) (hν : normalLaw ν 0 G⁻¹) :
    normalLaw (ν.map (matMap B)) 0 (B * G⁻¹ * Bᵀ) ∧ ∀ c, A *ᵥ (B *ᵥ c) = 0 :=
  ⟨linearLaw ν _ hν B, fun c => by rw [Matrix.mulVec_mulVec, hAB, Matrix.zero_mulVec]⟩

/-- The construction in the form z = Γf of Jidling et al.: Γ = BG^{-1/2}, AΓ = 0, ΓΓᵀ = BG⁻¹Bᵀ. -/
theorem jidlingForm {α : Type} [Fintype α] [DecidableEq α] (G : Matrix δ δ ℝ) (hG : G.PosDef)
    (B : Matrix ι δ ℝ) (A : Matrix α ι ℝ) (hAB : A * B = 0) (f : Measure (Space δ)) (hf : normalLaw f 0 1) :
    A * (B * CFC.sqrt G⁻¹) = 0 ∧ (B * CFC.sqrt G⁻¹) * (B * CFC.sqrt G⁻¹)ᵀ = B * G⁻¹ * Bᵀ ∧
      normalLaw (f.map (matMap (B * CFC.sqrt G⁻¹))) 0 (B * G⁻¹ * Bᵀ) := by
  have hi := hG.inv
  set C := CFC.sqrt G⁻¹ with hCdef
  have hc : C.PosSemidef := by
    have h := CFC.sqrt_nonneg G⁻¹
    change (C - 0).PosSemidef at h
    simpa using h
  have sq : C * C = G⁻¹ := CFC.sqrt_mul_sqrt_self G⁻¹ hi.posSemidef.nonneg
  have tr : Cᵀ = C := hc.isHermitian
  have hgg : (B * C) * (B * C)ᵀ = B * G⁻¹ * Bᵀ := by
    rw [Matrix.transpose_mul, tr, ← sq]; simp only [Matrix.mul_assoc]
  refine ⟨by rw [← Matrix.mul_assoc, hAB, Matrix.zero_mul], hgg, ?_⟩
  have := linearLaw f 1 hf (B * C)
  rwa [Matrix.mul_one, hgg] at this

/-- AB⊥ is invertible, so Az = 0 iff e = 0; and BG⁻¹Bᵀ = K - KAᵀ(AKAᵀ)⁻¹AK. -/
theorem conditionedCov (K : Matrix ι ι ℝ) (hK : K.PosDef) (B : Matrix ι δ ℝ) (P : Matrix ι ε ℝ)
    (hBB : Bᵀ * B = 1) (hPP : Pᵀ * P = 1) (hPB : Pᵀ * B = 0) (hC : B * Bᵀ + P * Pᵀ = 1)
    (A : Matrix ε ι ℝ) (hAB : A * B = 0) (hA : A.rank = Fintype.card ε) :
    IsUnit (A * P).det ∧ (∀ c e, A *ᵥ (B *ᵥ c + P *ᵥ e) = 0 ↔ e = 0) ∧
    B * (Bᵀ * K⁻¹ * B)⁻¹ * Bᵀ = K - K * Aᵀ * (A * K * Aᵀ)⁻¹ * A * K := by
  have hs : Kᵀ = K := hK.1
  have hKu : IsUnit K.det := isUnit_iff_ne_zero.mpr hK.det_pos.ne'
  have hUpd : (Pᵀ * K * P).PosDef := hK.conjTranspose_mul_mul_same (injOfOrtho P hPP)
  have hU : IsUnit (Pᵀ * K * P).det := isUnit_iff_ne_zero.mpr hUpd.det_pos.ne'
  have hU' : IsUnit (Pᵀ * (K * P)).det := by rw [← Matrix.mul_assoc]; exact hU
  have hAP : A = (A * P) * Pᵀ := by
    calc A = A * (B*Bᵀ + P*Pᵀ) := by rw [hC, Matrix.mul_one]
      _ = _ := by rw [Matrix.mul_add, ← Matrix.mul_assoc, hAB, Matrix.zero_mul, zero_add, Matrix.mul_assoc]
  have hsurj : Function.Surjective A.mulVec := by
    have hr : LinearMap.range A.mulVecLin = ⊤ :=
      Submodule.eq_top_of_finrank_eq (by rw [Module.finrank_fintype_fun_eq_card]; exact hA)
    intro y
    obtain ⟨x, hx⟩ := LinearMap.range_eq_top.mp hr y
    exact ⟨x, hx⟩
  have hunit : IsUnit (A * P) := Matrix.mulVec_surjective_iff_isUnit.mp fun y => by
    obtain ⟨x, hx⟩ := hsurj y
    exact ⟨Pᵀ *ᵥ x, by rw [Matrix.mulVec_mulVec, ← hAP, hx]⟩
  have hdet : IsUnit (A * P).det := (Matrix.isUnit_iff_isUnit_det _).mp hunit
  refine ⟨hdet, fun c e => ?_, ?_⟩
  · rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, hAB, Matrix.zero_mulVec, zero_add, Matrix.mulVec_mulVec]
    constructor
    · intro h
      have := congrArg (fun v => (A * P)⁻¹ *ᵥ v) h
      simpa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hdet] using this
    · rintro rfl; simp
  set T := A * P with hT
  have hTt : IsUnit Tᵀ.det := by rw [Matrix.det_transpose]; exact hdet
  have hAKA : A*K*Aᵀ = T*(Pᵀ*K*P)*Tᵀ := by
    rw [hAP, Matrix.transpose_mul, Matrix.transpose_transpose]; simp only [Matrix.mul_assoc]
  have key : K * Aᵀ * (A*K*Aᵀ)⁻¹ * A * K = K * P * (Pᵀ*K*P)⁻¹ * Pᵀ * K := by
    rw [hAKA, Matrix.mul_inv_rev, Matrix.mul_inv_rev, hAP, Matrix.transpose_mul, Matrix.transpose_transpose]
    simp only [Matrix.mul_assoc]
    rw [Matrix.mul_nonsing_inv_cancel_left _ _ hTt, Matrix.nonsing_inv_mul_cancel_left _ _ hdet]
  have hMP : (K - K*P*(Pᵀ*K*P)⁻¹*Pᵀ*K) * P = 0 := by
    rw [Matrix.sub_mul]; simp only [Matrix.mul_assoc]
    rw [Matrix.nonsing_inv_mul _ hU', Matrix.mul_one, sub_self]
  have hPM : Pᵀ * (K - K*P*(Pᵀ*K*P)⁻¹*Pᵀ*K) = 0 := by
    rw [Matrix.mul_sub]; simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc K P, ← Matrix.mul_assoc Pᵀ (K * P), Matrix.mul_nonsing_inv_cancel_left _ _ hU', sub_self]
  rw [key, Matrix.inv_eq_left_inv (nullSchur K hKu B P hBB hPB hC hU)]
  set M := K - K*P*(Pᵀ*K*P)⁻¹*Pᵀ*K with hM
  have hBB' : B*Bᵀ = 1 - P*Pᵀ := eq_sub_of_add_eq hC
  have l : (1 - P*Pᵀ) * M = M := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hPM, Matrix.mul_zero, sub_zero]
  have r : M * (1 - P*Pᵀ) = M := by
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hMP, Matrix.zero_mul, sub_zero]
  calc B * (Bᵀ * K * B - Bᵀ * K * P * (Pᵀ * K * P)⁻¹ * (Pᵀ * K * B)) * Bᵀ
      = (B*Bᵀ) * M * (B*Bᵀ) := by
        rw [hM]; simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    _ = M := by rw [hBB', l, r]
end NullSpace
/-! ## E.7–E.8 Observation model and posterior -/

/-- (E.7) Scaled perturbation of the Riemann variables w = (v + P(ρ), v) about w₀. -/
def scaledObs (P : ℝ → ℝ) (sref ρ v ρ₀ v₀ : ℝ) : Vec := sref⁻¹ • ![v + P ρ - v₀ - P ρ₀, v - v₀]
theorem eqE7 (P : ℝ → ℝ) (sref ρ v ρ₀ v₀ : ℝ) :
    scaledObs P sref ρ v ρ₀ v₀ = sref⁻¹ • ![v + P ρ - v₀ - P ρ₀, v - v₀] := rfl
theorem scaledObsInvariants (P : ℝ → ℝ) (sref ρ v ρ₀ v₀ : ℝ) :
    scaledObs P sref ρ v ρ₀ v₀ = sref⁻¹ • (![v + P ρ, v] - ![v₀ + P ρ₀, v₀]) := by
  unfold scaledObs; congr 1; ext i; fin_cases i <;> simp; ring

/-- ρ̂ = P⁻¹(ŵ₁ - ŵ₂) = √(2 max(ŵ₁ - ŵ₂, 0)/κ) inverts P(ρ) = κρ²/2 on ρ ≥ 0. -/
theorem pressureInverse (κ : ℝ) (hκ : 0 < κ) :
    (∀ z : ℝ, 0 ≤ z → κ * (Real.sqrt (2 * max z 0 / κ))^2 / 2 = z) ∧
    (∀ ρ : ℝ, 0 ≤ ρ → Real.sqrt (2 * max (κ * ρ^2 / 2) 0 / κ) = ρ) := by
  constructor
  · intro z hz
    rw [max_eq_left hz, Real.sq_sqrt (by positivity)]
    field_simp
  · intro ρ hρ
    rw [max_eq_left (by positivity)]
    rw [show 2 * (κ * ρ^2 / 2) / κ = ρ^2 by field_simp]
    exact Real.sqrt_sq hρ

section Posterior
variable {δ O : Type} [Fintype δ] [DecidableEq δ] [Fintype O] [DecidableEq O]

private theorem prodCov (ν : Measure (Space δ)) (ξ : Measure (Space O)) [IsGaussian ν] [IsGaussian ξ]
    (L M : (Space δ × Space O) →L[ℝ] ℝ) :
    covariance L M (ν.prod ξ) = covariance (L.comp (.inl ℝ _ _)) (M.comp (.inl ℝ _ _)) ν
      + covariance (L.comp (.inr ℝ _ _)) (M.comp (.inr ℝ _ _)) ξ := by
  have var (T : (Space δ × Space O) →L[ℝ] ℝ) := variance_dual_prod' (L := T)
    (IsGaussian.memLp_dual ν _ 2 (by simp)) (IsGaussian.memLp_dual ξ _ 2 (by simp))
  have add := var (L+M)
  change variance ((L : _ → ℝ) + (M : _ → ℝ)) (ν.prod ξ) =
    variance (((L.comp (.inl ℝ (Space δ) (Space O))) : Space δ → ℝ) + ((M.comp (.inl ℝ _ _)) : Space δ → ℝ)) ν +
    variance (((L.comp (.inr ℝ (Space δ) (Space O))) : Space O → ℝ) + ((M.comp (.inr ℝ _ _)) : Space O → ℝ)) ξ at add
  rw [variance_add (IsGaussian.memLp_dual (ν.prod ξ) L 2 (by simp)) (IsGaussian.memLp_dual _ M _ (by simp)),
    variance_add (IsGaussian.memLp_dual ν _ 2 (by simp)) (IsGaussian.memLp_dual ν _ 2 (by simp)),
    variance_add (IsGaussian.memLp_dual ξ _ 2 (by simp)) (IsGaussian.memLp_dual ξ _ 2 (by simp)), var L, var M] at add
  linarith

/-- Push-through and Woodbury identities for c ~ N(0, G⁻¹), y = Hc + ϵ, ϵ ~ N(0, σ²I). -/
theorem woodbury (G : Matrix δ δ ℝ) (hG : G.PosDef) (H : Matrix O δ ℝ) (σ : ℝ) (hσ : σ ≠ 0) :
    G⁻¹ * Hᵀ * (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ))⁻¹ =
      (σ^2)⁻¹ • ((G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * Hᵀ) ∧
    G⁻¹ - G⁻¹ * Hᵀ * (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ))⁻¹ * (G⁻¹ * Hᵀ)ᵀ =
      (G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ := by
  have hσ2 : 0 < σ^2 := by positivity
  have hGu : IsUnit G.det := isUnit_iff_ne_zero.mpr hG.det_pos.ne'
  have hs : (G⁻¹)ᵀ = G⁻¹ := hG.inv.1
  have hΛ : (G + (σ^2)⁻¹ • (Hᵀ * H)).PosDef :=
    hG.add_posSemidef ((Matrix.posSemidef_conjTranspose_mul_self H).smul (by positivity))
  have hΛu : IsUnit (G + (σ^2)⁻¹ • (Hᵀ * H)).det := isUnit_iff_ne_zero.mpr hΛ.det_pos.ne'
  have hS : (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ)).PosDef := by
    apply Matrix.PosDef.posSemidef_add (hG.inv.posSemidef.conjTranspose_mul_mul_same Hᵀ)
    rw [Matrix.smul_one_eq_diagonal]
    exact Matrix.posDef_diagonal_iff.mpr fun _ => hσ2
  have hSu : IsUnit (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ)).det := isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  have e : (G + (σ^2)⁻¹ • (Hᵀ * H)) * (G⁻¹ * Hᵀ) =
      ((σ^2)⁻¹ • Hᵀ) * (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ)) := by
    rw [Matrix.add_mul, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hGu, Matrix.one_mul, Matrix.mul_add,
      Matrix.mul_smul, Matrix.mul_one, smul_smul, mul_inv_cancel₀ hσ2.ne', one_smul]
    simp only [Matrix.smul_mul, Matrix.mul_assoc]
    abel
  have push : G⁻¹ * Hᵀ * (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ))⁻¹ =
      (σ^2)⁻¹ • ((G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * Hᵀ) := by
    calc _ = (G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * ((G + (σ^2)⁻¹ • (Hᵀ * H)) * (G⁻¹ * Hᵀ)) *
          (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ))⁻¹ := by
          rw [Matrix.nonsing_inv_mul_cancel_left _ _ hΛu]
      _ = _ := by
          rw [e, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv_cancel_right _ _ hSu, Matrix.mul_smul]
  refine ⟨push, ?_⟩
  have e2 : (G + (σ^2)⁻¹ • (Hᵀ * H)) * G⁻¹ = 1 + (σ^2)⁻¹ • (Hᵀ * H * G⁻¹) := by
    rw [Matrix.add_mul, Matrix.mul_nonsing_inv _ hGu, Matrix.smul_mul]
  have e3 : G⁻¹ = (G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ +
      (σ^2)⁻¹ • ((G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * (Hᵀ * H * G⁻¹)) := by
    calc G⁻¹ = (G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * ((G + (σ^2)⁻¹ • (Hᵀ * H)) * G⁻¹) :=
          (Matrix.nonsing_inv_mul_cancel_left _ _ hΛu).symm
      _ = _ := by rw [e2, Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul]
  rw [push, Matrix.transpose_mul, hs, Matrix.transpose_transpose]
  nth_rewrite 1 [e3]
  simp only [Matrix.smul_mul, Matrix.mul_assoc]
  abel

/-- The observation map c, ϵ ↦ Hc + ϵ. -/
def obsMap (H : Matrix O δ ℝ) : (Space δ × Space O) →L[ℝ] Space O :=
  (matMap H).comp (.fst ℝ _ _) + .snd ℝ _ _

/-- (E.8) Exact Gaussian posterior: the joint law of (y, c) is that of (y, m_c(y) + η) with
η ~ N(0, S_c) independent of y, S_c = (G + σ⁻²HᵀH)⁻¹ and m_c(y) = σ⁻² S_c Hᵀ y. -/
theorem eqE8 (G : Matrix δ δ ℝ) (hG : G.PosDef) (H : Matrix O δ ℝ) (σ : ℝ) (hσ : σ ≠ 0)
    (ν : Measure (Space δ)) (ξ : Measure (Space O)) (hν : normalLaw ν 0 G⁻¹)
    (hξ : normalLaw ξ 0 (σ^2 • (1 : Matrix O O ℝ))) :
    ∃ κ : Measure (Space δ), normalLaw κ 0 (G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ ∧
      (((ν.prod ξ).map (obsMap H)).prod κ).map
        (fun x => (x.1, ((σ^2)⁻¹ • ((G + (σ^2)⁻¹ • (Hᵀ * H))⁻¹ * Hᵀ)) *ᵥ x.1 + x.2)) =
      (ν.prod ξ).map (fun z => (obsMap H z, z.1)) := by
  letI := hν.1
  letI := hξ.1
  let X := obsMap H
  let Y : (Space δ × Space O) →L[ℝ] Space δ := .fst ℝ _ _
  have hl (i : O) : (coord X i).comp (.inl ℝ _ _) = coord (matMap H) i := by
    ext c; simp [coord, X, obsMap]
  have hr (i : O) : (coord X i).comp (.inr ℝ _ _) = ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : O => ℝ) i := by
    ext e; simp [coord, X, obsMap]
  have yl (i : δ) : (coord Y i).comp (.inl ℝ _ _) = ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : δ => ℝ) i := by
    ext c; simp [coord, Y]
  have yr (i : δ) : (coord Y i).comp (.inr ℝ _ _) = 0 := by
    ext e; simp [coord, Y]
  have cXX : crossGram (ν.prod ξ) X X = H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ) := by
    ext i j
    change covariance (coord X i) (coord X j) (ν.prod ξ) = _
    rw [prodCov, hl, hl, hr, hr, Matrix.add_apply]
    have a1 : covariance (coord (matMap H) i) (coord (matMap H) j) ν = (H * G⁻¹ * Hᵀ) i j := by
      have := congrFun (congrFun (crossLin ν H H) i) j
      rw [hν.2.2] at this; exact this
    have a2 : covariance (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : O => ℝ) i)
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : O => ℝ) j) ξ = (σ^2 • (1 : Matrix O O ℝ)) i j :=
      congrFun (congrFun hξ.2.2 i) j
    rw [a1, a2]
  have cYX : crossGram (ν.prod ξ) Y X = G⁻¹ * Hᵀ := by
    ext i j
    change covariance (coord Y i) (coord X j) (ν.prod ξ) = _
    rw [prodCov, yl, yr, hl, hr]
    simp only [ContinuousLinearMap.coe_zero', covariance_zero_left, add_zero]
    have := congrFun (congrFun (crossIdLin ν H) i) j
    rw [hν.2.2] at this; exact this
  have cYY : crossGram (ν.prod ξ) Y Y = G⁻¹ := by
    ext i j
    change covariance (coord Y i) (coord Y j) (ν.prod ξ) = _
    rw [prodCov, yl, yl, yr, yr]
    simp only [ContinuousLinearMap.coe_zero', covariance_zero_left, add_zero]
    exact congrFun (congrFun hν.2.2 i) j
  have hx (i : O) : (∫ z, coord X i z ∂(ν.prod ξ)) = 0 := by
    change (∫ z, coord (matMap H) i z.1 + z.2 i ∂(ν.prod ξ)) = 0
    have i1 : Integrable (fun z : Space δ × Space O => coord (matMap H) i z.1) (ν.prod ξ) :=
      ((IsGaussian.memLp_dual ν (coord (matMap H) i) 2 (by simp)).comp_fst ξ).integrable one_le_two
    have i2 : Integrable (fun z : Space δ × Space O => z.2 i) (ν.prod ξ) :=
      ((IsGaussian.memLp_dual ξ (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : O => ℝ) i) 2
        (by simp)).comp_snd ν).integrable one_le_two
    rw [integral_add i1 i2,
      integral_fun_fst (fun c => coord (matMap H) i c), integral_fun_snd (fun e : Space O => e i)]
    simp only [measureReal_univ_eq_one, one_smul]
    rw [linMean ν H hν.2.1 i]
    have := congrFun hξ.2.1 i
    simp only [mean, Pi.zero_apply] at this
    rw [this, add_zero]
  have hy (i : δ) : (∫ z, coord Y i z ∂(ν.prod ξ)) = 0 := by
    change (∫ z, z.1 i ∂(ν.prod ξ)) = 0
    rw [integral_fun_fst (fun c : Space δ => c i)]
    simp only [measureReal_univ_eq_one, one_smul]
    exact congrFun hν.2.1 i
  have hu : IsUnit (crossGram (ν.prod ξ) X X).det := by
    rw [cXX]
    have hS : (H * G⁻¹ * Hᵀ + σ^2 • (1 : Matrix O O ℝ)).PosDef := by
      apply Matrix.PosDef.posSemidef_add (hG.inv.posSemidef.conjTranspose_mul_mul_same Hᵀ)
      rw [Matrix.smul_one_eq_diagonal]
      exact Matrix.posDef_diagonal_iff.mpr fun _ => by positivity
    exact isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  obtain ⟨κ, hκ, hj⟩ := conditionalLaw (ν.prod ξ) X Y hx hy hu
  rw [cXX, cYX] at hj
  rw [cXX, cYX, cYY] at hκ
  obtain ⟨w1, w2⟩ := woodbury G hG H σ hσ
  rw [w2] at hκ
  rw [w1] at hj
  exact ⟨κ, hκ, hj⟩
end Posterior

/-! ## E.9–E.11 HC-GP–LWR -/

/-- (E.9) Operator family (i): (∂ₜ + λ∂ₓ)u. -/
theorem eqE9 (l : ℝ) (u : Field) (s : Site) : adv l u s = dt u s + l * dx u s := rfl

private theorem dtF {f : Field} (hf : Differentiable ℝ f) (s : Site) : dt f s = fderiv ℝ f s (0, 1) := by
  have h1 : HasDerivAt (fun t : ℝ => ((s.1, t) : Site)) ((0:ℝ), (1:ℝ)) s.2 :=
    (hasDerivAt_const s.2 s.1).prodMk (hasDerivAt_id s.2)
  exact ((hf (s.1, s.2)).hasFDerivAt.comp_hasDerivAt s.2 h1).deriv
private theorem dxF {f : Field} (hf : Differentiable ℝ f) (s : Site) : dx f s = fderiv ℝ f s (1, 0) := by
  have h1 : HasDerivAt (fun x : ℝ => ((x, s.2) : Site)) ((1:ℝ), (0:ℝ)) s.1 :=
    (hasDerivAt_id s.1).prodMk (hasDerivAt_const s.1 s.2)
  exact ((hf (s.1, s.2)).hasFDerivAt.comp_hasDerivAt s.1 h1).deriv

/-- (E.10) Operator family (ii) for u ∈ C²: (∂ₜ + c_f∂ₓ)(∂ₜ - c_b∂ₓ)u = uₜₜ + (c_f - c_b)uₜₓ - c_f c_b uₓₓ. -/
theorem eqE10 (cf cb : ℝ) (u : Field) (hu : ContDiff ℝ 2 u) (s : Site) :
    adv cf (adv (-cb) u) s = dt (dt u) s + (cf - cb) * dt (dx u) s - cf * cb * dx (dx u) s := by
  have hd : Differentiable ℝ u := hu.differentiable (by decide)
  have hdF : Differentiable ℝ (fderiv ℝ u) := (hu.fderiv_right (m := 1) (by decide)).differentiable le_rfl
  have pt : dt u = fun z => fderiv ℝ u z (0, 1) := funext (dtF hd)
  have px : dx u = fun z => fderiv ℝ u z (1, 0) := funext (dxF hd)
  have dv (v : Site) : Differentiable ℝ (fun z => fderiv ℝ u z v) :=
    fun z => (hdF z).clm_apply (differentiableAt_const v)
  have second (v w : Site) (z : Site) :
      fderiv ℝ (fun z => fderiv ℝ u z v) z w = fderiv ℝ (fderiv ℝ u) z w v := by
    rw [fderiv_clm_apply (hdF z) (differentiableAt_const v)]; simp
  have symm := (hu.contDiffAt (x := s)).isSymmSndFDerivAt (by simp)
  have ha : adv (-cb) u = fun z => fderiv ℝ u z (0, 1) + -cb * fderiv ℝ u z (1, 0) := by
    funext z; simp only [adv, pt, px]
  have hda : Differentiable ℝ (fun z => fderiv ℝ u z (0, 1) + -cb * fderiv ℝ u z (1, 0)) :=
    (dv _).add ((dv _).const_mul _)
  change dt (adv (-cb) u) s + cf * dx (adv (-cb) u) s = _
  rw [ha, pt, px, dtF hda, dxF hda, dtF (dv _), dtF (dv _), dxF (dv _),
    fderiv_fun_add (dv _ s) ((dv _ s).const_mul _), fderiv_const_mul (dv _ s)]
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply, smul_eq_mul, second]
  rw [symm (1, 0) (0, 1)]
  ring

/-- In (ii), ∂ₜₓ is discretized by central differences in x followed by t. -/
theorem mixedStencil (u : ℕ → ℕ → ℝ) (Δt Δx : ℝ) (ht : Δt ≠ 0) (hx : Δx ≠ 0) (i j : ℕ) :
    (u (i+1) (j+1) - u (i+1) (j-1) - u (i-1) (j+1) + u (i-1) (j-1)) / (4*Δt*Δx) =
      ((u (i+1) (j+1) - u (i+1) (j-1)) / (2*Δx) - (u (i-1) (j+1) - u (i-1) (j-1)) / (2*Δx)) / (2*Δt) := by
  field_simp; ring

section LWR
variable {O δ : Type} [Fintype O] [Fintype δ]

/-- (E.11) Observation matrix of HC-GP–LWR for standardized density and speed. -/
def lwrH (BO : Matrix O δ ℝ) (γ sr sv : ℝ) : Matrix (O ⊕ O) δ ℝ := Matrix.fromRows BO ((γ * (sr / sv)) • BO)
theorem eqE11 (BO : Matrix O δ ℝ) (γ sr sv : ℝ) :
    lwrH BO γ sr sv = Matrix.fromRows BO ((γ * (sr / sv)) • BO) := rfl

/-- With u = B_O c, ρ = ρ̄ + s_ρ u and v = v̄ + γ s_ρ u (δv = γδρ), H c stacks the standardized
density and speed. -/
theorem lwrObs (BO : Matrix O δ ℝ) (γ sr sv rbar vbar : ℝ) (hr : sr ≠ 0) (hv : sv ≠ 0) (c : δ → ℝ) :
    lwrH BO γ sr sv *ᵥ c = Sum.elim (fun o => ((rbar + sr * (BO *ᵥ c) o) - rbar) / sr)
      (fun o => ((vbar + γ * sr * (BO *ᵥ c) o) - vbar) / sv) := by
  rw [lwrH, Matrix.fromRows_mulVec]
  ext (o | o)
  · simp only [Sum.elim_inl]; field_simp; ring
  · simp only [Sum.elim_inr, Matrix.smul_mulVec, Pi.smul_apply, smul_eq_mul]; field_simp; ring
end LWR

/-! ## E.12 Null-space floor -/

/-- (E.12) The floor is a min over candidates of a least-squares problem; both minima are attained,
and no reconstruction w₀ + s_ref B c with the reference w₀ cancelling falls below it. -/
theorem eqE12 {K T D : Type*} [Fintype K] [Nonempty K] [Fintype T] [Fintype D]
    (y : K → EuclideanSpace ℝ T) (B : K → EuclideanSpace ℝ D →ₗ[ℝ] EuclideanSpace ℝ T) (N : ℝ) :
    let err := fun k c => ‖y k - B k c‖ / Real.sqrt (2*N)
    (∃ k c, (⨅ k, ⨅ c, err k c) = err k c ∧ ∀ k' c', err k c ≤ err k' c') ∧
    ∀ k c (w₀ : EuclideanSpace ℝ T) (s : ℝ), s ≠ 0 →
      (⨅ k, ⨅ c, err k c) ≤ ‖(w₀ + s • B k c) - (w₀ + s • y k)‖ / (|s| * Real.sqrt (2*N)) := by
  intro err
  have nn (k c) : 0 ≤ err k c := div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have bdd (k) : BddBelow (Set.range fun c => err k c) := ⟨0, by rintro _ ⟨c, rfl⟩; exact nn k c⟩
  have bdd' : BddBelow (Set.range fun k => ⨅ c, err k c) :=
    ⟨0, by rintro _ ⟨k, rfl⟩; exact le_ciInf fun c => nn k c⟩
  have le (k c) : (⨅ k, ⨅ c, err k c) ≤ err k c := (ciInf_le bdd' k).trans (ciInf_le (bdd k) c)
  have inner (k) : ∃ c, ∀ c', err k c ≤ err k c' := by
    let R := LinearMap.range (B k)
    obtain ⟨c, hc⟩ := LinearMap.mem_range.mp (R.starProjection_apply_mem (y k))
    refine ⟨c, fun c' => div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)⟩
    rw [hc, Submodule.starProjection_minimal (y k)]
    exact ciInf_le ⟨0, by rintro _ ⟨u, rfl⟩; exact norm_nonneg _⟩ (⟨B k c', LinearMap.mem_range_self _ _⟩ : R)
  choose c hc using inner
  obtain ⟨k₀, hk₀⟩ := Finite.exists_min (fun k => err k (c k))
  have best (k' c') : err k₀ (c k₀) ≤ err k' c' := (hk₀ k').trans (hc k' c')
  refine ⟨⟨k₀, c k₀, le_antisymm (le k₀ (c k₀)) (le_ciInf fun k => le_ciInf fun c' => best k c'), best⟩, ?_⟩
  intro k c' w₀ s hs
  have e : (w₀ + s • B k c') - (w₀ + s • y k) = s • (B k c' - y k) := by
    rw [smul_sub]; abel
  rw [e, norm_smul, Real.norm_eq_abs, norm_sub_rev, mul_div_mul_left _ _ (abs_ne_zero.mpr hs)]
  exact le k c'
end PEGP
