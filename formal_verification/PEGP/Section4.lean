import PEGP.Angles
import PEGP.Evaluation

noncomputable section
namespace PEGP
open scoped Matrix BigOperators

/-! Section 4: Edie cell states (78), null-space floor (83), kernel CKA (84), principal angles (85). -/

/-- (78) Edie's definitions from the total time spent and the total distance travelled. -/
def edieDensity (T Δx Δt : ℝ) := T / (Δx * Δt)
def edieFlow (D Δx Δt : ℝ) := D / (Δx * Δt)
def edieSpeed (T D : ℝ) := D / T
theorem eq78 {V : Type*} (vehicles : Finset V) (time dist : V → ℝ) (Δx Δt : ℝ) :
    let T := ∑ k ∈ vehicles, time k
    let D := ∑ k ∈ vehicles, dist k
    edieDensity T Δx Δt = T / (Δx * Δt) ∧ edieFlow D Δx Δt = D / (Δx * Δt) ∧
      edieSpeed T D = D / T := ⟨rfl, rfl, rfl⟩
theorem edieFundamental (T D Δx Δt : ℝ) (hT : T ≠ 0) :
    edieFlow D Δx Δt = edieDensity T Δx Δt * edieSpeed T D := by
  unfold edieFlow edieDensity edieSpeed; field_simp

/-- (83) The floor is attained by the orthogonal projection onto ker A. -/
theorem eq83 {ι κ : Type*} [Fintype ι] [Fintype κ]
    (A : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ κ) (y : EuclideanSpace ℝ ι) (N : ℝ) :
    let K := LinearMap.ker A
    let z := K.starProjection y
    A z = 0 ∧ ‖y - z‖ = ⨅ w : K, ‖y - w‖ ∧
      ∀ w, A w = 0 → ‖y - z‖ / Real.sqrt (2*N) ≤ ‖y - w‖ / Real.sqrt (2*N) := by
  intro K z
  have hz : z ∈ K := K.starProjection_apply_mem y
  refine ⟨hz, Submodule.starProjection_minimal y, fun w hw => ?_⟩
  apply div_le_div_of_nonneg_right _ (Real.sqrt_nonneg _)
  rw [Submodule.starProjection_minimal y]
  exact ciInf_le ⟨0, by rintro _ ⟨u, rfl⟩; exact norm_nonneg _⟩ (⟨w, hw⟩ : K)

/-- No estimate that satisfies one of the candidate constraints exactly has a test error
below the floor, the minimum over candidates and null-space states. -/
theorem floorLowerBound {ι κ τ ι' : Type*} [Fintype ι] [Fintype κ]
    (A : τ → EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ κ) (R : EuclideanSpace ℝ ι →ₗ[ℝ] ι' → ℝ)
    (err : (ι' → ℝ) → ℝ) (herr : ∀ v, 0 ≤ err v) (y : EuclideanSpace ℝ ι)
    (k : τ) (w : EuclideanSpace ℝ ι) (hw : A k w = 0) :
    (⨅ j, ⨅ u : LinearMap.ker (A j), err (R (y - u))) ≤ err (R (y - w)) := by
  have bdd (j : τ) : BddBelow (Set.range fun u : LinearMap.ker (A j) => err (R (y - u))) :=
    ⟨0, by rintro _ ⟨u, rfl⟩; exact herr _⟩
  refine (ciInf_le ⟨0, ?_⟩ k).trans (ciInf_le (bdd k) (⟨w, hw⟩ : LinearMap.ker (A k)))
  rintro _ ⟨j, rfl⟩
  exact le_ciInf fun u => herr _

/-! (84): CKA of centered covariance matrices. -/

def centering (n : ℕ) : Matrix (Fin n) (Fin n) ℝ := 1 - (1 / (n : ℝ)) • Matrix.of fun _ _ => 1
def frobInner {I J : Type*} [Fintype I] [Fintype J] (A B : Matrix I J ℝ) := ∑ i, ∑ j, A i j * B i j
def ckaKernel {n : ℕ} (Kp Kr : Matrix (Fin n) (Fin n) ℝ) :=
  let P := centering n * Kp * centering n
  let Q := centering n * Kr * centering n
  frobInner P Q / (frob P * frob Q)

theorem eq84 {n : ℕ} (Kp Kr : Matrix (Fin n) (Fin n) ℝ) :
    ckaKernel Kp Kr = frobInner (centering n * Kp * centering n) (centering n * Kr * centering n) /
      (frob (centering n * Kp * centering n) * frob (centering n * Kr * centering n)) := rfl

private theorem frobInner_trace {I J : Type*} [Fintype I] [Fintype J] (A B : Matrix I J ℝ) :
    frobInner A B = Matrix.trace (A * Bᵀ) := by
  simp [frobInner, Matrix.trace, Matrix.mul_apply]
private theorem frob_sq {I J : Type*} [Fintype I] [Fintype J] (A : Matrix I J ℝ) :
    frob A ^ 2 = frobInner A A := by
  unfold frob frobInner
  rw [Real.sq_sqrt (by positivity)]
  simp [sq]
private theorem frob_eq {I J : Type*} [Fintype I] [Fintype J] (A : Matrix I J ℝ) :
    frob A = Real.sqrt (frobInner A A) := by
  simp [frob, frobInner, sq]
private theorem gramInner {n p q : Type*} [Fintype n] [Fintype p] [Fintype q]
    (A : Matrix n p ℝ) (B : Matrix n q ℝ) :
    frobInner (A * Aᵀ) (B * Bᵀ) = frob (Aᵀ * B) ^ 2 := by
  rw [frob_sq, frobInner_trace, frobInner_trace]
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
  conv_lhs => rw [Matrix.mul_assoc, Matrix.trace_mul_comm]
  simp only [Matrix.mul_assoc]
private theorem gramFrob {n p : Type*} [Fintype n] [Fintype p] (A : Matrix n p ℝ) :
    frob (A * Aᵀ) = frob (Aᵀ * A) := by
  have h : frobInner (A * Aᵀ) (A * Aᵀ) = frobInner (Aᵀ * A) (Aᵀ * A) := by
    rw [frobInner_trace, frobInner_trace]
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
    conv_lhs => rw [Matrix.mul_assoc, Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  rw [frob_eq, frob_eq, h]

private theorem centering_mul {n p : ℕ} (X : Matrix (Fin n) (Fin p) ℝ) :
    centering n * X = centered X := by
  ext i j
  simp [centering, centered, Matrix.mul_apply, div_eq_inv_mul, sub_mul, Finset.sum_sub_distrib,
    Matrix.one_apply, Finset.mul_sum]
private theorem centering_transpose (n : ℕ) : (centering n)ᵀ = centering n := by
  ext i j
  simp [centering, Matrix.one_apply, eq_comm]

private theorem centeredGram {n p : ℕ} (X : Matrix (Fin n) (Fin p) ℝ) :
    centering n * (X * Xᵀ) * centering n = centered X * (centered X)ᵀ := by
  rw [← centering_mul, Matrix.transpose_mul, centering_transpose, Matrix.mul_assoc, Matrix.mul_assoc,
    Matrix.mul_assoc]

/-- The kernel form equals the linear CKA of any feature matrices with X Xᵀ = K_phys, Y Yᵀ = K_res. -/
theorem ckaKernelLinear {n p q : ℕ} (X : Matrix (Fin n) (Fin p) ℝ) (Y : Matrix (Fin n) (Fin q) ℝ) :
    ckaKernel (X * Xᵀ) (Y * Yᵀ) = cka X Y := by
  unfold ckaKernel cka
  simp only
  rw [centeredGram, centeredGram, gramInner, gramFrob, gramFrob]

private theorem frobInner_le {I J : Type*} [Fintype I] [Fintype J] (A B : Matrix I J ℝ) :
    frobInner A B ≤ frob A * frob B := by
  unfold frobInner frob
  simp_rw [← Finset.sum_product']
  exact Real.sum_mul_le_sqrt_mul_sqrt _ _ _

theorem ckaUnit {n p q : ℕ} (X : Matrix (Fin n) (Fin p) ℝ) (Y : Matrix (Fin n) (Fin q) ℝ) :
    0 ≤ ckaKernel (X * Xᵀ) (Y * Yᵀ) ∧ ckaKernel (X * Xᵀ) (Y * Yᵀ) ≤ 1 := by
  unfold ckaKernel
  simp only
  rw [centeredGram, centeredGram]
  have h0 (M : Matrix (Fin n) (Fin n) ℝ) : 0 ≤ frob M := Real.sqrt_nonneg _
  have num : 0 ≤ frobInner (centered X * (centered X)ᵀ) (centered Y * (centered Y)ᵀ) := by
    rw [gramInner]; positivity
  refine ⟨div_nonneg num (mul_nonneg (h0 _) (h0 _)), ?_⟩
  rcases (mul_nonneg (h0 (centered X * (centered X)ᵀ)) (h0 (centered Y * (centered Y)ᵀ))).eq_or_lt
    with h | h
  · rw [← h, div_zero]; exact zero_le_one
  · exact (div_le_one h).mpr (frobInner_le _ _)

/-- Every pair of positive semidefinite matrices has Gram factors, so CKA ∈ [0,1] for covariances. -/
theorem ckaUnitPSD {n : ℕ} (Kp Kr : Matrix (Fin n) (Fin n) ℝ) (hp : Kp.PosSemidef) (hr : Kr.PosSemidef) :
    0 ≤ ckaKernel Kp Kr ∧ ckaKernel Kp Kr ≤ 1 := by
  obtain ⟨B, rfl⟩ := Matrix.posSemidef_iff_eq_conjTranspose_mul_self.mp hp
  obtain ⟨C, rfl⟩ := Matrix.posSemidef_iff_eq_conjTranspose_mul_self.mp hr
  have e (M : Matrix (Fin n) (Fin n) ℝ) : Mᴴ * M = Mᵀ * Mᵀᵀ := by
    rw [Matrix.transpose_transpose, Matrix.conjTranspose_eq_transpose_of_trivial]
  rw [e B, e C]
  exact ckaUnit _ _

private theorem frob_smul {I J : Type*} [Fintype I] [Fintype J] (a : ℝ) (A : Matrix I J ℝ) (ha : 0 ≤ a) :
    frob (a • A) = a * frob A := by
  unfold frob
  simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
  rw [Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq ha]

theorem ckaScale {n : ℕ} (Kp Kr : Matrix (Fin n) (Fin n) ℝ) (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    ckaKernel (a • Kp) (b • Kr) = ckaKernel Kp Kr := by
  unfold ckaKernel
  simp only [Matrix.mul_smul, Matrix.smul_mul, frob_smul _ _ ha.le, frob_smul _ _ hb.le]
  have hi : frobInner (a • (centering n * Kp * centering n)) (b • (centering n * Kr * centering n)) =
      a * b * frobInner (centering n * Kp * centering n) (centering n * Kr * centering n) := by
    simp only [frobInner, Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [hi]
  rcases eq_or_ne (frob (centering n * Kp * centering n) * frob (centering n * Kr * centering n)) 0
    with h | h
  · have h' : a * frob (centering n * Kp * centering n) * (b * frob (centering n * Kr * centering n)) = 0 := by
      rw [show a * frob (centering n * Kp * centering n) * (b * frob (centering n * Kr * centering n)) =
        a * b * (frob (centering n * Kp * centering n) * frob (centering n * Kr * centering n)) by ring, h,
        mul_zero]
    rw [h, h', div_zero, div_zero]
  · field_simp

theorem ckaRotation {n p q : ℕ} (X : Matrix (Fin n) (Fin p) ℝ) (Y : Matrix (Fin n) (Fin q) ℝ)
    (Q : Matrix (Fin p) (Fin p) ℝ) (R : Matrix (Fin q) (Fin q) ℝ) (hQ : Q * Qᵀ = 1) (hR : R * Rᵀ = 1) :
    cka (X * Q) (Y * R) = cka X Y := by
  rw [← ckaKernelLinear, ← ckaKernelLinear, Matrix.transpose_mul, Matrix.transpose_mul,
    show X * Q * (Qᵀ * Xᵀ) = X * Xᵀ by rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul],
    show Y * R * (Rᵀ * Yᵀ) = Y * Yᵀ by rw [Matrix.mul_assoc, ← Matrix.mul_assoc R, hR, Matrix.one_mul]]

/-! (85): principal angles between orthonormal leading eigenvectors. -/

theorem eq85 (n r : ℕ) (Up Ur : Matrix (Fin n) (Fin r) ℝ) :
    (∃ (U : Matrix (Fin r) (Fin (min r r)) ℝ) (V : Matrix (Fin r) (Fin (min r r)) ℝ)
      (σ : Fin (min r r) → ℝ), Uᵀ*U = 1 ∧ Vᵀ*V = 1 ∧ (∀ i, 0 ≤ σ i) ∧
      Antitone σ ∧ Upᵀ*Ur = U * Matrix.diagonal σ * Vᵀ) ∧
    ∀ σ : ℝ, principalDegrees σ = 180/Real.pi * Real.arccos σ :=
  ⟨principalSVD n r r Up Ur, principalDegreesDef⟩

/-- For orthonormal columns the singular values lie in [0,1], so every angle lies in [0°,90°]. -/
theorem anglesRange {n r k : ℕ} (Up Ur : Matrix (Fin n) (Fin r) ℝ) (hp : Upᵀ * Up = 1) (hr : Urᵀ * Ur = 1)
    (U V : Matrix (Fin r) (Fin k) ℝ) (σ : Fin k → ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1)
    (hσ : ∀ i, 0 ≤ σ i) (h : Upᵀ * Ur = U * Matrix.diagonal σ * Vᵀ) (i : Fin k) :
    σ i ≤ 1 ∧ 0 ≤ principalDegrees (σ i) ∧ principalDegrees (σ i) ≤ 90 := by
  let P := Up * U
  let S := Ur * V
  have hd : Pᵀ * S = Matrix.diagonal σ := calc
    Pᵀ * S = Uᵀ * (Upᵀ * Ur) * V := by simp only [P, S, Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Uᵀ * (U * Matrix.diagonal σ * Vᵀ) * V := by rw [h]
    _ = (Uᵀ * U) * Matrix.diagonal σ * (Vᵀ * V) := by simp only [Matrix.mul_assoc]
    _ = Matrix.diagonal σ := by rw [hU, hV, Matrix.one_mul, Matrix.mul_one]
  have hP : Pᵀ * P = 1 := calc
    Pᵀ * P = Uᵀ * (Upᵀ * Up) * U := by simp only [P, Matrix.transpose_mul, Matrix.mul_assoc]
    _ = 1 := by rw [hp, Matrix.mul_one, hU]
  have hS : Sᵀ * S = 1 := calc
    Sᵀ * S = Vᵀ * (Urᵀ * Ur) * V := by simp only [S, Matrix.transpose_mul, Matrix.mul_assoc]
    _ = 1 := by rw [hr, Matrix.mul_one, hV]
  have e1 : σ i = ∑ m, P m i * S m i := by
    have := congrFun (congrFun hd i) i
    simpa [Matrix.mul_apply] using this.symm
  have e2 : ∑ m, P m i ^ 2 = 1 := by
    have := congrFun (congrFun hP i) i
    simpa [Matrix.mul_apply, sq] using this
  have e3 : ∑ m, S m i ^ 2 = 1 := by
    have := congrFun (congrFun hS i) i
    simpa [Matrix.mul_apply, sq] using this
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun m => P m i) (fun m => S m i)
  rw [← e1, e2, e3, one_mul] at cs
  have h1 : σ i ≤ 1 := by nlinarith [hσ i]
  refine ⟨h1, ?_, ?_⟩
  · unfold principalDegrees
    exact mul_nonneg (div_nonneg (by norm_num) Real.pi_pos.le) (Real.arccos_nonneg _)
  · unfold principalDegrees
    have ha := Real.arccos_le_pi_div_two.mpr (hσ i)
    calc 180 / Real.pi * Real.arccos (σ i) ≤ 180 / Real.pi * (Real.pi / 2) :=
          mul_le_mul_of_nonneg_left ha (div_nonneg (by norm_num) Real.pi_pos.le)
      _ = 90 := by field_simp; ring
end PEGP
