import PEGP.Inference

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Filter
open scoped Matrix Topology
def inverseState (Pinv : ℝ → ℝ) (w : Vec) : Vec := ![Pinv (w 0-w 1), w 1]
theorem eq75 (P : OpenPartialHomeomorph ℝ ℝ) (w : Vec) :
    inverseState P.symm w = ![P.symm (w 0-w 1),w 1] := rfl
def jac (p : ℝ) : Mat := !![1/p,-(1/p);0,1]

theorem inverseVariation (P : OpenPartialHomeomorph ℝ ℝ) (w h : Vec)
    (ht : w 0-w 1 ∈ P.target) (hd : DifferentiableAt ℝ P (P.symm (w 0-w 1)))
    (hn : deriv P (P.symm (w 0-w 1)) ≠ 0) :
    ∀ i, HasDerivAt (fun e : ℝ => inverseState P.symm (w + e • h) i)
      ((jac (deriv P (P.symm (w 0-w 1))) *ᵥ h) i) 0 := by
  intro i
  have path (j : Fin 2) : HasDerivAt (fun e : ℝ => w j + e*h j) (h j) 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const (h j)).const_add (w j)
  fin_cases i
  · have hi := P.hasDerivAt_symm ht hn hd.hasDerivAt
    have hp := (path 0).sub (path 1)
    have hc := (show HasDerivAt P.symm (deriv P (P.symm (w 0-w 1)))⁻¹
        ((w 0+0*h 0)-(w 1+0*h 1)) by simpa using hi).comp 0 hp
    convert hc using 1
    simp [jac, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    ring
  · simpa [inverseState,jac,Matrix.mulVec,dotProduct,Fin.sum_univ_two] using path 1

theorem eq77 (P : OpenPartialHomeomorph ℝ ℝ) (r v : ℝ) (w : Vec) :
    (![r,v] : Vec) + jac (deriv P r) *ᵥ (w - ![v+P r,v]) =
    (![r - P r/deriv P r,0] : Vec) + jac (deriv P r) *ᵥ w := by
  funext i
  fin_cases i <;> simp [jac,dotProduct,Fin.sum_univ_two, Matrix.vecHead, Matrix.vecTail] <;> ring

abbrev Cell (n m : ℕ) := Fin n × Fin m
def evalCells {n m : ℕ} (gt obs : Finset (Cell n m)) := gt \ obs
theorem eq79 {n m : ℕ} (gt obs : Finset (Cell n m)) :
    evalCells gt obs = gt \ obs ∧ (evalCells gt obs).card = (gt \ obs).card := ⟨rfl,rfl⟩
def mae {I : Type*} (cells : Finset I) (pred truth : I → ℝ) :=
  (1/(cells.card : ℝ))*∑ i ∈ cells, |pred i-truth i|
def rmse {I : Type*} (cells : Finset I) (pred truth : I → ℝ) :=
  Real.sqrt ((1/(cells.card : ℝ))*∑ i ∈ cells, (pred i-truth i)^2)
theorem eq80 {n m : ℕ} (cells : Finset (Cell n m)) (pred truth : Cell n m → ℝ) :
    mae cells pred truth = (1/(cells.card : ℝ))*∑ i ∈ cells, |pred i-truth i| := rfl
theorem eq81 {n m : ℕ} (cells : Finset (Cell n m)) (pred truth : Cell n m → ℝ) :
    rmse cells pred truth = Real.sqrt ((1/(cells.card : ℝ))*∑ i ∈ cells, (pred i-truth i)^2) := rfl
theorem eq82 (r v p d : ℝ) (hr : 0 ≤ r) (hp : 0 < p) (ha : -1 ≤ d/p) (hb : d/p ≤ 0) :
    v-r*p ≤ v+r*d ∧ v+r*d ≤ v := by
  have h := (le_div_iff₀ hp).mp ha
  have k : d ≤ 0 := by simpa using (div_le_iff₀ hp).mp hb
  constructor <;> nlinarith [mul_nonneg hr (show 0 ≤ d+p by linarith), mul_nonpos_of_nonneg_of_nonpos hr k]

def centered {I J : Type*} [Fintype I] (X : Matrix I J ℝ) : Matrix I J ℝ :=
  fun i j => X i j - (∑ k, X k j)/Fintype.card I
def frob {I J : Type*} [Fintype I] [Fintype J] (A : Matrix I J ℝ) :=
  Real.sqrt (∑ i, ∑ j, (A i j)^2)
def cka {I J K : Type*} [Fintype I] [Fintype J] [Fintype K] (X : Matrix I J ℝ) (Y : Matrix I K ℝ) :=
  frob ((centered X)ᵀ * centered Y)^2 /
    (frob ((centered X)ᵀ * centered X) * frob ((centered Y)ᵀ * centered Y))
/-- Linear CKA of feature matrices; Eq. (84) equals it (`ckaKernelLinear`). -/
theorem ckaFeature {I J K : Type*} [Fintype I] [Fintype J] [Fintype K] (X : Matrix I J ℝ) (Y : Matrix I K ℝ) :
    cka X Y = frob ((centered X)ᵀ * centered Y)^2 /
      (frob ((centered X)ᵀ * centered X) * frob ((centered Y)ᵀ * centered Y)) := rfl
def principalDegrees (σ : ℝ) := 180 / Real.pi * Real.arccos σ
/-- Angle in degrees, used in Eq. (85). -/
theorem principalDegreesDef (σ : ℝ) : principalDegrees σ = 180/Real.pi * Real.arccos σ := rfl

theorem eq86 (P : OpenPartialHomeomorph ℝ ℝ) (w : Vec) : inverseState P.symm w 1 = w 1 := rfl
theorem eq87 (P : OpenPartialHomeomorph ℝ ℝ) (r v : ℝ) (hr : r ∈ P.source) :
    P.symm ((v+P r)-v) = r := by simp [P.left_inv hr]
def plusNoise (S Λ : Mat) := S + Λ
theorem eq88 (S Λ : Mat) : plusNoise S Λ = S + Λ := rfl
theorem eq89 (P : OpenPartialHomeomorph ℝ ℝ) (m : Vec) : inverseState P.symm m 0 = P.symm (m 0-m 1) := rfl
theorem eq90 (q : Measure Vec) [IsGaussian q] :
    variance (fun w => w 1) q = cov q 1 1 ∧
    dotProduct (![0,1] : Vec) ((cov q) *ᵥ ![0,1]) = cov q 1 1 := by
  constructor
  · exact (covariance_self (measurable_pi_apply (1:Fin 2)).aemeasurable).symm
  · simp [Matrix.mulVec,dotProduct,Fin.sum_univ_two]

theorem eq92 (P : OpenPartialHomeomorph ℝ ℝ) (w h : Vec)
    (ht : w 0-w 1 ∈ P.target) (hd : DifferentiableAt ℝ P (P.symm (w 0-w 1)))
    (hn : deriv P (P.symm (w 0-w 1)) ≠ 0) :
    ∀ i, deriv (fun e : ℝ => inverseState P.symm (w + e • h) i) 0 =
      ((jac (deriv P (P.symm (w 0-w 1))) *ᵥ h) i) :=
  fun i => (inverseVariation P w h ht hd hn i).deriv

variable {Ω : Type*} [MeasurableSpace Ω] (q : Measure Ω) [IsProbabilityMeasure q]
theorem eq93 (μ scale : ℝ) (X E : Ω → ℝ) (hx : MemLp X 2 q) (he : MemLp E 2 q)
    (hi : IndepFun X E q) : variance (fun ω => μ+scale*(X ω+E ω)) q =
    scale^2 * (variance X q + variance E q) := by
  calc
    _ = variance (fun ω => scale*(X ω+E ω)) q := variance_const_add (((hx.add he).const_mul scale).aestronglyMeasurable) μ
    _ = _ := by rw [variance_mul, hi.variance_fun_add hx he]
theorem eq94 (μ scale : ℝ) (X E : Ω → ℝ) (hx : MemLp X 2 q) (he : MemLp E 2 q)
    (hi : IndepFun X E q) : variance (fun ω => μ+scale*(X ω+E ω)) q =
    scale^2 * (variance X q + variance E q) := eq93 q μ scale X E hx he hi
theorem eq95 {ι : Type*} {l : Filter ι} (sr su nr nu : ℝ) {r u : ι → ℝ}
    (hr : Tendsto r l (𝓝 0)) (hu : Tendsto u l (𝓝 0)) :
    Tendsto (fun i => sr^2*(r i+nr)) l (𝓝 (sr^2*nr)) ∧
    Tendsto (fun i => su^2*(u i+nu)) l (𝓝 (su^2*nu)) := by
  constructor
  · simpa using (hr.add_const nr).const_mul (sr^2)
  · simpa using (hu.add_const nu).const_mul (su^2)
end PEGP
