import PEGP.Physics

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix

abbrev ScalarKernel := Site → Site → ℝ
abbrev BlockKernel := Site → Site → Mat
def se (σ lx lt : ℝ) : ScalarKernel := fun s z =>
  σ^2 * Real.exp (-((s.1-z.1)^2)/(2*lx^2) - (s.2-z.2)^2/(2*lt^2))
theorem eq42 (σ lx lt : ℝ) (s z : Site) : se σ lx lt s z =
    σ^2 * Real.exp (-((s.1-z.1)^2)/(2*lx^2) - (s.2-z.2)^2/(2*lt^2)) := rfl
theorem eq43 (s : Site) : s = (s.1,s.2) := rfl
theorem eq44 (z : Site) : z = (z.1,z.2) := rfl
def diagonalKernel (k : ScalarKernel) : BlockKernel := fun s z => k s z • (1 : Mat)
theorem eq45 (k : ScalarKernel) (s z : Site) :
    diagonalKernel k s z = !![k s z,0;0,k s z] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [diagonalKernel, Matrix.one_apply]

-- Coefficients of (identity, time derivative, space derivative), in that order.
abbrev Stencil := Fin 3 → ℝ
def entries (l₁ l₂ a b : ℝ) : Matrix (Fin 2) (Fin 2) Stencil :=
  !![![-a,1,l₁], ![b,0,0]; ![-a,0,0], ![b,1,l₂]]
def applyEntry (p : Stencil) (f : Field) (s : Site) :=
  p 0 * f s + p 1 * dt f s + p 2 * dx f s
theorem eq46 (l₁ l₂ α β τ : ℝ) (W : State) (s : Site) (i : Fin 2) :
    operator l₁ l₂ α β τ W s i =
      ∑ r, applyEntry (entries l₁ l₂ (α/τ) (β/τ) i r) (fun z => W z r) s := by
  fin_cases i <;> simp [operator, speeds, coupling, entries, applyEntry, Fin.sum_univ_two,
    Matrix.vecHead, Matrix.vecTail, dotProduct] <;> ring
theorem eq47 (l₁ l₂ a b : ℝ) : (entries l₁ l₂ a b)ᵀ =
    !![![-a,1,l₁], ![-a,0,0]; ![b,0,0], ![b,1,l₂]] := by
  ext i j k
  fin_cases i <;> fin_cases j <;> rfl

def partialOp : Fin 3 → Field → Field := ![id,dt,dx]
def mixed (k : ScalarKernel) (s z : Site) (i j : Fin 3) : ℝ :=
  partialOp i (fun y => partialOp j (k y) z) s
def structured (l₁ l₂ a b : ℝ) (k : ScalarKernel) : BlockKernel := fun s z i j =>
  ∑ r, ∑ p, ∑ q, entries l₁ l₂ a b i r p * entries l₁ l₂ a b j r q * mixed k s z p q

-- (49) flattens (sample, output) to a single finite index. Z is the LF of (48).
theorem eq49 {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (Z : I → Ω → ℝ) (c : I → ℝ) (hz : ∀ i, MemLp (Z i) 2 μ) :
    (∑ i, ∑ j, c i * c j * covariance (Z i) (Z j) μ) =
      variance (fun ω => ∑ i, c i * Z i ω) μ ∧
    0 ≤ variance (fun ω => ∑ i, c i * Z i ω) μ := by
  refine ⟨?_, variance_nonneg _ _⟩
  rw [variance_fun_sum (fun i => (hz i).const_mul (c i))]
  simp_rw [covariance_mul_left, covariance_mul_right, mul_assoc]

variable (l₁ l₂ a b : ℝ) (k : ScalarKernel) (s z : Site)
local notation "J" => mixed k s z
local notation "K" => structured l₁ l₂ a b k s z
private lemma mixed00 : mixed k s z 0 0 = k s z := rfl
theorem eq50a : K 0 0 =
    J 1 1 + l₁^2*J 2 2 + l₁*(J 1 2+J 2 1) - a*(J 1 0+J 0 1+l₁*(J 2 0+J 0 2)) + (a^2+b^2)*k s z := by
  simp [structured, entries, Fin.sum_univ_two, Fin.sum_univ_three, mixed00]
  ring
theorem eq50b : K 0 1 =
    -a*(J 1 0+l₁*J 2 0) + b*(J 0 1+l₂*J 0 2) + (a^2+b^2)*k s z := by
  simp [structured, entries, Fin.sum_univ_two, Fin.sum_univ_three, mixed00]
  ring
theorem eq50c : K 1 0 =
    -a*(J 0 1+l₁*J 0 2) + b*(J 1 0+l₂*J 2 0) + (a^2+b^2)*k s z := by
  simp [structured, entries, Fin.sum_univ_two, Fin.sum_univ_three, mixed00]
  ring
theorem eq50d : K 1 1 =
    J 1 1 + l₂^2*J 2 2 + l₂*(J 1 2+J 2 1) + b*(J 1 0+J 0 1+l₂*(J 2 0+J 0 2)) + (a^2+b^2)*k s z := by
  simp [structured, entries, Fin.sum_univ_two, Fin.sum_univ_three, mixed00]
  ring

theorem eq51 (σ lx lt : ℝ) (s z : Site) : se σ lx lt s z =
    σ^2 * Real.exp (-((s.1-z.1)^2)/(2*lx^2) - (s.2-z.2)^2/(2*lt^2)) := rfl
theorem eq52 (k : ScalarKernel) (s z : Site) :
    diagonalKernel k s z = !![k s z,0;0,k s z] := eq45 _ _ _
def total (phys res : BlockKernel) : BlockKernel := phys + res
theorem eq54 (phys res : BlockKernel) (s z : Site) :
    total phys res s z = phys s z + res s z := rfl
theorem total_psd {n : Type*} [Fintype n] {A B : Matrix n n ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : (A+B).PosSemidef := hA.add hB
end PEGP
