import PEGP.Kernel

noncomputable section
namespace PEGP
open scoped MatrixOrder Matrix.Norms.L2Operator

variable {I : Type*} [Fintype I] [DecidableEq I] [Nonempty I]
def minEigen {A : Matrix I I ℝ} (h : A.IsHermitian) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty h.eigenvalues

private theorem scalarLower {A : Matrix I I ℝ} (h : A.IsHermitian) :
    algebraMap ℝ (Matrix I I ℝ) (minEigen h) ≤ A := by
  apply (algebraMap_le_iff_le_spectrum (p := IsSelfAdjoint) h).2
  rw [h.spectrum_real_eq_range_eigenvalues]
  rintro x ⟨i,rfl⟩
  exact Finset.inf'_le _ (Finset.mem_univ i)

theorem eq53 {A B : Matrix I I ℝ} (hA : A.IsHermitian) (hB : B.IsHermitian) :
    minEigen hA + minEigen hB ≤ minEigen (hA.add hB) := by
  have h := add_le_add (scalarLower hA) (scalarLower hB)
  rw [← map_add] at h
  have hall := (algebraMap_le_iff_le_spectrum (p := IsSelfAdjoint) (hA.add hB)).1 h
  exact Finset.le_inf' _ _ fun i _ => hall _ ((hA.add hB).eigenvalues_mem_spectrum_real i)
end PEGP
