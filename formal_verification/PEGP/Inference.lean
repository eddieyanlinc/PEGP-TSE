import PEGP.Kernel

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory
open scoped Matrix NNReal ENNReal

abbrev Outputs (n : ℕ) := Fin n × Fin 2
def gram {n m : ℕ} (K : BlockKernel) (s : Fin n → Site) (z : Fin m → Site) :
    Matrix (Outputs n) (Outputs m) ℝ := fun i j => K (s i.1) (z j.1) i.2 j.2

variable {n m : ℕ} (K : BlockKernel) (z : Fin m → Site) (s : Fin n → Site)
theorem eq60 (i j : Outputs m) : gram K z z i j = K (z i.1) (z j.1) i.2 j.2 := rfl
theorem eq61 (i : Outputs m) (j : Outputs n) : gram K z s i j = K (z i.1) (s j.1) i.2 j.2 := rfl
theorem eq62 (symm : ∀ x y, K x y = (K y x)ᵀ) : gram K s z = (gram K z s)ᵀ := by
  ext i j
  exact congrArg (fun A : Mat => A i.2 j.2) (symm _ _)
theorem eq63 (i j : Outputs n) : gram K s s i j = K (s i.1) (s j.1) i.2 j.2 := rfl

variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
abbrev Space (i : Type) := i → ℝ
def schur (F : Matrix J J ℝ) (B : Matrix J I ℝ) (U : Matrix I I ℝ) :=
  F - B * U⁻¹ * Bᵀ
theorem schurMatrixFormula (F : Matrix J J ℝ) (B : Matrix J I ℝ) (U : Matrix I I ℝ) :
    schur F B U = F - B * U⁻¹ * Bᵀ := rfl

def mean (q : Measure (Space I)) : Space I := fun i => ∫ x, x i ∂q
def cov (q : Measure (Space I)) : Matrix I I ℝ := fun i j => covariance (· i) (· j) q
def normalLaw (q : Measure (Space I)) (m : Space I) (S : Matrix I I ℝ) : Prop :=
  IsGaussian q ∧ mean q = m ∧ cov q = S
def variationalLaw (q : Measure (Space (Outputs m))) (v : Space (Outputs m))
    (S : Matrix (Outputs m) (Outputs m) ℝ) := S.PosDef ∧ normalLaw q v S
theorem eq65 (q : Measure (Space (Outputs m))) (v : Space (Outputs m))
    (S : Matrix (Outputs m) (Outputs m) ℝ) : variationalLaw q v S ↔
    S.PosDef ∧ IsGaussian q ∧ mean q = v ∧ cov q = S := Iff.rfl

-- The conditional normal is a translate of its centered noise distribution.
def affineMap (A : Matrix J I ℝ) : (Space I × Space J) →L[ℝ] Space J :=
  (Matrix.toLin' A).toContinuousLinearMap.comp (.fst ℝ _ _) + .snd ℝ _ _
def marginal (A : Matrix J I ℝ) (q : Measure (Space I)) (noise : Measure (Space J)) :=
  (q.prod noise).map (affineMap A)

private theorem componentLp (q : Measure (Space I)) [IsGaussian q] (i : I) :
    MemLp (fun x : Space I => x i) 2 q :=
  IsGaussian.memLp_dual q (ContinuousLinearMap.proj i) 2 (by simp)
private theorem rowLp (A : Matrix J I ℝ) (q : Measure (Space I)) [IsGaussian q] (i : J) :
    MemLp (fun x => (A *ᵥ x) i) 2 q :=
  IsGaussian.memLp_dual q ((ContinuousLinearMap.proj i).comp (Matrix.toLin' A).toContinuousLinearMap) 2 (by simp)

theorem affineMeanWithOffset (A : Matrix J I ℝ) (q : Measure (Space I)) (ν : Measure (Space J))
    [IsGaussian q] [IsGaussian ν] :
    mean (marginal A q ν) = A *ᵥ mean q + mean ν := by
  funext i
  unfold mean marginal
  rw [integral_map (affineMap A).continuous.measurable.aemeasurable (measurable_pi_apply i).aestronglyMeasurable]
  change (∫ p, (A *ᵥ p.1) i + p.2 i ∂q.prod ν) = _
  rw [integral_add (((rowLp A q i).comp_fst ν).integrable one_le_two)
    (((componentLp ν i).comp_snd q).integrable one_le_two), integral_fun_fst (fun x => (A *ᵥ x) i), integral_fun_snd (fun x : Space J => x i)]
  simp only [measureReal_univ_eq_one, one_smul, Pi.add_apply, add_left_inj]
  simp only [Matrix.mulVec, dotProduct]
  rw [integral_finset_sum _ (fun j _ => ((componentLp q j).const_mul (A i j)).integrable one_le_two)]
  simp_rw [integral_const_mul]

theorem affineMean (A : Matrix J I ℝ) (q : Measure (Space I)) (ν : Measure (Space J))
    [IsGaussian q] [IsGaussian ν] (hν : mean ν = 0) :
    mean (marginal A q ν) = A *ᵥ mean q := by rw [affineMeanWithOffset,hν,add_zero]

theorem eq66 (B : Matrix J I ℝ) (U : Matrix I I ℝ) (q : Measure (Space I))
    (ν : Measure (Space J)) [IsGaussian q] [IsGaussian ν] (hν : mean ν = 0) :
    mean (marginal (B*U⁻¹) q ν) = (B*U⁻¹) *ᵥ mean q := affineMean _ _ _ hν

theorem affineCov (A : Matrix J I ℝ) (q : Measure (Space I)) (ν : Measure (Space J))
    [IsGaussian q] [IsGaussian ν] :
    cov (marginal A q ν) = cov ν + A * cov q * Aᵀ := by
  ext i j
  unfold cov marginal
  rw [covariance_map (measurable_pi_apply i).aestronglyMeasurable (measurable_pi_apply j).aestronglyMeasurable (affineMap A).continuous.measurable.aemeasurable]
  let X := fun i (p : Space I × Space J) => (A *ᵥ p.1) i
  let E := fun i (p : Space I × Space J) => p.2 i
  have hx i : MemLp (X i) 2 (q.prod ν) := (rowLp A q i).comp_fst ν
  have he i : MemLp (E i) 2 (q.prod ν) := (componentLp ν i).comp_snd q
  have cross i j : covariance (X i) (E j) (q.prod ν) = 0 :=
    covariance_fst_snd_prod (rowLp A q i) (componentLp ν j)
  change covariance (X i + E i) (X j + E j) (q.prod ν) = _
  rw [covariance_add_left (hx i) (he i) ((hx j).add (he j)),
      covariance_add_right (hx i) (hx j) (he j), covariance_add_right (he i) (hx j) (he j),
      covariance_comm (E i) (X j), cross, cross, add_zero, zero_add]
  have projCov {D T : Type} [MeasurableSpace D] [MeasurableSpace T] {mD : Measure D}
      {mT : Measure T} (f : T → D) (hp : MeasurePreserving f mT mD)
      (u v : D → ℝ) (hu : Measurable u) (hv : Measurable v) :
      covariance (u ∘ f) (v ∘ f) mT = covariance u v mD := by
    rw [← hp.map_eq, covariance_map hu.aestronglyMeasurable hv.aestronglyMeasurable hp.measurable.aemeasurable]
  change covariance ((fun x => (A *ᵥ x) i) ∘ Prod.fst) ((fun x => (A *ᵥ x) j) ∘ Prod.fst) (q.prod ν) +
    covariance ((fun x : Space J => x i) ∘ Prod.snd) ((fun x : Space J => x j) ∘ Prod.snd) (q.prod ν) = _
  rw [projCov Prod.fst (measurePreserving_fst (μ := q) (ν := ν)) (fun x => (A *ᵥ x) i) (fun x => (A *ᵥ x) j)
       (((ContinuousLinearMap.proj i).comp (Matrix.toLin' A).toContinuousLinearMap).continuous.measurable)
       (((ContinuousLinearMap.proj j).comp (Matrix.toLin' A).toContinuousLinearMap).continuous.measurable),
      projCov Prod.snd (measurePreserving_snd (μ := q) (ν := ν)) (· i) (· j) (measurable_pi_apply i) (measurable_pi_apply j)]
  rw [add_comm]
  congr 1
  change covariance (fun x => ∑ k, A i k*x k) (fun x => ∑ k, A j k*x k) q = _
  rw [covariance_fun_sum_fun_sum (fun k => (componentLp q k).const_mul _) (fun k => (componentLp q k).const_mul _)]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul, covariance_mul_left, covariance_mul_right]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro l _
  ring

theorem eq67 (F : Matrix J J ℝ) (B : Matrix J I ℝ) (U : Matrix I I ℝ) (hs : Uᵀ = U)
    (hu : IsUnit U.det) (q : Measure (Space I)) (ν : Measure (Space J)) [IsGaussian q] [IsGaussian ν]
    (hν : cov ν = schur F B U) :
    cov (marginal (B*U⁻¹) q ν) = schur F B U + B*U⁻¹*cov q*U⁻¹*Bᵀ ∧
    cov (marginal (B*U⁻¹) q ν) = F + B*U⁻¹*(cov q-U)*U⁻¹*Bᵀ := by
  rw [affineCov, hν, Matrix.transpose_mul, Matrix.transpose_nonsing_inv, hs]
  constructor
  · simp only [Matrix.mul_assoc]
  · simp only [schur, Matrix.mul_sub, Matrix.sub_mul, U.nonsing_inv_mul_cancel_right B hu]
    simp only [Matrix.mul_assoc]
    abel

def likelihood (f : ℝ) (i : Fin 2) (v : Fin 2 → ℝ≥0) := gaussianReal f (v i)
theorem eq68 (f : ℝ) (i : Fin 2) (v : Fin 2 → ℝ≥0) :
    likelihood f i v = gaussianReal f (v i) := rfl

def elbo (qf : Measure (Space J)) (qu pu : Measure (Space I)) (logLik : Space J → ℝ) :=
  (((∫ f, logLik f ∂qf) : ℝ) : EReal) - (InformationTheory.klDiv qu pu : EReal)
theorem eq69 (qf : Measure (Space J)) (qu pu : Measure (Space I)) (logLik : Space J → ℝ) :
    elbo qf qu pu logLik = (((∫ f, logLik f ∂qf) : ℝ) : EReal) - (InformationTheory.klDiv qu pu : EReal) := rfl

-- Equality of measures in (72) is tested on all measurable sets.
theorem eq72 (A : Matrix J I ℝ) (q : Measure (Space I)) (ν : Measure (Space J))
    [IsGaussian q] [IsGaussian ν] :
    IsGaussian (marginal A q ν) ∧ ∀ B, MeasurableSet B →
      marginal A q ν B = ∫⁻ u, (ν.map (fun e => A *ᵥ u + e)) B ∂q := by
  refine ⟨inferInstanceAs (IsGaussian ((q.prod ν).map (affineMap A))), ?_⟩
  intro B hB
  rw [marginal, Measure.map_apply (affineMap A).continuous.measurable hB,
    Measure.prod_apply ((affineMap A).continuous.measurable hB)]
  congr 1
  funext u
  rw [Measure.map_apply (by fun_prop) hB]
  rfl

theorem eq73 (B : Matrix (Fin 2) I ℝ) (U : Matrix I I ℝ) (q : Measure (Space I))
    (ν : Measure Vec) [IsGaussian q] [IsGaussian ν] (hν : mean ν = 0) :
    mean (marginal (B*U⁻¹) q ν) = (B*U⁻¹) *ᵥ mean q := eq66 _ _ _ _ hν
theorem eq74 (F : Mat) (B : Matrix (Fin 2) I ℝ) (U : Matrix I I ℝ) (hs : Uᵀ = U)
    (hu : IsUnit U.det) (q : Measure (Space I)) (ν : Measure Vec) [IsGaussian q] [IsGaussian ν]
    (hν : cov ν = schur F B U) :
    cov (marginal (B*U⁻¹) q ν) = F - B*U⁻¹*(U-cov q)*U⁻¹*Bᵀ := by
  rw [(eq67 F B U hs hu q ν hν).2, ← neg_sub (cov q) U]
  simp only [Matrix.mul_neg, Matrix.neg_mul, sub_neg_eq_add]
end PEGP
