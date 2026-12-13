import PEGP.Regularization
import PEGP.Inference
import PEGP.Remainder

noncomputable section
namespace PEGP.Pending
open MeasureTheory ProbabilityTheory Asymptotics Set
open scoped Topology Matrix

/-- Exact order of the second branch remainder. Smallness is measured by the
max-norm of (δρ,δv). C² and P'>0 are the local hypotheses in the main text. -/
def eq29 : Prop := ∀ (P : ℝ → ℝ) (r v : ℝ), ContDiffAt ℝ 2 P r → 0 < deriv P r →
  (fun d : ℝ × ℝ => speedTwo P (r+d.1) (v+d.2) -
    (v-r*deriv P r + d.2 - (deriv P r+r*deriv (deriv P) r)*d.1))
      =O[𝓝 0] (fun d : ℝ × ℝ => ‖d‖^2)

/-- The Schur complement as the covariance of the centered conditional
innovation. Equality of joint measures encodes the conditional law, including
singular output covariance. The first coordinate contains the inducing values. -/
def eq64 : Prop := ∀ (m n : ℕ)
    (q : Measure (Space (Outputs m) × Space (Outputs n))), IsGaussian q →
    (∀ i, (∫ x, x.1 i ∂q) = 0) → (∀ j, (∫ x, x.2 j ∂q) = 0) →
    let U := Matrix.of fun i j => covariance (fun x => x.1 i) (fun x => x.1 j) q
    let F := Matrix.of fun i j => covariance (fun x => x.2 i) (fun x => x.2 j) q
    let B := Matrix.of fun i j => covariance (fun x => x.2 i) (fun x => x.1 j) q
    IsUnit U.det → ∃ ν : Measure (Space (Outputs n)),
      normalLaw ν 0 (F - B * U⁻¹ * Bᵀ) ∧
      ((q.map Prod.fst).prod ν).map (fun x => (x.1, (B * U⁻¹) *ᵥ x.1 + x.2)) = q

def eq71 : Prop := ∀ (m : ℕ) (q p : Measure (Space (Outputs m)))
    (v : Space (Outputs m)) (S K : Matrix (Outputs m) (Outputs m) ℝ),
    variationalLaw q v S → normalLaw p 0 K → K.PosDef →
    (InformationTheory.klDiv q p : EReal) =
      ((1/2)*(Real.log (K.det/S.det) - 2*(m:ℝ) + (K⁻¹*S).trace + dotProduct v (K⁻¹ *ᵥ v)) : ℝ)

/-- Missing identification in Proposition 3.1, tested at an arbitrary scalar
query and on every measurable event in the observations. A regular version of
the two posterior means is given by the displayed linear functions. -/
def posteriorIdentification : Prop := ∀ (n : ℕ)
    (p r : Measure (ℝ × Space (Fin n))) (noise : Measure (Space (Fin n)))
    (d : Fin n → ℝ), IsGaussian p → IsGaussian r →
    (∀ i, 0 < d i) → normalLaw noise 0 (Matrix.diagonal d) →
    (∫ x, x.1 ∂p) = 0 → (∫ x, x.1 ∂r) = 0 →
    (∀ i, (∫ x, x.2 i ∂p) = 0) → (∀ i, (∫ x, x.2 i ∂r) = 0) →
    let gram := fun q : Measure (ℝ × Space (Fin n)) =>
      Matrix.of fun i j => covariance (fun x => x.2 i) (fun x => x.2 j) q
    let row := fun (q : Measure (ℝ × Space (Fin n))) (i : Fin n) =>
      covariance (fun x => x.1) (fun x => x.2 i) q
    let ν := (p.prod r).prod noise
    let obs := fun x : ((ℝ × Space (Fin n)) × (ℝ × Space (Fin n))) × Space (Fin n) =>
      x.1.1.2 + x.1.2.2 + x.2
    let coeff := fun y : Space (Fin n) => (gram p + gram r + Matrix.diagonal d)⁻¹ *ᵥ y
    ∀ B : Set (Space (Fin n)), MeasurableSet B →
      (∫ x in obs ⁻¹' B, x.1.1.1 ∂ν) =
        (∫ x in obs ⁻¹' B, dotProduct (row p) (coeff (obs x)) ∂ν) ∧
      (∫ x in obs ⁻¹' B, x.1.2.1 ∂ν) =
        (∫ x in obs ⁻¹' B, dotProduct (row r) (coeff (obs x)) ∂ν)

end PEGP.Pending
