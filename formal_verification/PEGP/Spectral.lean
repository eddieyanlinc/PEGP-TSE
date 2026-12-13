import PEGP.Kernel
import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
import Mathlib.MeasureTheory.Measure.CharacteristicFunction

noncomputable section
namespace PEGP
open MeasureTheory Complex
open scoped ComplexConjugate

/-! Appendix D, (D.8): spectral representation of the SE kernel and the annihilator argument. -/

/-- One-dimensional Gaussian factor of the spectral density and its mass. -/
def gfac (l x : ℝ) : ℝ := Real.exp (-(l^2/2) * x^2)
def gmass (l : ℝ) : ℝ := ∫ x, gfac l x

theorem gmass_pos (l : ℝ) (hl : l ≠ 0) : 0 < gmass l := by
  unfold gmass gfac
  rw [integral_gaussian]
  apply Real.sqrt_pos.mpr
  have : 0 < l^2/2 := by positivity
  positivity

private theorem gfacC (l x : ℝ) : (gfac l x : ℂ) = cexp (-((l^2/2 : ℝ) : ℂ) * (x : ℂ)^2) := by
  simp only [gfac, Complex.ofReal_exp]
  push_cast; ring_nf

private theorem fourier1 (l : ℝ) (hl : l ≠ 0) (t : ℝ) :
    ∫ x : ℝ, (gfac l x : ℂ) * cexp (I * (x * t)) = gmass l * cexp (-((t:ℂ)^2/(2*(l:ℂ)^2))) := by
  have hb : 0 < ((l^2/2 : ℝ) : ℂ).re := by
    rw [Complex.ofReal_re]; positivity
  have h := fourierIntegral_gaussian hb (t : ℂ)
  have h0 := fourierIntegral_gaussian hb (0 : ℂ)
  have hm : (gmass l : ℂ) = (Real.pi / ((l^2/2:ℝ):ℂ)) ^ (1/2:ℂ) := by
    have : (gmass l : ℂ) = ∫ x : ℝ, cexp (I * (0:ℂ) * x) * cexp (-((l^2/2:ℝ):ℂ) * (x:ℂ)^2) := by
      rw [gmass, ← integral_complex_ofReal]
      congr 1; funext x
      rw [gfacC]; simp
    rw [this, h0]; simp
  have e : (fun x : ℝ => (gfac l x : ℂ) * cexp (I * (x * t))) =
      fun x : ℝ => cexp (I * t * x) * cexp (-((l^2/2:ℝ):ℂ) * (x:ℂ)^2) := by
    funext x; rw [gfacC, mul_comm]; ring_nf
  rw [e, h, hm]
  congr 2
  have : (l:ℂ) ≠ 0 := by exact_mod_cast hl
  push_cast
  field_simp
  ring

/-- Spectral density of the SE kernel: S(ξ) = σ² g_{ℓₓ}(ξ₁) g_{ℓₜ}(ξ₂) with normalized Gaussians. -/
def spec (σ lx lt : ℝ) (ξ : ℝ × ℝ) : ℝ := σ^2 * (gfac lx ξ.1 / gmass lx) * (gfac lt ξ.2 / gmass lt)

/-- Plane wave e^{i⟨ξ, s⟩}. -/
def wave2 (ξ : ℝ × ℝ) (s : Site) : ℂ := cexp (I * (ξ.1 * s.1 + ξ.2 * s.2))

variable {σ lx lt : ℝ}

theorem spec_pos (hσ : σ ≠ 0) (hlx : lx ≠ 0) (hlt : lt ≠ 0) (ξ : ℝ × ℝ) : 0 < spec σ lx lt ξ := by
  unfold spec gfac
  have := gmass_pos lx hlx; have := gmass_pos lt hlt
  positivity

theorem spec_integrable (hlx : lx ≠ 0) (hlt : lt ≠ 0) : Integrable (spec σ lx lt) := by
  have i1 : Integrable (fun x : ℝ => σ^2 * (gfac lx x / gmass lx)) :=
    ((integrable_exp_neg_mul_sq (show 0 < lx^2/2 by positivity)).div_const _).const_mul _
  have i2 : Integrable (fun x : ℝ => gfac lt x / gmass lt) :=
    (integrable_exp_neg_mul_sq (show 0 < lt^2/2 by positivity)).div_const _
  rw [Measure.volume_eq_prod]
  exact i1.mul_prod i2

theorem spec_continuous : Continuous (spec σ lx lt) := by
  unfold spec gfac; fun_prop

theorem wave2_continuous : Continuous (fun p : (ℝ × ℝ) × Site => wave2 p.1 p.2) := by
  unfold wave2; fun_prop

theorem norm_wave2 (ξ : ℝ × ℝ) (s : Site) : ‖wave2 ξ s‖ = 1 := by
  unfold wave2
  rw [Complex.norm_exp]
  simp

/-- se(r, 0) = ∫ S(ξ) e^{i⟨ξ, r⟩} dξ. -/
theorem seSpectral (hlx : lx ≠ 0) (hlt : lt ≠ 0) (r : Site) :
    (se σ lx lt r 0 : ℂ) = ∫ ξ : ℝ × ℝ, (spec σ lx lt ξ : ℂ) * wave2 ξ r := by
  have split : (fun ξ : ℝ × ℝ => (spec σ lx lt ξ : ℂ) * wave2 ξ r) =
      fun ξ => ((σ^2 : ℂ) / gmass lx * ((gfac lx ξ.1 : ℂ) * cexp (I * (ξ.1 * r.1)))) *
        ((1 : ℂ) / gmass lt * ((gfac lt ξ.2 : ℂ) * cexp (I * (ξ.2 * r.2)))) := by
    funext ξ
    simp only [spec, wave2]
    rw [mul_add, Complex.exp_add]
    push_cast; ring
  rw [split, Measure.volume_eq_prod,
    integral_prod_mul (fun x : ℝ => (σ^2 : ℂ) / gmass lx * ((gfac lx x : ℂ) * cexp (I * (x * r.1))))
      (fun y : ℝ => (1 : ℂ) / gmass lt * ((gfac lt y : ℂ) * cexp (I * (y * r.2)))),
    integral_const_mul, integral_const_mul, fourier1 lx hlx, fourier1 lt hlt]
  have m1 : (gmass lx : ℂ) ≠ 0 := by exact_mod_cast (gmass_pos lx hlx).ne'
  have m2 : (gmass lt : ℂ) ≠ 0 := by exact_mod_cast (gmass_pos lt hlt).ne'
  simp only [se, Prod.fst_zero, Prod.snd_zero, sub_zero]
  push_cast
  rw [sub_eq_add_neg, Complex.exp_add]
  field_simp

theorem spec_nonneg (ξ : ℝ × ℝ) : 0 ≤ spec σ lx lt ξ := by
  have m (l : ℝ) : 0 ≤ gmass l := integral_nonneg fun x => (Real.exp_pos _).le
  unfold spec gfac
  have := m lx; have := m lt
  positivity

/-- Fourier transform of a finite measure, ν̂(ξ) = ∫ e^{i⟨ξ, s⟩} dν(s). -/
def charF (ν : Measure Site) (ξ : ℝ × ℝ) : ℂ := ∫ s, wave2 ξ s ∂ν

theorem wave2_contL (s : Site) : Continuous fun ξ => wave2 ξ s := by unfold wave2; fun_prop
theorem wave2_contR (ξ : ℝ × ℝ) : Continuous fun s => wave2 ξ s := by unfold wave2; fun_prop

section Finite
variable (α β : Measure Site) [IsFiniteMeasure α] [IsFiniteMeasure β]

theorem charF_continuous : Continuous (charF α) := by
  show Continuous fun ξ => ∫ s, wave2 ξ s ∂α
  refine continuous_of_dominated (F := fun ξ s => wave2 ξ s) (bound := fun _ => (1:ℝ)) ?_ ?_ ?_ ?_
  · intro ξ; exact (wave2_contR ξ).aestronglyMeasurable
  · intro ξ; exact Filter.Eventually.of_forall fun s => (norm_wave2 ξ s).le
  · exact integrable_const _
  · exact Filter.Eventually.of_forall fun s => wave2_contL s

theorem norm_charF_le (ξ : ℝ × ℝ) : ‖charF α ξ‖ ≤ α.real Set.univ := by
  have := norm_integral_le_of_norm_le_const (μ := α) (f := wave2 ξ) (C := 1)
    (Filter.Eventually.of_forall fun s => (norm_wave2 ξ s).le)
  simpa [charF] using this

private theorem waveConj (ξ : ℝ × ℝ) (s z : Site) :
    wave2 ξ s * conj (wave2 ξ z) = wave2 ξ (s - z) := by
  unfold wave2
  rw [← Complex.exp_conj, ← Complex.exp_add]
  congr 1
  simp only [map_mul, map_add, Complex.conj_ofReal, Complex.conj_I, Prod.fst_sub, Prod.snd_sub]
  push_cast; ring

private theorem specNorm (ξ : ℝ × ℝ) : ‖(spec σ lx lt ξ : ℂ)‖ = spec σ lx lt ξ := by
  rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (spec_nonneg ξ)]

/-- ∫∫ k(s, s') dα(s) dβ(s') = ∫ S(ξ) α̂(ξ) conj(β̂(ξ)) dξ for finite measures α, β. -/
theorem doubleSpectral (hlx : lx ≠ 0) (hlt : lt ≠ 0) :
    ∫ z, ∫ s, (se σ lx lt s z : ℂ) ∂α ∂β =
      ∫ ξ, (spec σ lx lt ξ : ℂ) * (charF α ξ * conj (charF β ξ)) := by
  have hS := spec_integrable (σ := σ) hlx hlt
  have step0 (s z : Site) : (se σ lx lt s z : ℂ) = ∫ ξ, (spec σ lx lt ξ : ℂ) * wave2 ξ (s - z) := by
    have : se σ lx lt s z = se σ lx lt (s - z) 0 := by simp [se]
    rw [this, seSpectral hlx hlt]
  simp_rw [step0]
  have swap1 (z : Site) : ∫ s, (∫ ξ, (spec σ lx lt ξ : ℂ) * wave2 ξ (s - z)) ∂α =
      ∫ ξ, (spec σ lx lt ξ : ℂ) * (charF α ξ * conj (wave2 ξ z)) := by
    refine (integral_integral_swap ?_).trans ?_
    · apply Integrable.mono' ((integrable_const (1:ℝ)).mul_prod hS)
      · have : Continuous fun p : Site × (ℝ × ℝ) => (spec σ lx lt p.2 : ℂ) * wave2 p.2 (p.1 - z) := by
          unfold spec gfac wave2; fun_prop
        exact this.aestronglyMeasurable
      · exact Filter.Eventually.of_forall fun p => by
          show ‖(spec σ lx lt p.2 : ℂ) * wave2 p.2 (p.1 - z)‖ ≤ 1 * spec σ lx lt p.2
          rw [norm_mul, specNorm, norm_wave2, mul_one, one_mul]
    · congr 1; funext ξ
      simp_rw [← waveConj]
      rw [integral_const_mul, integral_mul_const]; rfl
  simp_rw [swap1]
  refine (integral_integral_swap ?_).trans ?_
  · apply Integrable.mono' ((integrable_const (α.real Set.univ)).mul_prod hS)
    · have h1 : Continuous fun p : Site × (ℝ × ℝ) => (spec σ lx lt p.2 : ℂ) := by
        unfold spec gfac; fun_prop
      have h2 : Continuous fun p : Site × (ℝ × ℝ) => charF α p.2 := (charF_continuous α).comp continuous_snd
      have h3 : Continuous fun p : Site × (ℝ × ℝ) => wave2 p.2 p.1 := by unfold wave2; fun_prop
      exact (h1.mul (h2.mul (Complex.continuous_conj.comp h3))).aestronglyMeasurable
    · exact Filter.Eventually.of_forall fun p => by
        show ‖(spec σ lx lt p.2 : ℂ) * (charF α p.2 * conj (wave2 p.2 p.1))‖ ≤
          α.real Set.univ * spec σ lx lt p.2
        rw [norm_mul, norm_mul, specNorm, RCLike.norm_conj, norm_wave2, mul_one, mul_comm]
        exact mul_le_mul_of_nonneg_right (norm_charF_le α p.2) (spec_nonneg p.2)
  · congr 1; funext ξ
    rw [integral_const_mul, integral_const_mul, integral_conj]; rfl
end Finite
/-- Kernel pairing ∫∫ k(s, s') dα(s) dβ(s'). -/
def kPair (σ lx lt : ℝ) (α β : Measure Site) : ℝ := ∫ z, ∫ s, se σ lx lt s z ∂α ∂β

section Signed
variable (ν₁ ν₂ : Measure Site) [IsFiniteMeasure ν₁] [IsFiniteMeasure ν₂]

private theorem castPair (α β : Measure Site) :
    (kPair σ lx lt α β : ℂ) = ∫ z, ∫ s, (se σ lx lt s z : ℂ) ∂α ∂β := by
  rw [kPair, ← integral_complex_ofReal]
  simp_rw [← integral_complex_ofReal]

private theorem pairIntegrable (α β : Measure Site) [IsFiniteMeasure α] [IsFiniteMeasure β]
    (hlx : lx ≠ 0) (hlt : lt ≠ 0) :
    Integrable fun ξ => (spec σ lx lt ξ : ℂ) * (charF α ξ * conj (charF β ξ)) := by
  apply Integrable.mono' ((spec_integrable (σ := σ) hlx hlt).const_mul (α.real Set.univ * β.real Set.univ))
  · have h1 : Continuous fun ξ => (spec σ lx lt ξ : ℂ) := by unfold spec gfac; fun_prop
    exact (h1.mul ((charF_continuous α).mul (Complex.continuous_conj.comp
      (charF_continuous β)))).aestronglyMeasurable
  · exact Filter.Eventually.of_forall fun ξ => by
      rw [norm_mul, norm_mul, specNorm, RCLike.norm_conj, mul_comm]
      exact mul_le_mul_of_nonneg_right (mul_le_mul (norm_charF_le α ξ) (norm_charF_le β ξ)
        (norm_nonneg _) measureReal_nonneg) (spec_nonneg ξ)

/-- (D.8). For the finite signed measure ν = ν₁ - ν₂, the bilinear expansion of ∫∫ k dν dν equals
∫ S(ξ) |ν̂(ξ)|² dξ. -/
theorem eqD8 (hlx : lx ≠ 0) (hlt : lt ≠ 0) :
    kPair σ lx lt ν₁ ν₁ - kPair σ lx lt ν₂ ν₁ - kPair σ lx lt ν₁ ν₂ + kPair σ lx lt ν₂ ν₂ =
      ∫ ξ, spec σ lx lt ξ * ‖charF ν₁ ξ - charF ν₂ ξ‖^2 := by
  apply Complex.ofReal_injective
  push_cast
  rw [castPair, castPair, castPair, castPair, doubleSpectral ν₁ ν₁ hlx hlt,
    doubleSpectral ν₂ ν₁ hlx hlt, doubleSpectral ν₁ ν₂ hlx hlt, doubleSpectral ν₂ ν₂ hlx hlt,
    ← integral_complex_ofReal]
  have key (ξ : ℝ × ℝ) : ((spec σ lx lt ξ * ‖charF ν₁ ξ - charF ν₂ ξ‖^2 : ℝ) : ℂ) =
      (spec σ lx lt ξ : ℂ) * (charF ν₁ ξ * conj (charF ν₁ ξ)) -
      (spec σ lx lt ξ : ℂ) * (charF ν₂ ξ * conj (charF ν₁ ξ)) -
      (spec σ lx lt ξ : ℂ) * (charF ν₁ ξ * conj (charF ν₂ ξ)) +
      (spec σ lx lt ξ : ℂ) * (charF ν₂ ξ * conj (charF ν₂ ξ)) := by
    have e : ((‖charF ν₁ ξ - charF ν₂ ξ‖^2 : ℝ) : ℂ) =
        (charF ν₁ ξ - charF ν₂ ξ) * conj (charF ν₁ ξ - charF ν₂ ξ) := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
    rw [Complex.ofReal_mul, e, map_sub]
    ring
  simp_rw [key]
  rw [integral_add, integral_sub, integral_sub]
  · exact pairIntegrable ν₁ ν₁ hlx hlt
  · exact pairIntegrable ν₂ ν₁ hlx hlt
  · exact (pairIntegrable ν₁ ν₁ hlx hlt).sub (pairIntegrable ν₂ ν₁ hlx hlt)
  · exact pairIntegrable ν₁ ν₂ hlx hlt
  · exact ((pairIntegrable ν₁ ν₁ hlx hlt).sub (pairIntegrable ν₂ ν₁ hlx hlt)).sub
      (pairIntegrable ν₁ ν₂ hlx hlt)
  · exact pairIntegrable ν₂ ν₂ hlx hlt

/-- If ν = ν₁ - ν₂ is concentrated on X and annihilates every kernel section k(·, z), z ∈ X,
then ν̂ = 0 and ν = 0 (the conclusion drawn from (D.8)). -/
theorem annihilatorZero (X : Set Site) (h1 : ν₁ Xᶜ = 0) (h2 : ν₂ Xᶜ = 0)
    (hann : ∀ z ∈ X, ∫ s, se σ lx lt s z ∂ν₁ = ∫ s, se σ lx lt s z ∂ν₂)
    (hσ : σ ≠ 0) (hlx : lx ≠ 0) (hlt : lt ≠ 0) :
    (∀ ξ, charF ν₁ ξ = charF ν₂ ξ) ∧ ν₁ = ν₂ := by
  have hb (b : Measure Site) (hb : b Xᶜ = 0) : kPair σ lx lt ν₁ b = kPair σ lx lt ν₂ b := by
    apply integral_congr_ae
    have : ∀ᵐ z ∂b, z ∈ X := ae_iff.mpr hb
    filter_upwards [this] with z hz
    exact hann z hz
  have hQ := eqD8 (σ := σ) ν₁ ν₂ hlx hlt
  rw [hb ν₁ h1, hb ν₂ h2, show ∀ a b : ℝ, a - a - b + b = 0 from fun a b => by ring] at hQ
  let f := fun ξ => spec σ lx lt ξ * ‖charF ν₁ ξ - charF ν₂ ξ‖^2
  have fnn : 0 ≤ f := fun ξ => mul_nonneg (spec_nonneg ξ) (sq_nonneg _)
  have fc : Continuous f := by
    have h1 : Continuous (spec σ lx lt) := by unfold spec gfac; fun_prop
    exact h1.mul (((charF_continuous ν₁).sub (charF_continuous ν₂)).norm.pow 2)
  have fi : Integrable f := by
    apply Integrable.mono' ((spec_integrable (σ := σ) hlx hlt).const_mul
      ((ν₁.real Set.univ + ν₂.real Set.univ)^2)) fc.aestronglyMeasurable
    exact Filter.Eventually.of_forall fun ξ => by
      have hd : ‖charF ν₁ ξ - charF ν₂ ξ‖ ≤ ν₁.real Set.univ + ν₂.real Set.univ :=
        (norm_sub_le _ _).trans (add_le_add (norm_charF_le ν₁ ξ) (norm_charF_le ν₂ ξ))
      rw [Real.norm_eq_abs, abs_of_nonneg (fnn ξ), mul_comm _ (spec σ lx lt ξ)]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hd 2) (spec_nonneg ξ)
  have hae : f =ᵐ[volume] 0 := (integral_eq_zero_iff_of_nonneg fnn fi).mp hQ.symm
  have hf0 : f = 0 := (fc.ae_eq_iff_eq volume continuous_const).mp hae
  have hφ (ξ : ℝ × ℝ) : charF ν₁ ξ = charF ν₂ ξ := by
    have := congrFun hf0 ξ
    simp only [f, Pi.zero_apply, mul_eq_zero, (spec_pos hσ hlx hlt ξ).ne', false_or,
      pow_eq_zero_iff (two_ne_zero), norm_eq_zero, sub_eq_zero] at this
    exact this
  refine ⟨hφ, Measure.ext_of_charFunDual (funext fun L => ?_)⟩
  have hL (ν : Measure Site) : charFunDual ν L = charF ν (L (1,0), L (0,1)) := by
    rw [charFunDual_apply]
    apply integral_congr_ae
    refine Filter.Eventually.of_forall fun v => ?_
    have : L v = L (1,0) * v.1 + L (0,1) * v.2 := by
      have hv : v = v.1 • ((1:ℝ),(0:ℝ)) + v.2 • ((0:ℝ),(1:ℝ)) := by ext <;> simp
      conv_lhs => rw [hv]
      rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; ring
    simp only [wave2, this]
    push_cast; ring_nf
  rw [hL, hL, hφ]
end Signed
end PEGP
