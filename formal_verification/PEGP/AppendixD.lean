import PEGP.AppendixC
import PEGP.Regularization
import PEGP.Remainder
import PEGP.PosteriorMean

noncomputable section
namespace PEGP
open MeasureTheory ProbabilityTheory Set Filter
open scoped Matrix RealInnerProductSpace Topology

/-! Appendix D: structured prior, definitions and proofs. -/

/-! ## D.1 Observation model -/

section Observation
variable {n : ℕ}

/-- (D.1) Observation evaluation 𝓔(f). -/
def obsEval (loc : Fin n → Site) (d : Fin n → Fin 2) (f : State) : Fin n → ℝ := fun j => f (loc j) (d j)
theorem eqD1 (loc : Fin n → Site) (d : Fin n → Fin 2) (f : State) :
    obsEval loc d f = fun j => f (loc j) (d j) := rfl

/-- (D.2) Observation-noise covariance diag(σ²_{y,d_j}), positive definite when every σ²_{y,d} > 0. -/
def noiseCov (sy : Fin 2 → ℝ) (d : Fin n → Fin 2) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal fun j => sy (d j)^2
theorem eqD2 (sy : Fin 2 → ℝ) (d : Fin n → Fin 2) (h : ∀ i, 0 < sy i ^ 2) :
    noiseCov sy d = Matrix.diagonal (fun j => sy (d j)^2) ∧ (noiseCov sy d).PosDef :=
  ⟨rfl, Matrix.posDef_diagonal_iff.mpr fun j => h (d j)⟩

/-- (D.3) [K_obs]_{jk} = [K_tot(s_(j), s_(k))]_{d_j d_k}. -/
def kObs (K : BlockKernel) (loc : Fin n → Site) (d : Fin n → Fin 2) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun j k => K (loc j) (loc k) (d j) (d k)
theorem eqD3 (K : BlockKernel) (loc : Fin n → Site) (d : Fin n → Fin 2) (j k : Fin n) :
    kObs K loc d j k = K (loc j) (loc k) (d j) (d k) := rfl
end Observation

/-! ## D.4–D.5 Quotient norms -/

/-- (D.5) For a bounded operator T on a Hilbert space, min{‖h‖ : Th = f} is attained, uniquely,
by the preimage orthogonal to ker T. -/
theorem eqD5 {H V : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    [NormedAddCommGroup V] [NormedSpace ℝ V] (T : H →L[ℝ] V) (h₀ : H) :
    ∃ h, T h = T h₀ ∧ h ∈ (LinearMap.ker T)ᗮ ∧ ‖h‖ = (⨅ h' : {h' // T h' = T h₀}, ‖h'.1‖) ∧
      ∀ h', T h' = T h₀ → ‖h‖ ≤ ‖h'‖ ∧ (‖h'‖ = ‖h‖ → h' = h) := by
  let K := LinearMap.ker T
  haveI : CompleteSpace K := (ContinuousLinearMap.isClosed_ker T).completeSpace_coe
  let h := h₀ - K.starProjection h₀
  have hK : K.starProjection h₀ ∈ K := K.starProjection_apply_mem h₀
  have hT : T h = T h₀ := by
    simp only [h, map_sub, LinearMap.mem_ker.mp hK, sub_zero]
  have hperp : h ∈ Kᗮ := K.sub_starProjection_mem_orthogonal h₀
  have key (h' : H) (hh : T h' = T h₀) : ‖h'‖^2 = ‖h‖^2 + ‖h' - h‖^2 := by
    have hm : h' - h ∈ K := by
      change T (h' - h) = 0
      rw [map_sub, hh, hT, sub_self]
    have hi : inner ℝ h (h' - h) = 0 := Submodule.inner_left_of_mem_orthogonal hm hperp
    have := norm_add_sq_eq_norm_sq_add_norm_sq_real hi
    rw [add_sub_cancel] at this
    nlinarith [this]
  have bound (h' : H) (hh : T h' = T h₀) : ‖h‖ ≤ ‖h'‖ := by
    nlinarith [key h' hh, norm_nonneg h, norm_nonneg h', sq_nonneg ‖h' - h‖]
  haveI : Nonempty {h' // T h' = T h₀} := ⟨⟨h₀, rfl⟩⟩
  refine ⟨h, hT, hperp, ?_, fun h' hh => ⟨bound h' hh, fun he => ?_⟩⟩
  · exact le_antisymm (le_ciInf fun x => bound x.1 x.2)
      (ciInf_le (⟨0, by rintro _ ⟨x, rfl⟩; exact norm_nonneg x.1⟩ :
        BddBelow (Set.range fun x : {h' // T h' = T h₀} => ‖x.1‖)) ⟨h, hT⟩)
  · have := key h' hh
    rw [he] at this
    have : ‖h' - h‖ = 0 := by nlinarith [norm_nonneg (h' - h)]
    exact sub_eq_zero.mp (norm_eq_zero.mp this)

private theorem quotMin {E V : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    [NormedAddCommGroup V] [NormedSpace ℝ V] (T : E →L[ℝ] V) (e : E) :
    ∃ e', T e' = T e ∧ ‖e'‖ = (⨅ x : {x // T x = T e}, ‖x.1‖) ∧ ‖e'‖ ≤ ‖e‖ := by
  obtain ⟨e', h1, -, h2, h3⟩ := eqD5 T e
  exact ⟨e', h1, h2, (h3 e rfl).1⟩

/-- (D.4) Sum-space norm: the quotient norm of (f₁, f₂) ↦ f₁ + f₂ on the L² product is attained and
equals the minimum over decompositions f = f₁ + f₂ of ‖f₁‖² + ‖f₂‖² in the two quotient norms. -/
theorem eqD4 {H₁ H₂ V : Type*} [NormedAddCommGroup H₁] [InnerProductSpace ℝ H₁] [CompleteSpace H₁]
    [NormedAddCommGroup H₂] [InnerProductSpace ℝ H₂] [CompleteSpace H₂]
    [NormedAddCommGroup V] [NormedSpace ℝ V] (A : H₁ →L[ℝ] V) (C : H₂ →L[ℝ] V) (a₀ : H₁) (b₀ : H₂) :
    ∃ a b, A a + C b = A a₀ + C b₀ ∧
      (∀ a' b', A a' + C b' = A a₀ + C b₀ → ‖a‖^2 + ‖b‖^2 ≤ ‖a'‖^2 + ‖b'‖^2) ∧
      ‖a‖^2 + ‖b‖^2 = (⨅ x : {x // A x = A a}, ‖x.1‖)^2 + (⨅ y : {y // C y = C b}, ‖y.1‖)^2 ∧
      ∀ a' b', A a' + C b' = A a₀ + C b₀ →
        ‖a‖^2 + ‖b‖^2 ≤ (⨅ x : {x // A x = A a'}, ‖x.1‖)^2 + (⨅ y : {y // C y = C b'}, ‖y.1‖)^2 := by
  let S : WithLp 2 (H₁ × H₂) →L[ℝ] V :=
    (A.comp (ContinuousLinearMap.fst ℝ H₁ H₂) + C.comp (ContinuousLinearMap.snd ℝ H₁ H₂)).comp
      (WithLp.prodContinuousLinearEquiv 2 ℝ H₁ H₂).toContinuousLinearMap
  have hS (x : WithLp 2 (H₁ × H₂)) : S x = A x.fst + C x.snd := rfl
  obtain ⟨p, hp, -, -, hmin⟩ := eqD5 S (WithLp.toLp 2 (a₀, b₀))
  have hn (x : WithLp 2 (H₁ × H₂)) := WithLp.prod_norm_sq_eq_of_L2 x
  have least (a' : H₁) (b' : H₂) (h : A a' + C b' = A a₀ + C b₀) : ‖p.fst‖^2 + ‖p.snd‖^2 ≤ ‖a'‖^2 + ‖b'‖^2 := by
    have := (hmin (WithLp.toLp 2 (a', b')) (by rw [hS, hS]; simpa using h)).1
    have h1 := hn p
    have h2 := hn (WithLp.toLp 2 (a', b'))
    simp only [WithLp.toLp_fst, WithLp.toLp_snd] at h2
    rw [← h1, ← h2]
    exact pow_le_pow_left₀ (norm_nonneg _) this 2
  have hf : A p.fst + C p.snd = A a₀ + C b₀ := by
    have := hp
    rw [hS, hS] at this
    simpa using this
  refine ⟨p.fst, p.snd, hf, least, ?_, ?_⟩
  · obtain ⟨a', ha, qa, la⟩ := quotMin A p.fst
    obtain ⟨b', hb, qb, lb⟩ := quotMin C p.snd
    rw [← qa, ← qb]
    apply le_antisymm
    · exact least a' b' (by rw [ha, hb]; exact hf)
    · nlinarith [norm_nonneg a', norm_nonneg b']
  · intro a' b' h
    obtain ⟨x, hx, qx, -⟩ := quotMin A a'
    obtain ⟨y, hy, qy, -⟩ := quotMin C b'
    rw [← qx, ← qy]
    exact least x y (by rw [hx, hy]; exact h)

/-! ## D.6–D.7 Exact component means and first-order conditions -/

section Feature
variable {H G : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G]

/-- Matrix kernel of a feature map: K(s,t)ᵢⱼ = ⟪φᵢ(s), φⱼ(t)⟫. -/
def featureKernel (φ : Fin 2 → Site → H) : BlockKernel := fun s t i j => inner ℝ (φ i s) (φ j t)

theorem kObsGram {n : ℕ} (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G) (loc : Fin n → Site)
    (d : Fin n → Fin 2) :
    kObs (total (featureKernel φ) (featureKernel ψ)) loc d =
      Matrix.gram ℝ (fun j => φ (d j) (loc j)) + Matrix.gram ℝ (fun j => ψ (d j) (loc j)) := by
  ext j k; rfl

/-- The observed values of a feature field are inner products with the representers. -/
theorem obsRepresenter {n : ℕ} (φ : Fin 2 → Site → H) (loc : Fin n → Site) (d : Fin n → Fin 2) (h : H)
    (j : Fin n) : obsEval loc d (featureField φ h) j = inner ℝ (φ (d j) (loc j)) h :=
  real_inner_comm _ _

/-- (D.6) The unique minimizer of the additive objective has components kᵒᵇˢ(s) c with
c = (K_obs + Σ_y,obs)⁻¹ y. -/
theorem eqD6 {n : ℕ} (φ : Fin 2 → Site → H) (ψ : Fin 2 → Site → G) (loc : Fin n → Site)
    (d : Fin n → Fin 2) (y : Fin n → ℝ) (sy : Fin 2 → ℝ) (hs : ∀ i, 0 < sy i ^ 2) :
    let c := (kObs (total (featureKernel φ) (featureKernel ψ)) loc d + noiseCov sy d)⁻¹ *ᵥ y
    (∀ s i, featureField φ (∑ j, c j • φ (d j) (loc j)) s i = ∑ j, featureKernel φ s (loc j) i (d j) * c j) ∧
    (∀ s i, featureField ψ (∑ j, c j • ψ (d j) (loc j)) s i = ∑ j, featureKernel ψ s (loc j) i (d j) * c j) ∧
    ∀ f' g', objective (fun j => φ (d j) (loc j)) (fun j => ψ (d j) (loc j)) y (fun j => sy (d j)^2)
        (∑ j, c j • φ (d j) (loc j)) (∑ j, c j • ψ (d j) (loc j)) ≤
      objective (fun j => φ (d j) (loc j)) (fun j => ψ (d j) (loc j)) y (fun j => sy (d j)^2) f' g' ∧
      (objective (fun j => φ (d j) (loc j)) (fun j => ψ (d j) (loc j)) y (fun j => sy (d j)^2)
        (∑ j, c j • φ (d j) (loc j)) (∑ j, c j • ψ (d j) (loc j)) =
        objective (fun j => φ (d j) (loc j)) (fun j => ψ (d j) (loc j)) y (fun j => sy (d j)^2) f' g' ↔
        f' = ∑ j, c j • φ (d j) (loc j) ∧ g' = ∑ j, c j • ψ (d j) (loc j)) := by
  intro c
  have hM : kObs (total (featureKernel φ) (featureKernel ψ)) loc d + noiseCov sy d =
      Matrix.gram ℝ (fun j => φ (d j) (loc j)) + Matrix.gram ℝ (fun j => ψ (d j) (loc j)) +
        Matrix.diagonal (fun j => sy (d j)^2) := by rw [kObsGram]; rfl
  refine ⟨fun s i => ?_, fun s i => ?_, ?_⟩
  · simp only [featureField, sum_inner, real_inner_smul_left, featureKernel]
    exact Finset.sum_congr rfl fun j _ => by rw [real_inner_comm]; ring
  · simp only [featureField, sum_inner, real_inner_smul_left, featureKernel]
    exact Finset.sum_congr rfl fun j _ => by rw [real_inner_comm]; ring
  · have e := eq56 (fun j => φ (d j) (loc j)) (fun j => ψ (d j) (loc j)) y (fun j => sy (d j)^2)
      (fun j => hs (d j))
    simp only at e
    simp only [c, hM]
    exact e

/-- (D.7) First-order conditions: (f, g) minimizes the additive objective iff
f = 𝓔*Σ⁻¹[y - 𝓔(f + g)] and g = 𝓔*Σ⁻¹[y - 𝓔(f + g)], i.e. f = Σ cᵢkᵢ, g = Σ cᵢlᵢ with
cᵢ = (yᵢ - ⟪kᵢ, f⟫ - ⟪lᵢ, g⟫)/dᵢ. -/
theorem eqD7 {I : Type*} [Fintype I] [DecidableEq I] (k : I → H) (l : I → G) (y dd : I → ℝ)
    (hd : ∀ i, 0 < dd i) (f : H) (g : G) :
    (∀ f' g', objective k l y dd f g ≤ objective k l y dd f' g') ↔
      (f = ∑ i, ((y i - inner ℝ (k i) f - inner ℝ (l i) g) / dd i) • k i ∧
       g = ∑ i, ((y i - inner ℝ (k i) f - inner ℝ (l i) g) / dd i) • l i) := by
  let M := Matrix.gram ℝ k + Matrix.gram ℝ l + Matrix.diagonal dd
  have pd : M.PosDef := Matrix.PosDef.posSemidef_add
    ((Matrix.posSemidef_gram ℝ k).add (Matrix.posSemidef_gram ℝ l)) (Matrix.posDef_diagonal_iff.mpr hd)
  have hMu : IsUnit M.det := isUnit_iff_ne_zero.mpr pd.det_pos.ne'
  have e := eq56 k l y dd hd
  simp only at e
  have row (c : I → ℝ) (i : I) : (M *ᵥ c) i =
      inner ℝ (k i) (∑ j, c j • k j) + inner ℝ (l i) (∑ j, c j • l j) + dd i * c i := by
    simp only [M, Matrix.add_mulVec, Pi.add_apply, Matrix.mulVec_diagonal, inner_sum, real_inner_smul_right]
    simp only [Matrix.mulVec, dotProduct, Matrix.gram_apply, mul_comm]
  have solve (c : I → ℝ) (hc : M *ᵥ c = y) : c = M⁻¹ *ᵥ y := by
    rw [← hc, Matrix.mulVec_mulVec, M.nonsing_inv_mul hMu, Matrix.one_mulVec]
  let c₀ := M⁻¹ *ᵥ y
  have hc₀ : M *ᵥ c₀ = y := by
    simp only [c₀, Matrix.mulVec_mulVec, M.mul_nonsing_inv hMu, Matrix.one_mulVec]
  have coef (i : I) : c₀ i = (y i - inner ℝ (k i) (∑ j, c₀ j • k j) - inner ℝ (l i) (∑ j, c₀ j • l j)) / dd i := by
    have := row c₀ i
    rw [hc₀] at this
    field_simp [(hd i).ne']
    linarith
  constructor
  · intro hmin
    obtain ⟨rfl, rfl⟩ := ((e f g).2).mp (le_antisymm (e f g).1 (hmin _ _))
    constructor <;> exact Finset.sum_congr rfl fun i _ => by rw [← coef i]
  · rintro ⟨hf, hg⟩
    let c := fun i => (y i - inner ℝ (k i) f - inner ℝ (l i) g) / dd i
    have hMc : M *ᵥ c = y := by
      funext i
      rw [row c i, ← hf, ← hg]
      simp only [c]
      field_simp [(hd i).ne']
      ring
    have hc : c = c₀ := solve c hMc
    intro f' g'
    have h1 : f = ∑ j, c₀ j • k j := by rw [← hc]; exact hf
    have h2 : g = ∑ j, c₀ j • l j := by rw [← hc]; exact hg
    rw [h1, h2]
    exact (e f' g').1
end Feature

/-! ## D.11–D.14 Nonlinear linearization remainder -/

/-- (D.11) The nonlinear ARZ operator in Riemann coordinates. -/
theorem eqD11 (P Pinv V : ℝ → ℝ) (τ : ℝ) (w : State) (s : Site) (i : Fin 2) :
    nonlinear P Pinv V τ w s i = dt (fun z => w z i) s +
      branch (w s 1) (speedTwo P (Pinv (w s 0 - w s 1)) (w s 1)) i * dx (fun z => w z i) s -
      (V (Pinv (w s 0 - w s 1)) - w s 1) / τ := rfl

/-- Taylor's theorem with the Lagrange bound ½ sup|ψ''| h². -/
theorem taylorLagrange {ψ ψ' ψ2 : ℝ → ℝ} {z₀ e M h : ℝ}
    (h1 : ∀ z, |z - z₀| ≤ e → HasDerivAt ψ (ψ' z) z) (h2 : ∀ z, |z - z₀| ≤ e → HasDerivAt ψ' (ψ2 z) z)
    (hM : ∀ z, |z - z₀| ≤ e → |ψ2 z| ≤ M) (hh : |h| ≤ e) :
    |ψ (z₀ + h) - ψ z₀ - ψ' z₀ * h| ≤ M / 2 * h^2 := by
  have side (a b : ℝ) (hab : a < b) (ha : |a - z₀| ≤ e) (hb : |b - z₀| ≤ e) (z : ℝ) (hz : z ∈ Icc a b) :
      |z - z₀| ≤ e := by
    rcases hz with ⟨hz1, hz2⟩
    rw [abs_le] at ha hb ⊢; constructor <;> linarith
  rcases lt_trichotomy h 0 with hn | rfl | hp
  · -- h < 0 on [z₀ + h, z₀]
    have ha : |z₀ + h - z₀| ≤ e := by simpa using hh
    have hb : |z₀ - z₀| ≤ e := by simpa using (abs_nonneg h).trans hh
    have hab : z₀ + h < z₀ := by linarith
    have inI := side _ _ hab ha hb
    let f := fun y => ψ y - ψ z₀ - ψ' z₀ * (y - z₀)
    let g := fun y : ℝ => (y - z₀)^2
    have hfc : ContinuousOn f (Icc (z₀ + h) z₀) := fun z hz =>
      ((h1 z (inI z hz)).continuousAt.sub continuousAt_const |>.sub (by fun_prop)).continuousWithinAt
    have hgc : ContinuousOn g (Icc (z₀ + h) z₀) := by fun_prop
    obtain ⟨c, hc, hcm⟩ := exists_ratio_hasDerivAt_eq_ratio_slope f (fun y => ψ' y - ψ' z₀) hab hfc
      (fun z hz => by
        have := ((h1 z (inI z (Ioo_subset_Icc_self hz))).sub_const (ψ z₀)).sub
          (((hasDerivAt_id z).sub_const z₀).const_mul (ψ' z₀))
        simpa [f] using this)
      g (fun y => 2 * (y - z₀)) hgc
      (fun z _ => by simpa [g] using ((hasDerivAt_id z).sub_const z₀).pow 2)
    have hcI : c ∈ Icc (z₀ + h) z₀ := Ioo_subset_Icc_self hc
    have hcz : c < z₀ := hc.2
    obtain ⟨d, hd, hdm⟩ := exists_hasDerivAt_eq_slope ψ' ψ2 hcz
      (fun z hz => (h2 z (inI z ⟨hcI.1.trans hz.1, hz.2⟩)).continuousAt.continuousWithinAt)
      (fun z hz => h2 z (inI z ⟨hcI.1.trans hz.1.le, hz.2.le⟩))
    have hdI : |d - z₀| ≤ e := inI d ⟨hcI.1.trans hd.1.le, hd.2.le⟩
    have e1 : ψ' c - ψ' z₀ = ψ2 d * (c - z₀) := by
      rw [hdm]; field_simp [(sub_pos.mpr hcz).ne']; ring
    simp only [f, g] at hcm
    have hval : ψ (z₀ + h) - ψ z₀ - ψ' z₀ * h = ψ2 d / 2 * h^2 := by
      have hne : c - z₀ ≠ 0 := (sub_neg.mpr hcz).ne
      rw [e1] at hcm
      have : (ψ (z₀ + h) - ψ z₀ - ψ' z₀ * (z₀ + h - z₀)) * (2 * (c - z₀)) =
          (ψ2 d / 2 * h^2) * (2 * (c - z₀)) := by
        simp only [sub_self, mul_zero, zero_sub, add_sub_cancel_left] at hcm ⊢
        nlinarith [hcm]
      have := mul_right_cancel₀ (mul_ne_zero two_ne_zero hne) this
      simpa using this
    rw [hval, abs_mul, abs_div, abs_two, abs_of_nonneg (sq_nonneg h)]
    have := hM d hdI
    nlinarith [sq_nonneg h]
  · simp
  · have ha : |z₀ - z₀| ≤ e := by simpa using (abs_nonneg h).trans hh
    have hb : |z₀ + h - z₀| ≤ e := by simpa using hh
    have hab : z₀ < z₀ + h := by linarith
    have inI := side _ _ hab ha hb
    let f := fun y => ψ y - ψ z₀ - ψ' z₀ * (y - z₀)
    let g := fun y : ℝ => (y - z₀)^2
    have hfc : ContinuousOn f (Icc z₀ (z₀ + h)) := fun z hz =>
      ((h1 z (inI z hz)).continuousAt.sub continuousAt_const |>.sub (by fun_prop)).continuousWithinAt
    have hgc : ContinuousOn g (Icc z₀ (z₀ + h)) := by fun_prop
    obtain ⟨c, hc, hcm⟩ := exists_ratio_hasDerivAt_eq_ratio_slope f (fun y => ψ' y - ψ' z₀) hab hfc
      (fun z hz => by
        have := ((h1 z (inI z (Ioo_subset_Icc_self hz))).sub_const (ψ z₀)).sub
          (((hasDerivAt_id z).sub_const z₀).const_mul (ψ' z₀))
        simpa [f] using this)
      g (fun y => 2 * (y - z₀)) hgc
      (fun z _ => by simpa [g] using ((hasDerivAt_id z).sub_const z₀).pow 2)
    have hcI : c ∈ Icc z₀ (z₀ + h) := Ioo_subset_Icc_self hc
    have hzc : z₀ < c := hc.1
    obtain ⟨d, hd, hdm⟩ := exists_hasDerivAt_eq_slope ψ' ψ2 hzc
      (fun z hz => (h2 z (inI z ⟨hz.1, hz.2.trans hcI.2⟩)).continuousAt.continuousWithinAt)
      (fun z hz => h2 z (inI z ⟨hz.1.le, hz.2.le.trans hcI.2⟩))
    have hdI : |d - z₀| ≤ e := inI d ⟨hd.1.le, hd.2.le.trans hcI.2⟩
    have e1 : ψ' c - ψ' z₀ = ψ2 d * (c - z₀) := by
      rw [hdm]; field_simp [(sub_pos.mpr hzc).ne']
    simp only [f, g] at hcm
    have hval : ψ (z₀ + h) - ψ z₀ - ψ' z₀ * h = ψ2 d / 2 * h^2 := by
      have hne : c - z₀ ≠ 0 := (sub_pos.mpr hzc).ne'
      rw [e1] at hcm
      have : (ψ (z₀ + h) - ψ z₀ - ψ' z₀ * (z₀ + h - z₀)) * (2 * (c - z₀)) =
          (ψ2 d / 2 * h^2) * (2 * (c - z₀)) := by
        simp only [sub_self, mul_zero, sub_zero, add_sub_cancel_left] at hcm ⊢
        nlinarith [hcm]
      have := mul_right_cancel₀ (mul_ne_zero two_ne_zero hne) this
      simpa using this
    rw [hval, abs_mul, abs_div, abs_two, abs_of_nonneg (sq_nonneg h)]
    have := hM d hdI
    nlinarith [sq_nonneg h]

/-- (D.13) With ψ(z₀) = v₀, ψ'(z₀) = α, β = 1 + α and δz = δw₁ - δw₂:
ψ(z₀ + δz) - v₀ - δw₂ = αδw₁ - βδw₂ + r_ψ with |r_ψ| ≤ ½ sup|ψ''| δz². -/
theorem eqD13 {ψ ψ2 : ℝ → ℝ} {z₀ e M v₀ α : ℝ}
    (h1 : ∀ z, |z - z₀| ≤ e → HasDerivAt ψ (deriv ψ z) z) (h2 : ∀ z, |z - z₀| ≤ e → HasDerivAt (deriv ψ) (ψ2 z) z)
    (hM : ∀ z, |z - z₀| ≤ e → |ψ2 z| ≤ M) (hv : ψ z₀ = v₀) (hα : deriv ψ z₀ = α)
    (dw₁ dw₂ : ℝ) (hdz : |dw₁ - dw₂| ≤ e) :
    ψ (z₀ + (dw₁ - dw₂)) - v₀ - dw₂ =
      α * dw₁ - beta α * dw₂ + (ψ (z₀ + (dw₁ - dw₂)) - v₀ - α * (dw₁ - dw₂)) ∧
    |ψ (z₀ + (dw₁ - dw₂)) - v₀ - α * (dw₁ - dw₂)| ≤ M / 2 * (dw₁ - dw₂)^2 := by
  refine ⟨by unfold beta; ring, ?_⟩
  rw [← hv, ← hα]
  exact taylorLagrange h1 h2 hM hdz

private theorem linearComponentD (l₁ l₂ α β τ : ℝ) (W : State) (s : Site) (i : Fin 2) :
    operator l₁ l₂ α β τ W s i = dt (fun z => W z i) s +
    branch l₁ l₂ i * dx (fun z => W z i) s - (α*W s 0-β*W s 1)/τ := by
  fin_cases i <;> simp [operator,branch,speeds,coupling,Matrix.vecHead,Matrix.vecTail,
    dotProduct,Fin.sum_univ_two] <;> ring

/-- (D.12), (D.14) The remainder has the form R_i = [λᵢ(g(w₀+W)) - λᵢ⁰]∂ₓδwᵢ - r_ψ/τ and obeys
|Rᵢ| ≤ C_N ε² with C_N = Lip + (2/τ) sup|ψ''|, when ‖W‖∞, ‖∂ₓW‖∞ ≤ ε ≤ ε₀, Lip bounds the
characteristic speeds on the ε₀-box and |ψ''| ≤ M on |z - z₀| ≤ 2ε₀. -/
theorem eqD12 {P V : ℝ → ℝ} {r τ : ℝ} (hP : ContDiffAt ℝ 2 P r) (hV : ContDiffAt ℝ 2 V r)
    (hp : 0 < deriv P r) (ht : 0 < τ) (X : Set Site) (ε₀ Lip M : ℝ) (ψ2 : ℝ → ℝ) (hL : 0 ≤ Lip)
    (hψ1 : ∀ z, |z - P r| ≤ 2*ε₀ → HasDerivAt (V ∘ (pressureChart hP hp).symm)
      (deriv (V ∘ (pressureChart hP hp).symm) z) z)
    (hψ2 : ∀ z, |z - P r| ≤ 2*ε₀ → HasDerivAt (deriv (V ∘ (pressureChart hP hp).symm)) (ψ2 z) z)
    (hM : ∀ z, |z - P r| ≤ 2*ε₀ → |ψ2 z| ≤ M)
    (hLip : ∀ (i : Fin 2) (w : Vec), |w 0 - equilibrium P V r 0| ≤ ε₀ → |w 1 - equilibrium P V r 1| ≤ ε₀ →
      |branch (w 1) (speedTwo P ((pressureChart hP hp).symm (w 0 - w 1)) (w 1)) i -
        branch (V r) (speedTwo P r (V r)) i| ≤ Lip * max |w 0 - equilibrium P V r 0| |w 1 - equilibrium P V r 1|)
    (ε : ℝ) (hε : 0 ≤ ε) (he : ε ≤ ε₀) (W : State)
    (hW : ∀ s ∈ X, ∀ i, |W s i| ≤ ε) (hx : ∀ s ∈ X, ∀ i, |dx (fun z => W z i) s| ≤ ε) :
    let Pinv := (pressureChart hP hp).symm
    let ψ := V ∘ Pinv
    let w := fun s => equilibrium P V r + W s
    let R : State := nonlinear P Pinv V τ w - linearAt P V r τ W
    nonlinear P Pinv V τ w = linearAt P V r τ W + R ∧
    (∀ s i, R s i = (branch (w s 1) (speedTwo P (Pinv (w s 0 - w s 1)) (w s 1)) i -
        branch (V r) (speedTwo P r (V r)) i) * dx (fun z => W z i) s -
      (ψ (P r + (W s 0 - W s 1)) - V r - alpha V P r * (W s 0 - W s 1)) / τ) ∧
    ∀ s ∈ X, ∀ i, |R s i| ≤ (Lip + 2 / τ * M) * ε^2 := by
  intro Pinv ψ w R
  let p := pressureChart hP hp
  let z₀ := P r
  have hm : r ∈ p.source := hP.mem_toOpenPartialHomeomorph_source _ _
  have hm' : z₀ ∈ p.target := p.map_source hm
  have hinv : p.symm z₀ = r := p.left_inv hm
  have hdp : HasDerivAt p (deriv P r) (p.symm z₀) := by
    rw [hinv]; exact (hP.differentiableAt (by decide)).hasDerivAt
  have hgi := p.hasDerivAt_symm hm' hp.ne' hdp
  have hψ₀ : ψ z₀ = V r := by simp [ψ, Pinv, p, z₀, hinv]
  have hψ' : deriv ψ z₀ = alpha V P r := by
    have hdV : HasDerivAt V (deriv V r) (p.symm z₀) := by
      rw [hinv]; exact (hV.differentiableAt (by decide)).hasDerivAt
    simpa [ψ, Pinv, p, alpha, div_eq_mul_inv] using (hdV.comp z₀ hgi).deriv
  have exactR (s : Site) (i : Fin 2) : R s i = (branch (w s 1) (speedTwo P (Pinv (w s 0 - w s 1)) (w s 1)) i -
        branch (V r) (speedTwo P r (V r)) i) * dx (fun z => W z i) s -
      (ψ (P r + (W s 0 - W s 1)) - V r - alpha V P r * (W s 0 - W s 1)) / τ := by
    have dz : equilibrium P V r 0 + W s 0 - (equilibrium P V r 1 + W s 1) = P r + (W s 0 - W s 1) := by
      simp [equilibrium, Matrix.vecHead, Matrix.vecTail]; ring
    change nonlinear P Pinv V τ w s i - linearAt P V r τ W s i = _
    unfold linearAt
    rw [linearComponentD]
    simp only [nonlinear, source, w, Pi.add_apply, dt, dx, deriv_const_add]
    rw [dz]
    simp [equilibrium, ψ, beta, Matrix.vecHead, Matrix.vecTail]
    ring
  refine ⟨by change _ = _ + (_ - _); abel, exactR, ?_⟩
  intro s hs i
  rw [exactR]
  have hW0 := hW s hs 0
  have hW1 := hW s hs 1
  have hdz : |W s 0 - W s 1| ≤ 2 * ε₀ := by
    calc _ ≤ |W s 0| + |W s 1| := abs_sub _ _
      _ ≤ 2 * ε₀ := by linarith
  have hdz' : |W s 0 - W s 1| ≤ 2 * ε := by
    calc _ ≤ |W s 0| + |W s 1| := abs_sub _ _
      _ ≤ 2 * ε := by linarith
  have hb0 : |w s 0 - equilibrium P V r 0| ≤ ε := by simpa [w] using hW0
  have hb1 : |w s 1 - equilibrium P V r 1| ≤ ε := by simpa [w] using hW1
  have hdl := hLip i (w s) (hb0.trans he) (hb1.trans he)
  have hdl' : |branch (w s 1) (speedTwo P (Pinv (w s 0 - w s 1)) (w s 1)) i -
      branch (V r) (speedTwo P r (V r)) i| ≤ Lip * ε :=
    hdl.trans (mul_le_mul_of_nonneg_left (max_le hb0 hb1) hL)
  have hrψ := taylorLagrange (ψ := ψ) (ψ2 := ψ2) (z₀ := P r) (e := 2*ε₀) (M := M) hψ1 hψ2 hM hdz
  rw [hψ₀, hψ'] at hrψ
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM (P r) (by simp; linarith))
  have hsq : (W s 0 - W s 1)^2 ≤ 4 * ε^2 := by
    nlinarith [sq_abs (W s 0 - W s 1), abs_nonneg (W s 0 - W s 1)]
  calc _ ≤ |(branch (w s 1) (speedTwo P (Pinv (w s 0 - w s 1)) (w s 1)) i -
        branch (V r) (speedTwo P r (V r)) i) * dx (fun z => W z i) s| +
      |(ψ (P r + (W s 0 - W s 1)) - V r - alpha V P r * (W s 0 - W s 1)) / τ| := abs_sub _ _
    _ ≤ (Lip * ε) * ε + (M / 2 * (4 * ε^2)) / τ := by
      rw [abs_mul, abs_div, abs_of_pos ht]
      apply add_le_add (mul_le_mul hdl' (hx s hs i) (abs_nonneg _) (by positivity))
      apply div_le_div_of_nonneg_right _ ht.le
      exact hrψ.trans (mul_le_mul_of_nonneg_left hsq (by positivity))
    _ = _ := by field_simp; ring
/-! ## D.10 Residual variance in the limit τ → ∞ -/

section Limit

private theorem dtSub (g : Field) (s z : Site) : dt (fun y => g (y - z)) s = dt g (s - z) := by
  exact deriv_comp_sub_const (fun t' => g (s.1 - z.1, t')) z.2 s.2
private theorem dxSub (g : Field) (s z : Site) : dx (fun y => g (y - z)) s = dx g (s - z) := by
  exact deriv_comp_sub_const (fun x' => g (x', s.2 - z.2)) z.1 s.1
private theorem dtSub' (g : Field) (y z : Site) : dt (fun z' => g (y - z')) z = -dt g (y - z) := by
  exact deriv_comp_const_sub (fun t' => g (y.1 - z.1, t')) y.2 z.2
private theorem dxSub' (g : Field) (y z : Site) : dx (fun z' => g (y - z')) z = -dx g (y - z) := by
  exact deriv_comp_const_sub (fun x' => g (x', y.2 - z.2)) y.1 z.1
private theorem dtNeg (h : Field) (s : Site) : dt (fun y => -h y) s = -dt h s := deriv.fun_neg
private theorem dxNeg (h : Field) (s : Site) : dx (fun y => -h y) s = -dx h s := deriv.fun_neg

/-- For a translation-invariant kernel k(y, z) = g(y - z),
D_s D_z k(s, z) = -(∂ₜₜ + c∂ₜₓ + c∂ₓₜ + c²∂ₓₓ) g (s - z). -/
theorem lwrKernelSub (c : ℝ) (g : Field) (s z : Site) :
    lwrKernel c (fun y z => g (y - z)) s z =
      -(dt (dt g) (s - z) + c * dt (dx g) (s - z) + c * dx (dt g) (s - z) + c^2 * dx (dx g) (s - z)) := by
  have m11 : mixed (fun y z => g (y - z)) s z 1 1 = -dt (dt g) (s - z) := by
    show dt (fun y => dt (fun z' => g (y - z')) z) s = _
    simp_rw [dtSub']; rw [dtNeg, dtSub]
  have m12 : mixed (fun y z => g (y - z)) s z 1 2 = -dt (dx g) (s - z) := by
    show dt (fun y => dx (fun z' => g (y - z')) z) s = _
    simp_rw [dxSub']; rw [dtNeg, dtSub]
  have m21 : mixed (fun y z => g (y - z)) s z 2 1 = -dx (dt g) (s - z) := by
    show dx (fun y => dt (fun z' => g (y - z')) z) s = _
    simp_rw [dtSub']; rw [dxNeg, dxSub]
  have m22 : mixed (fun y z => g (y - z)) s z 2 2 = -dx (dx g) (s - z) := by
    show dx (fun y => dx (fun z' => g (y - z')) z) s = _
    simp_rw [dxSub']; rw [dxNeg, dxSub]
  unfold lwrKernel
  rw [m11, m12, m21, m22]
  ring

variable (σ lx lt c : ℝ)

private theorem seT (s : Site) :
    HasDerivAt (fun t => se σ lx lt (s.1, t) 0) (-(s.2/lt^2) * se σ lx lt s 0) s.2 := by
  have h := ((((hasDerivAt_id' s.2).sub_const (0:ℝ)).pow 2).div_const (2*lt^2)).const_sub
    (-((s.1-0)^2)/(2*lx^2)) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun t => σ^2 * Real.exp (-((s.1-0)^2)/(2*lx^2) - (t-0)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Nat.cast_ofNat, Prod.fst_zero, Prod.snd_zero]
  ring
private theorem seX (s : Site) :
    HasDerivAt (fun x => se σ lx lt (x, s.2) 0) (-(s.1/lx^2) * se σ lx lt s 0) s.1 := by
  have h := ((((((hasDerivAt_id' s.1).sub_const (0:ℝ)).pow 2).neg).div_const (2*lx^2)).sub_const
    ((s.2-0)^2/(2*lt^2))) |>.exp |>.const_mul (σ^2)
  show HasDerivAt (fun x => σ^2 * Real.exp (-((x-0)^2)/(2*lx^2) - (s.2-0)^2/(2*lt^2))) _ _
  convert h using 1
  unfold se
  simp only [Pi.pow_apply, Pi.neg_apply, Nat.cast_ofNat, Prod.fst_zero, Prod.snd_zero]
  ring

/-- Product of a polynomial factor with the SE profile: partial derivatives. -/
private theorem dtPE (A : Field) (a : ℝ) (r : Site) (hA : HasDerivAt (fun t => A (r.1, t)) a r.2) :
    dt (fun r => A r * se σ lx lt r 0) r = (a - A r * (r.2/lt^2)) * se σ lx lt r 0 := by
  have := hA.mul (seT σ lx lt r)
  convert this.deriv using 1
  ring
private theorem dxPE (A : Field) (a : ℝ) (r : Site) (hA : HasDerivAt (fun x => A (x, r.2)) a r.1) :
    dx (fun r => A r * se σ lx lt r 0) r = (a - A r * (r.1/lx^2)) * se σ lx lt r 0 := by
  have := hA.mul (seX σ lx lt r)
  convert this.deriv using 1
  ring

private def A1 : Field := fun r => 1/lt^2 + c^2/lx^2 - (r.2/lt^2 + c*r.1/lx^2)^2
private def A1t : Field := fun r => -(2*(r.2/lt^2 + c*r.1/lx^2)*(1/lt^2))
private def A1x : Field := fun r => -(2*(r.2/lt^2 + c*r.1/lx^2)*(c/lx^2))
private def A2 : Field := fun r => A1t lx lt c r - A1 lx lt c r * (r.2/lt^2)
private def A3 : Field := fun r => A1x lx lt c r - A1 lx lt c r * (r.1/lx^2)

private theorem hA1t (r : Site) : HasDerivAt (fun t => A1 lx lt c (r.1, t)) (A1t lx lt c r) r.2 := by
  have hu : HasDerivAt (fun t => t/lt^2 + c*r.1/lx^2) (1/lt^2) r.2 :=
    ((hasDerivAt_id' r.2).div_const (lt^2)).add_const _
  have := (hu.pow 2).const_sub (1/lt^2 + c^2/lx^2)
  convert this using 1
  simp only [A1t, Nat.cast_ofNat]; ring
private theorem hA1x (r : Site) : HasDerivAt (fun x => A1 lx lt c (x, r.2)) (A1x lx lt c r) r.1 := by
  have hu : HasDerivAt (fun x => r.2/lt^2 + c*x/lx^2) (c/lx^2) r.1 := by
    have := (((hasDerivAt_id' r.1).const_mul c).div_const (lx^2)).const_add (r.2/lt^2)
    convert this using 1; ring
  have := (hu.pow 2).const_sub (1/lt^2 + c^2/lx^2)
  convert this using 1
  simp only [A1x, Nat.cast_ofNat]; ring

private theorem g1t : dt (fun r => A1 lx lt c r * se σ lx lt r 0) = fun r => A2 lx lt c r * se σ lx lt r 0 := by
  funext r; rw [dtPE σ lx lt _ _ r (hA1t lx lt c r)]; rfl
private theorem g1x : dx (fun r => A1 lx lt c r * se σ lx lt r 0) = fun r => A3 lx lt c r * se σ lx lt r 0 := by
  funext r; rw [dxPE σ lx lt _ _ r (hA1x lx lt c r)]; rfl

/-- The four second partial derivatives of D_s D_z k₀ at the origin. -/
private theorem secondAtZero :
    let g := fun r => A1 lx lt c r * se σ lx lt r 0
    dt (dt g) 0 = (-(2/lt^4) - (1/lt^2 + c^2/lx^2)/lt^2) * σ^2 ∧
    dx (dt g) 0 = -(2*c/(lx^2*lt^2)) * σ^2 ∧
    dt (dx g) 0 = -(2*c/(lt^2*lx^2)) * σ^2 ∧
    dx (dx g) 0 = (-(2*c^2/lx^4) - (1/lt^2 + c^2/lx^2)/lx^2) * σ^2 := by
  intro g
  have s0 : se σ lx lt (0 : Site) 0 = σ^2 := by simp [se]
  have u (t : ℝ) : HasDerivAt (fun t : ℝ => t/lt^2) (1/lt^2) t := (hasDerivAt_id' t).div_const _
  have ux (x : ℝ) : HasDerivAt (fun x : ℝ => c*x/lx^2) (c/lx^2) x := by
    have := ((hasDerivAt_id' x).const_mul c).div_const (lx^2)
    convert this using 1; ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [g1t]
    have hA : HasDerivAt (fun t => A2 lx lt c ((0:Site).1, t)) (-(2/lt^4) - (1/lt^2 + c^2/lx^2)/lt^2) (0:Site).2 := by
      have h1 : HasDerivAt (fun t : ℝ => A1t lx lt c (0, t)) (-(2*(1/lt^2)*(1/lt^2))) 0 := by
        have := (((u 0).add_const (c*0/lx^2)).const_mul 2).mul_const (1/lt^2) |>.neg
        convert this using 1
      have h2 := (hA1t lx lt c (0:Site)).mul (u 0)
      have := h1.sub h2
      convert this using 1
      simp [A1, A1t]; ring
    rw [dtPE σ lx lt _ _ 0 hA, s0]; simp
  · rw [g1t]
    have hA : HasDerivAt (fun x => A2 lx lt c (x, (0:Site).2)) (-(2*c/(lx^2*lt^2))) (0:Site).1 := by
      have h1 : HasDerivAt (fun x : ℝ => A1t lx lt c (x, 0)) (-(2*(c/lx^2)*(1/lt^2))) 0 := by
        have := ((((ux 0).const_add (0/lt^2)).const_mul 2).mul_const (1/lt^2)).neg
        convert this using 1
      have h2 := (hA1x lx lt c (0:Site)).mul_const ((0:ℝ)/lt^2)
      have := h1.sub h2
      convert this using 1
      simp only [zero_div, mul_zero, sub_zero]; ring
    rw [dxPE σ lx lt _ _ 0 hA, s0]; simp
  · rw [g1x]
    have hA : HasDerivAt (fun t => A3 lx lt c ((0:Site).1, t)) (-(2*c/(lt^2*lx^2))) (0:Site).2 := by
      have h1 : HasDerivAt (fun t : ℝ => A1x lx lt c (0, t)) (-(2*(1/lt^2)*(c/lx^2))) 0 := by
        have := (((u 0).add_const (c*0/lx^2)).const_mul 2).mul_const (c/lx^2) |>.neg
        convert this using 1
      have h2 := (hA1t lx lt c (0:Site)).mul_const ((0:ℝ)/lx^2)
      have := h1.sub h2
      convert this using 1
      simp only [zero_div, mul_zero, sub_zero]; ring
    rw [dtPE σ lx lt _ _ 0 hA, s0]; simp
  · rw [g1x]
    have hA : HasDerivAt (fun x => A3 lx lt c (x, (0:Site).2)) (-(2*c^2/lx^4) - (1/lt^2 + c^2/lx^2)/lx^2) (0:Site).1 := by
      have h1 : HasDerivAt (fun x : ℝ => A1x lx lt c (x, 0)) (-(2*(c/lx^2)*(c/lx^2))) 0 := by
        have := ((((ux 0).const_add (0/lt^2)).const_mul 2).mul_const (c/lx^2)).neg
        convert this using 1
      have h2 := (hA1x lx lt c (0:Site)).mul ((hasDerivAt_id' (0:ℝ)).div_const (lx^2))
      have := h1.sub h2
      convert this using 1
      simp [A1, A1x]; ring
    rw [dxPE σ lx lt _ _ 0 hA, s0]; simp

/-- (D.10), second equality: D_s² D_z² k₀(s, z) at z = s equals 3σ²(1/ℓₜ² + c²/ℓₓ²)². -/
theorem residualVarianceKernel (s : Site) :
    lwrKernel c (lwrKernel c (se σ lx lt)) s s = 3 * σ^2 * (1/lt^2 + c^2/lx^2)^2 := by
  have h1 : lwrKernel c (se σ lx lt) = fun y z => (fun r => A1 lx lt c r * se σ lx lt r 0) (y - z) := by
    funext y z
    rw [eqC13]
    simp only [A1, se, Prod.fst_sub, Prod.snd_sub, Prod.fst_zero, Prod.snd_zero, sub_zero]
  rw [h1]
  refine (lwrKernelSub c (fun r => A1 lx lt c r * se σ lx lt r 0) s s).trans ?_
  rw [sub_self]
  obtain ⟨a, b, c', d⟩ := secondAtZero σ lx lt c
  rw [a, b, c', d]
  ring
end Limit

section LimitVariance
open scoped ContDiff

private theorem seSmoothD (σ lx lt : ℝ) : ContDiff ℝ ∞ (fun p : Site × Site => se σ lx lt p.1 p.2) := by
  unfold se
  fun_prop

private theorem smoothRightD {k : ScalarKernel} (hk : ContDiff ℝ ∞ (fun p : Site × Site => k p.1 p.2))
    (j : Fin 3) : ContDiff ℝ ∞ (fun p : Site × Site => partialOp j (k p.1) p.2) := by
  have dir (d : Site × Site) : ContDiff ℝ ∞ (fun p => fderiv ℝ (fun q : Site × Site => k q.1 q.2) p d) :=
    (hk.contDiff_fderiv_apply (by simp)).comp (contDiff_id.prodMk contDiff_const)
  have hd (p : Site × Site) := (hk.differentiable (by simp) p).hasFDerivAt
  fin_cases j
  · exact hk
  · convert dir (0,(0,1)) using 1
    funext p
    have path : HasDerivAt (fun t : ℝ => (p.1,(p.2.1,t))) (0,(0,1)) p.2.2 :=
      (hasDerivAt_const p.2.2 p.1).prodMk ((hasDerivAt_const p.2.2 p.2.1).prodMk (hasDerivAt_id _))
    exact ((hd p).comp_hasDerivAt p.2.2 path).deriv
  · convert dir (0,(1,0)) using 1
    funext p
    have path : HasDerivAt (fun x : ℝ => (p.1,(x,p.2.2))) (0,(1,0)) p.2.1 :=
      (hasDerivAt_const p.2.1 p.1).prodMk ((hasDerivAt_id _).prodMk (hasDerivAt_const p.2.1 p.2.2))
    exact ((hd p).comp_hasDerivAt p.2.1 path).deriv

private theorem mixedSmoothD {k : ScalarKernel} (hk : ContDiff ℝ ∞ (fun p : Site × Site => k p.1 p.2))
    (i j : Fin 3) : ContDiff ℝ ∞ (fun p : Site × Site => mixed k p.1 p.2 i j) := by
  have hr := smoothRightD hk j
  let kr := fun z s => partialOp j (k s) z
  have hs : ContDiff ℝ ∞ (fun p : Site × Site => kr p.1 p.2) :=
    hr.comp (contDiff_snd.prodMk contDiff_fst)
  exact (smoothRightD hs i).comp (contDiff_snd.prodMk contDiff_fst)

private theorem lwrSmooth (c σ lx lt : ℝ) :
    ContDiff ℝ ∞ (fun p : Site × Site => lwrKernel c (se σ lx lt) p.1 p.2) := by
  unfold lwrKernel
  have h := fun i j => mixedSmoothD (seSmoothD σ lx lt) i j
  exact (((h 1 1).add (contDiff_const.mul (h 1 2))).add (contDiff_const.mul (h 2 1))).add
    (contDiff_const.mul (h 2 2))

private theorem fieldPartialsD {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (F : Site → H) (K : ScalarKernel) (hK : ContDiff ℝ ∞ (fun p : Site × Site => K p.1 p.2))
    (U : Set Site) (hu : IsOpen U) (hg : ∀ s ∈ U, ∀ z ∈ U, inner ℝ (F s) (F z) = K s z)
    (s : Site) (hs : s ∈ U) : partialsExist F s := by
  have along (f : ℝ → Site) (hf : ContDiff ℝ ∞ f) (r : ℝ) (hr : f r ∈ U) :
      DifferentiableAt ℝ (F ∘ f) r := by
    apply gramCurveDifferentiable _ _ (fun p => K (f p.1) (f p.2))
      (contDiff_infty.mp (hK.comp ((hf.comp contDiff_fst).prodMk (hf.comp contDiff_snd))) 2)
      (f ⁻¹' U) ((hu.preimage hf.continuous).mem_nhds hr)
    exact fun _ hx _ hy => hg _ hx _ hy
  exact ⟨along (fun t => (s.1,t)) (contDiff_const.prodMk contDiff_id) s.2 hs,
    along (fun x => (x,s.2)) (contDiff_id.prodMk contDiff_const) s.1 hs⟩

private theorem mixedBilinD {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (T : H →L[ℝ] H →L[ℝ] ℝ) (F G : Site → H) (s z : Site) (p q : Fin 3)
    (hf : partialsExist F s) (hg : partialsExist G z) :
    mixed (fun y y' => T (F y) (G y')) s z p q = T (jet F s p) (jet G z q) := by
  unfold mixed
  simp_rw [mapJet _ G z q hg]
  exact mapJet (T.flip (jet G z q)) F s p hf

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

private theorem centeredCovD (F G : RV μ) (h : (∫ w, F w ∂μ) = 0) :
    inner ℝ F G = covariance F G μ := by
  rw [covariance_eq_sub (Lp.memLp F) (Lp.memLp G),h,zero_mul,sub_zero,L2.inner_def]
  exact integral_congr_ae (Filter.Eventually.of_forall (fun w => mul_comm (G w) (F w)))

/-- (D.10). In the limit τ → ∞ the operator is diag(Dᵢ), Dᵢ = ∂ₜ + λᵢ∂ₓ (`transformed λ₁ λ₂ 0 0`).
With Z_lin = L F and independent zero-mean SE components of F, the ith component of L Z_lin has
variance Dᵢ,ₛ² Dᵢ,ₛ'² k₀(s, s')|ₛ'=ₛ = 3σ²(1/ℓₜ² + λᵢ²/ℓₓ²)². -/
theorem eqD10 (σ lx lt l₁ l₂ : ℝ) (U : Set Site) (hu : IsOpen U) (F : Fin 2 → Site → RV μ)
    (h0 : ∀ i s, s ∈ U → (∫ w, (F i s) w ∂μ) = 0)
    (hK : ∀ i j s, s ∈ U → ∀ z ∈ U, covariance (F i s) (F j z) μ =
      if i=j then se σ lx lt s z else 0)
    (s : Site) (hs : s ∈ U) (i : Fin 2) :
    variance (transformed (H := RV μ) l₁ l₂ 0 0 (fun r z => transformed l₁ l₂ 0 0 F z r) s i) μ =
      lwrKernel (branch l₁ l₂ i) (lwrKernel (branch l₁ l₂ i) (se σ lx lt)) s s ∧
    variance (transformed (H := RV μ) l₁ l₂ 0 0 (fun r z => transformed l₁ l₂ 0 0 F z r) s i) μ =
      3 * σ^2 * (1/lt^2 + (branch l₁ l₂ i)^2/lx^2)^2 := by
  let Z := fun r z => transformed (H := RV μ) l₁ l₂ 0 0 F z r
  let c := branch l₁ l₂ i
  let K := lwrKernel c (se σ lx lt)
  have hF := seProcessPartials μ σ lx lt U hu F h0 hK
  have hZ0 (t : Site) (ht : t ∈ U) : (∫ w, (Z i t) w ∂μ) = 0 := by
    rw [← expectationL_apply]
    have base : ∀ r t, t ∈ U → expectationL μ (F r t) = (fun _ _ => (0:ℝ)) r t :=
      fun r t ht => (expectationL_apply μ _).trans (h0 r t ht)
    rw [show expectationL μ (Z i t) = _ from transformedMap _ l₁ l₂ 0 0 F _ U hu base t ht (hF t ht) i]
    simp [applyEntry,dx,dt]
  have hcov (y : Site) (hy : y ∈ U) (z : Site) (hz : z ∈ U) : covariance (Z i y) (Z i z) μ = K y z := by
    rw [eq48 μ l₁ l₂ 0 0 σ lx lt U hu F h0 hK y z hy hz i i]
    obtain ⟨a, b, -, -⟩ := structuredLWR l₁ l₂ (se σ lx lt) y z
    fin_cases i
    · exact a
    · exact b
  have hZ : partialsExist (Z i) s :=
    fieldPartialsD (Z i) K (lwrSmooth c σ lx lt) U hu
      (fun y hy z hz => (centeredCovD μ _ _ (hZ0 y hy)).trans (hcov y hy z hz)) s hs
  have pair (p q : Fin 3) : covForm μ (jet (Z i) s p) (jet (Z i) s q) = mixed K s s p q := by
    rw [← mixedBilinD _ _ _ _ _ _ _ hZ hZ]
    apply partialCongr hu hs
    intro y hy
    apply partialCongr hu hs
    intro y' hy'
    exact (covForm_apply μ _ _).trans (hcov y hy y' hy')
  have lin : transformed (H := RV μ) l₁ l₂ 0 0 Z s i = jet (Z i) s 1 + c • jet (Z i) s 2 := by
    obtain ⟨a, b⟩ := transformedLWR l₁ l₂ Z s
    fin_cases i
    · exact a
    · exact b
  have first : variance (transformed (H := RV μ) l₁ l₂ 0 0 Z s i) μ = lwrKernel c K s s := by
    rw [← covariance_self (Lp.memLp _).aemeasurable, ← covForm_apply, lin]
    simp only [map_add, map_smul, ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
      smul_eq_mul, pair]
    unfold lwrKernel
    ring
  exact ⟨first, first.trans (residualVarianceKernel σ lx lt c s)⟩
end LimitVariance
end PEGP
