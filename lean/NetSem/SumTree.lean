/-
NetSem.SumTree: the clause of the contract on sums holds for EVERY order of addition with 24-bit (single precision) rounding.
`Sums s t` says that `t` can come out when the numbers of the multiset `s` are added in some order and some grouping, each step rounded
to a nearest 24-bit number; products may be rounded first or fused into the addition; accumulators may start at zero; any result below
2^-126 may be replaced by zero.  Subnormal factors may be treated as zero (`linVal_of_sums`).
-/
import NetSem.Kernel

open scoped BigOperators

namespace NetSem

/-- numbers with a 24-bit significand (IEEE binary32 without an upper limit; the contract keeps all sums below 2^120) -/
def F24 (x : ℝ) : Prop := ∃ m e : ℤ, |m| ≤ 2 ^ 24 ∧ -149 ≤ e ∧ x = m * (2:ℝ) ^ e

/-- `r` is a nearest 24-bit number to `t` -/
def Rd24 (t r : ℝ) : Prop := F24 r ∧ ∀ s, F24 s → |t - r| ≤ |t - s|

/-- one step of the hardware: a nearest 24-bit number, or zero in place of a result below 2^-126 -/
def Step (t r : ℝ) : Prop := Rd24 t r ∨ (r = 0 ∧ |t| < (2:ℝ) ^ (-126:ℤ))

/-- every way to add up a multiset with rounding -/
inductive Sums : Multiset ℝ → ℝ → Prop
  | start : Sums 0 0
  | leaf {x y : ℝ} : Step x y → Sums {x} y
  | fused {s : Multiset ℝ} {a x c : ℝ} : Sums s a → Step (a + x) c → Sums (x ::ₘ s) c
  | node {s t : Multiset ℝ} {a b c : ℝ} : Sums s a → Sums t b → Step (a + b) c → Sums (s + t) c

theorem Rd24.exact {t r : ℝ} (h : Rd24 t r) (ht : F24 t) : r = t := by
  have := h.2 t ht
  rw [sub_self, abs_zero] at this
  have := abs_nonpos_iff.mp this
  linarith

theorem F24.zero : F24 0 := ⟨0, 0, by norm_num, by norm_num, by simp⟩

/-- relative error 2^-24, plus half of the smallest single-precision number -/
theorem Rd24.err {t r : ℝ} (h : Rd24 t r) : |r - t| ≤ |t| / 2 ^ 24 + (2:ℝ) ^ (-150:ℤ) := by
  have two : (2:ℝ) ≠ 0 := by norm_num
  have main : ∀ e : ℤ, -149 ≤ e → |t| ≤ 2 ^ 24 * (2:ℝ) ^ e → |r - t| ≤ (2:ℝ) ^ e / 2 := by
    intro e h1 h3
    have hp : (0:ℝ) < (2:ℝ) ^ e := by positivity
    have h4 : |t / (2:ℝ) ^ e| ≤ 2 ^ 24 := by rw [abs_div, abs_of_pos hp, div_le_iff₀ hp]; exact h3
    have h5 := abs_sub_round (t / (2:ℝ) ^ e)
    have hz : |round (t / (2:ℝ) ^ e)| ≤ 2 ^ 24 := by
      have h6 : |(round (t / (2:ℝ) ^ e) : ℝ)| < 2 ^ 24 + 1 := by
        have := abs_sub_abs_le_abs_sub ((round (t / (2:ℝ) ^ e) : ℝ)) (t / (2:ℝ) ^ e)
        rw [abs_sub_comm] at this; linarith
      have h7 : |round (t / (2:ℝ) ^ e)| < 2 ^ 24 + 1 := by exact_mod_cast h6
      omega
    have h8 := h.2 _ ⟨round (t / (2:ℝ) ^ e), e, hz, h1, rfl⟩
    rw [abs_sub_comm]; refine h8.trans ?_
    have : t - (round (t / (2:ℝ) ^ e) : ℝ) * (2:ℝ) ^ e = (t / (2:ℝ) ^ e - round (t / (2:ℝ) ^ e)) * (2:ℝ) ^ e := by field_simp
    rw [this, abs_mul, abs_of_pos hp]; nlinarith
  have hq : (0:ℝ) < (2:ℝ) ^ (-150:ℤ) := by positivity
  by_cases hs : |t| ≤ (2:ℝ) ^ (-125:ℤ)
  · have := main (-149) (by norm_num) (hs.trans (le_of_eq (by
      rw [show (2:ℝ) ^ 24 = (2:ℝ) ^ (24:ℤ) by norm_cast, ← zpow_add₀ two]; norm_num)))
    have e1 : (2:ℝ) ^ (-149:ℤ) / 2 = (2:ℝ) ^ (-150:ℤ) := by
      rw [show (-149:ℤ) = -150 + 1 by norm_num, zpow_add₀ two]; norm_num
    rw [e1] at this
    exact this.trans (le_add_of_nonneg_left (by positivity))
  · rw [not_le] at hs
    have hpos : 0 < |t| := lt_trans (by positivity) hs
    obtain ⟨n, hn1, hn2⟩ := exists_mem_Ico_zpow hpos (by norm_num : (1:ℝ) < 2)
    have hn3 : -126 < n := by
      have := (zpow_lt_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)).mp (hs.trans hn2); omega
    have e2 : (2:ℝ) ^ (n + 1) = 2 ^ 24 * (2:ℝ) ^ (n - 23) := by
      rw [show (2:ℝ) ^ 24 = (2:ℝ) ^ (24:ℤ) by norm_cast, ← zpow_add₀ two]; congr 1; ring
    have e3 : (2:ℝ) ^ (n - 23) / 2 = (2:ℝ) ^ n / 2 ^ 24 := by
      rw [zpow_sub₀ two, show ((2:ℝ) ^ (23:ℤ)) = 2 ^ 23 by norm_cast]; field_simp
    have := main (n - 23) (by omega) (by rw [← e2]; exact hn2.le)
    rw [e3] at this
    have h9 : (2:ℝ) ^ n / 2 ^ 24 ≤ |t| / 2 ^ 24 := div_le_div_of_nonneg_right hn1 (by positivity)
    linarith

theorem Step.f24 {t r : ℝ} (h : Step t r) : F24 r := by rcases h with h | h; exacts [h.1, h.1 ▸ F24.zero]

/-- a 24-bit number is returned unchanged, unless it is so small that it may become zero -/
theorem Step.exact {t r : ℝ} (h : Step t r) (ht : F24 t) (hb : t = 0 ∨ (2:ℝ) ^ (-126:ℤ) ≤ |t|) : r = t := by
  rcases h with h | h
  · exact h.exact ht
  · rcases hb with h0 | h0
    · rw [h.1, h0]
    · exact absurd h0 (not_le.mpr h.2)

/-- error of one step: relative 2^-24, plus 2^-126 -/
theorem Step.err {t r : ℝ} (h : Step t r) : |r - t| ≤ |t| / 2 ^ 24 + (2:ℝ) ^ (-126:ℤ) := by
  rcases h with h | h
  · refine h.err.trans (add_le_add le_rfl (zpow_le_zpow_right₀ (by norm_num) (by norm_num)))
  · rw [h.1, zero_sub, abs_neg]; have h0 : 0 ≤ |t| / 2 ^ 24 := by positivity
    exact h.2.le.trans (le_add_of_nonneg_left h0)

/-- total size of a multiset -/
noncomputable def asum (s : Multiset ℝ) : ℝ := (s.map fun x => |x|).sum
/-- number of non-zero entries -/
noncomputable def cnt (s : Multiset ℝ) : ℕ := by classical exact (s.filter fun x => x ≠ 0).card

theorem asum_nonneg (s : Multiset ℝ) : 0 ≤ asum s := Multiset.sum_nonneg fun y hy => by
  obtain ⟨x, _, rfl⟩ := Multiset.mem_map.mp hy; exact abs_nonneg x
theorem abs_sum_le (s : Multiset ℝ) : |s.sum| ≤ asum s := Multiset.abs_sum_le_sum_abs
theorem asum_add (s t : Multiset ℝ) : asum (s + t) = asum s + asum t := by simp [asum]
theorem cnt_add (s t : Multiset ℝ) : cnt (s + t) = cnt s + cnt t := by simp [cnt]
theorem cnt_zero_sum {s : Multiset ℝ} (h : cnt s = 0) : s.sum = 0 ∧ asum s = 0 := by
  classical
  have h1 : ∀ x ∈ s, x = 0 := by
    intro x hx; by_contra hne
    have : x ∈ s.filter fun x => x ≠ 0 := Multiset.mem_filter.mpr ⟨hx, hne⟩
    have h2 : 0 < (s.filter fun x => x ≠ 0).card := Multiset.card_pos_iff_exists_mem.mpr ⟨x, this⟩
    unfold cnt at h; omega
  exact ⟨Multiset.sum_eq_zero h1, Multiset.sum_eq_zero fun y hy => by
    obtain ⟨x, hx, rfl⟩ := Multiset.mem_map.mp hy; rw [h1 x hx, abs_zero]⟩

/-- error bound with `k` non-zero summands of total size `A` -/
noncomputable def Bnd (k : ℕ) (A : ℝ) : ℝ := ((1 + 1 / 2 ^ 24) ^ k - 1) * A + (4 * k - 3) * (1 + 1 / 2 ^ 24) ^ k * (2:ℝ) ^ (-126:ℤ)
/-- a partial sum that became zero may have lost one more value below 2^-126 -/
noncomputable def lost (t : ℝ) : ℝ := by classical exact if t = 0 then (2:ℝ) ^ (-126:ℤ) else 0

theorem lost_bd (t : ℝ) : 0 ≤ lost t ∧ lost t ≤ (2:ℝ) ^ (-126:ℤ) := by
  unfold lost; split_ifs; exacts [⟨by positivity, le_rfl⟩, ⟨le_rfl, by positivity⟩]

/-- a step that adds nothing: the value stays or becomes zero -/
theorem step_idle {a c S B : ℝ} (h : Step a c) (ha : F24 a) (h1 : |a - S| ≤ B + lost a) : |c - S| ≤ B + lost c := by
  rcases h with h | h
  · rw [h.exact ha]; exact h1
  · by_cases h0 : a = 0
    · rw [h.1, ← h0]; exact h1
    · have e1 : lost a = 0 := by unfold lost; rw [ite_eq_right h0]
      have e2 : lost c = (2:ℝ) ^ (-126:ℤ) := by unfold lost; rw [ite_eq_left h.1]
      rw [e1, add_zero] at h1; rw [e2, h.1]
      have h2 := abs_sub_le (0:ℝ) a S
      rw [zero_sub a, abs_neg] at h2
      linarith [h.2]

/-- one rounded addition of two partial sums that both have non-zero entries -/
theorem bnd_step {a b c S1 S2 A1 A2 : ℝ} {k1 k2 : ℕ} (hk1 : 1 ≤ k1) (hk2 : 1 ≤ k2) (h1 : |a - S1| ≤ Bnd k1 A1 + lost a)
    (h2 : |b - S2| ≤ Bnd k2 A2 + lost b) (hA1 : |S1| ≤ A1) (hA2 : |S2| ≤ A2) (hc : Step (a + b) c) :
    |c - (S1 + S2)| ≤ Bnd (k1 + k2) (A1 + A2) + lost c := by
  set v := (1:ℝ) + 1 / 2 ^ 24 with hv
  have hv1 : 1 ≤ v := by rw [hv]; norm_num
  have hv2 : v ≤ 2 := by rw [hv]; norm_num
  have la := (lost_bd a).2; have lb := (lost_bd b).2; have lc := (lost_bd c).1
  set η := (2:ℝ) ^ (-126:ℤ) with hη
  have hη0 : 0 < η := by positivity
  have hA10 : 0 ≤ A1 := (abs_nonneg _).trans hA1
  have hA20 : 0 ≤ A2 := (abs_nonneg _).trans hA2
  obtain ⟨n, hn⟩ : ∃ n, k1 + k2 = n + 1 := ⟨k1 + k2 - 1, by omega⟩
  have p1 : v ^ k1 ≤ v ^ n := pow_le_pow_right₀ hv1 (by omega)
  have p2 : v ^ k2 ≤ v ^ n := pow_le_pow_right₀ hv1 (by omega)
  have p0 : 1 ≤ v ^ n := one_le_pow₀ hv1
  have r1 : (1:ℝ) ≤ k1 := by exact_mod_cast hk1
  have r2 : (1:ℝ) ≤ k2 := by exact_mod_cast hk2
  have hB1 : Bnd k1 A1 ≤ (v ^ n - 1) * A1 + (4 * k1 - 3) * v ^ n * η := by
    unfold Bnd; rw [← hv, ← hη]
    have a1 := mul_le_mul_of_nonneg_right p1 hA10
    have a2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left p1 (by linarith : 0 ≤ 4 * (k1:ℝ) - 3)) hη0.le
    linarith
  have hB2 : Bnd k2 A2 ≤ (v ^ n - 1) * A2 + (4 * k2 - 3) * v ^ n * η := by
    unfold Bnd; rw [← hv, ← hη]
    have a1 := mul_le_mul_of_nonneg_right p2 hA20
    have a2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left p2 (by linarith : 0 ≤ 4 * (k2:ℝ) - 3)) hη0.le
    linarith
  have h3 : |c - (a + b)| ≤ |a + b| / 2 ^ 24 + η := hc.err
  have h4 : |a + b - (S1 + S2)| ≤ (Bnd k1 A1 + lost a) + (Bnd k2 A2 + lost b) := by
    rw [show a + b - (S1 + S2) = (a - S1) + (b - S2) by ring]; exact (abs_add_le _ _).trans (add_le_add h1 h2)
  have h5 : |a + b| ≤ A1 + A2 + |a + b - (S1 + S2)| := by
    have := abs_sub_abs_le_abs_sub (a + b) (S1 + S2)
    have := (abs_add_le S1 S2).trans (add_le_add hA1 hA2)
    linarith
  have h6 := abs_sub_le c (a + b) (S1 + S2)
  have e1 : (v:ℝ) ^ (n + 1) = v ^ n * v := pow_succ _ _
  unfold Bnd
  rw [← hv, ← hη, hn, e1]
  have e2 : ((n + 1 : ℕ) : ℝ) = k1 + k2 := by rw [← hn]; push_cast; ring
  rw [e2]
  set D := |a + b - (S1 + S2)| with hD
  have hη1 : η ≤ v ^ n * η := by nlinarith
  have h7 : D ≤ (v ^ n - 1) * (A1 + A2) + (4 * k1 + 4 * k2 - 4) * v ^ n * η := by linarith
  have h8 : |c - (S1 + S2)| ≤ v * D + (v - 1) * (A1 + A2) + η := by
    have : (v - 1) = 1 / 2 ^ 24 := by rw [hv]; ring
    have h9 : |a + b| / 2 ^ 24 ≤ (v - 1) * (A1 + A2 + D) := by rw [this]; have := div_le_div_of_nonneg_right h5 (show (0:ℝ) ≤ 2 ^ 24 by positivity); linarith
    have e : v * D + (v - 1) * (A1 + A2) + η = D + (v - 1) * (A1 + A2 + D) + η := by ring
    rw [e]
    have h12 : ∀ W X Y Z : ℝ, X ≤ W → Z ≤ X + η → Y ≤ Z + D → Y ≤ D + W + η := by intro W X Y Z a1 a2 a3; linarith
    exact h12 _ _ _ _ h9 h3 h6
  have h10 := mul_le_mul_of_nonneg_left h7 (show 0 ≤ v by linarith)
  have h11 : η ≤ v ^ n * v * η := by
    have : 1 ≤ v ^ n * v := by nlinarith
    nlinarith
  nlinarith

/-- **every order**: finite 24-bit result, error bound, and exactness on whole multiples -/
theorem Sums.spec {s : Multiset ℝ} {t : ℝ} (h : Sums s t) :
    F24 t ∧ (cnt s = 0 → t = 0) ∧ (1 ≤ cnt s → |t - s.sum| ≤ Bnd (cnt s) (asum s) + lost t) ∧
    ∀ e : ℤ, -126 ≤ e → (∀ x ∈ s, ∃ z : ℤ, x = z * (2:ℝ) ^ e) → asum s ≤ (2:ℝ) ^ 24 * (2:ℝ) ^ e → t = s.sum := by
  -- a sum of whole multiples that fits is a 24-bit number, and zero or at least 2^-126
  have fits : ∀ (s : Multiset ℝ) (e : ℤ), -126 ≤ e → (∀ x ∈ s, ∃ z : ℤ, x = z * (2:ℝ) ^ e) → asum s ≤ (2:ℝ) ^ 24 * (2:ℝ) ^ e →
      F24 s.sum ∧ (s.sum = 0 ∨ (2:ℝ) ^ (-126:ℤ) ≤ |s.sum|) := by
    intro s e he hz hs
    have hp : (0:ℝ) < (2:ℝ) ^ e := by positivity
    have h1 : ∃ z : ℤ, s.sum = z * (2:ℝ) ^ e := by
      clear hs
      induction s using Multiset.induction_on with
      | empty => exact ⟨0, by simp⟩
      | cons x s ih =>
        obtain ⟨z1, h1⟩ := hz x (Multiset.mem_cons_self x s)
        obtain ⟨z2, h2⟩ := ih fun y hy => hz y (Multiset.mem_cons_of_mem hy)
        exact ⟨z1 + z2, by rw [Multiset.sum_cons, h1, h2]; push_cast; ring⟩
    obtain ⟨z, h1⟩ := h1
    constructor
    · refine ⟨z, e, ?_, by omega, h1⟩
      have h2 := (abs_sum_le s).trans hs
      rw [h1, abs_mul, abs_of_pos hp] at h2
      have h3 : |(z:ℝ)| ≤ 2 ^ 24 := le_of_mul_le_mul_right h2 hp
      exact_mod_cast h3
    · by_cases hz0 : z = 0
      · left; rw [h1, hz0]; simp
      · right; rw [h1, abs_mul, abs_of_pos hp]
        have h3 : (1:ℝ) ≤ |(z:ℝ)| := by exact_mod_cast Int.one_le_abs hz0
        have h4 : (2:ℝ) ^ (-126:ℤ) ≤ (2:ℝ) ^ e := zpow_le_zpow_right₀ (by norm_num) he
        nlinarith
  have asum_cons : ∀ (x : ℝ) (s : Multiset ℝ), asum (x ::ₘ s) = |x| + asum s := by intro x s; simp [asum]
  have hη0 : (0:ℝ) < (2:ℝ) ^ (-126:ℤ) := by positivity
  have zero_st : ∀ {c : ℝ}, Step 0 c → c = 0 := fun h => h.exact F24.zero (Or.inl rfl)
  -- one summand, rounded (or cut to zero)
  have one : ∀ {x c : ℝ}, Step x c → |c - x| ≤ Bnd 1 |x| + lost c := by
    intro x c h
    have h1 := h.err; have h2 := (lost_bd c).1
    unfold Bnd; norm_num at h1 ⊢; nlinarith [abs_nonneg x]
  induction h with
  | start => exact ⟨F24.zero, fun _ => rfl, fun h => by simp [cnt] at h, fun _ _ _ _ => by simp⟩
  | @leaf x y hxy =>
    refine ⟨hxy.f24, ?_, ?_, ?_⟩
    · intro h0
      have := (cnt_zero_sum h0).1; rw [Multiset.sum_singleton] at this
      rw [this] at hxy; exact zero_st hxy
    · intro _
      classical
      have hc : cnt ({x} : Multiset ℝ) = 1 := by
        have h1 : cnt ({x} : Multiset ℝ) ≤ 1 := by unfold cnt; exact (Multiset.card_le_card (Multiset.filter_le _ _)).trans (by simp)
        omega
      have ha : asum ({x} : Multiset ℝ) = |x| := by simp [asum]
      rw [hc, Multiset.sum_singleton, ha]; exact one hxy
    · intro e he hz hs
      rw [Multiset.sum_singleton]
      have := fits {x} e he hz hs
      rw [Multiset.sum_singleton] at this
      exact hxy.exact this.1 this.2
  | @fused s a x c hs hc ih =>
    obtain ⟨f1, f2, f3, f4⟩ := ih
    have hsum : (x ::ₘ s).sum = s.sum + x := by rw [Multiset.sum_cons]; ring
    classical
    have hcnt : cnt (x ::ₘ s) = cnt s + if x = 0 then 0 else 1 := by
      unfold cnt; by_cases hx : x = 0 <;> simp [hx]
    refine ⟨hc.f24, ?_, ?_, ?_⟩
    · intro h0
      have hx : x = 0 := by by_contra hne; rw [hcnt, ite_eq_right hne] at h0; omega
      rw [hcnt, ite_eq_left hx] at h0
      rw [f2 (by omega), hx, add_zero] at hc; exact zero_st hc
    · intro h1
      by_cases hx : x = 0
      · rw [hcnt, ite_eq_left hx, add_zero] at h1 ⊢
        rw [hx, add_zero] at hc
        rw [hsum, hx, add_zero, asum_cons, abs_zero, zero_add]; exact step_idle hc f1 (f3 h1)
      · rw [hcnt, ite_eq_right hx, hsum, asum_cons, add_comm |x|]
        have hx1 : |x - x| ≤ Bnd 1 |x| + lost x := by
          rw [sub_self, abs_zero]; have := (lost_bd x).1; unfold Bnd
          have := abs_nonneg x
          norm_num; positivity
        by_cases h0 : cnt s = 0
        · obtain ⟨z1, z2⟩ := cnt_zero_sum h0
          rw [f2 h0, zero_add] at hc
          rw [h0, z1, z2, zero_add, zero_add, zero_add]; exact one hc
        · exact bnd_step (by omega) le_rfl (f3 (by omega)) hx1 (abs_sum_le s) le_rfl hc
    · intro e he hz hA
      rw [asum_cons] at hA
      have h1 := f4 e he (fun y hy => hz y (Multiset.mem_cons_of_mem hy)) (by have := abs_nonneg x; linarith)
      rw [h1, ← hsum] at hc
      have := fits _ e he hz (by rw [asum_cons]; exact hA)
      exact hc.exact this.1 this.2
  | @node s t a b c hs ht hc ih1 ih2 =>
    obtain ⟨f1, f2, f3, f4⟩ := ih1
    obtain ⟨g1, g2, g3, g4⟩ := ih2
    refine ⟨hc.f24, ?_, ?_, ?_⟩
    · intro h0; rw [cnt_add] at h0
      rw [f2 (by omega), g2 (by omega), add_zero] at hc; exact zero_st hc
    · intro h1
      rw [cnt_add] at h1 ⊢; rw [asum_add, Multiset.sum_add]
      by_cases h0 : cnt s = 0
      · obtain ⟨z1, z2⟩ := cnt_zero_sum h0
        rw [f2 h0, zero_add] at hc
        rw [h0, z1, z2, zero_add, zero_add, zero_add]; exact step_idle hc g1 (g3 (by omega))
      · by_cases h0' : cnt t = 0
        · obtain ⟨z1, z2⟩ := cnt_zero_sum h0'
          rw [g2 h0', add_zero] at hc
          rw [h0', z1, z2, add_zero, add_zero, add_zero]; exact step_idle hc f1 (f3 (by omega))
        · exact bnd_step (by omega) (by omega) (f3 (by omega)) (g3 (by omega)) (abs_sum_le s) (abs_sum_le t) hc
    · intro e he hz hA
      rw [asum_add] at hA
      have a1 := asum_nonneg s; have a2 := asum_nonneg t
      have h1 := f4 e he (fun y hy => hz y (Multiset.mem_add.mpr (Or.inl hy))) (by linarith)
      have h2 := g4 e he (fun y hy => hz y (Multiset.mem_add.mpr (Or.inr hy))) (by linarith)
      rw [h1, h2, ← Multiset.sum_add] at hc
      have := fits _ e he hz (by rw [asum_add]; exact hA)
      exact hc.exact this.1 this.2

/-- **The clause on sums is met by every order of addition.**  A kernel may multiply `w j * x j` or treat the product as zero when a factor
is subnormal (`f j`), and may then add in any order and grouping, with 24-bit rounding at every step and with or without cutting results
below 2^-126 to zero.  The value before the final rounding always satisfies `LinVal`, for up to 1024 summands. -/
theorem linVal_of_sums {κ : Type} [Fintype κ] (w x : κ → B16) (f : κ → ℝ)
    (hf : ∀ j, f j = (w j).val * (x j).val ∨ (f j = 0 ∧ ¬ (Nrm (w j) ∧ Nrm (x j)))) {t : ℝ} (hn : Fintype.card κ ≤ 1024)
    (h : Sums (Finset.univ.val.map f) t) : LinVal w x t := by
  classical
  obtain ⟨_, h2, h3, h4⟩ := h.spec
  have e1 : (Finset.univ.val.map f).sum = ∑ j, f j := rfl
  have e2 : asum (Finset.univ.val.map f) = ∑ j, |f j| := by unfold asum; rw [Multiset.map_map]; rfl
  have e3 : cnt (Finset.univ.val.map f) = nnz f := by
    unfold cnt nnz; rw [Multiset.filter_map, Multiset.card_map]; rfl
  set g : κ → ℝ := fun j => (w j).val * (x j).val with hg
  have hfz : ∀ j, g j = 0 → f j = 0 := fun j h0 => by rcases hf j with h | h; exacts [h.trans h0, h.1]
  have hle : ∀ j, |f j| ≤ |g j| := fun j => by
    rcases hf j with h | h
    · rw [h]
    · rw [h.1, abs_zero]; exact abs_nonneg _
  have hnz : nnz f ≤ nnz g := by
    unfold nnz; apply Finset.card_le_card; intro j hj
    rw [Finset.mem_filter] at hj ⊢; exact ⟨hj.1, fun h0 => hj.2 (hfz j h0)⟩
  have hk : (nnz g) ≤ 1024 := by unfold nnz; exact (Finset.card_filter_le _ _).trans (by simpa using hn)
  have hη0 : (0:ℝ) < (2:ℝ) ^ (-126:ℤ) := by positivity
  -- what cutting subnormal factors can change
  have hcut : |∑ j, f j - ∑ j, g j| ≤ (2:ℝ) ^ (-126:ℤ) * ∑ j, (|(w j).val| + |(x j).val|) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    have w0 := abs_nonneg (w j).val; have x0 := abs_nonneg (x j).val
    rcases hf j with h | h
    · rw [h, sub_self, abs_zero]; positivity
    · rw [h.1, zero_sub, abs_neg, hg]; simp only; rw [abs_mul]
      have : |(w j).val| < (2:ℝ) ^ (-126:ℤ) ∨ |(x j).val| < (2:ℝ) ^ (-126:ℤ) := by
        by_contra hh; rw [not_or, not_lt, not_lt] at hh; exact h.2 ⟨Or.inr hh.1, Or.inr hh.2⟩
      rcases this with h5 | h5 <;> nlinarith
  refine ⟨?_, ?_, ?_⟩
  · have hmain : |t - ∑ j, f j| ≤ nnz g * ((2:ℝ) ^ (-23:ℤ) * ∑ j, |g j| + (2:ℝ) ^ (-123:ℤ)) := by
      rcases Nat.eq_zero_or_pos (nnz f) with h0 | h0
      · rw [← e3] at h0
        rw [h2 h0, ← e1, (cnt_zero_sum h0).1, sub_zero, abs_zero]; positivity
      · rw [← e3] at h0
        have h5 := h3 h0
        rw [e1, e2, e3] at h5
        have h50 := (lost_bd t).2
        set k := nnz f with hkd
        set A := ∑ j, |f j| with hA
        set A' := ∑ j, |g j| with hA'
        have hAA : A ≤ A' := Finset.sum_le_sum fun j _ => hle j
        have hA0 : 0 ≤ A := Finset.sum_nonneg fun _ _ => abs_nonneg _
        have kr : (k:ℝ) ≤ 1024 := by exact_mod_cast hnz.trans hk
        have kk : (k:ℝ) ≤ nnz g := by exact_mod_cast hnz
        have kr0 : (0:ℝ) ≤ k := by positivity
        -- (1+u)^k <= 1 + 2ku for ku <= 1/2
        have hpow : ∀ n : ℕ, n ≤ 1024 → ((1:ℝ) + 1 / 2 ^ 24) ^ n ≤ 1 + 2 * n * (1 / 2 ^ 24) := by
          intro n hn
          induction n with
          | zero => norm_num
          | succ n ih =>
            have hn' : (n:ℝ) ≤ 1024 := by exact_mod_cast (by omega : n ≤ 1024)
            have hn0 : (0:ℝ) ≤ n := by positivity
            rw [pow_succ]
            calc _ ≤ (1 + 2 * (n:ℝ) * (1 / 2 ^ 24)) * (1 + 1 / 2 ^ 24) := mul_le_mul_of_nonneg_right (ih (by omega)) (by norm_num)
              _ ≤ _ := by push_cast; norm_num; nlinarith
        have h6 := hpow k (hnz.trans hk)
        have e23 : (2:ℝ) ^ (-23:ℤ) = 2 * (1 / 2 ^ 24) := by norm_num [zpow_neg]
        have e148 : (2:ℝ) ^ (-123:ℤ) = 8 * (2:ℝ) ^ (-126:ℤ) := by
          rw [show (-123:ℤ) = 3 + (-126) by norm_num, zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]; norm_num
        unfold Bnd at h5; rw [e23, e148]
        have h7 : ((1:ℝ) + 1 / 2 ^ 24) ^ k ≤ 2 := h6.trans (by norm_num; nlinarith)
        have hk1 : (1:ℝ) ≤ k := by rw [← e3]; exact_mod_cast h0
        have h8 : (((1:ℝ) + 1 / 2 ^ 24) ^ k - 1) * A ≤ 2 * k * (1 / 2 ^ 24) * A := mul_le_mul_of_nonneg_right (by linarith) hA0
        have h9 : (4 * (k:ℝ) - 3) * (1 + 1 / 2 ^ 24) ^ k ≤ 8 * k - 6 := by nlinarith
        have h10 := mul_le_mul_of_nonneg_right h9 hη0.le
        calc |t - ∑ j, f j| ≤ 2 * k * (1 / 2 ^ 24) * A + (8 * k - 6) * (2:ℝ) ^ (-126:ℤ) + (2:ℝ) ^ (-126:ℤ) :=
              h5.trans (add_le_add (add_le_add h8 h10) h50)
          _ ≤ k * (2 * (1 / 2 ^ 24) * A + 8 * (2:ℝ) ^ (-126:ℤ)) := by
              have key : ∀ k u A q : ℝ, 0 < q → 2 * k * u * A + (8 * k - 6) * q + q ≤ k * (2 * u * A + 8 * q) := by intro k u A q hq; nlinarith
              exact key _ _ _ _ hη0
          _ ≤ k * (2 * (1 / 2 ^ 24) * A' + 8 * (2:ℝ) ^ (-126:ℤ)) := by
              apply mul_le_mul_of_nonneg_left _ kr0
              have := mul_le_mul_of_nonneg_left hAA (show (0:ℝ) ≤ 2 * (1 / 2 ^ 24) by norm_num); linarith
          _ ≤ _ := mul_le_mul_of_nonneg_right kk (by positivity)
    exact (abs_sub_le t (∑ j, f j) (∑ j, g j)).trans (add_le_add hmain hcut)
  · intro h0
    apply h2; rw [e3]
    unfold nnz; rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro j _; rw [not_not]; exact hfz j (h0 j)
  · intro e he hnr hz hs
    have hfg : ∀ j, f j = g j := fun j => by
      rcases hf j with h | h
      · exact h
      · rcases hnr j with h5 | h5
        · rw [h.1]; exact h5.symm
        · exact absurd h5 h.2
    have e5 : ∑ j, g j = ∑ j, f j := Finset.sum_congr rfl fun j _ => (hfg j).symm
    show t = ∑ j, g j
    rw [e5, ← e1]
    refine h4 e he (fun y hy => ?_) (by
      rw [e2]; rw [show (2:ℝ) ^ 24 = (2:ℝ) ^ (24:ℤ) by norm_cast]
      refine le_trans (le_of_eq (Finset.sum_congr rfl fun j _ => by rw [hfg j])) hs)
    obtain ⟨j, _, rfl⟩ := Multiset.mem_map.mp hy
    obtain ⟨z, hz⟩ := hz j; exact ⟨z, by rw [hfg j]; exact hz⟩

end NetSem
