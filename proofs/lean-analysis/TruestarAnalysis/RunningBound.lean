import Mathlib

/-!
# T5: the running error bound of a sequential sum

The rule in `src/truestar/tolerance.py` (`_running_sigma`, and `_partial_sum_sigma` for matmul
partial sums): a sum of terms `t_0, t_1, ...` added one after another, every addition rounded with
relative error at most `u` (the standard model `fl(a + b) = (a + b)(1 + delta)`, `|delta| <= u`;
float32 round to nearest `u = 2^-24`, valid without underflow and overflow), is within
`u * sum_k |s_k|` of the exact sum to first order, where `s_k` are the exact partial sums
(Wilkinson's running error analysis; Higham, Accuracy and Stability, sec. 3.3).

* `running_bound`: `|fl - s_n| <= (1 + u)^n * u * sum_{k < n} |s_{k+1}|` for every `n`, so also
  for every prefix (cumsum).
* `code_rule_sound`: whenever `(1 + u)^n <= c`, the code's first order rule times `c` bounds the
  error (the code multiplies sigma by at least 8; `(1 + 2^-24)^n <= 8` for `n` up to 3.4e7).
* `partial_le_checkpoint`, `chunk_sum_le`: inside a chunk ending at `e`, `|s_k| <= |s_e| + a`
  with `a` the chunk's absolute sum, so `n_b (|s_e| + a)` bounds the chunk's share
  (`_partial_sum_sigma`, which only sees the partial sums every 32 terms).
* `err_eq_sum_steps`, `nearest_step_le`, `split_small`: the error is the sum of the step errors;
  with round to nearest onto a set that holds the old sum, a step's error is at most the term
  added; so the terms the code charges in full (`B`, below one ulp of the running sum) bound
  their steps' part with no assumption, and only the other steps are left to the
  probabilistic estimate (which is not proved here).

The rounding errors `delta k` are arbitrary (adversarial) within `u`. The order is the order of
the index: a kernel that sums in another order has other partial sums.
-/
namespace Truestar.RunningBound

open Finset

/-- Exact partial sum of the first `n` terms. -/
def S (t : ℕ → ℝ) (n : ℕ) : ℝ := ∑ k ∈ range n, t k

/-- Sequential rounded sum: step `n` adds `t n` with relative error `δ n`. -/
def R (t δ : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => (R t δ n + t n) * (1 + δ n)

theorem err_succ (t δ : ℕ → ℝ) (n : ℕ) :
    R t δ (n + 1) - S t (n + 1) = (R t δ n - S t n) * (1 + δ n) + S t (n + 1) * δ n := by
  simp only [R, S, sum_range_succ]; ring

/-- **T5.** The running error bound, with its exact higher order factor `(1 + u)^n`. -/
theorem running_bound (t δ : ℕ → ℝ) (u : ℝ) (hu : 0 ≤ u) (hδ : ∀ k, |δ k| ≤ u) :
    ∀ n, |R t δ n - S t n| ≤ (1 + u) ^ n * (u * ∑ k ∈ range n, |S t (k + 1)|) := by
  intro n
  induction n with
  | zero => simp [R, S]
  | succ n ih =>
    rw [err_succ, sum_range_succ]
    have h1 : (1 : ℝ) ≤ 1 + u := by linarith
    have hP : 0 ≤ ∑ k ∈ range n, |S t (k + 1)| := sum_nonneg (fun _ _ => abs_nonneg _)
    have e2 : |1 + δ n| ≤ 1 + u :=
      (abs_add_le _ _).trans (by rw [abs_one]; linarith [hδ n])
    have hk : 1 ≤ (1 + u) ^ (n + 1) := one_le_pow₀ h1
    have hA : 0 ≤ (1 + u) ^ n * (u * ∑ k ∈ range n, |S t (k + 1)|) :=
      mul_nonneg (pow_nonneg (by linarith) n) (mul_nonneg hu hP)
    have hlast : |S t (n + 1)| * u ≤ (1 + u) ^ (n + 1) * (u * |S t (n + 1)|) := by
      have h0 : 0 ≤ u * |S t (n + 1)| := mul_nonneg hu (abs_nonneg _)
      nlinarith
    calc |(R t δ n - S t n) * (1 + δ n) + S t (n + 1) * δ n|
        ≤ |R t δ n - S t n| * |1 + δ n| + |S t (n + 1)| * |δ n| := by
          rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
      _ ≤ ((1 + u) ^ n * (u * ∑ k ∈ range n, |S t (k + 1)|)) * (1 + u) + |S t (n + 1)| * u :=
          add_le_add (mul_le_mul ih e2 (abs_nonneg _) hA)
            (mul_le_mul_of_nonneg_left (hδ n) (abs_nonneg _))
      _ = (1 + u) ^ (n + 1) * (u * ∑ k ∈ range n, |S t (k + 1)|) + |S t (n + 1)| * u := by ring
      _ ≤ (1 + u) ^ (n + 1) * (u * ∑ k ∈ range n, |S t (k + 1)|)
            + (1 + u) ^ (n + 1) * (u * |S t (n + 1)|) := by linarith
      _ = (1 + u) ^ (n + 1) * (u * (∑ k ∈ range n, |S t (k + 1)| + |S t (n + 1)|)) := by ring

/-- The code's first order rule `u * sum_k |s_k|`, times any `c >= (1 + u)^n`, is a bound. -/
theorem code_rule_sound (t δ : ℕ → ℝ) (u c : ℝ) (hu : 0 ≤ u) (hδ : ∀ k, |δ k| ≤ u) (n : ℕ)
    (hc : (1 + u) ^ n ≤ c) :
    |R t δ n - S t n| ≤ c * (u * ∑ k ∈ range n, |S t (k + 1)|) := by
  have hP : 0 ≤ u * ∑ k ∈ range n, |S t (k + 1)| :=
    mul_nonneg hu (sum_nonneg (fun _ _ => abs_nonneg _))
  exact (running_bound t δ u hu hδ n).trans (mul_le_mul_of_nonneg_right hc hP)

/-- A partial sum is within the absolute sum of the terms after it of a later checkpoint. -/
theorem partial_le_checkpoint (t : ℕ → ℝ) (k m : ℕ) (h : k ≤ m) :
    |S t k| ≤ |S t m| + ∑ j ∈ Ico k m, |t j| := by
  have e : S t m = S t k + ∑ j ∈ Ico k m, t j := by
    simp only [S]; rw [sum_range_add_sum_Ico _ h]
  have : S t k = S t m - ∑ j ∈ Ico k m, t j := by linarith
  rw [this]
  exact (abs_sub _ _).trans (add_le_add le_rfl (abs_sum_le_sum_abs _ _))

/-- The steps `c, ..., c + n - 1` of a chunk: their partial sums `s_{k+1}` add up to at most
`n (|s_{c+n}| + a)`, `a` the chunk's absolute sum (`_partial_sum_sigma`'s `m * n_b`). -/
theorem chunk_sum_le (t : ℕ → ℝ) (c n : ℕ) :
    ∑ k ∈ Ico c (c + n), |S t (k + 1)| ≤ n * (|S t (c + n)| + ∑ j ∈ Ico c (c + n), |t j|) := by
  have hb : ∀ k ∈ Ico c (c + n),
      |S t (k + 1)| ≤ |S t (c + n)| + ∑ j ∈ Ico c (c + n), |t j| := by
    intro k hk
    rw [mem_Ico] at hk
    refine (partial_le_checkpoint t (k + 1) (c + n) (by omega)).trans ?_
    have hsub : Ico (k + 1) (c + n) ⊆ Ico c (c + n) := Ico_subset_Ico (by omega) le_rfl
    have := sum_le_sum_of_subset_of_nonneg hsub (fun j _ _ => abs_nonneg (t j))
    linarith
  calc ∑ k ∈ Ico c (c + n), |S t (k + 1)|
      ≤ ∑ _k ∈ Ico c (c + n), (|S t (c + n)| + ∑ j ∈ Ico c (c + n), |t j|) := sum_le_sum hb
    _ = n * (|S t (c + n)| + ∑ j ∈ Ico c (c + n), |t j|) := by
        rw [sum_const, Nat.card_Ico, show c + n - c = n by omega, nsmul_eq_mul]

/-- Step error: what step `k` adds beyond the exact `old + t k`. -/
def step (t δ : ℕ → ℝ) (k : ℕ) : ℝ := R t δ (k + 1) - (R t δ k + t k)

theorem err_eq_sum_steps (t δ : ℕ → ℝ) :
    ∀ n, R t δ n - S t n = ∑ k ∈ range n, step t δ k := by
  intro n
  induction n with
  | zero => simp [R, S]
  | succ n ih =>
    rw [sum_range_succ, ← ih]
    simp only [step, S, sum_range_succ]; ring

/-- Round to nearest onto a set `F` that holds the old sum: the step's error is at most the
term added (the old sum itself is a candidate). -/
theorem nearest_step_le (F : Set ℝ) (rnd : ℝ → ℝ)
    (hn : ∀ x, ∀ f ∈ F, |rnd x - x| ≤ |f - x|) (a t : ℝ) (ha : a ∈ F) :
    |rnd (a + t) - (a + t)| ≤ |t| := by
  calc |rnd (a + t) - (a + t)| ≤ |a - (a + t)| := hn _ a ha
    _ = |t| := by rw [show a - (a + t) = -t by ring, abs_neg]

/-- The error splits into the steps the code charges in full (`small`: each at most its term)
and the rest. -/
theorem split_small (t δ : ℕ → ℝ) (n : ℕ) (small : ℕ → Prop) [DecidablePred small]
    (hs : ∀ k ∈ range n, small k → |step t δ k| ≤ |t k|) :
    |R t δ n - S t n| ≤ ∑ k ∈ (range n).filter small, |t k|
      + |∑ k ∈ (range n).filter (fun k => ¬ small k), step t δ k| := by
  rw [err_eq_sum_steps, ← sum_filter_add_sum_filter_not (range n) small]
  refine (abs_add_le _ _).trans (add_le_add ?_ le_rfl)
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k hk => ?_)
  rw [mem_filter] at hk
  exact hs k hk.1 hk.2

end Truestar.RunningBound
