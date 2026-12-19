/-!
# T8, existence half: Garner's mixed radix reconstruction hits every residue

`kernel/ozaki2.py` rebuilds the integer `X` from its residues `c_j` (one per modulus `m_j`) in two
steps. `garner` computes digits: for modulus `j` it starts from `t = c_j mod m_j` and, for each
earlier digit `i < j`, replaces `t` by `((t - v_i) * inv_ij) mod m_j`, where `inv_ij` is the inverse
of `m_i` modulo `m_j`; the digit `v_j` is `t` moved into the balanced range (`t - m_j` when `t` is
above the upper bound). `rebuild_ints` evaluates `X = v_0 + m_0 (v_1 + m_1 (v_2 + ...))`.

Proved here (Lean core only): every digit sequence that satisfies those equations rebuilds to an
`X` with `X ≡ c_j (mod m_j)` for every `j` (`garner_hits`), for any balancing bound and any `c_j`.
The only hypothesis on the moduli is the one `inverses` provides: `m_j ∣ inv_ij * m_i - 1` for
`i < j`. With `Crt.crt_unique` (equal residues and a window shorter than the product give equal
integers) this closes T8: when the true product lies in the window the digits can reach, the
rebuilt integer is the true product.
-/
namespace Truestar.Garner

/-- `pre m i = m 0 * m 1 * ... * m (i-1)`. -/
def pre (m : Nat → Int) : Nat → Int
  | 0 => 1
  | i + 1 => pre m i * m i

/-- The first `i` digits as a number: `v 0 + v 1 * pre 1 + ... + v (i-1) * pre (i-1)`. -/
def part (m v : Nat → Int) : Nat → Int
  | 0 => 0
  | i + 1 => part m v i + v i * pre m i

/-- `rebuild_ints`: `r` digits from `k` in Horner form, `v k + m k * (v (k+1) + m (k+1) * ...)`. -/
def horner (m v : Nat → Int) (k : Nat) : Nat → Int
  | 0 => 0
  | r + 1 => v k + m k * horner m v (k + 1) r

/-- The temporaries of `garner` for one modulus `mj` and residue `c`: `inv i` is `inv_ij`. -/
def temp (mj c : Int) (inv v : Nat → Int) : Nat → Int
  | 0 => c % mj
  | i + 1 => ((temp mj c inv v i - v i) * inv i) % mj

/-- The balanced digit: `t - mj` above the bound `hi`, `t` otherwise. -/
def bal (mj hi t : Int) : Int := if t > hi then t - mj else t

theorem emod_sub_self (a b : Int) : b ∣ a % b - a :=
  ⟨-(a / b), by have := Int.mul_ediv_add_emod a b; grind⟩

theorem bal_sub (mj hi t : Int) : mj ∣ bal mj hi t - t := by
  unfold bal
  split
  · exact ⟨-1, by grind⟩
  · exact ⟨0, by grind⟩

/-- The Horner form is the prefix sum: `part (k + r) = part k + pre k * horner k r`. -/
theorem part_horner (m v : Nat → Int) :
    ∀ r k, part m v (k + r) = part m v k + pre m k * horner m v k r := by
  intro r
  induction r with
  | zero => intro k; simp [horner]
  | succ r ih =>
    intro k
    have h := ih (k + 1)
    rw [show k + (r + 1) = k + 1 + r by omega, h]
    simp only [part, pre, horner]
    grind

/-- The invariant of `garner`'s loop for modulus `j`: after the first `i` digits,
`t * pre i ≡ c - part i (mod m_j)`. -/
theorem temp_inv (m v inv : Nat → Int) (mj c : Int) (j : Nat)
    (hinv : ∀ i, i < j → mj ∣ inv i * m i - 1) :
    ∀ i, i ≤ j → mj ∣ temp mj c inv v i * pre m i - (c - part m v i) := by
  intro i
  induction i with
  | zero =>
    intro _
    simp only [temp, pre, part]
    have := emod_sub_self c mj
    have e : c % mj * 1 - (c - 0) = c % mj - c := by grind
    rw [e]; exact this
  | succ i ih =>
    intro hi
    have h0 := ih (by omega)
    have h1 := emod_sub_self ((temp mj c inv v i - v i) * inv i) mj
    have h2 := hinv i (by omega)
    simp only [temp, pre, part]
    generalize temp mj c inv v i = t at h0 h1
    generalize ((t - v i) * inv i) % mj = r at h1
    obtain ⟨a, ha⟩ := h0
    obtain ⟨b, hb⟩ := h1
    obtain ⟨d, hd⟩ := h2
    refine ⟨b * (pre m i * m i) + (t - v i) * pre m i * d + a, ?_⟩
    grind

/-- **T8, existence.** Digits that satisfy Garner's equations rebuild (in `rebuild_ints`'s Horner
form) to an integer with residue `c j` modulo every `m j`, `j < n`. -/
theorem garner_hits (n : Nat) (m c hi v : Nat → Int) (inv : Nat → Nat → Int)
    (hinv : ∀ i j, i < j → j < n → m j ∣ inv i j * m i - 1)
    (hv : ∀ j, j < n → v j = bal (m j) (hi j) (temp (m j) (c j) (fun i => inv i j) v j)) :
    ∀ j, j < n → m j ∣ horner m v 0 n - c j := by
  intro j hj
  have hrest := part_horner m v (n - (j + 1)) (j + 1)
  rw [show j + 1 + (n - (j + 1)) = n by omega] at hrest
  have h0 := part_horner m v n 0
  simp only [Nat.zero_add, part, pre, Int.one_mul, Int.zero_add] at h0
  rw [← h0, hrest]
  have hloop := temp_inv m v (fun i => inv i j) (m j) (c j) j
    (fun i hi => hinv i j hi hj) j (Nat.le_refl j)
  have hb := bal_sub (m j) (hi j) (temp (m j) (c j) (fun i => inv i j) v j)
  rw [← hv j hj] at hb
  simp only [part, pre]
  generalize temp (m j) (c j) (fun i => inv i j) v j = t at hloop hb
  generalize horner m v (j + 1) (n - (j + 1)) = h
  obtain ⟨a, ha⟩ := hloop
  obtain ⟨b, hb⟩ := hb
  refine ⟨b * pre m j + a + pre m j * h, ?_⟩
  grind

/-- The balanced digit stays in `[hi - mj + 1, hi]` when `t` is in `[0, mj)` and `0 ≤ hi < mj`;
`garner` uses `hi = (m - 1) / 2`, so its digits are `bal_lo .. bal_hi`. -/
theorem bal_range (mj hi t : Int) (ht0 : 0 ≤ t) (ht1 : t < mj) (hh0 : 0 ≤ hi) (hh1 : hi < mj) :
    hi - mj + 1 ≤ bal mj hi t ∧ bal mj hi t ≤ hi := by
  unfold bal
  split <;> omega

end Truestar.Garner
