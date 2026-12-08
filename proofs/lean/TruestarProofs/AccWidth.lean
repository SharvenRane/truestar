import TruestarProofs.Basic
import TruestarProofs.Determinism
import TruestarProofs.Binned
import TruestarProofs.Constants
import TruestarProofs.AccConstants

/-!
# T10: the narrowest exact accumulator (range contract)

`src/truestar/kernel/accwidth.py` chooses the width of an exact integer contraction ahead of time:
the weight side `w` is certified once (per channel `sum_k |w_k|`, the L1 norm, over every chunk of
the K walk), the activation side is declared `|a_k| <= A` and checked per call (TS1340 refuses a
violation). When `A * l1 chunk <= 2^31 - 1`, int32 holds the chunk.

Proved here (Lean core only):
* `term_le`, `dot_abs_le`: the triangle inequality `|sum a_k w_k| <= A * sum |w_k|`;
* `partial_le`: every partial sum the hardware may form inside a chunk (any subset of its terms,
  in any order: `PartOf` the chunk) is bounded by the same `A * l1 chunk`, so a saturating
  unit never saturates;
* `wrap_tree`, `chunk_int32_exact`: int32 wrapping addition along any reduction tree of the
  chunk's products returns the exact integer when `A * l1 chunk <= ACC_INT32_MAX`;
* `combine_int64_exact`: chunk totals added in int64 along any tree return the exact total when it
  is at most `ACC_INT64_MAX` in magnitude;
* the instances at the Python constants: `ACC_INT32_MAX = 2^31 - 1`, `ACC_INT64_MAX = 2^63 - 1`,
  `INT8_MAG = 128` (it covers -128), the CRT residue GEMM (`CRT_MAX_K * 128 * 128` fits int32) and
  the tcexact digit product (`MAX_KB * 127 * 127` fits int32). `lake build` fails if one of them
  is weakened in the Python source.
-/
namespace Truestar.Acc

open Truestar Truestar.Det Truestar.Binned Truestar.Const

/-- `sum_k a_k w_k` over the pairs `(a_k, w_k)` of one chunk. -/
def dot (l : List (Int × Int)) : Int := sumBy (fun p => p.1 * p.2) l

/-- `sum_k |w_k|`: the weight side's L1 norm over the chunk. -/
def l1 (l : List (Int × Int)) : Int := sumBy (fun p => (p.2.natAbs : Int)) l

/-- One term: `|a w| <= A |w|` when `|a| <= A`. -/
theorem term_le (A : Nat) (a w : Int) (ha : a.natAbs ≤ A) :
    ((a * w).natAbs : Int) ≤ (A : Int) * (w.natAbs : Int) := by
  rw [Int.natAbs_mul]
  have h := Nat.mul_le_mul_right w.natAbs ha
  exact_mod_cast h

/-- **The triangle inequality.** `|sum a_k w_k| <= A * sum |w_k|` when every `|a_k| <= A`. -/
theorem dot_abs_le (A : Nat) (l : List (Int × Int)) (h : ∀ p ∈ l, p.1.natAbs ≤ A) :
    -((A : Int) * l1 l) ≤ dot l ∧ dot l ≤ (A : Int) * l1 l := by
  induction l with
  | nil => simp [dot, l1]
  | cons p l ih =>
    have hp := term_le A p.1 p.2 (h p (by simp))
    have ih' := ih (fun q hq => h q (by simp [hq]))
    simp only [dot, l1, sumBy_cons] at *
    rw [Int.mul_add]
    omega

theorem l1_nonneg (l : List (Int × Int)) : 0 ≤ l1 l :=
  sumBy_nonneg _ l (fun _ _ => by omega)

theorem l1_sublist {l₁ l₂ : List (Int × Int)} (h : l₁.Sublist l₂) : l1 l₁ ≤ l1 l₂ := by
  induction h with
  | slnil => simp [l1]
  | cons a _ ih => simp only [l1, sumBy_cons] at *; omega
  | cons_cons a _ ih => simp only [l1, sumBy_cons] at *; omega

/-- `part` is some of `chunk`'s terms in some order: a reordering of a sublist of it (Lean core has
no such relation, so it is spelled out here). -/
def PartOf (part chunk : List (Int × Int)) : Prop := ∃ l, List.Perm l part ∧ List.Sublist l chunk

/-- **Every partial sum.** Any subset of a chunk's terms, added in any order, stays within
`A * l1 chunk`. -/
theorem partial_le (A : Nat) (chunk part : List (Int × Int)) (hs : PartOf part chunk)
    (h : ∀ p ∈ chunk, p.1.natAbs ≤ A) :
    -((A : Int) * l1 chunk) ≤ dot part ∧ dot part ≤ (A : Int) * l1 chunk := by
  obtain ⟨l, hperm, hsub⟩ := hs
  have he : dot l = dot part := by unfold dot; exact sumBy_perm _ hperm
  have h1 := dot_abs_le A l (fun p hp => h p (hsub.subset hp))
  have h2 := l1_sublist hsub
  have h3 : (A : Int) * l1 l ≤ (A : Int) * l1 chunk :=
    Int.mul_le_mul_of_nonneg_left h2 (by omega)
  omega

/-- Wrapping `n` bit addition along any reduction tree is the integer sum modulo `2^n`. -/
theorem wrap_tree (n : Nat) (q : Nat → Int) (t : Tree) :
    eval (· + ·) (fun i => BitVec.ofInt n (q i)) t = BitVec.ofInt n (((leaves t).map q).sum) := by
  induction t with
  | leaf i => simp [eval, leaves]
  | node l r ihl ihr =>
    simp only [eval, leaves, List.map_append, List.sum_append, ihl, ihr, BitVec.ofInt_add]

theorem int32_limit_ok : ACC_INT32_MAX = 2 ^ 31 - 1 := by decide

theorem int64_limit_ok : ACC_INT64_MAX = 2 ^ 63 - 1 := by decide

/-- **T10, int32.** A chunk whose terms are the leaves of any reduction tree, with `|a_i| <= A`
and `A * l1 <= ACC_INT32_MAX`: int32 wrapping addition along the tree, read as a signed integer,
is the exact dot product. -/
theorem chunk_int32_exact (A : Nat) (a w : Nat → Int) (t : Tree)
    (ha : ∀ i ∈ leaves t, (a i).natAbs ≤ A)
    (hc : (A : Int) * l1 ((leaves t).map (fun i => (a i, w i))) ≤ ACC_INT32_MAX) :
    (eval (· + ·) (fun i => BitVec.ofInt 32 (a i * w i)) t).toInt =
      dot ((leaves t).map (fun i => (a i, w i))) := by
  have hd := dot_abs_le A ((leaves t).map (fun i => (a i, w i))) (by
    intro p hp
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
    exact ha i hi)
  have hsum : ((leaves t).map (fun i => a i * w i)).sum =
      dot ((leaves t).map (fun i => (a i, w i))) := by
    simp [dot, sumBy, List.map_map, Function.comp_def]
  have hl := int32_limit_ok
  rw [wrap_tree 32 (fun i => a i * w i) t, BitVec.toInt_ofInt, hsum]
  apply Int.bmod_eq_of_le <;> omega

/-- **T10, the int64 combine.** Chunk totals `s_i` added in int64 along any tree return the exact
total when its magnitude is at most `ACC_INT64_MAX` (true when `A * l1 <= ACC_INT64_MAX` over the
whole K, by `dot_abs_le`). -/
theorem combine_int64_exact (s : Nat → Int) (t : Tree)
    (hb : -ACC_INT64_MAX ≤ ((leaves t).map s).sum ∧ ((leaves t).map s).sum ≤ ACC_INT64_MAX) :
    (eval (· + ·) (fun i => BitVec.ofInt 64 (s i)) t).toInt = ((leaves t).map s).sum := by
  have hl := int64_limit_ok
  rw [wrap_tree 64 s t, BitVec.toInt_ofInt]
  apply Int.bmod_eq_of_le <;> omega

/-- `INT8_MAG` covers every int8 value, -128 included: the dtype is the activation bound. -/
theorem int8_mag_ok : INT8_MAG = 128 := by decide

theorem int8_covers (v : Int) (h1 : -128 ≤ v) (h2 : v ≤ 127) : v.natAbs ≤ INT8_MAG := by
  rw [int8_mag_ok]; omega

/-- The CRT residue GEMM (kernel/ozaki2.py): `CRT_MAX_K` columns of residues of magnitude at most
`RESIDUE_MAG` on both sides fit one int32. -/
theorem crt_k_ok : ((CRT_MAX_K * RESIDUE_MAG * RESIDUE_MAG : Nat) : Int) ≤ ACC_INT32_MAX := by decide

/-- The tcexact digit product: `MAX_KB` columns of digits of magnitude at most `TOP_MAX` fit int32. -/
theorem tc_digit_k_ok : ((MAX_KB * TOP_MAX * TOP_MAX : Nat) : Int) ≤ ACC_INT32_MAX := by decide

end Truestar.Acc
