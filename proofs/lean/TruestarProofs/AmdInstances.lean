import TruestarProofs.Instances
import TruestarProofs.TCWindowLate

/-!
# T1L at the CDNA3 constants

`Constants.lean` carries the widths of the CDNA3 FP16 and BF16 MFMA rule, generated from
`src/truestar/devsim/tensorcore.py` (`CDNA3_*`). Every side condition below is checked by `decide`
on those values, so `lake build` fails if the rule is changed in a way the lemma does not cover: a
product window below `TC_FRAC_BITS_MIN` (the condition shared with the NVIDIA units), a product sum
or normalized stage below 23 fraction bits, or a normalization floor above `2^23`.
-/
namespace Truestar.Inst

open Truestar Truestar.TC Truestar.Digits Truestar.Const

/-- The three widths of the CDNA3 rule are at least the 23 bits the lemma needs. -/
theorem cdna3_widths_ok : 23 ≤ CDNA3_PROD_FRAC_BITS ∧ 23 ≤ CDNA3_DOT_FRAC_BITS ∧
    23 ≤ CDNA3_NORM_FRAC_BITS := by decide

/-- The shared window condition: the CDNA3 product window is no narrower than the narrowest
NVIDIA window the portable mode accepts. -/
theorem cdna3_shared_window : TC_FRAC_BITS_MIN ≤ CDNA3_PROD_FRAC_BITS := by decide

theorem cdna3_floor_ok : CDNA3_NORM_MIN_EXP ≤ 23 := by decide

/-- The CDNA3 unit in units of `2^-L`. -/
def cdna3Unit (L : Nat) : LateUnit :=
  ⟨CDNA3_PROD_FRAC_BITS, CDNA3_DOT_FRAC_BITS, CDNA3_NORM_FRAC_BITS, CDNA3_NORM_MIN_EXP + L⟩

/-- **The fp16 engine of tcexact on CDNA3, exact.** For a K block of at most `MAX_KB` columns whose
digits satisfy the T3 ranges, and any weight `w`: on the CDNA3 FP16 or BF16 MFMA rule, whatever
grouping and order the products are fed in, the chain started at `ACC_START` returns
`ACC_START + I_w` exactly. -/
theorem cdna3_fp16_engine_exact (round : Int → Int) (cexp : Int → Int) (L : Nat)
    (hround : ∀ n : Int, n.natAbs < 2 ^ 24 → round (n * 2 ^ L) = n * 2 ^ L)
    (hc : ∀ c : Int, c ≠ 0 → cexp c ≤ (Nat.log2 c.natAbs : Int))
    (w : Nat) (cols : List (Dig × Dig)) (hk : cols.length ≤ MAX_KB)
    (hdig : ∀ c ∈ cols, c.1.ok ∧ c.2.ok)
    (ps : List (Int × Int)) (hps : ps.map Prod.fst = products w cols)
    (hexp : ∀ x ∈ ps, x.1 ≠ 0 → x.2 ≤ (Nat.log2 (x.1 * 2 ^ L).natAbs : Int))
    (gs : List (List (Int × Int))) (hperm : gs.flatten.Perm ps) :
    lateChain (cdna3Unit L) round cexp (ACC_START * 2 ^ L) (gs.map (List.map (prodTerm L))) =
      (ACC_START + (products w cols).sum) * 2 ^ L := by
  have hw := cdna3_widths_ok
  have hfl : (cdna3Unit L).nFloor ≤ 23 + L := by
    have := cdna3_floor_ok
    show CDNA3_NORM_MIN_EXP + (L : Int) ≤ 23 + L
    omega
  have hk' : cols.length ≤ 128 := Nat.le_trans hk block_consts_ok.1
  have hb := (block_sum_bound w cols hk' hdig).1
  have habs : absSum ps = sumBy (fun z => (z.natAbs : Int)) (products w cols) := by
    rw [← hps, sumBy_map]; rfl
  have hsum : sumBy Prod.fst ps = (products w cols).sum := by
    rw [← hps]; simp [sumBy]
  have hwin := acc_window_ok
  rw [late_chain_exact_perm (cdna3Unit L) round cexp L hw.1 hw.2.1 hw.2.2 hfl hround hc ps gs hperm
    hexp ACC_START (by omega) (by omega), hsum]

end Truestar.Inst
