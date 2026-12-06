import TruestarProofs.TCWindow

/-!
# T1L: the exact window on a unit that adds `c` after the products (AMD CDNA3 MFMA)

## The hardware model (what is assumed)

The FP16 and BF16 MFMA instructions of AMD CDNA3 (MI300A, MI300X) as published by Khattak, Mikaitis
and Graziani (arXiv 2609.14845, section 4.3, Algorithm 1) and by Xie et al. (arXiv 2511.10909,
Algorithm 10), the model of `src/truestar/devsim/tensorcore.py` (`c_stage = "late_rd"`). One step
takes the exact, unnormalized products of one group and the accumulator `c`:

1. `E`, the largest exponent read from a nonzero product; every product is cut toward zero to the
   grid `2^(E - pF)` and the cut products are added exactly into `t`;
2. if `e_c <= E` (the exponent read from `c`): `c` is cut toward minus infinity to the same grid,
   and `t + c'` is rounded once;
3. else: `t` is cut toward minus infinity to the grid `2^(e_c - tF)`, `s = t' + c`, then `s` is cut
   toward minus infinity to `nF` fraction bits below its leading exponent (at least `nFloor`, the
   subnormal aware normalization), and rounded once;
4. with no nonzero product, `c` goes through the normalization and the rounding of 3.

Groups chain: the rounded result of one step is the `c` of the next. Values and exponents are in
units of `2^-L` as in `TCWindow.lean`. The assumptions used, of the hardware: it follows this model
with `pF, tF, nF >= 23` and `nFloor <= 23` (CDNA3: 24, 32, 31 and -126); the exponent read for a
nonzero term is never above its true exponent; the final rounding returns every integer below
`2^24` unchanged (round to nearest even into float32 does). Group size, order and grouping are not
assumed, as in T1.
-/
namespace Truestar.TC

/-- A unit that adds `c` after the products (exponents in units of `2^-L`). -/
structure LateUnit where
  pF : Nat
  tF : Nat
  nF : Nat
  nFloor : Int

/-- The leading exponent the normalization reads (never below the floor). -/
def leadExp (u : LateUnit) (s : Int) : Int := max (Nat.log2 s.natAbs : Int) u.nFloor

/-- Normalize and cut toward minus infinity to `nF` fraction bits. -/
def normCut (u : LateUnit) (s : Int) : Int := cut .rd s (leadExp u s - u.nF)

/-- One step: products first, then `c`, as in the model above. -/
def lateGroup (u : LateUnit) (round : Int → Int) (c : Term) (ps : List Term) : Int :=
  match topExp ps with
  | none => round (normCut u c.v)
  | some E =>
    if c.e ≤ E then round (sumBy (fun p => cut .rz p.v (E - u.pF)) ps + cut .rd c.v (E - u.pF))
    else round (normCut u (cut .rd (sumBy (fun p => cut .rz p.v (E - u.pF)) ps) (c.e - u.tF) + c.v))

/-- A chain of steps along K, in order; `cexp` is the exponent the unit reads from `c`. -/
def lateChain (u : LateUnit) (round : Int → Int) (cexp : Int → Int) (c : Int) :
    List (List Term) → Int
  | [] => c
  | g :: gs => lateChain u round cexp (lateGroup u round ⟨c, cexp c⟩ g) gs

/-! ## Lemmas -/

theorem log2_mul_le (L : Nat) (n : Int) (hn : n.natAbs < 2 ^ 24) :
    (Nat.log2 (n * 2 ^ L).natAbs : Int) ≤ 23 + L := by
  by_cases h0 : n * 2 ^ L = 0
  · rw [h0]
    show ((Nat.log2 0 : Nat) : Int) ≤ 23 + L
    rw [Nat.log2_zero]
    omega
  · exact exp_le L ⟨n * 2 ^ L, Nat.log2 (n * 2 ^ L).natAbs⟩ n rfl hn h0 (Int.le_refl _)

/-- The normalization cut keeps every multiple of `2^L` below `2^(24 + L)`. -/
theorem normCut_id (u : LateUnit) (L : Nat) (hnF : 23 ≤ u.nF) (hfl : u.nFloor ≤ 23 + L)
    (n : Int) (hn : n.natAbs < 2 ^ 24) : normCut u (n * 2 ^ L) = n * 2 ^ L := by
  unfold normCut leadExp
  apply cut_id _ _ _ L _ ⟨n, Int.mul_comm _ _⟩
  have := log2_mul_le L n hn
  simp only [Int.max_def]
  split <;> omega

/-- One step is exact when `c` and every product are integers below `2^24`, the exponent read
from `c` is at most `23` (in units: `23 + L`), the exact sum is an integer below `2^24`, and every
width is at least 23 fraction bits. -/
theorem late_group_exact (u : LateUnit) (round : Int → Int) (L : Nat)
    (hpF : 23 ≤ u.pF) (htF : 23 ≤ u.tF) (hnF : 23 ≤ u.nF) (hfl : u.nFloor ≤ 23 + L)
    (hround : ∀ n : Int, n.natAbs < 2 ^ 24 → round (n * 2 ^ L) = n * 2 ^ L)
    (c : Term) (qc : Int) (hcv : c.v = qc * 2 ^ L) (hce : c.e ≤ 23 + L)
    (ps : List Term)
    (hps : ∀ t ∈ ps, ∃ q : Int, t.v = q * 2 ^ L ∧ q.natAbs < 2 ^ 24 ∧
      (t.v ≠ 0 → t.e ≤ (Nat.log2 t.v.natAbs : Int)))
    (n : Int) (hsum : c.v + sumBy Term.v ps = n * 2 ^ L) (hn : n.natAbs < 2 ^ 24) :
    lateGroup u round c ps = n * 2 ^ L := by
  have hnorm := normCut_id u L hnF hfl n hn
  unfold lateGroup
  split
  · rename_i h
    have hz := topExp_none ps h
    have h0 : ∀ l : List Term, sumBy (fun _ => (0 : Int)) l = 0 := by
      intro l
      induction l with
      | nil => rfl
      | cons _ _ ih => simp [ih]
    have hs0 : sumBy Term.v ps = sumBy (fun _ => (0 : Int)) ps := sumBy_congr _ _ _ hz
    have hcz : c.v = n * 2 ^ L := by
      rw [← hsum, hs0, h0, Int.add_zero]
    rw [hcz, hnorm, hround n hn]
  · rename_i E hE
    have hEle : E ≤ 23 + L := by
      apply topExp_le (23 + L) ps _ E hE
      intro t ht hne
      obtain ⟨q, hv, hq, he⟩ := hps t ht
      exact exp_le L t q hv hq hne (he hne)
    have hcut : sumBy (fun p => cut Cut.rz p.v (E - u.pF)) ps = sumBy Term.v ps := by
      apply sumBy_congr
      intro t ht
      obtain ⟨q, hv, _, _⟩ := hps t ht
      exact cut_id _ _ _ L (by omega) ⟨q, by rw [hv, Int.mul_comm]⟩
    have hcd : (2 : Int) ^ L ∣ c.v := ⟨qc, by rw [hcv, Int.mul_comm]⟩
    have hpd : (2 : Int) ^ L ∣ sumBy Term.v ps :=
      ⟨n - qc, by rw [Int.mul_sub, Int.mul_comm _ n, Int.mul_comm _ qc, ← hsum, hcv,
        Int.add_sub_cancel_left]⟩
    by_cases hcE : c.e ≤ E
    · rw [if_pos hcE, hcut, cut_id Cut.rd c.v (E - u.pF) L (by omega) hcd, Int.add_comm, hsum,
        hround n hn]
    · rw [if_neg hcE, hcut, cut_id Cut.rd _ (c.e - u.tF) L (by omega) hpd, Int.add_comm, hsum,
        hnorm, hround n hn]

/-- **T1L, chain form.** Start at an integer `a` with every partial sum in `[2^23, 2^24)`. For any
split of the products into steps, the late `c` chain returns `a + sum of products` exactly. -/
theorem late_chain_exact (u : LateUnit) (round : Int → Int) (cexp : Int → Int) (L : Nat)
    (hpF : 23 ≤ u.pF) (htF : 23 ≤ u.tF) (hnF : 23 ≤ u.nF) (hfl : u.nFloor ≤ 23 + L)
    (hround : ∀ n : Int, n.natAbs < 2 ^ 24 → round (n * 2 ^ L) = n * 2 ^ L)
    (hc : ∀ c : Int, c ≠ 0 → cexp c ≤ (Nat.log2 c.natAbs : Int)) :
    ∀ (gs : List (List (Int × Int))),
      (∀ x ∈ gs.flatten, x.1 ≠ 0 → x.2 ≤ (Nat.log2 (x.1 * 2 ^ L).natAbs : Int)) →
      ∀ a : Int, 2 ^ 23 ≤ a - absSum gs.flatten → a + absSum gs.flatten < 2 ^ 24 →
      lateChain u round cexp (a * 2 ^ L) (gs.map (List.map (prodTerm L))) =
        (a + sumBy Prod.fst gs.flatten) * 2 ^ L := by
  intro gs
  induction gs with
  | nil => intro _ a _ _; simp [lateChain]
  | cons g gs ih =>
    intro hexp a hlo hhi
    have hsplit : absSum (g :: gs).flatten = absSum g + absSum gs.flatten := by
      simp only [absSum]; exact sumBy_flatten_cons _ g gs
    have hgs : -absSum g ≤ sumBy Prod.fst g ∧ sumBy Prod.fst g ≤ absSum g := sumBy_abs_le Prod.fst g
    have hR0 : 0 ≤ absSum g := sumBy_nonneg _ _ (fun _ _ => by omega)
    have hR1 : 0 ≤ absSum gs.flatten := sumBy_nonneg _ _ (fun _ _ => by omega)
    simp only [List.map_cons, lateChain]
    have hane : a * 2 ^ L ≠ 0 := by
      intro h0
      have h1 : (a * 2 ^ L).natAbs = a.natAbs * 2 ^ L := by
        rw [Int.natAbs_mul, Int.natAbs_pow]; rfl
      have h3 : (0 : Int).natAbs = 0 := rfl
      rw [h0, h3] at h1
      have h2 : 0 < a.natAbs * 2 ^ L :=
        Nat.mul_pos (Int.natAbs_pos.mpr (by omega)) (Nat.two_pow_pos L)
      exact absurd h1 (Nat.ne_of_lt h2)
    have hstep : lateGroup u round ⟨a * 2 ^ L, cexp (a * 2 ^ L)⟩ (g.map (prodTerm L)) =
        (a + sumBy Prod.fst g) * 2 ^ L := by
      apply late_group_exact u round L hpF htF hnF hfl hround ⟨a * 2 ^ L, cexp (a * 2 ^ L)⟩ a rfl
      · exact exp_le L ⟨a * 2 ^ L, cexp (a * 2 ^ L)⟩ a rfl (by omega) hane (hc _ hane)
      · intro t ht
        obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
        have hxa : (x.1.natAbs : Int) ≤ absSum g :=
          le_sumBy_of_mem _ g (fun _ _ => by omega) x hx
        refine ⟨x.1, rfl, by omega, ?_⟩
        intro hne
        exact hexp x (List.mem_flatten.mpr ⟨g, by simp, hx⟩) (by
          intro h0; apply hne; simp [prodTerm, h0])
      · have hm : sumBy Term.v (g.map (prodTerm L)) = sumBy Prod.fst g * 2 ^ L := by
          rw [← sumBy_mul_right]; simp [sumBy, prodTerm, List.map_map, Function.comp_def]
        show a * 2 ^ L + sumBy Term.v (g.map (prodTerm L)) = (a + sumBy Prod.fst g) * 2 ^ L
        rw [hm, Int.add_mul]
      · omega
    rw [hstep]
    have hexp' : ∀ x ∈ gs.flatten, x.1 ≠ 0 → x.2 ≤ (Nat.log2 (x.1 * 2 ^ L).natAbs : Int) :=
      fun x hx => hexp x (by simp only [List.flatten_cons]; exact List.mem_append_right _ hx)
    rw [ih hexp' (a + sumBy Prod.fst g) (by omega) (by omega)]
    rw [sumBy_flatten_cons]
    congr 1
    omega

/-- **T1L, any order.** Any grouping and order of a permutation of the products gives
`C + sum ps`, exactly. -/
theorem late_chain_exact_perm (u : LateUnit) (round : Int → Int) (cexp : Int → Int) (L : Nat)
    (hpF : 23 ≤ u.pF) (htF : 23 ≤ u.tF) (hnF : 23 ≤ u.nF) (hfl : u.nFloor ≤ 23 + L)
    (hround : ∀ n : Int, n.natAbs < 2 ^ 24 → round (n * 2 ^ L) = n * 2 ^ L)
    (hc : ∀ c : Int, c ≠ 0 → cexp c ≤ (Nat.log2 c.natAbs : Int))
    (ps : List (Int × Int)) (gs : List (List (Int × Int))) (hperm : gs.flatten.Perm ps)
    (hexp : ∀ x ∈ ps, x.1 ≠ 0 → x.2 ≤ (Nat.log2 (x.1 * 2 ^ L).natAbs : Int))
    (C : Int) (hlo : 2 ^ 23 ≤ C - absSum ps) (hhi : C + absSum ps < 2 ^ 24) :
    lateChain u round cexp (C * 2 ^ L) (gs.map (List.map (prodTerm L))) =
      (C + sumBy Prod.fst ps) * 2 ^ L := by
  have h1 : absSum gs.flatten = absSum ps := sumBy_perm _ hperm
  have h2 : sumBy Prod.fst gs.flatten = sumBy Prod.fst ps := sumBy_perm _ hperm
  rw [late_chain_exact u round cexp L hpF htF hnF hfl hround hc gs
    (fun x hx => hexp x (hperm.subset hx)) C (by omega) (by omega), h2]

end Truestar.TC
