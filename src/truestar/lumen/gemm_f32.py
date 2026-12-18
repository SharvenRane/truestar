"""Lumen float32 contractions: a strict IEEE SGEMM on the FMA units, a TF32 GEMM on the tensor
cores, and a declared pointwise epilogue (bias, residual, relu) applied to the accumulator
before the store, so the fused forms of a linear layer are one kernel.

    from truestar import lumen
    c = lumen.matmul(a, b)                               # float32 a [M, K], b [K, N]: strict
    c = lumen.matmul(x, w, b_layout="nk", bias=bv, relu=True)    # relu(x @ w.T + bv)
    c = lumen.matmul(a, b, precision="tf32")             # TF32, only when asked by name

**Strict float32** (`ORDER_FMA`, `fma_chain(k=ascending, init=+0, pad=none, split_k=1)`): every
output is

    acc = +0.0
    for k in 0 .. K - 1, ascending:
        acc = fma(A[i, k], B[k, j], acc)        # one IEEE float32 FMA, round to nearest even

Exactly K steps, no padding, no split K. This is the sequential order of the checker's strict
float32 model (docs/TOLERANCE.md: the running sums of a sequential order, one rounding per
term) with the product never rounded on its own, so its error is at most the model's and the
bits are the same on every IEEE device (`mma.IeeeFmaChain`, CPU replay `mma.emulate_chain`). The
kernel writes every FMA as `fma.rn.f32`; ptxas runs with --fmad=false, so nothing else is fused
and no multiply or add is left for a compiler to decide about.

**TF32** (`ORDER_TF32`, `mma_chain(kstep=8, k=ascending, init=+0, pad=zeros, split_k=1,
operand=tf32_rz)`): one mma.sync m16n8k8 tf32 per step of 8, K padded with exact zeros to a
multiple of 8. The tensor core reads the float32 operand bits and drops the low 13 fraction bits
(round toward zero, docs/BIAS.md), then sums in the arch's native fused dot product model
(`mma.native_model(arch, "tf32")`). TF32 is never chosen for a caller that did not name it.

**Epilogue** (`Epilogue`): out = relu(((acc + bias[j]) + res[i, j])), each present step in that
order: `add.rn.f32` for the adds, relu as `x <= 0 ? +0.0 : x` (a NaN stays a NaN). Pointwise, so
it cannot change the accumulation order.

Schedule parameters (tile sizes, the register block or warp grid, pipeline depth, swizzle,
block raster) are not in any order: every config gives the same bits, and the translation
validator (gemm_validate.check32) proves it for each compiled kernel.

Opt in only: explicit calls, or the contraction library route under TRUESTAR_LUMEN=1
(kernel/library.py). Defaults are unchanged.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

from . import driver, gemm, gemv_f32, mma
from .gemv_f32 import GemvConfig
from .errors import I32_MAX, LumenError, Unsupported, refuse_over_i32, require_sm80_forms
from .gemm import GemmConfig, _Frame, _G, _emit_swz

ZERO = "0f00000000"
FOLDS = ("", "par", "reg", "loc")      # SgemmConfig.fold
MMA_TF32 = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"


@dataclass(frozen=True)
class Order32:
    """The declared accumulation order of a Lumen float32 contraction (config independent)."""
    kind: str   # "fma" (strict IEEE) or "tf32"

    @property
    def kstep(self) -> int:
        """K elements per rounded step: 1 for the fma chain, 8 for a TF32 MMA."""
        return 1 if self.kind == "fma" else 8

    def __str__(self):
        if self.kind == "fma":
            return "fma_chain(k=ascending, init=+0, pad=none, split_k=1)"
        return "mma_chain(kstep=8, k=ascending, init=+0, pad=zeros, split_k=1, operand=tf32_rz)"


ORDER_FMA = Order32("fma")
ORDER_TF32 = Order32("tf32")
ORDERS = {"fma": ORDER_FMA, "tf32": ORDER_TF32}
PRECISIONS = {"strict": "fma", "tf32": "tf32"}


@dataclass(frozen=True)
class Epilogue:
    """Pointwise steps on the float32 accumulator before the store, in this order."""
    bias: bool = False       # + bias[j]            (add.rn.f32)
    residual: bool = False   # + res[i, j]          (add.rn.f32)
    relu: bool = False       # x <= 0 ? +0.0 : x    (NaN kept)
    gelu: bool = False       # gelu_tanh(x), the declared float32 function GELU_TANH

    def __str__(self):
        s = "acc"
        if self.bias:
            s = f"({s} + bias[j])"
        if self.residual:
            s = f"({s} + res[i, j])"
        if self.gelu:
            s = f"gelu_tanh({s})"
        return f"relu({s})" if self.relu else s


PLAIN = Epilogue()

# GELU_TANH: the declared float32 function of the GELU epilogue (the tanh form, as written
# x / (1 + exp(-2 u)), u = sqrt(2 / pi) (x + 0.044715 x^3), which is 0.5 x (1 + tanh(u))). Every
# step is one IEEE operation rounded to nearest (no approximate instruction), so its bits are the
# same on every IEEE float32 device and `gelu_tanh_spec` replays them on the CPU:
#   z = clamp((x * K) * fma(x * x, 0.044715, 1), -87, 89)        K = -2 sqrt(2 / pi)
#   n = rint(z * log2 e);  r = fma(n, -ln2_lo, fma(n, -ln2_hi, z))  (Cody and Waite)
#   e = p(r) * 2^n         p: degree 7, Horner in fma, coefficients fitted for exp on |r| <= 0.354
#   y = x / (e + 1)        (div.rn: z above 88.7 gives e = inf and y = -0.0 for a finite x)
# The clamp keeps 2^n a normal number or inf; below -87 exp(z) + 1 rounds to 1 anyway.
GELU_C = ("0f3F800000", "0f3F800000", "0f3F000000", "0f3E2AAAAA", "0f3D2AAA2B", "0f3C088991",
          "0f3AB6DA56", "0f394F5467")
GELU_PROTO = ".func (.reg .f32 y) lumen_gelu_tanh (.reg .f32 x);"
GELU_FUNC = "\n".join([
    ".func (.reg .f32 y) lumen_gelu_tanh (.reg .f32 x)",
    "{",
    "    .reg .f32 %g<12>;",
    "    .reg .b32 %gi<2>;",
    "    mul.rn.f32 %g1, x, x;",
    "    fma.rn.f32 %g2, %g1, 0f3D372713, 0f3F800000;",
    "    mul.rn.f32 %g3, x, 0fBFCC422A;",
    "    mul.rn.f32 %g4, %g3, %g2;",
    "    max.f32 %g4, %g4, 0fC2AE0000;",
    "    min.f32 %g4, %g4, 0f42B20000;",
    "    mul.rn.f32 %g5, %g4, 0f3FB8AA3B;",
    "    cvt.rni.f32.f32 %g5, %g5;",
    "    fma.rn.f32 %g6, %g5, 0fBF317200, %g4;",
    "    fma.rn.f32 %g6, %g5, 0fB5BFBE8E, %g6;",
    f"    mov.f32 %g7, {GELU_C[7]};"]
    + [f"    fma.rn.f32 %g7, %g7, %g6, {GELU_C[i]};" for i in range(6, -1, -1)]
    + ["    cvt.rzi.s32.f32 %gi1, %g5;",
       "    add.s32 %gi1, %gi1, 127;",
       "    shl.b32 %gi1, %gi1, 23;",
       "    mov.b32 %g8, %gi1;",
       "    mul.rn.f32 %g9, %g7, %g8;",
       "    add.rn.f32 %g10, %g9, 0f3F800000;",
       "    div.rn.f32 y, x, %g10;",
       "    ret;",
       "}", ""])


def _whole_slots(cfg, threads: int):
    """Every thread copies the same number of 16 byte chunks per tile: a thread without a chunk
    would still issue a zero filling cp.async, racing with the owner of the chunk it is clamped
    to (the validator rejects that kernel; this names the reason)."""
    for what, chunks in (("A", cfg.BM * cfg.BK // 4), ("B", cfg.BK * cfg.BN // 4)):
        if chunks % threads:
            raise Unsupported("TS1600", f"{cfg}: the {what} tile has {chunks} chunks, not a "
                                        f"multiple of the {threads} threads")


@dataclass(frozen=True)
class SgemmConfig:
    """Schedule of the strict SGEMM: a BM x BN block, each thread a TM x TN register block
    (rows ty + GY * i, columns tx + GX * j: interleaved, so a warp's shared reads and global
    stores are consecutive words). None of it appears in the declared order."""
    BM: int = 128
    BN: int = 128
    BK: int = 16
    TM: int = 8
    TN: int = 8
    stages: int = 2
    group_m: int = 8
    body: str = "v1"     # "v1": swizzled tiles, scalar kn reads; "v2": padded tiles, vector reads
    maxreg: int = 0      # .maxnreg for ptxas (0: none)
    # v2: read the next 4 k of a full tile before this 4 k's FMAs (two register sets of operands).
    # False holds one set, so a 16 x 8 or 8 x 16 register block (128 accumulators) fits in 255
    # registers without a spill (BIG_SQUARE). Schedule only: the FMAs run in the same order.
    prefetch: bool = True
    # How a product in the split order (split_count > 1, TRUESTAR_LUMEN_SPLIT_ALL_M) sums its chunks:
    # "par" chunk blocks into a workspace plus the combine kernel, "reg" one kernel keeping the running
    # chunk total in a second register set, "loc" one kernel keeping it in per thread (local) memory, so
    # the k loop holds no more registers than the plain chain. "" a product without a split (or the
    # forms the split switches had before: A stored [K, M] and the small M switch run "par"). Schedule
    # only: every form gives the declared split order's bits (each kernel validated against it).
    fold: str = ""

    def __repr__(self):     # the field list of the dataclass repr; prefetch and fold only when set (repr keys caches)
        s = (f"SgemmConfig(BM={self.BM}, BN={self.BN}, BK={self.BK}, TM={self.TM}, TN={self.TN}, "
             f"stages={self.stages}, group_m={self.group_m}, body={self.body!r}, maxreg={self.maxreg}")
        s += ", prefetch=False" if not self.prefetch else ""
        return s + (f", fold={self.fold!r})" if self.fold else ")")

    @property
    def pad(self) -> int:
        """float32 words of padding per shared row (v2: rows stay 16 byte aligned and the
        reads of a warp's rows land in different banks)."""
        return 4 if self.body == "v2" else 0

    @property
    def GY(self) -> int:
        """Thread rows of the block, ``BM // TM``."""
        return self.BM // self.TM

    @property
    def GX(self) -> int:
        """Thread columns of the block, ``BN // TN``."""
        return self.BN // self.TN

    @property
    def threads(self) -> int:
        """Threads per block, ``GX * GY``."""
        return self.GX * self.GY

    def check(self, b_layout: str):
        """Refuse a config the float32 FMA kernel cannot run.

        Args:
            b_layout: the layout of B, ``"kn"`` or ``"nk"``.

        Raises:
            Unsupported: TS1600 when the block is not divisible by the register block, the thread count
                is not whole warps up to 1024, BK, BN or TN do not fit the body, there are fewer than 2
                stages, maxreg is outside 32 to 255, or the schedule is one measured to spill registers.
        """
        if self.TM < 1 or self.TN < 1 or self.BM % self.TM or self.BN % self.TN:
            raise Unsupported("TS1600", f"{self}: block not divisible by the register block")
        if self.threads % 32 or not 32 <= self.threads <= 1024:
            raise Unsupported("TS1600", f"{self}: {self.threads} threads (whole warps, at most 1024)")
        if self.BK % 4 or not (self.BK == 16 or self.BK % 32 == 0):
            raise Unsupported("TS1600", f"{self}: BK must be 16 or a multiple of 32")
        if b_layout == "kn" and self.BN % 4:
            raise Unsupported("TS1600", f"{self}: BN must be a multiple of 4")
        if self.stages < 2:
            raise Unsupported("TS1600", f"{self}: at least 2 pipeline stages")
        if self.body not in ("v1", "v2"):
            raise Unsupported("TS1600", f"{self}: body {self.body!r} (v1 or v2)")
        if self.body == "v2" and b_layout == "kn" and self.TN % 4:
            raise Unsupported("TS1600", f"{self}: the v2 kn body reads B in groups of 4 columns")
        if self.maxreg and not 32 <= self.maxreg <= 255:
            raise Unsupported("TS1600", f"{self}: maxreg {self.maxreg} (32 to 255)")
        if not self.prefetch and self.body != "v2":
            raise Unsupported("TS1600", f"{self}: prefetch off is a v2 body schedule")
        if not self.prefetch and b_layout == "nk" and self.TN > 8:
            # ptxas -v (12.8.93, sm_120, 2026-12-01): the nk B reads of a 16 wide block spill 112 to
            # 128 bytes at 255 registers; kn and 16 x 8 nk do not spill
            raise Unsupported("TS1600", f"{self}: an nk B with TN above 8 and prefetch off spills registers")
        if self.fold not in FOLDS:
            raise Unsupported("TS1600", f"{self}: fold {self.fold!r} (one of {', '.join(map(repr, FOLDS))})")
        if self.fold in ("reg", "loc") and SPLIT_KM % self.BK:
            raise Unsupported("TS1600", f"{self}: a chunk of {SPLIT_KM} k is not a whole number of BK tiles")
        _whole_slots(self, self.threads)

    def smem_bytes(self, b_layout: Optional[str] = None) -> int:
        """The shared memory this config needs.

        Args:
            b_layout: the layout of B; None for the default.

        Returns:
            The bytes.
        """
        return smem_bytes(self, b_layout)

    def __str__(self):
        s = (f"BM{self.BM}_BN{self.BN}_BK{self.BK}_T{self.TM}x{self.TN}_S{self.stages}"
             f"_G{self.group_m}")
        if self.body != "v1":
            s += f"_{self.body}"
        if self.maxreg:
            s += f"_R{self.maxreg}"
        if not self.prefetch:
            s += "_P0"
        if self.fold:
            s += f"_F{self.fold}"
        return s


def check_tf32(cfg: GemmConfig, b_layout: str):
    """Refuse a config the TF32 MMA kernel cannot run.

    Args:
        cfg: the GEMM config.
        b_layout: the layout of B, ``"kn"`` or ``"nk"``.

    Raises:
        Unsupported: TS1600 when the block is not divisible by the warp grid, the warp tile is not a
            multiple of 16 x 8, BK or BN do not fit, there are fewer than 2 stages or more than 16
            warps, or the schedule is one measured to spill registers.
    """
    BM, BN, BK, WM, WN = cfg.BM, cfg.BN, cfg.BK, cfg.WM, cfg.WN
    if BM % WM or BN % WN:
        raise Unsupported("TS1600", f"{cfg}: block not divisible by the warp grid")
    if (BM // WM) % 16 or (BN // WN) % 8:
        raise Unsupported("TS1600", f"{cfg}: warp tile must be a multiple of 16 x 8")
    if not (BK == 16 or (BK % 32 == 0 and BK > 0)):
        raise Unsupported("TS1600", f"{cfg}: BK must be 16 or a multiple of 32")
    if b_layout == "kn" and BN % 32:
        raise Unsupported("TS1600", f"{cfg}: BN must be a multiple of 32 for a kn B")
    if cfg.stages < 2:
        raise Unsupported("TS1600", f"{cfg}: at least 2 pipeline stages")
    if cfg.warps > 16:
        raise Unsupported("TS1600", f"{cfg}: at most 16 warps")
    # fragpipe needs an even number of k steps per tile (8 per step): BK 16 or a multiple of 32 has one
    if cfg.fragpipe and BK >= 32 and (BM // WM) * (BN // WN) >= 64 * 64:
        # ptxas -v (12.9.86, sm_80, sm_89, sm_120, 2026-12-04): 128 accumulators per thread with the
        # second fragment set and the addresses of 4 or more k steps spill 12 to 96 bytes (BK 64: 460+)
        raise Unsupported("TS1600", f"{cfg}: the fragment pipeline with a 64 x 64 warp tile and BK above 16 "
                                    f"spills registers")
    _whole_slots(cfg, cfg.threads)


def smem_bytes(cfg, b_layout: Optional[str] = None, a_layout: Optional[str] = None) -> int:
    """Dynamic shared memory of a float32 GEMM; a layout None: the larger of its two layouts."""
    P = getattr(cfg, "pad", 0)
    if not P:
        return cfg.stages * (cfg.BM * cfg.BK + cfg.BK * cfg.BN) * 4
    b = {"kn": cfg.BK * (cfg.BN + P), "nk": cfg.BN * (cfg.BK + P)}
    a = {"mk": cfg.BM * (cfg.BK + P), "km": cfg.BK * (cfg.BM + P)}
    bw = b[b_layout] if b_layout in b else max(b.values())
    aw = a[a_layout] if a_layout in a else max(a.values())
    return cfg.stages * (aw + bw) * 4


# ====================================================================== PTX generation

def _k_loop(g: _G, F: _Frame, compute, fold=None):
    """The pipelined k loop every GEMM body shares: full tiles, then the ragged last tile.
    compute(rd, krag) emits the steps of the tile in stage rd; with krag (K left in the last
    tile) it skips the steps at or past K by uniform branches to LUMEN_EPI. fold(kt), when given,
    emits code after each full tile with kt the count of full tiles done (the register chunks)."""
    S, BK = F.S, F.cfg.BK
    rd, kt = g.reg("r"), g.reg("r")
    g(f"mov.u32 {rd}, 0;")
    g(f"mov.u32 {kt}, 0;")
    KTF, krag = g.reg("r"), g.reg("r")
    g(f"div.u32 {KTF}, {F.rK}, {BK};")
    g(f"rem.u32 {krag}, {F.rK}, {BK};")
    pz = g.reg("p")
    g(f"setp.eq.u32 {pz}, {KTF}, 0;")
    g(f"@{pz} bra LUMEN_TAIL;")
    g.label("LUMEN_LOOP")
    g(f"cp.async.wait_group {S - 2};")
    g("bar.sync 0;")
    F.issue_tile()
    F.advance_stage(F.wr)
    compute(rd, None)
    F.advance_stage(rd)
    g(f"add.u32 {kt}, {kt}, 1;")
    if fold is not None:
        fold(kt)
    pl = g.reg("p")
    g(f"setp.lt.u32 {pl}, {kt}, {KTF};")
    g(f"@{pl} bra LUMEN_LOOP;")
    g.label("LUMEN_TAIL")
    pt = g.reg("p")
    g(f"setp.eq.u32 {pt}, {krag}, 0;")
    g(f"@{pt} bra LUMEN_EPI;")
    g(f"cp.async.wait_group {S - 2};")
    g("bar.sync 0;")
    compute(rd, krag)
    g.label("LUMEN_EPI")
    g("cp.async.wait_group 0;")


def _k_loop_fragpipe(g: _G, F: _Frame, KK: int, addresses, load, mmas, compute, set0, set1):
    """_k_loop with the fragment pipeline (GemmConfig.fragpipe, as gemm.generate): tile kt's step 0
    fragments are read before the loop or at the end of the trip of tile kt - 1; in the trip of
    tile kt the copy of tile kt + S - 1 goes into the stage of tile kt - 1 (every read of it came
    before the last barrier), then for each step kk the fragments of kk + 1 into the other register
    set and the mmas of kk; before the last step's mmas the wait for tile kt + 1, the barrier and
    its step 0 fragments. The mmas run in _k_loop's order on the same operands. The ragged tail
    reads its own fragments after the last barrier (or the one before the loop when KTF is 0).
    KK even (check_tf32: BK 16 or a multiple of 32, 8 per step), so tile kt + 1 starts in set0."""
    S, BK = F.S, F.cfg.BK
    sets = (set0, set1)
    rd, kt = g.reg("r"), g.reg("r")
    g(f"mov.u32 {rd}, 0;")
    g(f"mov.u32 {kt}, 0;")
    KTF, krag = g.reg("r"), g.reg("r")
    g(f"div.u32 {KTF}, {F.rK}, {BK};")
    g(f"rem.u32 {krag}, {F.rK}, {BK};")
    g(f"cp.async.wait_group {S - 2};")
    g("bar.sync 0;")
    pz = g.reg("p")
    g(f"setp.eq.u32 {pz}, {KTF}, 0;")
    g(f"@{pz} bra LUMEN_TAIL;")
    addresses(rd)
    load(0, *set0)
    g.label("LUMEN_LOOP")
    F.issue_tile()
    F.advance_stage(F.wr)
    for kk in range(KK):
        nxt = sets[(kk + 1) % 2]
        if kk < KK - 1:
            load(kk + 1, *nxt)
        else:
            g(f"cp.async.wait_group {S - 2};")
            g("bar.sync 0;")
            F.advance_stage(rd)
            addresses(rd)
            load(0, *nxt)
        mmas(*sets[kk % 2])
    g(f"add.u32 {kt}, {kt}, 1;")
    pl = g.reg("p")
    g(f"setp.lt.u32 {pl}, {kt}, {KTF};")
    g(f"@{pl} bra LUMEN_LOOP;")
    g.label("LUMEN_TAIL")
    pt = g.reg("p")
    g(f"setp.eq.u32 {pt}, {krag}, 0;")
    g(f"@{pt} bra LUMEN_EPI;")
    compute(rd, krag)
    g.label("LUMEN_EPI")
    g("cp.async.wait_group 0;")


def _k_loop_chunked(g: _G, F: _Frame, compute, acc, TM: int, TN: int, BK: int):
    """_k_loop, then, with F.rchunk set, the register chunks of the split order in one kernel: every
    rchunk k the chain in acc, from +0, is folded into tot (the first chunk moved, every later one
    added left to right) and acc restarts at +0; after the loop the last chunk, when K leaves one, is
    added the same way, so acc ends as the combine of split_k(chunk=rchunk, ..., left_to_right_add)
    would leave it, bit for bit."""
    rch = getattr(F, "rchunk", 0)
    if not rch:
        _k_loop(g, F, compute)
        return
    cpt = rch // BK
    if getattr(F, "rfold", "reg") == "loc":
        _k_loop_chunked_local(g, F, compute, acc, TM, TN, rch, cpt)
        return
    tot = [[g.reg("f") for _ in range(TN)] for _ in range(TM)]

    def fold(kt):
        q, pq, pf = g.reg("r"), g.reg("p"), g.reg("p")
        g(f"and.b32 {q}, {kt}, {cpt - 1};")
        g(f"setp.ne.u32 {pq}, {q}, 0;")
        g(f"@{pq} bra LUMEN_NOFOLD;")
        g(f"setp.ne.u32 {pf}, {kt}, {cpt};")
        g(f"@{pf} bra LUMEN_FOLDADD;")
        for i in range(TM):
            for j in range(TN):
                g(f"mov.f32 {tot[i][j]}, {acc[i][j]};")
        g("bra LUMEN_FOLDZERO;")
        g.label("LUMEN_FOLDADD")
        for i in range(TM):
            for j in range(TN):
                g(f"add.rn.f32 {tot[i][j]}, {tot[i][j]}, {acc[i][j]};")
        g.label("LUMEN_FOLDZERO")
        for i in range(TM):
            for j in range(TN):
                g(f"mov.f32 {acc[i][j]}, {ZERO};")
        g.label("LUMEN_NOFOLD")

    _k_loop(g, F, compute, fold)
    p1, kr, p2 = g.reg("p"), g.reg("r"), g.reg("p")
    g(f"setp.lt.u32 {p1}, {F.rK}, {rch};")
    g(f"@{p1} bra LUMEN_FIN;")
    g(f"and.b32 {kr}, {F.rK}, {rch - 1};")
    g(f"setp.eq.u32 {p2}, {kr}, 0;")
    g(f"@{p2} bra LUMEN_FINMOV;")
    for i in range(TM):
        for j in range(TN):
            g(f"add.rn.f32 {acc[i][j]}, {tot[i][j]}, {acc[i][j]};")
    g("bra LUMEN_FIN;")
    g.label("LUMEN_FINMOV")
    for i in range(TM):
        for j in range(TN):
            g(f"mov.f32 {acc[i][j]}, {tot[i][j]};")
    g.label("LUMEN_FIN")


LOCAL_TOT = "lumen_tot"      # the per thread array of the "loc" fold (SgemmConfig.fold)


def _k_loop_chunked_local(g: _G, F: _Frame, compute, acc, TM: int, TN: int, rch: int, cpt: int):
    """_k_loop_chunked with the running chunk total in per thread memory (``.local lumen_tot``, one
    word per accumulator) instead of a second register set: after the first chunk the accumulators are
    stored there; after every later one each word is loaded, the chunk added to it (``add.rn.f32``,
    total on the left) and stored back; the accumulators restart at +0. After the loop the total is
    loaded into the accumulators (K a whole number of chunks) or added to the last, shorter chunk. The
    same adds in the same order as the register form, so the same bits; the k loop keeps only the
    accumulators and operands live, as the plain chain does."""
    flat = [x for row in acc for x in row]
    n = len(flat)
    w = 4 if n % 4 == 0 else 1
    F.local_words = n
    tmp = [g.reg("f") for _ in range(w)]

    def vec(regs):
        return f"{{{', '.join(regs)}}}" if w == 4 else regs[0]

    def st(q, regs):
        g(f"st.local{'.v4' if w == 4 else ''}.f32 [{LOCAL_TOT}+{4 * q}], {vec(regs)};")

    def ld(q, regs):
        g(f"ld.local{'.v4' if w == 4 else ''}.f32 {vec(regs)}, [{LOCAL_TOT}+{4 * q}];")

    def fold(kt):
        q_, pq, pf = g.reg("r"), g.reg("p"), g.reg("p")
        g(f"and.b32 {q_}, {kt}, {cpt - 1};")
        g(f"setp.ne.u32 {pq}, {q_}, 0;")
        g(f"@{pq} bra LUMEN_NOFOLD;")
        g(f"setp.ne.u32 {pf}, {kt}, {cpt};")
        g(f"@{pf} bra LUMEN_FOLDADD;")
        for q in range(0, n, w):
            st(q, flat[q:q + w])
        g("bra LUMEN_FOLDZERO;")
        g.label("LUMEN_FOLDADD")
        for q in range(0, n, w):
            ld(q, tmp)
            for t in range(w):
                g(f"add.rn.f32 {tmp[t]}, {tmp[t]}, {flat[q + t]};")
            st(q, tmp)
        g.label("LUMEN_FOLDZERO")
        for x in flat:
            g(f"mov.f32 {x}, {ZERO};")
        g.label("LUMEN_NOFOLD")

    _k_loop(g, F, compute, fold)
    p1, kr, p2 = g.reg("p"), g.reg("r"), g.reg("p")
    g(f"setp.lt.u32 {p1}, {F.rK}, {rch};")
    g(f"@{p1} bra LUMEN_FIN;")
    g(f"and.b32 {kr}, {F.rK}, {rch - 1};")
    g(f"setp.eq.u32 {p2}, {kr}, 0;")
    g(f"@{p2} bra LUMEN_FINMOV;")
    for q in range(0, n, w):
        ld(q, tmp)
        for t in range(w):
            g(f"add.rn.f32 {flat[q + t]}, {tmp[t]}, {flat[q + t]};")
    g("bra LUMEN_FIN;")
    g.label("LUMEN_FINMOV")
    for q in range(0, n, w):
        ld(q, flat[q:q + w])
    g.label("LUMEN_FIN")


def _fma_body(g: _G, F: _Frame, cfg: SgemmConfig, b_layout: str):
    """Strict SGEMM body. Returns (local rows, local columns, accumulators [TM][TN])."""
    TM, TN, BK, GX, GY = cfg.TM, cfg.TN, cfg.BK, cfg.GX, cfg.GY
    LA, LB, sbase = F.LA, F.LB, F.sbase
    g.comment(f"register block {TM} x {TN} per thread, rows ty + {GY} i, columns tx + {GX} j")
    tx, ty = g.reg("r"), g.reg("r")
    g(f"rem.u32 {tx}, {F.tid}, {GX};")
    g(f"div.u32 {ty}, {F.tid}, {GX};")
    rloc, cloc = [], []
    for i in range(TM):
        r = g.reg("r")
        g(f"add.u32 {r}, {ty}, {GY * i};")
        rloc.append(r)
    for j in range(TN):
        c = g.reg("r")
        g(f"add.u32 {c}, {tx}, {GX * j};")
        cloc.append(c)

    def row_parts(rows, L, base_off):
        """Per shared row: the swizzle key times 16 and the byte offset of the row."""
        keys, bases = [], []
        for r in rows:
            k, b = g.reg("r"), g.reg("r")
            if L == 64:
                g(f"shr.u32 {k}, {r}, 1;")
                g(f"and.b32 {k}, {k}, 3;")
            else:
                g(f"and.b32 {k}, {r}, 7;")
            g(f"shl.b32 {k}, {k}, 4;")
            g(f"mad.lo.u32 {b}, {r}, {L}, {sbase};")
            if base_off:
                g(f"add.u32 {b}, {b}, {base_off};")
            keys.append(k)
            bases.append(b)
        return keys, bases

    keyA, baseA = row_parts(rloc, LA, 0)
    if b_layout == "kn":      # rows k, plain layout: the word of column n is 4 n
        keyB, baseB = None, []
        for c in cloc:
            b = g.reg("r")
            g(f"shl.b32 {b}, {c}, 2;")
            g(f"add.u32 {b}, {b}, {sbase};")
            g(f"add.u32 {b}, {b}, {F.A_BYTES};")
            baseB.append(b)
    else:                     # rows n, k contiguous, swizzled like A
        keyB, baseB = row_parts(cloc, LB, F.A_BYTES)
    acc = [[g.reg("f") for _ in range(TN)] for _ in range(TM)]
    for row in acc:
        for x in row:
            g(f"mov.f32 {x}, {ZERO};")
    a = [[g.reg("f") for _ in range(4)] for _ in range(TM)]
    b = [[g.reg("f") for _ in range(TN)] for _ in range(4)]
    adA = [g.reg("r") for _ in range(TM)]
    adB = [g.reg("r") for _ in range(TN)]
    tmp = g.reg("r")

    def compute(rd, krag):
        for i in range(TM):
            g(f"add.u32 {adA[i]}, {rd}, {baseA[i]};")
        for j in range(TN):
            g(f"add.u32 {adB[j]}, {rd}, {baseB[j]};")
        for ku in range(BK // 4):
            if krag is not None and ku:
                ps = g.reg("p")
                g(f"setp.le.u32 {ps}, {krag}, {4 * ku};")
                g(f"@{ps} bra LUMEN_EPI;")
            for i in range(TM):
                g(f"xor.b32 {tmp}, {keyA[i]}, {ku << 4};")
                g(f"add.u32 {tmp}, {tmp}, {adA[i]};")
                g(f"ld.shared.v4.f32 {{{a[i][0]}, {a[i][1]}, {a[i][2]}, {a[i][3]}}}, [{tmp}];")
            if b_layout == "kn":
                for kq in range(4):
                    for j in range(TN):
                        g(f"ld.shared.f32 {b[kq][j]}, [{adB[j]}+{(4 * ku + kq) * LB}];")
            else:
                for j in range(TN):
                    g(f"xor.b32 {tmp}, {keyB[j]}, {ku << 4};")
                    g(f"add.u32 {tmp}, {tmp}, {adB[j]};")
                    g(f"ld.shared.v4.f32 {{{b[0][j]}, {b[1][j]}, {b[2][j]}, {b[3][j]}}}, [{tmp}];")
            for kq in range(4):
                for i in range(TM):
                    for j in range(TN):
                        g(f"fma.rn.f32 {acc[i][j]}, {a[i][kq]}, {b[kq][j]}, {acc[i][j]};")

    _k_loop_chunked(g, F, compute, acc, TM, TN, cfg.BK)
    return rloc, cloc, acc


def _fma_body2(g: _G, F: _Frame, cfg: SgemmConfig, b_layout: str):
    """Strict SGEMM body v2 (same declared order as v1, other schedule). Shared rows are padded
    by 4 words instead of swizzled, so every shared read is one vector load at a fixed offset
    from one base register per operand: no address arithmetic in the k loop.

    A tile [BM][BK + 4]: thread rows ty + GY i, read 4 k at a time (one v4 per row; a warp
    reads 32 / GX rows, which the padding puts in different banks).
    kn B tile [BK][BN + 4]: thread columns 4 tx + c + 4 GX h (c < 4), one v4 per k and h,
    a warp's reads are consecutive words. nk B tile [BN][BK + 4]: columns tx + GX j, read
    4 k at a time like A. Returns (local rows, local columns, accumulators [TM][TN])."""
    TM, TN, BK, GX, GY = cfg.TM, cfg.TN, cfg.BK, cfg.GX, cfg.GY
    LA, LB, sbase = F.LA, F.LB, F.sbase
    kn = b_layout == "kn"
    km = F.a_layout == "km"       # A tile [BK][BM + 4]: thread rows 4 ty + r + 4 GY h, one v4 per k and h
    g.comment(f"v2 register block {TM} x {TN}: rows " + (f"4 ty + r + {4 * GY} h" if km else f"ty + {GY} i")
              + ", columns " + (f"4 tx + c + {4 * GX} h" if kn else f"tx + {GX} j"))
    tx, ty = g.reg("r"), g.reg("r")
    g(f"rem.u32 {tx}, {F.tid}, {GX};")
    g(f"div.u32 {ty}, {F.tid}, {GX};")
    rloc, cloc = [], []
    if km:
        r0 = g.reg("r")
        g(f"shl.b32 {r0}, {ty}, 2;")
        rows = [(r0, 4 * GY * h + r) for h in range(TM // 4) for r in range(4)]
    else:
        rows = [(ty, GY * i) for i in range(TM)]
    for base, off in rows:
        r = g.reg("r")
        g(f"add.u32 {r}, {base}, {off};")
        rloc.append(r)
    if kn:
        c0 = g.reg("r")
        g(f"shl.b32 {c0}, {tx}, 2;")
        cols = [(4 * GX * h + c) for h in range(TN // 4) for c in range(4)]
    else:
        c0 = tx
        cols = [GX * j for j in range(TN)]
    for off in cols:
        c = g.reg("r")
        g(f"add.u32 {c}, {c0}, {off};")
        cloc.append(c)
    aB, bB = g.reg("r"), g.reg("r")
    if km:
        g(f"shl.b32 {aB}, {ty}, 4;")
        g(f"add.u32 {aB}, {aB}, {sbase};")
    else:
        g(f"mad.lo.u32 {aB}, {ty}, {LA}, {sbase};")
    if kn:
        g(f"shl.b32 {bB}, {tx}, 4;")
    else:
        g(f"mul.lo.u32 {bB}, {tx}, {LB};")
    g(f"add.u32 {bB}, {bB}, {sbase};")
    g(f"add.u32 {bB}, {bB}, {F.A_BYTES};")
    acc = [[g.reg("f") for _ in range(TN)] for _ in range(TM)]
    for row in acc:
        for x in row:
            g(f"mov.f32 {x}, {ZERO};")
    adA, adB = g.reg("r"), g.reg("r")
    nku = BK // 4

    def regs_a():
        return [[g.reg("f") for _ in range(4)] for _ in range(TM)]

    def regs_b():
        return [[g.reg("f") for _ in range(TN)] for _ in range(4)]

    def load(ku):
        a, b = regs_a(), regs_b()
        if km:
            for kq in range(4):
                for h in range(TM // 4):
                    v = [a[4 * h + r][kq] for r in range(4)]
                    g(f"ld.shared.v4.f32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, "
                      f"[{adA}+{(4 * ku + kq) * LA + 16 * GY * h}];")
        else:
            for i in range(TM):
                g(f"ld.shared.v4.f32 {{{a[i][0]}, {a[i][1]}, {a[i][2]}, {a[i][3]}}}, "
                  f"[{adA}+{GY * i * LA + 16 * ku}];")
        if kn:
            for kq in range(4):
                for h in range(TN // 4):
                    v = b[kq][4 * h: 4 * h + 4]
                    g(f"ld.shared.v4.f32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, "
                      f"[{adB}+{(4 * ku + kq) * LB + 16 * GX * h}];")
        else:
            for j in range(TN):
                g(f"ld.shared.v4.f32 {{{b[0][j]}, {b[1][j]}, {b[2][j]}, {b[3][j]}}}, "
                  f"[{adB}+{GX * j * LB + 16 * ku}];")
        return a, b

    def fmas(a, b):
        for kq in range(4):
            for i in range(TM):
                for j in range(TN):
                    g(f"fma.rn.f32 {acc[i][j]}, {a[i][kq]}, {b[kq][j]}, {acc[i][j]};")

    def compute(rd, krag):
        g(f"add.u32 {adA}, {rd}, {aB};")
        g(f"add.u32 {adB}, {rd}, {bB};")
        if krag is None and not cfg.prefetch:   # full tile, one operand set: read 4 k, then their FMAs
            for ku in range(nku):
                fmas(*load(ku))
            return
        if krag is None:            # full tile: the next 4 k are read before these 4 k's FMAs
            cur = load(0)
            for ku in range(nku):
                nxt = load(ku + 1) if ku + 1 < nku else None
                fmas(*cur)
                cur = nxt
            return
        for ku in range(nku):
            if ku:
                ps = g.reg("p")
                g(f"setp.le.u32 {ps}, {krag}, {4 * ku};")
                g(f"@{ps} bra LUMEN_EPI;")
            fmas(*load(ku))

    _k_loop_chunked(g, F, compute, acc, TM, TN, BK)
    return rloc, cloc, acc


def _tf32_body(g: _G, F: _Frame, cfg: GemmConfig, b_layout: str):
    """TF32 body: warp tiles of m16n8k8 MMAs, fragments read word by word from the swizzled
    shared tiles. Returns (local rows, local columns, accumulators as a matrix)."""
    BM, BN, BK, WM, WN = cfg.BM, cfg.BN, cfg.BK, cfg.WM, cfg.WN
    WTM, WTN = BM // WM, BN // WN
    MI, NI, KK = WTM // 16, WTN // 8, BK // 8
    LA, LB, sbase = F.LA, F.LB, F.sbase
    gq, t4, t4b = g.reg("r"), g.reg("r"), g.reg("r")
    g(f"shr.u32 {gq}, {F.lane}, 2;")
    g(f"and.b32 {t4}, {F.lane}, 3;")
    g(f"shl.b32 {t4b}, {t4}, 2;")
    g.comment("fragment word addresses (the swizzle key depends on the lane only)")
    arow = g.reg("r")
    g(f"mad.lo.u32 {arow}, {F.wm}, {WTM}, {gq};")       # A row of a0 (mi = 0)
    offA = []       # [kk][c]: k = 8 kk + 4 c + t4
    for kk in range(KK):
        pair = []
        for c in range(2):
            o = _emit_swz(g, arow, str(2 * kk + c), LA, "x")
            g(f"add.u32 {o}, {o}, {t4b};")
            g(f"add.u32 {o}, {o}, {sbase};")
            pair.append(o)
        offA.append(pair)
    offB = []
    if b_layout == "kn":
        # b0, b1: rows k = t4 (+ 8 kk + 4 c), word n = wn * WTN + 8 ni + gq
        g4, glo, cb = g.reg("r"), g.reg("r"), g.reg("r")
        g(f"shr.u32 {g4}, {gq}, 2;")
        g(f"and.b32 {glo}, {gq}, 3;")
        g(f"shl.b32 {glo}, {glo}, 2;")
        g(f"mad.lo.u32 {cb}, {F.wn}, {WTN // 4}, {g4};")
        for ni in range(NI):
            c = g.reg("r")
            g(f"add.u32 {c}, {cb}, {2 * ni};")
            o = _emit_swz(g, t4, c, LB, "p4")
            g(f"add.u32 {o}, {o}, {glo};")
            g(f"add.u32 {o}, {o}, {F.A_BYTES};")
            g(f"add.u32 {o}, {o}, {sbase};")
            offB.append(o)
    else:
        # b0, b1: rows n = wn * WTN + gq (+ 8 ni), word k = 8 kk + 4 c + t4
        brow = g.reg("r")
        g(f"mad.lo.u32 {brow}, {F.wn}, {WTN}, {gq};")
        for kk in range(KK):
            pair = []
            for c in range(2):
                o = _emit_swz(g, brow, str(2 * kk + c), LB, "x")
                g(f"add.u32 {o}, {o}, {t4b};")
                g(f"add.u32 {o}, {o}, {F.A_BYTES};")
                g(f"add.u32 {o}, {o}, {sbase};")
                pair.append(o)
            offB.append(pair)
    acc = [[[g.reg("f") for _ in range(4)] for _ in range(NI)] for _ in range(MI)]
    for mi in range(MI):
        for ni in range(NI):
            for x in acc[mi][ni]:
                g(f"mov.f32 {x}, {ZERO};")
    fA = [[g.reg("r") for _ in range(4)] for _ in range(MI)]
    fB = [[g.reg("r") for _ in range(2)] for _ in range(NI)]
    adA = [[g.reg("r") for _ in range(2)] for _ in range(KK)]
    adB = ([g.reg("r") for _ in range(NI)] if b_layout == "kn"
           else [[g.reg("r") for _ in range(2)] for _ in range(KK)])

    def addresses(rd):
        for kk in range(KK):
            for c in range(2):
                g(f"add.u32 {adA[kk][c]}, {rd}, {offA[kk][c]};")
                if b_layout == "nk":
                    g(f"add.u32 {adB[kk][c]}, {rd}, {offB[kk][c]};")
        if b_layout == "kn":
            for ni in range(NI):
                g(f"add.u32 {adB[ni]}, {rd}, {offB[ni]};")

    def load(kk, fa, fb):
        """The A and B fragment words of k step kk of the tile at addresses()."""
        for mi in range(MI):
            # a0 (g, t4), a1 (g + 8, t4), a2 (g, t4 + 4), a3 (g + 8, t4 + 4)
            for r, (ro, c) in enumerate(((0, 0), (8, 0), (0, 1), (8, 1))):
                g(f"ld.shared.b32 {fa[mi][r]}, [{adA[kk][c]}+{(16 * mi + ro) * LA}];")
        for ni in range(NI):
            for c in range(2):       # b0 (k = t4, n = g), b1 (k = t4 + 4, n = g)
                if b_layout == "kn":
                    g(f"ld.shared.b32 {fb[ni][c]}, [{adB[ni]}+{(8 * kk + 4 * c) * LB}];")
                else:
                    g(f"ld.shared.b32 {fb[ni][c]}, [{adB[kk][c]}+{8 * ni * LB}];")

    def mmas(fa, fb):
        for mi in range(MI):
            x = fa[mi]
            for ni in range(NI):
                y, d = fb[ni], acc[mi][ni]
                g(f"{MMA_TF32} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
                  f"{{{x[0]}, {x[1]}, {x[2]}, {x[3]}}}, {{{y[0]}, {y[1]}}}, "
                  f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")

    def compute(rd, krag):
        addresses(rd)
        for kk in range(KK):
            if krag is not None and kk:
                ps = g.reg("p")
                g(f"setp.le.u32 {ps}, {krag}, {8 * kk};")
                g(f"@{ps} bra LUMEN_EPI;")
            load(kk, fA, fB)
            mmas(fA, fB)

    if not cfg.fragpipe:
        _k_loop(g, F, compute)
    else:
        _k_loop_fragpipe(g, F, KK, addresses, load, mmas, compute, (fA, fB),
                         ([[g.reg("r") for _ in range(4)] for _ in range(MI)],
                          [[g.reg("r") for _ in range(2)] for _ in range(NI)]))
    # c0 (g, 2 t4), c1 (g, 2 t4 + 1), c2 (g + 8, 2 t4), c3 (g + 8, 2 t4 + 1)
    rbase, cbase = g.reg("r"), g.reg("r")
    g(f"mad.lo.u32 {rbase}, {F.wm}, {WTM}, {gq};")
    g(f"shl.b32 {cbase}, {t4}, 1;")
    g(f"mad.lo.u32 {cbase}, {F.wn}, {WTN}, {cbase};")
    rloc, cloc = [], []
    for mi in range(MI):
        for h in range(2):
            r = g.reg("r")
            g(f"add.u32 {r}, {rbase}, {16 * mi + 8 * h};")
            rloc.append(r)
    for ni in range(NI):
        for x in range(2):
            c = g.reg("r")
            g(f"add.u32 {c}, {cbase}, {8 * ni + x};")
            cloc.append(c)
    accm = [[acc[mi][ni][2 * h + x] for ni in range(NI) for x in range(2)]
            for mi in range(MI) for h in range(2)]
    return rloc, cloc, accm


def _epilogue(g: _G, F: _Frame, rloc: List[str], cloc: List[str], accm, epi: Epilogue,
              pBias: str, pRes: str, ldr: str):
    """The declared epilogue and the bounds predicated stores (one float32 per store)."""
    g.comment(f"epilogue: {epi}")
    prow, crow, rrow = [], [], []
    for r in rloc:
        ra, p, cr = g.reg("r"), g.reg("p"), g.reg("rd")
        g(f"add.u32 {ra}, {r}, {F.m0};")
        g(f"setp.lt.u32 {p}, {ra}, {F.rM};")
        g(f"mul.wide.u32 {cr}, {ra}, {F.ldc};")
        g(f"shl.b64 {cr}, {cr}, 2;")
        g(f"add.s64 {cr}, {cr}, {F.pC};")
        prow.append(p)
        crow.append(cr)
        if epi.residual:
            rr = g.reg("rd")
            g(f"mul.wide.u32 {rr}, {ra}, {ldr};")
            g(f"shl.b64 {rr}, {rr}, 2;")
            g(f"add.s64 {rr}, {rr}, {pRes};")
            rrow.append(rr)
    pcol, coff, bv = [], [], []
    for c in cloc:
        ca, p, co = g.reg("r"), g.reg("p"), g.reg("rd")
        g(f"add.u32 {ca}, {c}, {F.n0};")
        g(f"setp.lt.u32 {p}, {ca}, {F.rN};")
        g(f"mul.wide.u32 {co}, {ca}, 4;")
        pcol.append(p)
        coff.append(co)
        if epi.bias:
            v, ad = g.reg("f"), g.reg("rd")
            g(f"mov.f32 {v}, {ZERO};")
            g(f"add.s64 {ad}, {pBias}, {co};")
            g(f"@{p} ld.global.f32 {v}, [{ad}];")
            bv.append(v)
    ad = g.reg("rd")
    for i in range(len(rloc)):
        for j in range(len(cloc)):
            p = g.reg("p")
            g(f"and.pred {p}, {prow[i]}, {pcol[j]};")
            v = accm[i][j]
            if epi.bias:
                n = g.reg("f")
                g(f"add.rn.f32 {n}, {v}, {bv[j]};")
                v = n
            if epi.residual:
                rv, n = g.reg("f"), g.reg("f")
                g(f"mov.f32 {rv}, {ZERO};")
                g(f"add.s64 {ad}, {rrow[i]}, {coff[j]};")
                g(f"@{p} ld.global.f32 {rv}, [{ad}];")
                g(f"add.rn.f32 {n}, {v}, {rv};")
                v = n
            if epi.gelu:
                n = g.reg("f")
                g(f"call.uni ({n}), lumen_gelu_tanh, ({v});")
                v = n
            if epi.relu:
                pz, n = g.reg("p"), g.reg("f")
                g(f"setp.le.f32 {pz}, {v}, {ZERO};")
                g(f"selp.f32 {n}, {ZERO}, {v}, {pz};")
                v = n
            g(f"add.s64 {ad}, {crow[i]}, {coff[j]};")
            g(f"@{p} st.global.f32 [{ad}], {v};")
    g("ret;")


# The split order of a weight gradient (A stored [K, M], K summed over the batch's rows): K is cut
# into chunks of SPLIT_KM, always, whatever M, N, K or the schedule; each chunk is the strict FMA
# chain from +0.0 over its k ascending (ORDER_FMA on the chunk), and the partials are added left to
# right, p0 + p1 + ... (add.rn.f32), before the epilogue. K <= SPLIT_KM is one chunk: ORDER_FMA.
SPLIT_KM = 256


def a_layout_of(a) -> str:
    """"km" for an A with a strided k axis and a unit m stride (read in place), else "mk"."""
    if a.dim() == 2 and a.shape[1] > 1 and a.stride(1) != 1 and (a.shape[0] == 1 or a.stride(0) == 1):
        return "km"
    return "mk"


# The same split order for a small M product with A stored [M, K], OFF by default
# (TRUESTAR_LUMEN_SPLIT_SMALL_M=on): rows SPLIT_SMALL_MIN to SPLIT_SMALL_MAX, at most SPLIT_SMALL_OUT
# outputs (M x N) and K > SPLIT_KM, every B layout and epilogue. A strict chain over all of K leaves
# such a product with about one warp per SM scheduler, latency bound (DONE_06_L14_F32GEMM.md); the
# chunks put K / SPLIT_KM times the blocks on the GPU. Which order a product takes depends on M, N,
# K, the layout of A and the switch only: never on the schedule, the device, the SM count, the
# occupancy or the launch mode (eager or graphed), so its bits are the same run to run and at every
# launch config. With the switch on these products take other bits than ORDER_FMA (the chunk sums are
# rounded, then added), and a row's bits depend on whether its product is in that range (not batch
# invariant across its bounds); off, nothing changes.
SPLIT_SMALL_MIN = 9          # SMALL_M + 1: the GEMV rows (M <= 8) keep ORDER_FMA
SPLIT_SMALL_MAX = 128        # MID_M
SPLIT_SMALL_OUT = 131072     # at most 2**17 outputs (128 tiles of 32 x 32): a larger product already has the blocks
SPLIT_SMALL_SWITCH = "TRUESTAR_LUMEN_SPLIT_SMALL_M"
SPLIT_ALL_SWITCH = "TRUESTAR_LUMEN_SPLIT_ALL_M"     # option B: the split order at every M (batch invariant)


def _switch_on(name: str) -> bool:
    import os
    v = os.environ.get(name, "off").strip().lower()
    if v in ("on", "1"):
        return True
    if v in ("off", "0", ""):
        return False
    raise Unsupported("TS1600", f"{name}={v!r} (on or off)")


def split_small_m_on() -> bool:
    """True when TRUESTAR_LUMEN_SPLIT_SMALL_M is on (read on every call, so a process can switch)."""
    return _switch_on(SPLIT_SMALL_SWITCH)


def split_all_m_on() -> bool:
    """True when TRUESTAR_LUMEN_SPLIT_ALL_M is on (read on every call)."""
    return _switch_on(SPLIT_ALL_SWITCH)


def _small_split_shape(M: int, N: int) -> bool:
    return SPLIT_SMALL_MIN <= M <= SPLIT_SMALL_MAX and M * N <= SPLIT_SMALL_OUT


def split_count(M: int, N: int, K: int, a_layout: str, kind: str = "fma") -> int:
    """How many K chunks of SPLIT_KM a strict product of this shape sums (1: the plain ORDER_FMA).
    A function of M, N, K, the layout of A and the switches alone (never the device or the launch).
    TRUESTAR_LUMEN_SPLIT_ALL_M on: every product with K > SPLIT_KM, whatever M (batch invariant)."""
    if kind != "fma" or K <= SPLIT_KM:
        return 1
    if a_layout == "km" or split_all_m_on() or (_small_split_shape(M, N) and split_small_m_on()):
        return -(-K // SPLIT_KM)
    return 1


PAR_MAX_OUT = 1 << 19      # the parallel form is timed for products of at most this many outputs


def _forms_timed(M: int, N: int, a_layout: str) -> tuple:
    """SgemmConfig.fold values the timing tries for a product in the split order with
    TRUESTAR_LUMEN_SPLIT_ALL_M (an A stored [M, K]): the two one kernel forms always, the parallel
    form (S workspace partials of M x N) only up to PAR_MAX_OUT outputs, where it adds blocks a
    large product does not need."""
    return ("reg", "loc", "par") if M * N <= PAR_MAX_OUT else ("reg", "loc")


def _all_m_split(M: int, N: int, K: int, a_layout: str, kind: str = "fma") -> bool:
    """True for a product the TRUESTAR_LUMEN_SPLIT_ALL_M forms run (its fold picks the kernel)."""
    return kind == "fma" and a_layout == "mk" and split_all_m_on() and split_count(M, N, K, a_layout, kind) > 1


def split_form(cfg, M: int, N: int, K: int, a_layout: str, kind: str = "fma") -> str:
    """How a launch of cfg computes this product: "" the plain chain (no split), "par" chunk blocks into
    a workspace plus the combine kernel, "reg" or "loc" one kernel summing the chunks itself. Every
    form gives the declared order's bits; the timed schedule's fold picks one. An A stored [K, M] and
    the small M switch keep "par"; with TRUESTAR_LUMEN_SPLIT_ALL_M a schedule without a fold sums in
    registers."""
    if split_count(M, N, K, a_layout, kind) == 1:
        return ""
    if not _all_m_split(M, N, K, a_layout, kind):
        return "par"
    f = getattr(cfg, "fold", "")
    return f if f in ("par", "reg", "loc") else "reg"


def with_form(cfg, M: int, N: int, K: int, a_layout: str, kind: str = "fma"):
    """cfg with the fold its launch of this product takes (none for a plain or a legacy split product,
    so their configs, keys and caches stay as they were)."""
    if not isinstance(cfg, SgemmConfig):
        return cfg
    want = split_form(cfg, M, N, K, a_layout, kind) if _all_m_split(M, N, K, a_layout, kind) else ""
    return cfg if cfg.fold == want else replace(cfg, fold=want)


def split_workspace_elems(M: int, N: int, K: int, a_layout: str) -> int:
    """float32 elements of the split partials a strict GEMM of this shape may write (0: none): the
    parallel form's, when a schedule of this shape can take it."""
    S = split_count(M, N, K, a_layout)
    if S == 1 or (_all_m_split(M, N, K, a_layout) and "par" not in _forms_timed(M, N, a_layout)):
        return 0
    return S * M * N


def order_of(a_layout: str, K: int, M: Optional[int] = None, N: Optional[int] = None) -> str:
    """The declared accumulation order of a float32 FMA contraction, as text.

    Args:
        a_layout: the layout of A, ``"mk"`` or ``"km"``.
        K: the summed length.
        M, N: the rows and columns (for the small M split of an ``mk`` A; None: as 1).

    Returns:
        A split K order for a ``km`` A longer than ``SPLIT_KM``, for every product longer than that
        with TRUESTAR_LUMEN_SPLIT_ALL_M on, and, with TRUESTAR_LUMEN_SPLIT_SMALL_M on, for an ``mk``
        A of SPLIT_SMALL_MIN to SPLIT_SMALL_MAX rows and at most SPLIT_SMALL_OUT outputs; else the
        plain ascending fma chain.
    """
    if split_count(1 if M is None else M, 1 if N is None else N, K, a_layout) > 1:
        return (f"split_k(chunk={SPLIT_KM}, part=fma_chain(k=ascending, init=+0, pad=none), "
                f"combine=left_to_right_add)")
    return str(ORDER_FMA)


def _tune_key(M: int, N: int, K: int, b_layout: str, a_layout: str, epi) -> tuple:
    """The key of a timed strict schedule; a split product with A stored [M, K] adds its chunk count
    (and, with TRUESTAR_LUMEN_SPLIT_ALL_M, that the winner carries its form in its fold), so the split
    and the plain form of one shape never share a winner."""
    key = ("fma", M, N, K, b_layout, a_layout, epi)
    S = split_count(M, N, K, a_layout)
    if a_layout != "mk" or S == 1:
        return key
    return key + ((("split", S, "forms") if split_all_m_on() else ("split", S)),)


def generate_combine(epi: Epilogue = PLAIN, arch: str = "sm_120") -> str:
    """PTX of the second pass of the split order: C[i, j] = epilogue(((W[0, i, j] + W[1, i, j]) +
    ...) + W[S - 1, i, j]), one thread per output, W the partials [S][M][N]."""
    from .ptx import ptx_version
    g = _G()
    pW, pC, pBias, pRes = (g.reg("rd") for _ in range(4))
    for r_, n_ in ((pW, "p_W"), (pC, "p_C"), (pBias, "p_bias"), (pRes, "p_res")):
        g(f"ld.param.u64 {r_}, [{n_}];")
        g(f"cvta.to.global.u64 {r_}, {r_};")
    rM, rN, rS, ldc, ldr = (g.reg("r") for _ in range(5))
    for r_, n_ in ((rM, "M"), (rN, "N"), (rS, "S"), (ldc, "ldc"), (ldr, "ldr")):
        g(f"ld.param.u32 {r_}, [{n_}];")
    tid, idx, MN, i, j, z = (g.reg("r") for _ in range(6))
    g(f"mov.u32 {tid}, %tid.x;")
    g(f"mov.u32 {idx}, %ctaid.x;")
    g(f"mad.lo.u32 {idx}, {idx}, 256, {tid};")
    g(f"mul.lo.u32 {MN}, {rM}, {rN};")
    p = g.reg("p")
    g(f"setp.ge.u32 {p}, {idx}, {MN};")
    g(f"@{p} bra LUMEN_DONE;")
    g(f"div.u32 {i}, {idx}, {rN};")
    g(f"rem.u32 {j}, {idx}, {rN};")
    ad, step = g.reg("rd"), g.reg("rd")
    g(f"mul.wide.u32 {ad}, {idx}, 4;")
    g(f"add.s64 {ad}, {ad}, {pW};")
    g(f"mul.wide.u32 {step}, {MN}, 4;")
    acc, v = g.reg("f"), g.reg("f")
    g(f"ld.global.f32 {acc}, [{ad}];")
    g(f"mov.u32 {z}, 1;")
    g.label("LUMEN_SUM")
    pz = g.reg("p")
    g(f"setp.ge.u32 {pz}, {z}, {rS};")
    g(f"@{pz} bra LUMEN_EPI;")
    g(f"add.s64 {ad}, {ad}, {step};")
    g(f"ld.global.f32 {v}, [{ad}];")
    g(f"add.rn.f32 {acc}, {acc}, {v};")
    g(f"add.u32 {z}, {z}, 1;")
    g("bra LUMEN_SUM;")
    g.label("LUMEN_EPI")
    x = acc
    if epi.bias:
        b, n, a2 = g.reg("f"), g.reg("f"), g.reg("rd")
        g(f"mul.wide.u32 {a2}, {j}, 4;")
        g(f"add.s64 {a2}, {a2}, {pBias};")
        g(f"ld.global.f32 {b}, [{a2}];")
        g(f"add.rn.f32 {n}, {x}, {b};")
        x = n
    if epi.residual:
        r, n, a2, t = g.reg("f"), g.reg("f"), g.reg("rd"), g.reg("r")
        g(f"mad.lo.u32 {t}, {i}, {ldr}, {j};")
        g(f"mul.wide.u32 {a2}, {t}, 4;")
        g(f"add.s64 {a2}, {a2}, {pRes};")
        g(f"ld.global.f32 {r}, [{a2}];")
        g(f"add.rn.f32 {n}, {x}, {r};")
        x = n
    if epi.gelu:
        n = g.reg("f")
        g(f"call.uni ({n}), lumen_gelu_tanh, ({x});")
        x = n
    if epi.relu:
        pr, n = g.reg("p"), g.reg("f")
        g(f"setp.le.f32 {pr}, {x}, {ZERO};")
        g(f"selp.f32 {n}, {ZERO}, {x}, {pr};")
        x = n
    t, a2 = g.reg("r"), g.reg("rd")
    g(f"mad.lo.u32 {t}, {i}, {ldc}, {j};")
    g(f"mul.wide.u32 {a2}, {t}, 4;")
    g(f"add.s64 {a2}, {a2}, {pC};")
    g(f"st.global.f32 [{a2}], {x};")
    g.label("LUMEN_DONE")
    g("ret;")
    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen float32 split combine: left to right add of the partials, epilogue {epi}", ""]
    if epi.gelu:
        head += [GELU_PROTO, ""]
    head += [".visible .entry lumen_combine32(",
             "    .param .u64 p_W, .param .u64 p_C, .param .u32 M, .param .u32 N, .param .u32 S,",
             "    .param .u32 ldc, .param .u64 p_bias, .param .u64 p_res, .param .u32 ldr)",
             ".maxntid 256, 1, 1", "{",
             f"    .reg .b32 %r<{g.n['r'] + 1}>;", f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
             f"    .reg .pred %p<{g.n['p'] + 1}>;", f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    return "\n".join(head + g.lines + ["}", ""] + ([GELU_FUNC] if epi.gelu else []))


_combines: Dict[tuple, object] = {}


def _combine_kernel(epi: Epilogue, device: int):
    key = (epi, device)
    k = _combines.get(key)
    if k is None:
        arch = driver.arch(device)
        text = generate_combine(epi, arch)
        require_sm80_forms(text, arch, "float32 GEMM combine")
        from . import gemm_validate
        gemm_validate.check_combine(text, epi)            # every compile, like the chunk kernel
        if gemm.ptxas() is not None:
            image, _ = gemm.assemble(text, arch)
            mod = driver.Module(image, device)
        else:
            mod = driver.Module(text, device)
        fn = mod.function("lumen_combine32")
        k = (mod, fn, driver.Launcher(fn, ["p", "p", "i", "i", "i", "i", "p", "p", "i"]))
        _combines[key] = k
    return k


def generate(cfg, kind: str, b_layout: str = "kn", epi: Epilogue = PLAIN,
             arch: str = "sm_120", a_layout: str = "mk", split: int = 0, rchunk: int = 0) -> str:
    """PTX of a Lumen float32 GEMM (kind "fma": strict SGEMM, cfg a SgemmConfig; kind "tf32":
    cfg a GemmConfig). Parameters: p_A, p_B, p_C (u64), M, N, K, lda, ldb, ldc (u32, element
    strides), p_bias (u64, [N]), p_res (u64, [M, N]), ldr (u32). Layouts as gemm.generate;
    a_layout "km" (strict v2 only): A stored [K, M] with a unit m stride and M a multiple of 4.
    rchunk: the split order summed in registers (chunks of rchunk k, a power of two at least BK and
    at most 4096, strict only, not with split)."""
    from .ptx import ptx_version
    if kind not in ORDERS:
        raise Unsupported("TS1600", f"float32 GEMM kind {kind!r} (fma or tf32)")
    if b_layout not in ("kn", "nk"):
        raise Unsupported("TS1600", f"b_layout {b_layout!r} (kn or nk)")
    if a_layout not in ("mk", "km"):
        raise Unsupported("TS1600", f"a_layout {a_layout!r} (mk or km)")
    if a_layout == "km" and not (kind == "fma" and getattr(cfg, "body", "") == "v2" and cfg.TM % 4 == 0):
        raise Unsupported("TS1600", f"{cfg}: an A stored [K, M] needs the strict v2 body with TM a multiple of 4")
    if epi.gelu and epi.relu:
        raise Unsupported("TS1600", "a GELU and a relu epilogue together")
    if split and (kind != "fma" or epi != PLAIN):
        raise Unsupported("TS1600", "a split chunk kernel is strict with no epilogue (the combine applies it)")
    if rchunk and (kind != "fma" or split or rchunk & (rchunk - 1) or not cfg.BK <= rchunk <= 4096
                   or rchunk % cfg.BK):
        raise Unsupported("TS1600", f"{cfg}: register chunks of {rchunk} (strict, no split, a power of two, "
                                    f"a whole number of BK tiles)")
    rfold = getattr(cfg, "fold", "") if rchunk else ""
    rfold = rfold if rfold in ("reg", "loc") else ("reg" if rchunk else "")
    g = _G()
    if kind == "fma":
        if not isinstance(cfg, SgemmConfig):
            raise Unsupported("TS1600", "the strict SGEMM takes a SgemmConfig")
        cfg.check(b_layout)
        if cfg.body == "v2":
            F = _Frame(g, cfg, b_layout, 4, cfg.threads, 1, ("none", "none"), pad=cfg.pad,
                       a_layout=a_layout)
        else:
            F = _Frame(g, cfg, b_layout, 4, cfg.threads, 1,
                       ("x", "none" if b_layout == "kn" else "x"))
    else:
        if not isinstance(cfg, GemmConfig):
            raise Unsupported("TS1600", "the TF32 GEMM takes a GemmConfig")
        check_tf32(cfg, b_layout)
        F = _Frame(g, cfg, b_layout, 4, cfg.threads, cfg.WN,
                   ("x", "p4" if b_layout == "kn" else "x"))
    F.split = split
    F.rchunk = rchunk
    F.rfold = rfold
    F.local_words = 0
    F.setup()
    pBias, pRes, ldr = g.reg("rd"), g.reg("rd"), g.reg("r")
    for r_, n_ in ((pBias, "p_bias"), (pRes, "p_res")):
        g(f"ld.param.u64 {r_}, [{n_}];")
        g(f"cvta.to.global.u64 {r_}, {r_};")
    g(f"ld.param.u32 {ldr}, [ldr];")
    F.pipeline()
    body = (_fma_body2 if cfg.body == "v2" else _fma_body) if kind == "fma" else _tf32_body
    rloc, cloc, accm = body(g, F, cfg, b_layout)
    _epilogue(g, F, rloc, cloc, accm, epi, pBias, pRes, ldr)
    step = "fma.rn.f32" if kind == "fma" else MMA_TF32
    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen float32 GEMM ({kind}) b_{b_layout}, {cfg}",
            f"// declared order: {ORDERS[kind]}" + (f" on k chunk ctaid.y of {split} (split_k)" if split else "")
            + (f" in register chunks of {rchunk} (split_k, left_to_right_add)" if rfold == "reg" else "")
            + (f" in chunks of {rchunk} totalled in per thread memory (split_k, left_to_right_add)"
               if rfold == "loc" else "") + f", step {step}",
            f"// declared epilogue: {epi}",
            ".extern .shared .align 128 .b8 lumen_smem[];", ""]
    if epi.gelu:
        head += [GELU_PROTO, ""]
    head += [".visible .entry lumen_gemm32(",
            "    .param .u64 p_A, .param .u64 p_B, .param .u64 p_C,",
            "    .param .u32 M, .param .u32 N, .param .u32 K,",
            "    .param .u32 lda, .param .u32 ldb, .param .u32 ldc,",
            "    .param .u64 p_bias, .param .u64 p_res, .param .u32 ldr)",
            f".maxntid {cfg.threads}, 1, 1"]
    if getattr(cfg, "maxreg", 0):
        head.append(f".maxnreg {cfg.maxreg}")
    elif arch == "sm_90":
        # ptxas 12.8 and 12.9 hold the tf32 "mid" schedule with a bias plus residual epilogue to 128
        # registers on sm_90 and spill 4 bytes (TS1605 on the H100, either B layout); the full budget
        # spills none. Other targets keep their PTX byte for byte.
        head.append(".maxnreg 255")
    head += ["{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;",
            f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;",
            f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    if F.local_words:
        head.append(f"    .local .align 16 .b8 {LOCAL_TOT}[{4 * F.local_words}];")
    tail = ["}", ""] + ([GELU_FUNC] if epi.gelu else [])
    return "\n".join(head + g.lines + tail)


# ====================================================================== compile and launch

@dataclass
class Gemm32Kernel:
    """A built float32 Lumen GEMM: its config, kind, layout, epilogue, target arch, PTX, the build
    record and, once loaded, the CUDA function, launcher and module.
    """
    cfg: object
    kind: str
    b_layout: str
    epi: Epilogue
    arch: str
    ptx: str
    record: Dict
    fn: "driver.Function" = None
    launcher: "driver.Launcher" = None
    module: "driver.Module" = None
    smem: int = 0

    def grid(self, M: int, N: int) -> int:
        """The number of blocks for an M x N output.

        Args:
            M: rows.
            N: columns.

        Returns:
            The block count.
        """
        if isinstance(self.cfg, GemvConfig):
            return self.cfg.grid(M, N)
        return -(-M // self.cfg.BM) * -(-N // self.cfg.BN)


_cache: Dict[tuple, Gemm32Kernel] = {}
_lock = threading.Lock()
stats = {"compiles": 0, "launches": 0, "codegen_s": 0.0, "validate_s": 0.0, "assemble_s": 0.0}


def compile_gemm32(cfg, kind: str, b_layout: str = "kn", epi: Epilogue = PLAIN,
                   arch: Optional[str] = None, device: int = 0, validate: bool = True,
                   load: bool = True, a_layout: str = "mk", split: int = 0, rchunk: int = 0) -> Gemm32Kernel:
    """Generate, validate (gemm_validate.check32), assemble with the pinned ptxas and load.
    split: the chunk kernel of the split order (its validation runs chunk 0 and a ragged chunk 1).
    rchunk: the split order summed in registers (validated at K below one chunk, at one chunk and at
    two chunks and a ragged third)."""
    fold = getattr(cfg, "fold", "")
    if fold and not split and not rchunk:      # the split form a schedule names (SgemmConfig.fold)
        if fold == "par":
            split, epi = SPLIT_KM, PLAIN
        else:
            rchunk = SPLIT_KM
    arch = arch or driver.arch(device)
    pa = gemm.ptxas()
    key = (cfg, kind, b_layout, epi, arch, device, pa, load, a_layout, split) + ((rchunk,) if rchunk else ())
    with _lock:
        k = _cache.get(key)
    if k is not None:
        return k
    t0 = time.perf_counter()
    gemv = isinstance(cfg, GemvConfig)
    if gemv:
        if kind != "fma" or a_layout != "mk" or split or rchunk:
            raise Unsupported("TS1600", f"{cfg}: the GEMV is strict float32 with A stored [M, K], no split")
        text = gemv_f32.generate(cfg, b_layout, epi, arch)
    else:
        text = generate(cfg, kind, b_layout, epi, arch, a_layout, split, rchunk)
    require_sm80_forms(text, arch, f"float32 GEMM {cfg}")
    t1 = time.perf_counter()
    vinfo = {}
    if validate and gemv:
        vinfo = gemv_f32.check(text, cfg, b_layout, epi)
    elif validate:
        from . import gemm_validate
        if rchunk:
            M = cfg.BM - (4 if a_layout == "km" else 1) if cfg.BM > 16 else cfg.BM
            base = (f"check32|{cfg!r}|{kind}|{b_layout}|{epi!r}|{a_layout}|rchunk {rchunk}"
                    f"|smem {smem_bytes(cfg)} {smem_bytes(cfg, b_layout, a_layout)}|kstep {ORDERS[kind].kstep}|{ORDERS[kind]}")
            for Kv in (2 * rchunk + 12, rchunk, rchunk - 4):     # 3 chunks, the last ragged; 1; 1 ragged
                sz = (M, cfg.BN, Kv)
                got = gemm.validated(text, f"{base}|{sz}", lambda sz=sz: gemm_validate.check32(
                    text, cfg, kind, b_layout, epi, sizes=sz, a_layout=a_layout, rchunk=rchunk))
                vinfo = vinfo or got
        elif split:
            M = cfg.BM - (4 if a_layout == "km" else 1) if cfg.BM > 16 else cfg.BM
            sz = (M, cfg.BN, split + cfg.BK * (cfg.stages + 1) - 4)
            tag = (f"check32|{cfg!r}|{kind}|{b_layout}|{epi!r}|{sz}|{a_layout}|{split}"
                   f"|smem {smem_bytes(cfg)} {smem_bytes(cfg, b_layout, a_layout)}|kstep {ORDERS[kind].kstep}|{ORDERS[kind]}")
            vinfo = gemm.validated(text, tag + "|0", lambda: gemm_validate.check32(
                text, cfg, kind, b_layout, epi, sizes=sz, a_layout=a_layout, split=split, chunk=0))
            gemm.validated(text, tag + "|1", lambda: gemm_validate.check32(
                text, cfg, kind, b_layout, epi, sizes=sz, a_layout=a_layout, split=split, chunk=1))
        else:
            vinfo = gemm.validated(text, f"check32|{cfg!r}|{kind}|{b_layout}|{epi!r}|{a_layout}"
                                   f"|smem {smem_bytes(cfg)} {smem_bytes(cfg, b_layout, a_layout)}|kstep {ORDERS[kind].kstep}|{ORDERS[kind]}",
                                   lambda: gemm_validate.check32(text, cfg, kind, b_layout, epi, a_layout=a_layout))
    t2 = time.perf_counter()
    if kind == "fma":
        model, same = mma.IeeeFmaChain(), "every IEEE float32 device"
    else:
        model = mma.resolve(mma.Native(), arch, "tf32")
        same = mma.same_bits_archs(arch, "tf32") if arch in mma.ARCH_GEN else [arch]
    record = {"order": str(ORDERS[kind]) + (f" on chunks of {split}" if split else "")
              + (f" in register chunks of {rchunk}" if rchunk else ""),
              "epilogue": str(epi), "sem": str(model),
              "config": str(cfg), "arch": arch, "same_bits_archs": same,
              "ptx_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "validated": bool(validate), "validator": vinfo, "a_layout": a_layout}
    k = Gemm32Kernel(cfg, kind, b_layout, epi, arch, text, record)
    if load:
        if pa is not None:
            image, info = gemm.assemble(text, arch)
            record.update(info)
            record["assembler"] = "ptxas"
            k.module = driver.Module(image, device)
        else:
            record["assembler"] = "driver jit (no pinned ptxas found)"
            k.module = driver.Module(text, device)
        k.fn = k.module.function("lumen_gemm32")
        smem = 0 if gemv else smem_bytes(cfg, b_layout, a_layout)
        k.smem = smem
        if smem > 48 * 1024:
            k.fn.set_max_dynamic_smem(smem)
        k.launcher = driver.Launcher(k.fn, ["p", "p", "p", "i", "i", "i", "i", "i", "i",
                                            "p", "p", "i"])
    t3 = time.perf_counter()
    stats["compiles"] += 1
    stats["codegen_s"] += t1 - t0
    stats["validate_s"] += t2 - t1
    stats["assemble_s"] += t3 - t2
    record["fingerprint"] = hashlib.sha256(
        f"{ORDERS[kind]}|{epi}|{model}|{record.get('ptxas', '')}|{record['ptx_sha256']}"
        .encode()).hexdigest()[:16]
    with _lock:
        _cache[key] = k
    return k


# Default schedules. Chosen from the layout (bank conflict free shared reads, coalesced stores,
# register budget), not yet timed on an idle GPU: every one gives the same bits as every other,
# so the benchmark's tuner (scripts/bench_lumen_gemm.py) may pick freely.
SCONFIGS = {
    "large": SgemmConfig(128, 128, 16, 8, 8, 2),
    "wide": SgemmConfig(64, 256, 16, 8, 8, 2),
    "deep": SgemmConfig(64, 128, 32, 4, 8, 2),     # 8 x 8 with BK 32 spills registers
    "mid": SgemmConfig(64, 128, 16, 4, 8, 2),
    "small": SgemmConfig(64, 64, 16, 4, 4, 2),
    "decode": SgemmConfig(16, 128, 32, 2, 8, 2),
}
# 12-04 (L40S, CUDA graph timing, same bits): the fragment pipeline makes the 128 row blocks 3 to 52%
# faster (2048 cubed 0.78 to 1.04x cuBLAS), and 256 x 128 in raster groups of 16 is the best big block.
TCONFIGS = {
    "huge": GemmConfig(256, 128, 16, 4, 2, 3, group_m=16, fragpipe=True),
    "large": GemmConfig(128, 128, 16, 2, 2, 4, fragpipe=True),
    "wide": GemmConfig(128, 256, 16, 2, 4, 3, fragpipe=True),
    "deep": GemmConfig(128, 128, 32, 2, 2, 3),
    "mid": GemmConfig(64, 128, 16, 2, 2, 4),
    "small": GemmConfig(64, 64, 16, 2, 2, 4),
    # 12-05 (L40S, 1500 MHz, CUDA graph timing, same bits): a 16 row TF32 GEMM is memory bound, so
    # the K a block has in flight sets its speed: BK 128 over 4 stages reads 0.99x cuBLAS's time at
    # M = 1 and 1.16x at M = 16 (N 11008, K 4096), where BK 32 over 4 stages reads 0.90x and 1.06x.
    "decode": GemmConfig(16, 32, 128, 1, 2, 4),
}
_tuned: Dict[tuple, object] = {}


def tune_space(b_layout: str, M: int, N: int, K: int, a_layout: str = "mk") -> List[SgemmConfig]:
    """Strict SGEMM schedules a tuner may try for one shape (all give the same bits)."""
    out = []
    if a_layout == "km":
        return [c for c in tune_space(b_layout, M, N, K) if c.body == "v2" and c.TM % 4 == 0
                and smem_bytes(c, b_layout, "km") <= 99 * 1024]
    for BM, BN, TM, TN in ((128, 128, 8, 8), (128, 64, 8, 8), (64, 128, 8, 8), (64, 64, 8, 8),
                           (128, 128, 8, 4), (128, 128, 4, 8), (64, 128, 4, 8), (128, 64, 8, 4),
                           (64, 64, 4, 8), (64, 64, 8, 4), (64, 64, 4, 4), (32, 128, 4, 8),
                           (32, 64, 4, 4), (128, 32, 8, 4), (32, 32, 4, 4)):
        for BK, S in ((16, 2), (16, 3), (32, 2)):
            c = SgemmConfig(BM, BN, BK, TM, TN, S, body="v2")
            try:
                c.check(b_layout)
            except Unsupported:
                continue
            if smem_bytes(c, b_layout) > 99 * 1024:
                continue
            out.append(c)
    out.append(SCONFIGS["large"])
    out.append(SCONFIGS["mid"])
    for c in AUTO_BIG:      # the big square schedules (scripts/bench_gemm32.py --mode tune times them)
        try:
            c.check(b_layout)
        except Unsupported:
            continue
        if smem_bytes(c, b_layout) <= 99 * 1024 and c not in out:
            out.append(c)
    return out


# Strict SGEMM schedules the first call of a shape times (``autotune``): the winners of the RTX 5070
# Ti tune of 2026-11-29 (reports/gemm32.md) over the MLP, small Llama and square shapes. Schedule
# parameters only: every one gives the same bits.
AUTO = (
    SgemmConfig(64, 64, 16, 8, 4, 2, body="v2"), SgemmConfig(64, 64, 16, 8, 4, 3, body="v2"),
    SgemmConfig(64, 128, 16, 8, 8, 2, body="v2"), SgemmConfig(64, 64, 32, 8, 4, 2, body="v2"),
    SgemmConfig(64, 64, 16, 8, 8, 2, body="v2"), SgemmConfig(128, 128, 32, 8, 8, 2, body="v2"),
    SgemmConfig(128, 64, 32, 8, 4, 2, body="v2"), SgemmConfig(64, 64, 32, 4, 4, 2, body="v2"),
    SgemmConfig(32, 64, 32, 4, 4, 2, body="v2"), SgemmConfig(128, 32, 32, 8, 4, 2, body="v2"),
    SgemmConfig(32, 32, 32, 4, 4, 2, body="v2"),
)
# Big squares (512 to 4096 cubed at 0.78 to 0.94x of cuBLAS): register blocks of 128
# accumulators per thread (16 x 8, 8 x 16) with one operand set (prefetch off, so they fit in 255
# registers), twice the FMAs per shared read of the 8 x 8 blocks, and the 8 x 8 block with 3 stages.
# Schedules only (same bits, gemm_validate.check32 per kernel). Added to the timed list for M, N
# and K >= BIG_MIN once BIG_SQUARE is on; it stays off until the locked pass has timed them
#.
AUTO_BIG = (
    SgemmConfig(128, 128, 16, 16, 8, 2, body="v2", prefetch=False),
    SgemmConfig(128, 128, 16, 8, 16, 2, body="v2", prefetch=False),
    SgemmConfig(128, 256, 16, 8, 16, 2, body="v2", prefetch=False),
    SgemmConfig(256, 128, 16, 16, 8, 2, body="v2", prefetch=False),
    SgemmConfig(128, 128, 16, 8, 8, 3, body="v2"),
)
# On since 12-04: timed on the L40S (CUDA graph replays, same bits as AUTO): 0.92 to 0.93x of cuBLAS on
# the 2048 and 4096 squares where the best of AUTO is 0.89 to 0.90x.
BIG_SQUARE = True
BIG_MIN = 1024


def auto_list(M: int, N: int, K: int) -> tuple:
    """The schedules ``autotune`` times for a shape with M > SMALL_M."""
    if BIG_SQUARE and min(M, N, K) >= BIG_MIN:
        return AUTO + AUTO_BIG       # a schedule a layout refuses (SgemmConfig.check) is skipped by the timing loop
    if M <= MID_M:
        return AUTO_MID + AUTO
    return AUTO


# SMALL_M < M <= MID_M (a batch of 9 to 128 rows through nn.Linear weights): still bound by the
# weight's reads, and 32 x 64 blocks of 32 K leave N 2048 with 64 blocks on 142 SMs. 16 and 32 row
# blocks with 64 to 256 K in flight: L40S, 1500 MHz, CUDA graph timing, M = 64, the MLP
# 1024-2048x3-1000 of the launch rows: K 1024 N 2048 24.7 us (32 x 32, BK 64) against 30.6 for the
# best AUTO block and cuBLAS 29.0; K 2048 N 2048 45.2 (16 x 64, BK 128) against 58.5 and 42.3; K 2048
# N 1000 32.2 (16 x 32, BK 256) against 58.5 and 50.8. Schedules of the validated family (same
# ORDER_FMA bits). The 2 column per thread block reads B stored [N, K] only (check() refuses it for
# [K, N]; the timing loop skips it).
MID_M = 128
AUTO_MID = (
    SgemmConfig(32, 32, 64, 4, 4, 2, body="v2"), SgemmConfig(32, 32, 64, 4, 4, 3, body="v2"),
    SgemmConfig(16, 64, 64, 2, 4, 2, body="v2"), SgemmConfig(16, 64, 128, 2, 4, 2, body="v2"),
    SgemmConfig(16, 32, 256, 2, 4, 2, body="v2"), SgemmConfig(32, 16, 128, 4, 2, 2, body="v2"),
    # 12-07 (L40S, 1500 MHz, gpu_time, M = 64, the same MLP; a sweep of 606 v2 schedules of 64 to 256
    # threads, every one bitwise equal to the default): 2 columns per thread put 64 to 128 blocks of
    # 256 threads on the 142 SMs. K 1024 N 2048 23.1 us (was 25.6 for the best of this list), K 2048
    # N 2048 42.2 (45.6), K 2048 N 1000 28.7 (33.0). B stored [N, K] only (check() refuses TN 2 for
    # [K, N] and the timing loop skips them there)
    SgemmConfig(32, 32, 32, 4, 2, 2, body="v2"), SgemmConfig(32, 32, 128, 4, 2, 2, body="v2"),
    SgemmConfig(32, 32, 64, 4, 2, 2, body="v2"), SgemmConfig(16, 64, 32, 4, 2, 3, body="v2"),
    SgemmConfig(16, 32, 128, 2, 2, 2, body="v2"), SgemmConfig(32, 16, 128, 2, 2, 2, body="v2"),
)


# M <= SMALL_M (decode, batch 1 to 8): blocks of 8 rows, one row per thread row (BK so the A tile
# is a whole number of 16 byte chunks per thread), so N / 64 or N / 32
# blocks keep every SM busy where 32 x 64 blocks leave most of them idle (M 1, N 2048: 32 blocks on
# 70 SMs). The same validated kernel family, so the same ORDER_FMA bits as every other schedule.
SMALL_M = 8
AUTO_SMALL = (
    SgemmConfig(8, 32, 32, 1, 4, 3, body="v2"), SgemmConfig(8, 64, 64, 1, 4, 2, body="v2"),
    SgemmConfig(8, 128, 64, 1, 8, 2, body="v2"), SgemmConfig(8, 64, 32, 1, 8, 2, body="v2"),
    # 12-05 (L40S, 1500 MHz, graph timing): the M = 1 row of a 180 MB weight is memory bound; 256 K in
    # flight per block reads 0.999x cuBLAS's time (N 11008, K 4096) where the best tiled block read 0.949x
    SgemmConfig(8, 32, 256, 1, 4, 2, body="v2"), SgemmConfig(8, 32, 128, 1, 4, 3, body="v2"),
    # 12-05 (L40S, 1500 MHz, CUDA graph timing, M = 3, the MLP 1024-2048x3-1000 of the launch rows):
    # 16 column blocks of 2 per thread put 63 to 128 blocks on the 142 SMs where 32 columns left N = 1000
    # with 32; K 2048 N 2048 16.6 us against cuBLAS 21.0 (the 8 x 32 block 22.6), N 1000 15.2 against 13.5.
    # B stored [N, K] only (nn.Linear's weight): the v2 kn body reads B in groups of 4 columns (check()
    # refuses TN 2 there and the timing loop skips it)
    SgemmConfig(8, 16, 256, 1, 2, 2, body="v2"), SgemmConfig(8, 16, 512, 1, 2, 2, body="v2"),
)


def default_v2(M: int, N: int, sms: int, a_layout: str = "mk") -> SgemmConfig:
    """The untimed choice (TRUESTAR_TUNE=off, or a shape whose timing failed): 64 x 64 blocks of
    128 threads, 64 x 128 when there are blocks for four waves, 32 x 64 when 64 x 64 leaves SMs idle,
    8 x 32 for M <= SMALL_M with an A stored [M, K] (AUTO_SMALL[0], no register spill in either B layout)."""
    if M <= SMALL_M and a_layout == "mk":
        return AUTO_SMALL[0]
    tiles = -(-M // 64) * -(-N // 64)
    if tiles < sms:
        return SgemmConfig(32, 64, 32, 4, 4, 2, body="v2")
    if tiles >= 4 * sms and N >= 2048:
        return SgemmConfig(64, 128, 16, 8, 8, 2, body="v2")
    return SgemmConfig(64, 64, 16, 8, 4, 2, body="v2")


def autotune(run, M: int, N: int, K: int, b_layout: str, a_layout: str, epi: Epilogue, device: int,
             sms: int):
    """The fastest of AUTO on this call's operands (``run(cfg)`` launches one schedule into a
    scratch output): two samples of 3 launches each per schedule, CUDA events, the minimum. Kept
    per (M, N, K, layouts, epilogue) for the process. Timing picks a schedule only; the bits are the
    declared order's whatever it picks (with TRUESTAR_LUMEN_SPLIT_ALL_M a split product's schedules
    come in each form of ``_forms_timed``, so the winner's fold names the form too)."""
    import os
    import torch
    key = _tune_key(M, N, K, b_layout, a_layout, epi)
    if key in _tuned:
        return _tuned[key]
    best = (float("inf"), None)
    tuning = os.environ.get("TRUESTAR_TUNE", "auto").strip().lower() not in ("off", "0", "no", "false")
    auto = auto_list(M, N, K)
    # the schedules this shape times, and the disk key: the small M list is the one timed, so a winner
    # timed over an older AUTO_SMALL is not read back as this list's (it was keyed on AUTO alone)
    timed = (GemvConfig(M),) + AUTO_SMALL + AUTO if M <= SMALL_M else auto
    if _all_m_split(M, N, K, a_layout):     # each schedule in each split form: that list keys the winner
        timed = tuple(_timed_list(M, N, K, a_layout))
    disk = _autotune_path(key, device, timed) if tuning else None
    got = _autotune_load(disk)
    if got is not None:     # this shape's winner, timed by an earlier process (schedules only)
        _tuned[key] = got
        stats["autotunes_cached"] = stats.get("autotunes_cached", 0) + 1
        return got
    if tuning:
        timed = _timed_list(M, N, K, a_layout, b_layout, device)
        _prebuild(timed, "fma", b_layout, epi, device, a_layout)
        for cfg in timed:
            try:
                compile_gemm32(cfg, "fma", b_layout, epi, device=device, a_layout=a_layout)
                run(cfg)
                t = gpu_time(lambda: run(cfg))
            except LumenError:
                continue
            if t < best[0]:
                best = (t, cfg)
    cfg = best[1] or default_v2(M, N, sms, a_layout)
    stats["autotunes"] = stats.get("autotunes", 0) + 1
    _tuned[key] = cfg
    if best[1] is not None:
        _autotune_store(disk, cfg)
    return cfg


def _timed_list(M: int, N: int, K: int, a_layout: str, b_layout: Optional[str] = None,
                device: Optional[int] = None) -> list:
    """The schedules ``autotune`` times for this shape, in its order. With b_layout and device:
    without the schedules the timing loop could only skip (``_launchable``), so nothing builds them."""
    out = [c for c in ((GemvConfig(M),) + AUTO_SMALL + AUTO if M <= SMALL_M else auto_list(M, N, K))
           if not (a_layout == "km" and c.TM % 4)]
    if _all_m_split(M, N, K, a_layout):     # the split order at every M: each schedule in each form
        out = [replace(c, fold=f) for f in _forms_timed(M, N, a_layout) for c in out
               if isinstance(c, SgemmConfig) and not (f in ("reg", "loc") and SPLIT_KM % c.BK)]
    if b_layout is None or device is None:
        return out
    return [c for c in out if _launchable(c, b_layout, a_layout, device)]


# CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, per device (read once)
_SMEM_OPTIN_ATTR = 97
_smem_optin: Dict[int, int] = {}


def _launchable(cfg, b_layout: str, a_layout: str, device: int) -> bool:
    """False only for a schedule the timing loop is certain to skip: one SgemmConfig.check refuses
    for this B layout (generate raises TS1600 before any text exists), or one whose dynamic shared
    memory is above the device's opt-in limit per block (cuFuncSetAttribute refuses it after the
    schedule was generated, validated and assembled: TS1604). The loop skipped each of them before,
    so the timed set and the winner are the same; only the work of building them goes. On the L40S
    (99 KB) SgemmConfig(16, 32, 256, 2, 4, 2) of AUTO_MID needs 104.5 KB with B stored [K, N], and
    it was the most expensive schedule of its list to validate and assemble. True when the limit
    cannot be read (the loop decides, as before)."""
    if isinstance(cfg, GemvConfig):
        return True
    try:
        cfg.check(b_layout)
    except Unsupported:
        return False
    lim = _smem_optin.get(device)
    if lim is None:
        try:
            lim = _smem_optin[device] = driver.device_attr(_SMEM_OPTIN_ATTR, device)
        except Exception:  # noqa: BLE001 (no driver: the loop decides)
            return True
    return lim <= 0 or smem_bytes(cfg, b_layout, a_layout) <= lim


# torch.cuda._sleep before a timed burst: about 1.3 ms at 1500 MHz, longer than the host takes to issue
# a burst (3 launches of 10 to 40 us each), so the burst is queued before the GPU reaches it
HOLD_CYCLES = 2_000_000


def gpu_time(launch, reps: int = 3, samples: int = 2) -> float:
    """GPU milliseconds of ``reps`` back to back ``launch()`` calls, the minimum of ``samples``. The
    stream is held busy (torch.cuda._sleep) while the burst is issued, so the timing events see the
    launches queued and back to back: the host's cost per launch (the Python launch path, 10 to 30 us)
    is not in the number. Without the hold a memory bound small M kernel (13 to 40 us) timed the host,
    and the strict M = 3 decode shapes kept an 8 x 64 block at 0.48x cuBLAS where an 8 x 32 block with
    256 K in flight takes 0.6x of its time (L40S, 2026-12-05)."""
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(samples):
        torch.cuda._sleep(HOLD_CYCLES)
        e0.record()
        for _ in range(reps):
            launch()
        e1.record()
        e1.synchronize()
        best = min(best, e0.elapsed_time(e1))
    return best


def prefetch_tune(a, b, b_layout: str = "kn", precision: str = "strict", bias=None, residual=None,
                  relu: bool = False, gelu: bool = False) -> bool:
    """The dry run before a program's first call (kernel/compiler.py, CompiledKernel.prefetch):
    where ``matmul`` on operands like these (meta tensors are fine) would time its schedules
    (``autotune``: strict float32, no winner in this process or on disk), start validating and
    assembling them now in the prebuild workers, without waiting, so the prebuilds of every GEMM of
    the program overlap each other and the Triton compiles. ``autotune``'s own prebuild then waits
    for that one. Nothing is launched or timed and no choice is made here: True when started."""
    import os
    if prebuild_mode() != "procs" or os.name == "nt" or not gemm.disk_cache_on() or gemm.ptxas() is None:
        return False
    if os.environ.get("TRUESTAR_TUNE", "auto").strip().lower() in ("off", "0", "no", "false"):
        return False
    try:
        kind, a_layout, _, M, N, K, dev = _operands(a, b, b_layout, precision, bias, residual, None,
                                                     pointers=False)
    except (Unsupported, ValueError):
        return False
    if kind != "fma" or M == 0 or N == 0 or K == 0 or split_count(M, N, K, a_layout) > 1:
        return False
    epi = Epilogue(bias is not None, residual is not None, bool(relu), bool(gelu))
    key = _tune_key(M, N, K, b_layout, a_layout, epi)
    if key in _tuned:
        return False
    import torch
    if dev is not None and dev.type == "cuda" and dev.index is not None:
        di = dev.index
    else:                       # meta operands: the current device
        di = torch.cuda.current_device() if torch.cuda.is_available() else 0
    if _autotune_load(_autotune_path(key, di, auto_list(M, N, K))) is not None:
        return False
    arch = driver.arch(di)
    cfgs = _timed_list(M, N, K, a_layout, b_layout, di)
    pa = gemm.ptxas()
    todo = [c for c in cfgs if (c, "fma", b_layout, epi, arch, di, pa, True, a_layout, 0) not in _cache]
    if len(todo) < 2:
        return False
    started = _prebuild_async(todo, "fma", b_layout, epi, arch, a_layout)
    if started and ahead_enabled():
        def like(t):
            return None if t is None else (tuple(t.shape), tuple(t.stride()))
        with _ahead_lock:
            if key not in _ahead:
                _ahead[key] = (_inflight_key(todo, "fma", b_layout, epi, arch, a_layout), di, like(a), like(b),
                               b_layout, like(bias), like(residual), bool(relu), bool(gelu))
    return started


def _cpus() -> int:
    from ..kernel.tune import usable_cpus
    return usable_cpus()


# GEMMs the dry run started prebuilds for and no call has timed yet: autotune key -> (prebuild key,
# device, operand shapes and strides, layout, epilogue). tune_ahead times them while the calling
# thread would only wait.
_ahead: Dict[tuple, tuple] = {}
_ahead_lock = threading.Lock()
ahead_stats = {"timed": 0, "failed": 0}
AHEAD_MAX_BYTES = 64 << 20      # the stand in operands of one GEMM timed ahead, at most


TUNE_AHEAD = True


def ahead_enabled() -> bool:
    """TUNE_AHEAD False: each GEMM times its schedules at its own first call only."""
    return bool(TUNE_AHEAD)


def tune_ahead(busy, wait=None) -> None:
    """While ``busy()`` (the calling thread waits for a Triton compile of the first call), time the
    schedules of GEMMs later in the program whose prebuild is over (``autotune``, keyed as their
    own call keys it), so their first calls find the winner. A GEMM's cold first call timed its
    schedules after the kernels before it ran: encoder cold first result, L40S, 2026-12-06, its 3
    GEMMs after the attention kernel timed for 0.15 s after that kernel's compile, while the calling
    thread had waited 0.9 s for it with the GPU idle.

    The timing runs on zero filled operands of the call's shapes and strides: a float32 FMA
    schedule's time does not depend on the values (no data dependent path in the kernel), and
    every schedule gives the same bits (the declared order), so the winner is chosen as before and
    no result changes. Only GEMMs whose prebuild is over are timed, so this never builds a
    schedule on the calling thread; one GEMM at a time, checking ``busy()`` before each. ``wait(s)``
    (True to look again): waits up to s seconds for the compile while no prebuild is over yet."""
    import torch
    while busy():
        with _ahead_lock:
            pick = None
            for key, rec in list(_ahead.items()):
                if key in _tuned:
                    del _ahead[key]
                    continue
                ev = _inflight.get(rec[0])
                if ev is not None and ev.is_set():
                    pick = key, _ahead.pop(key)
                    break
        if pick is None:
            if not _ahead or wait is None or not wait(0.01):     # none ready yet: look again shortly
                return
            continue
        key, (_, di, a_s, b_s, b_layout, bias_s, res_s, relu, gelu) = pick
        span = sum(1 + sum((n - 1) * abs(st) for n, st in zip(*s)) for s in (a_s, b_s, bias_s, res_s) if s is not None)
        if (span + 2 * key[1] * key[2]) * 4 > AHEAD_MAX_BYTES:    # stand ins, matmul's output and scratch
            continue
        if torch.cuda.is_current_stream_capturing():    # nothing into a graph being captured
            return
        try:
            dev = torch.device("cuda", di)

            def zeros(s):
                return None if s is None else torch.empty_strided(s[0], s[1], dtype=torch.float32, device=dev).zero_()
            a0, b0, bias0, res0 = zeros(a_s), zeros(b_s), zeros(bias_s), zeros(res_s)
            with torch.cuda.device(dev):
                matmul(a0, b0, b_layout, "strict", bias0, res0, relu, gelu=gelu)
            ahead_stats["timed" if key in _tuned else "failed"] += 1
        except Exception as e:  # noqa: BLE001 (the GEMM's own first call times it, as before)
            ahead_stats["failed"] += 1
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                return


# prebuilds the dry run started: (kind, b_layout, epi, arch, a_layout, cache dir, schedules) -> done
_inflight: Dict[tuple, threading.Event] = {}
_inflight_lock = threading.Lock()
_queue = None


def _inflight_key(cfgs, kind, b_layout, epi, arch, a_layout) -> tuple:
    from ..kernel.compiler import cache_dir
    return (kind, b_layout, epi, arch, a_layout, str(cache_dir()), tuple(cfgs))


def _prebuild_async(todo, kind, b_layout, epi, arch, a_layout) -> bool:
    """Queue one prebuild for the background thread (first queued, first built)."""
    import os
    import queue
    global _queue
    k = _inflight_key(todo, kind, b_layout, epi, arch, a_layout)
    with _inflight_lock:
        if k in _inflight:
            return True
        ev = _inflight[k] = threading.Event()
        if _queue is None:
            _queue = queue.Queue()
            threading.Thread(target=_prebuild_loop, args=(_queue,), daemon=True,
                             name="truestar-lumen-prebuild").start()
    _queue.put((k, ev, todo, kind, b_layout, epi, arch, a_layout, os.environ.get("TRUESTAR_CACHE_DIR")))
    return True


def _prebuild_loop(q) -> None:
    """The queued prebuilds, in one stream through the worker pool: a worker that finds nothing
    left of the current prebuild takes the next queued one's schedules, so no worker idles while
    the last schedules of a prebuild finish. Each prebuild's event is set once all of its own
    schedules are over (its autotune can start timing while later ones still build)."""
    import os
    import queue
    while True:
        first = q.get()
        evs, left, owner = [first[1]], [], []

        def jobs_of(item, new: bool):
            k, ev, todo, kind, b_layout, epi, arch, a_layout, _ = item
            if new:
                evs.append(ev)
            j = len(left)
            left.append(len(todo))
            out = _payloads(todo, kind, b_layout, epi, arch, a_layout, cache=k[5])
            owner.extend([j] * len(out))
            if not out:
                ev.set()
            return out

        def more():
            try:
                item = q.get_nowait()
            except queue.Empty:
                return None
            return jobs_of(item, True)

        def done(i):
            j = owner[i]
            left[j] -= 1
            if left[j] == 0:
                evs[j].set()
        try:
            n = max(2, min(len(first[2]), _cpus() - 1, 8))
            _pool_run(jobs_of(first, False), n, more=more, done=done)
        except Exception:  # noqa: BLE001 (autotune's own prebuild builds what is missing)
            pass
        finally:
            for ev in evs:
                ev.set()


def _prebuild(cfgs, kind: str, b_layout: str, epi: Epilogue, device: int, a_layout: str) -> None:
    """Generate, validate and assemble the schedules ``autotune`` will time, in a thread pool, into
    the disk cache (gemm.validated, gemm.assemble), so the timing loop's compile_gemm32 calls only
    load modules. ptxas runs in a subprocess and the validator mostly in NumPy, so the schedules
    build side by side (11 one after the other: about 2.4 s per GEMM shape, an estimate from a profile, UNMEASURED as a bench). The same
    functions run on the same text: a failing schedule fails again in the loop and is skipped there.
    Nothing happens with the disk cache off or without the pinned ptxas."""
    if not gemm.disk_cache_on() or gemm.ptxas() is None:
        return
    import os
    from concurrent.futures import ThreadPoolExecutor
    arch = driver.arch(device)
    todo = [c for c in cfgs if (c, kind, b_layout, epi, arch, device, gemm.ptxas(), True, a_layout, 0) not in _cache]
    if len(todo) < 2:
        return
    ev = _inflight.get(_inflight_key(todo, kind, b_layout, epi, arch, a_layout))
    if ev is not None:          # the dry run started this one (prefetch_tune): wait, never twice
        ev.wait(600)
        return

    n = max(1, min(len(todo), _cpus() - 1, 8))
    if prebuild_mode() == "procs" and n > 1 and os.name != "nt" and _prebuild_procs(todo, kind, b_layout, epi, arch, a_layout, n):
        return

    def one(cfg):
        _prebuild_one(cfg, kind, b_layout, epi, arch, device, a_layout)
    with ThreadPoolExecutor(n, thread_name_prefix="truestar-lumen") as ex:
        list(ex.map(one, todo))


def _prebuild_one(cfg, kind, b_layout, epi, arch, device, a_layout) -> None:
    try:
        compile_gemm32(cfg, kind, b_layout, epi, arch=arch, device=device, a_layout=a_layout, load=False)
        gemm.assemble(generate(cfg, kind, b_layout, epi, arch, a_layout, 0), arch)
    except Exception:   # noqa: BLE001 (the timing loop compiles it again and skips it)
        pass


def prebuild_mode() -> str:
    """How ``_prebuild`` runs the schedules side by side: "procs" (the default: worker processes,
    each validating and assembling some schedules into the disk cache) or "threads"
    (TRUESTAR_LUMEN_PREBUILD=threads, one process). The validator is Python over small NumPy arrays
    and holds the GIL: 11 schedules in 7 threads took 2.6 to 3.6 s, one after the other 3.7 s
    (encoder cold first result, L40S, 2026-12-05, a profile, not a bench)."""
    import os
    v = os.environ.get("TRUESTAR_LUMEN_PREBUILD", "procs").strip().lower()
    return "threads" if v in ("threads", "thread", "0", "off") else "procs"


# the last process prebuild (tests read it): live workers, schedules handed out, schedules a worker
# could not finish (a crash or a timeout: built in the calling process instead)
prebuild_stats: Dict[str, int] = {"procs": 0, "schedules": 0, "worker_failures": 0, "started": 0}


class _Pool:
    """Prebuild worker processes (``_prebuild_child``), started at the first prebuild of a process
    and kept for the next ones: a worker pays its Python and NumPy start and the validator's first
    call once (0.2 s and about 0.3 s), not once per GEMM epilogue and layout. Each job is one
    schedule, sent to whichever worker is free. The workers hold no CUDA context; they exit when
    their stdin closes (this process exiting, killed included) and are closed at exit."""

    def __init__(self, n: int):
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        # one BLAS thread: the validator does integer work on small arrays and calls no BLAS, and
        # NumPy's OpenBLAS starting a thread per CPU in each worker cost 0.7 s of CPU per worker
        # (0.81 s user against 0.11 s for the import, 8 CPUs, 2026-12-06), on the cold first
        # result's critical path while the workers compete for the CPU
        env = dict(os.environ, TRUESTAR_LUMEN_PREBUILD="threads", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        self.procs = []
        for _ in range(n):
            try:
                p = subprocess.Popen([sys.executable, "-c", "from truestar.lumen.gemm_f32 import _prebuild_child; "
                                      "_prebuild_child()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env, bufsize=0)
            except OSError:
                break
            self.procs.append(p)
            prebuild_stats["started"] += 1

    def run(self, jobs, timeout: float = 600.0, more=None, done=None) -> int:
        """Run every job; returns how many no worker finished (a worker that fails is dropped).
        more(): called when a worker is free and no job is left, returns further jobs (or nothing),
        so a later prebuild's schedules fill the workers this one leaves idle. done(i): job i (in
        the order given, then as more() added them) is over, finished or not."""
        import pickle
        import selectors
        import struct
        import time
        todo, failed, busy = list(enumerate(jobs)), 0, {}
        count = [len(todo)]
        sel = selectors.DefaultSelector()

        def over(i) -> None:
            if done is not None:
                done(i)

        def feed(p) -> None:        # the next job to the free worker p
            if not todo and more is not None and p in self.procs:
                extra = list(more() or ())
                todo.extend(enumerate(extra, count[0]))
                count[0] += len(extra)
            while todo and p in self.procs:
                data = pickle.dumps(todo[0][1])
                try:
                    p.stdin.write(struct.pack("<I", len(data)) + data)
                    p.stdin.flush()
                except OSError:
                    self._drop(p)
                    return
                busy[p] = todo.pop(0)[0]
                sel.register(p.stdout, selectors.EVENT_READ, p)
                return
        try:
            for p in list(self.procs):
                feed(p)
            deadline = time.monotonic() + timeout
            while busy:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                for key, _ in sel.select(left):
                    p = key.data
                    sel.unregister(p.stdout)
                    i = busy.pop(p)
                    if p.stdout.read(1) == b"\x01":
                        over(i)
                        feed(p)
                    else:                   # the worker died: its schedule is built here
                        failed += 1
                        over(i)
                        self._drop(p)
                        for q in self.procs:        # idle workers take what is left
                            if q not in busy:
                                feed(q)
            for p in list(busy):            # past the deadline: these workers are stopped
                failed += 1
                over(busy.pop(p))
                self._drop(p)
            failed += len(todo)
            for i, _ in todo:
                over(i)
        finally:
            sel.close()
        return failed

    def _drop(self, p) -> None:
        if p in self.procs:
            self.procs.remove(p)
        try:
            p.kill()
        except OSError:
            pass
        p.wait()

    def close(self) -> None:
        for p in self.procs:
            try:
                p.stdin.close()
            except OSError:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()
                p.wait()
        self.procs = []


_pool: Optional[_Pool] = None
_pool_lock = threading.Lock()


def close_prebuild_pool() -> None:
    """Stop the prebuild workers (at exit; tests)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


def _prebuild_procs(todo, kind, b_layout, epi, arch, a_layout, n, cache=None) -> bool:
    """Validate and assemble ``todo`` in the prebuild workers (``_Pool``: no torch, no CUDA: the
    generator, the validators and ptxas only), which write their passes and cubins into this
    process's disk cache (gemm.validated, gemm.assemble). The timing loop reads them back under the
    same keys: the same validator source on the same PTX text, the same proof. A schedule no worker
    finished is generated, validated and assembled here as before. False: no worker could start
    (the threads run instead)."""
    return _pool_run(_payloads(todo, kind, b_layout, epi, arch, a_layout, cache), n)


def _payloads(todo, kind, b_layout, epi, arch, a_layout, cache=None) -> list:
    """The worker jobs of one prebuild, the largest tiles first (their validation and ptxas take
    longest)."""
    from ..kernel.compiler import cache_dir
    pa = gemm.ptxas()
    d = cache or str(cache_dir())
    order = sorted(todo, key=lambda c: -(getattr(c, "BM", 1) * getattr(c, "BN", 1) * getattr(c, "BK", 1)))
    return [(d, pa, c, kind, b_layout, epi, arch, a_layout) for c in order]


def start_prebuild_pool() -> None:
    """Start the prebuild workers now, while the program still compiles (kernel/compiler.py, at
    the first kernel a library slot can take), so their start (a Python process importing the
    generator and NumPy each) overlaps the compile instead of the first call's first prebuild: mlp
    cold first result on the 8 vCPU L40S box, 2026-12-06. The same pool _pool_run starts: the same
    size, the same workers, the same jobs later; nothing when the prebuild would not use them."""
    import atexit
    import os
    global _pool
    if prebuild_mode() != "procs" or os.name == "nt" or not gemm.disk_cache_on() or gemm.ptxas() is None:
        return
    with _pool_lock:
        if _pool is None:
            atexit.register(close_prebuild_pool)
            _pool = _Pool(min((os.cpu_count() or 2) - 1, 8))


def _pool_run(jobs, n, more=None, done=None) -> bool:
    """Run worker jobs in the process's pool (started here the first time). False: no worker
    could start."""
    import atexit
    import os
    global _pool
    with _pool_lock:
        if _pool is None or not _pool.procs:
            if _pool is None:
                atexit.register(close_prebuild_pool)
            _pool = _Pool(max(n, min(_cpus() - 1, 8)))
        if not _pool.procs:
            return False
        handed = [len(jobs)]

        def more_():
            extra = more() if more is not None else None
            handed[0] += len(extra or ())
            return extra
        failed = _pool.run(jobs, more=more_ if more is not None else None, done=done)
        prebuild_stats.update(procs=len(_pool.procs), schedules=handed[0])
        prebuild_stats["worker_failures"] += failed
    return True


# The prebuild workers run below the calling process's priority (nice 10, ptxas included): a
# prebuild overlaps the Triton compiles the first call waits for and the calling process's own
# work, and whichever schedules finish later only delay their own GEMM's timing. Cold first
# result, 3 rounds, L40S, 8 CPUs, 2026-12-06: encoder 3.73 -> 3.56 s, decode 4.79 -> 4.51 s
# (nice 5, 10 and 19 the same within 0.01 s), mlp 2.69 -> 2.74 s, resnet18 9.28 -> 9.22 s.
PREBUILD_NICE = 10


def _prebuild_child() -> None:
    """A prebuild worker (``_Pool``): length prefixed pickled jobs on stdin, one byte back per job
    done (a schedule the validator or ptxas refuses is done too: the timing loop skips it)."""
    import os
    import pickle
    import struct
    import sys
    try:
        os.nice(PREBUILD_NICE)
    except (AttributeError, OSError):    # no nice (Windows): the normal priority
        pass
    inp = sys.stdin.buffer
    out = os.fdopen(os.dup(1), "wb", 0)     # the reply channel; anything printed goes to stderr
    os.dup2(2, 1)
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        d, pa, cfg, kind, b_layout, epi, arch, a_layout = pickle.loads(inp.read(struct.unpack("<I", head)[0]))
        os.environ["TRUESTAR_CACHE_DIR"] = d
        gemm._PTXAS = pa if pa is not None else ("", "")
        _cache.clear()          # nothing from another cache directory stands for this one
        _prebuild_one(cfg, kind, b_layout, epi, arch, 0, a_layout)
        out.write(b"\x01")


def _autotune_path(key, device, auto=AUTO):
    """Where the winner of ``autotune`` for ``key`` is kept across processes (the tune directory of
    the kernel cache), keyed on the shape, the layouts, the epilogue, the GPU's name, the candidate
    list and the pinned ptxas; None when the disk cache is off or the GPU cannot be named."""
    if not gemm.disk_cache_on():
        return None
    import json
    try:
        import torch
        from ..kernel.tune import tune_dir
        name = torch.cuda.get_device_name(device)
        text = json.dumps([list(map(str, key)), name, [repr(c) for c in auto], list(gemm.ptxas() or ())])
        return tune_dir() / f"lumen32_{hashlib.sha256(text.encode()).hexdigest()[:32]}.json"
    except Exception:  # noqa: BLE001 (no name, no cache: the timing runs)
        return None


def _autotune_load(path):
    if path is None:
        return None
    import json
    try:
        with open(path) as f:
            r = json.load(f).get("config")
    except (OSError, ValueError, AttributeError):
        return None
    # only a schedule of the current candidate lists is accepted; the big square schedules only
    # while BIG_SQUARE is on. AUTO_MID too: without it a 9 to 128 row shape's winner (the A1 mlp's
    # M = 64) was never read back, so every warm process timed its GEMMs again (0.27 s, L40S, 12-10)
    # and could pick another schedule (another binary: no check receipt reuse)
    big = AUTO_BIG if BIG_SQUARE else ()
    for c in AUTO + big + AUTO_MID + AUTO_SMALL + tuple(GemvConfig(m) for m in range(1, SMALL_M + 1)):
        if repr(c) == r:
            return c
        if isinstance(c, SgemmConfig):          # a split product's winner names its form (fold)
            for f in FOLDS[1:]:
                if repr(replace(c, fold=f)) == r:
                    return replace(c, fold=f)
    return None


def _autotune_store(path, cfg) -> None:
    if path is None:
        return
    import json
    try:
        gemm._write_atomic(path, json.dumps({"config": repr(cfg)}).encode())
    except OSError:
        pass


# The untimed schedules a call falls back to, in order, when the chosen one does not assemble on this
# chip (TS1605: ptxas 12.9.86 spills SgemmConfig(64, 64, 16, 8, 4, 2, v2), default_v2's mid size
# choice, for an nk B on sm_89 with every epilogue, so an untimed call there raised instead of
# computing, 12-04). Schedules only: every one gives the declared order's bits.
FALLBACK = {"fma": (SgemmConfig(64, 128, 16, 8, 8, 2, body="v2"), SgemmConfig(32, 64, 32, 4, 4, 2, body="v2"),
                    SgemmConfig(64, 64, 16, 4, 4, 2, body="v2")),
            "tf32": (GemmConfig(64, 128, 16, 2, 2, 4), GemmConfig(64, 64, 16, 2, 2, 4))}


def buildable(cfg, kind: str, b_layout: str, epi: Epilogue, device: int, a_layout: str = "mk", S: int = 1,
              validate: bool = True, rchunk: int = 0):
    """cfg, or the first schedule of FALLBACK[kind] this chip's ptxas assembles when cfg does not
    (TS1605). Any other outcome returns cfg unchanged, so its own launch path refuses or runs it as
    before (an sm_75 GPU, an unsupported layout); a TS1605 of every fallback leaves cfg too."""
    fold = getattr(cfg, "fold", "")
    for i, c in enumerate((cfg,) + FALLBACK[kind]):
        if i and fold and isinstance(c, SgemmConfig):
            c = replace(c, fold=fold)         # a fallback computes the same split form
        if isinstance(c, GemvConfig) or (a_layout == "km" and not (getattr(c, "body", "") == "v2" and c.TM % 4 == 0)):
            if i == 0:
                return cfg
            continue
        try:
            compile_gemm32(c, kind, b_layout, PLAIN if S > 1 else epi, device=device, validate=validate,
                           a_layout=a_layout, split=SPLIT_KM if S > 1 else 0, rchunk=0 if S > 1 else rchunk)
            return c
        except LumenError as e:
            if "TS1605" not in str(e):
                return cfg
    return cfg


def pick_config(kind: str, M: int, N: int, K: int, sms: int = 58, b_layout: str = "kn",
                a_layout: str = "mk"):
    """The config for a GEMM shape: a tuned one when known, else a default chosen from the block count
    against the SM count.

    Args:
        kind: ``"fma"`` or ``"tf32"``.
        M: rows.
        N: columns.
        K: the summed length.
        sms: the SM count of the GPU.
        b_layout: the layout of B.
        a_layout: the layout of A.

    Returns:
        The config.
    """
    t = _tuned.get((kind, M, N, K))
    if t is not None and (a_layout == "mk" or getattr(t, "body", "") == "v2" and t.TM % 4 == 0):
        return t
    if kind == "fma":
        return default_v2(M, N, sms, a_layout)
    C = SCONFIGS if kind == "fma" else TCONFIGS
    if M <= 16:
        return C["decode"]
    if -(-M // 256) * -(-N // 128) >= 4 * sms:
        return C["huge"]
    if -(-M // 128) * -(-N // 128) >= 2 * sms:
        return C["large"]
    if -(-M // 64) * -(-N // 128) >= sms:
        return C["mid"]
    return C["small"]


def _check_operand(t, name: str, pointers: bool = True):
    if t.dim() != 2:
        raise Unsupported("TS1600", f"{name}: 2D tensors only (got {t.dim()}D)")
    if t.numel() == 0:                     # nothing is read: no layout requirement
        return
    refuse_over_i32(t, name)               # element offsets are 32 bit in the PTX
    if t.shape[1] > 1 and t.stride(1) != 1:
        raise Unsupported("TS1600", f"{name}: the last axis must be contiguous")
    if (t.shape[0] > 1 and t.stride(0) % 4) or (pointers and t.data_ptr() % 16):
        raise Unsupported("TS1600", f"{name}: row stride must be a multiple of 4 elements and the "
                                    f"base 16 byte aligned")


def _operands(a, b, b_layout, precision, bias, residual, out, pointers: bool = True):
    """The checks of ``matmul`` on its operands (TS1600 where Lumen does not take them): (kind,
    a_layout, a_mat, M, N, K, dev). ``bind`` runs the same checks once per signature.
    ``pointers=False``: the checks of shapes, strides and dtypes only (no device, no base address),
    so meta tensors are fine (``takes``)."""
    import torch
    if precision not in PRECISIONS:
        raise ValueError(f"[TS023] precision {precision!r} (strict or tf32)")
    kind = PRECISIONS[precision]
    for t, name in ((a, "a"), (b, "b"), (bias, "bias"), (residual, "residual"), (out, "out")):
        if t is not None and t.dtype != torch.float32:
            raise Unsupported("TS1600", f"{name}: float32 only (got {t.dtype})")
        if pointers and t is not None and t.device != a.device:
            raise Unsupported("TS1600", f"{name}: on {t.device}, a is on {a.device}")
    if pointers and a.device.type != "cuda":
        raise Unsupported("TS1600", "Lumen GEMM runs on CUDA devices")
    a_layout, a_mat = "mk", a
    if a.dim() == 2 and a.numel() and a.shape[1] > 1 and a.stride(1) != 1 and \
            (a.shape[0] == 1 or a.stride(0) == 1) and kind == "fma":
        a_layout, a_mat = "km", a.t()      # A stored [K, M] (a transposed view): unit m stride
        if a.shape[0] % 4:
            raise Unsupported("TS1600", f"an A stored [K, M] needs M a multiple of 4 (got M={a.shape[0]})")
    _check_operand(a_mat, "a", pointers)
    _check_operand(b, "b", pointers)
    M, K = a.shape
    if b_layout == "kn":
        K2, N = b.shape
    elif b_layout == "nk":
        N, K2 = b.shape
    else:
        raise Unsupported("TS1600", f"b_layout {b_layout!r} (kn or nk)")
    if K != K2:
        raise ValueError(f"[TS023] inner sizes differ: {K} and {K2}")
    if K % 4 or N % 4:
        raise Unsupported("TS1600", f"K and N must be multiples of 4 (got K={K}, N={N})")
    if M * N > I32_MAX:                    # the combine indexes M x N outputs in 32 bit
        raise Unsupported("TS1600", f"{M} x {N} outputs do not fit 32 bit offsets")
    dev = a.device
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != N
                             or (N > 1 and bias.stride(0) != 1) or (pointers and bias.data_ptr() % 4)):
        raise Unsupported("TS1600", f"bias must be a contiguous [{N}] vector")
    for t, name in ((residual, "residual"), (out, "out")):
        if t is not None and (tuple(t.shape) != (M, N) or (N > 1 and t.stride(1) != 1)
                              or (pointers and t.data_ptr() % 4)):
            raise Unsupported("TS1600", f"{name} must be [{M}, {N}] with a contiguous last axis")
        if t is not None:
            refuse_over_i32(t, name)
    return kind, a_layout, a_mat, M, N, K, dev


def takes(a, b, b_layout: str = "kn", precision: str = "strict", bias=None, residual=None,
          out=None, gelu: bool = False) -> bool:
    """True when ``matmul`` takes operands of these shapes, strides and dtypes wherever they sit
    in memory: ``matmul``'s own operand checks (``_operands``) without the device and base address
    ones. Meta tensors are fine. The contraction library route of the default mode is this rule
    (kernel/library.py ``covers``), never a timing."""
    try:
        _, _, _, M, N, K, _ = _operands(a, b, b_layout, precision, bias, residual, out, pointers=False)
    except Unsupported:
        return False
    return not (K == 0 and gelu and M and N)


# The launch of a signature that passed every check of ``matmul`` before, with its schedule named
# (gemm._launches has the measurement): keyed on the dtype, device, shape and strides of every
# tensor argument, the layout, the precision, the epilogue flags and the schedule. The pointer checks
# (operands 16 byte aligned, bias, residual and out 4 byte aligned) run on every call; a miss or a
# failed check takes the full path. The split order (an A stored [K, M]) is never kept here.
_launches: Dict[tuple, tuple] = {}
_LAUNCHES_MAX = 4096


def _tsig(t):
    return None if t is None else (t.dtype, t.device, t.shape, t.stride())


def matmul(a, b, b_layout: str = "kn", precision: str = "strict", bias=None, residual=None,
           relu: bool = False, config=None, out=None, validate: bool = True, gelu: bool = False,
           workspace=None):
    """C = epilogue(A @ B) on CUDA float32 tensors (b_layout kn: b [K, N]; nk: b [N, K], A @
    B.T). precision "strict": IEEE float32 in ORDER_FMA; "tf32": tensor cores in ORDER_TF32,
    only when named. bias [N], residual [M, N] and relu make the declared Epilogue. workspace: a
    float32 buffer of at least ``split_workspace_elems(M, N, K, a_layout)`` elements for the
    split partials (else they are allocated here)."""
    import torch
    sig = None
    if config is not None and workspace is None:
        sig = (_tsig(a), _tsig(b), _tsig(bias), _tsig(residual), _tsig(out), b_layout, precision,
               bool(relu), bool(gelu), config, validate, split_small_m_on(), split_all_m_on())
        hit = _launches.get(sig)
        if hit is not None:
            k, grid, threads, smem, M, N, K, lda, ldb, ldr, di = hit
            if out is None:
                out = torch.empty((M, N), dtype=torch.float32, device=a.device)
            pa, pb, pc = a.data_ptr(), b.data_ptr(), out.data_ptr()
            pbias = bias.data_ptr() if bias is not None else 0
            pres = residual.data_ptr() if residual is not None else 0
            if not (pa % 16 or pb % 16 or pc % 4 or pbias % 4 or pres % 4):
                driver.ensure_context(di)
                k.launcher((grid, 1, 1), (threads, 1, 1), [pa, pb, pc, M, N, K, lda, ldb, out.stride(0), pbias,
                                                           pres, ldr],
                           torch._C._cuda_getCurrentRawStream(di), smem=k.smem)
                stats["launches"] += 1
                return out
    kind, a_layout, a_mat, M, N, K, dev = _operands(a, b, b_layout, precision, bias, residual, out)
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32, device=dev)
    if M == 0 or N == 0:
        return out
    if K == 0:                             # acc = +0.0 everywhere: the epilogue alone, no launch
        if gelu:
            raise Unsupported("TS1600", "K = 0 with the GELU epilogue")
        if residual is not None and residual.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
            residual = residual.clone()    # the output may be the residual (memory planner, in place)
        out.zero_()
        if bias is not None:
            out.add_(bias)
        if residual is not None:
            out.add_(residual)
        if relu:
            out.copy_(torch.where(out <= 0, torch.zeros_like(out), out))
        return out
    epi = Epilogue(bias is not None, residual is not None, bool(relu), bool(gelu))
    di = dev.index or 0
    driver.ensure_context(di)

    Sk = split_count(M, N, K, a_layout, kind)          # chunks of the declared order
    stream = torch._C._cuda_getCurrentRawStream(di)

    def launch(cfg, dst):
        form = split_form(cfg, M, N, K, a_layout, kind)
        if isinstance(cfg, GemvConfig) and (cfg.MR != M or form):
            raise Unsupported("TS1600", f"{cfg} computes exactly {cfg.MR} rows of an unsplit product (M = {M})")
        if form != "par":
            # one kernel: the plain chain, or the split order summed inside it (fold reg or loc)
            k = compile_gemm32(cfg, kind, b_layout, epi, device=di, validate=validate, a_layout=a_layout,
                               rchunk=SPLIT_KM if form else 0)
            k.launcher((k.grid(M, N), 1, 1), (cfg.threads, 1, 1),
                       [a.data_ptr(), b.data_ptr(), dst.data_ptr(), M, N, K, a_mat.stride(0), b.stride(0),
                        dst.stride(0), bias.data_ptr() if bias is not None else 0,
                        residual.data_ptr() if residual is not None else 0,
                        residual.stride(0) if residual is not None else 0],
                       stream, smem=k.smem)
            return
        # the split order: Sk chunk partials into a workspace [Sk][M][N], then the left to right combine
        k = compile_gemm32(cfg, kind, b_layout, PLAIN, device=di, validate=validate, a_layout=a_layout,
                           split=SPLIT_KM)
        if workspace is not None and dst is out:
            if workspace.numel() < Sk * M * N or workspace.dtype != torch.float32:
                raise Unsupported("TS1600", f"workspace of {workspace.numel()} elements, the split needs {Sk * M * N}")
            ws = workspace.view(-1)[:Sk * M * N]
        else:
            ws = torch.empty((Sk, M, N), dtype=torch.float32, device=dev)
        k.launcher((k.grid(M, N), Sk, 1), (cfg.threads, 1, 1),
                   [a.data_ptr(), b.data_ptr(), ws.data_ptr(), M, N, K, a_mat.stride(0), b.stride(0), N,
                    0, 0, 0], stream, smem=k.smem)
        _, _, comb = _combine_kernel(epi, di)
        comb((-(-(M * N) // 256), 1, 1), (256, 1, 1),
             [ws.data_ptr(), dst.data_ptr(), M, N, Sk, dst.stride(0),
              bias.data_ptr() if bias is not None else 0, residual.data_ptr() if residual is not None else 0,
              residual.stride(0) if residual is not None else 0], stream)
    cfg = config
    if cfg is None and kind == "fma":
        cfg = _tuned.get(_tune_key(M, N, K, b_layout, a_layout, epi))
        if cfg is not None:
            pass                         # timed before: no scratch, nothing allocated but the call's own
        elif torch.cuda.is_current_stream_capturing():
            cfg = default_v2(M, N, driver.sm_count(di), a_layout)
        else:
            try:
                scratch = torch.empty((M, N), dtype=torch.float32, device=dev)   # out may be the residual
            except torch.cuda.OutOfMemoryError:
                # no room for the timing scratch: the untimed schedule (every schedule gives the same
                # bits), not kept, so a later call with room times it
                torch.cuda.empty_cache()
                scratch = None
                cfg = default_v2(M, N, driver.sm_count(di), a_layout)
            if scratch is not None:
                cfg = autotune(lambda c: launch(c, scratch), M, N, K, b_layout, a_layout, epi, di,
                               driver.sm_count(di))
    elif cfg is None:
        cfg = pick_config(kind, M, N, K, driver.sm_count(di), b_layout, a_layout)
    cfg = with_form(cfg, M, N, K, a_layout, kind)
    form = split_form(cfg, M, N, K, a_layout, kind)
    if config is None:
        cfg = buildable(cfg, kind, b_layout, epi, di, a_layout, Sk if form == "par" else 1, validate,
                        SPLIT_KM if form in ("reg", "loc") else 0)
    launch(cfg, out)
    stats["launches"] += 1
    if sig is not None and not form and len(_launches) < _LAUNCHES_MAX:
        k = compile_gemm32(cfg, kind, b_layout, epi, device=di, validate=validate, a_layout=a_layout)
        _launches[sig] = (k, k.grid(M, N), cfg.threads, k.smem, M, N, K, a_mat.stride(0), b.stride(0),
                          residual.stride(0) if residual is not None else 0, di)
    return out


# ====================================================================== CPU spec

def tf32_rz(x):
    """float32 values with the low 13 fraction bits dropped: what a TF32 MMA reads."""
    import numpy as np
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFFE000)
    return bits.view(np.float32)


def _f32(h: str):
    import numpy as np
    return np.array([int(h[2:], 16)], dtype=np.uint32).view(np.float32)[0]


def fma32(a, b, c):
    """IEEE float32 fma(a, b, c), round to nearest even, exact: the product of two float32 values
    is exact in float64, the sum is formed in float64 rounded to odd (TwoSum gives the exact
    remainder), and rounding that to float32 is then correct (53 >= 24 + 2 bits)."""
    import numpy as np
    a = np.asarray(a, np.float32).astype(np.float64)
    b = np.asarray(b, np.float32).astype(np.float64)
    c = np.asarray(c, np.float32).astype(np.float64)
    with np.errstate(all="ignore"):
        p = a * b
        s = p + c
        bp = s - c
        err = (p - bp) + (c - (s - bp))           # TwoSum: p + c = s + err exactly
        fin = np.isfinite(s) & np.isfinite(err)
        bits = s.view(np.int64)
        fix = fin & (err != 0) & ((bits & 1) == 0)
        s = np.where(fix, np.nextafter(s, np.where(err > 0, np.inf, -np.inf)), s)
        return s.astype(np.float32)


def gelu_tanh_spec(x):
    """CPU replay of GELU_TANH, operation by operation (bitwise the kernel's epilogue)."""
    import numpy as np
    x = np.asarray(x, np.float32)
    F = _f32
    with np.errstate(all="ignore"):
        g1 = x * x
        g2 = fma32(g1, F("0f3D372713"), np.float32(1))
        g3 = x * F("0fBFCC422A")
        g4 = (g3 * g2).astype(np.float32)
        g4 = np.fmin(np.fmax(g4, np.float32(-87.0)), np.float32(89.0))
        g5 = np.rint(g4 * F("0f3FB8AA3B")).astype(np.float32)
        g6 = fma32(g5, F("0fBF317200"), g4)
        g6 = fma32(g5, F("0fB5BFBE8E"), g6)
        p = np.full_like(x, F(GELU_C[7]))
        for i in range(6, -1, -1):
            p = fma32(p, g6, F(GELU_C[i]))
        n = np.trunc(g5).astype(np.int64)
        two = ((n + 127) << 23).astype(np.uint32).view(np.float32)
        e = (p * two).astype(np.float32)
        return (x / (e + np.float32(1))).astype(np.float32)


def spec(a, b, kind: str = "fma", arch: Optional[str] = None, b_layout: str = "kn", bias=None,
         residual=None, relu: bool = False, gelu: bool = False, a_layout: str = "mk"):
    """CPU spec bits of matmul: the declared order (ORDER_FMA: mma.emulate_chain under
    IeeeFmaChain; ORDER_TF32: operands truncated to TF32, K padded with zeros to a multiple of
    8, the arch's native model; a split shape (split_count: an A stored [K, M], or a small M with
    TRUESTAR_LUMEN_SPLIT_SMALL_M on, and K > SPLIT_KM): the split order, chunk chains
    then left to right float32 adds), then the declared epilogue in float32. a, b: float32 arrays
    (a as [M, K] whatever its layout). Returns float32."""
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if b_layout == "nk":
        b = b.T
    if kind == "fma" and split_count(a.shape[0], b.shape[1], a.shape[1], a_layout) > 1:
        acc = None
        for k0 in range(0, a.shape[1], SPLIT_KM):
            p = np.asarray(mma.emulate_chain(a[:, k0:k0 + SPLIT_KM], b[k0:k0 + SPLIT_KM],
                                             mma.IeeeFmaChain(), arch or "", "f32"), np.float32)
            acc = p if acc is None else (acc + p).astype(np.float32)
    elif kind == "fma":
        acc = mma.emulate_chain(a, b, mma.IeeeFmaChain(), arch or "", "f32")
    else:
        a, b = tf32_rz(a), tf32_rz(b)
        pad = (-a.shape[1]) % ORDER_TF32.kstep
        if pad:
            a = np.concatenate([a, np.zeros((a.shape[0], pad), np.float32)], 1)
            b = np.concatenate([b, np.zeros((pad, b.shape[1]), np.float32)], 0)
        if a.shape[1] == 0:
            acc = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
        else:
            acc = mma.emulate_chain(a, b, mma.Native(), arch, "tf32")
    acc = np.asarray(acc, dtype=np.float32)
    with np.errstate(all="ignore"):
        if bias is not None:
            acc = acc + np.asarray(bias, dtype=np.float32)[None, :]
        if residual is not None:
            acc = acc + np.asarray(residual, dtype=np.float32)
        if gelu:
            acc = gelu_tanh_spec(acc)
        if relu:
            acc = np.where(acc <= 0, np.float32(0.0), acc)
    return acc.astype(np.float32)


# ====================================================================== bound launch


class BoundGemm:
    """``matmul`` of one operand signature with everything but the pointers fixed (kernel/compiler.py
    binds one per library slot step): the operand checks, the epilogue, the config, the kernels, the
    grid and the integer arguments were found by ``bind`` on the first call's operands. ``run``
    checks this call's pointer alignment (the one thing a signature does not fix) and makes the
    same launches ``matmul`` makes, so the bits are the same. It returns False, launching nothing,
    where the alignment differs: the caller then takes the full path."""

    __slots__ = ("k", "comb", "grid", "block", "smem", "tail", "S", "MN", "ws_need", "di", "stream_of",
                 "has_bias", "has_res", "cgrid", "ctail", "ctx")

    def run(self, a_ptr: int, b_ptr: int, out, bias_ptr: int = 0, res_ptr: int = 0, workspace=None) -> bool:
        """Launch the bound ``matmul`` on this call's pointers.

        Args:
            a_ptr: device address of the left operand.
            b_ptr: device address of the right operand.
            out: the output tensor; its data pointer is written.
            bias_ptr: device address of the bias, or 0 without one.
            res_ptr: device address of the residual, or 0 without one.
            workspace: an optional float32 tensor reused for a split K partial sum when it is large enough.

        Returns:
            True after the launches, or False, launching nothing, when a pointer's alignment differs
            from the bound signature's (the caller then takes the full path).
        """
        import torch
        o_ptr = out.data_ptr()
        if a_ptr % 16 or b_ptr % 16 or o_ptr % 4 or bias_ptr % 4 or res_ptr % 4:
            return False
        if self.ctx.get(threading.get_ident()) is None:     # the runtime's context, once per thread
            driver.ensure_context(self.di)
            self.ctx[threading.get_ident()] = True
        stream = self.stream_of(self.di)
        if self.S == 1:
            self.k.launcher(self.grid, self.block, [a_ptr, b_ptr, o_ptr] + self.tail[0] + [bias_ptr] + self.tail[1]
                            + [res_ptr] + self.tail[2], stream, smem=self.smem)
        else:
            if workspace is not None and workspace.numel() >= self.ws_need and workspace.dtype == torch.float32:
                ws = workspace
            else:
                ws = torch.empty(self.ws_need, dtype=torch.float32, device=out.device)
            w = ws.data_ptr()
            self.k.launcher(self.grid, self.block, [a_ptr, b_ptr, w] + self.tail[0], stream, smem=self.smem)
            self.comb(self.cgrid, (256, 1, 1), [w, o_ptr] + self.ctail[0] + [bias_ptr, res_ptr] + self.ctail[1],
                      stream)
        stats["launches"] += 1
        return True


def bind(a, b, b_layout: str = "kn", precision: str = "strict", bias=None, residual=None,
         relu: bool = False, gelu: bool = False, out=None):
    """A ``BoundGemm`` for these operands' shapes, strides and dtypes, or None where ``matmul`` would
    not make one plain launch sequence for them without more work: operands Lumen refuses, an empty
    or K = 0 product, or a strict config not tuned yet (``matmul`` tunes it on its first call;
    bind again after that). Nothing is launched."""
    import torch
    try:
        kind, a_layout, a_mat, M, N, K, dev = _operands(a, b, b_layout, precision, bias, residual, out)
    except (Unsupported, ValueError):
        return None
    if M == 0 or N == 0 or K == 0:
        return None
    epi = Epilogue(bias is not None, residual is not None, bool(relu), bool(gelu))
    di = dev.index or 0
    Sk = split_count(M, N, K, a_layout, kind)
    if kind == "fma":
        cfg = _tuned.get(_tune_key(M, N, K, b_layout, a_layout, epi))
        if cfg is None:
            return None
        cfg = with_form(cfg, M, N, K, a_layout, kind)
    else:
        cfg = buildable(pick_config(kind, M, N, K, driver.sm_count(di), b_layout, a_layout), kind, b_layout,
                        epi, di, a_layout, Sk, True)
    form = split_form(cfg, M, N, K, a_layout, kind)
    S = Sk if form == "par" else 1            # chunk launches; reg and loc sum the chunks in one kernel
    rch = SPLIT_KM if form in ("reg", "loc") else 0
    g = BoundGemm()
    g.di, g.S, g.ctx = di, S, {}
    g.block = (cfg.threads, 1, 1)
    g.has_bias, g.has_res = bias is not None, residual is not None
    get_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if get_stream is None:
        g.stream_of = lambda d: torch.cuda.current_stream(d).cuda_stream
    else:
        g.stream_of = get_stream
    o_stride = N                           # the output the caller passes is a contiguous [M, N]
    rs = residual.stride(0) if residual is not None else 0
    try:    # a kernel Lumen refuses here (an sm_80 form on an older GPU: TS1600): no bound GEMM
        if S == 1:
            g.k = compile_gemm32(cfg, kind, b_layout, epi, device=di, a_layout=a_layout, rchunk=rch)
        else:
            g.k = compile_gemm32(cfg, kind, b_layout, PLAIN, device=di, a_layout=a_layout, split=SPLIT_KM)
            _, _, g.comb = _combine_kernel(epi, di)
    except LumenError:
        return None
    if S == 1:
        g.grid = (g.k.grid(M, N), 1, 1)
        g.smem = g.k.smem
        g.tail = [[M, N, K, a_mat.stride(0), b.stride(0), o_stride], [], [rs]]
    else:
        g.grid = (g.k.grid(M, N), S, 1)
        g.smem = g.k.smem
        g.tail = [[M, N, K, a_mat.stride(0), b.stride(0), N, 0, 0, 0]]
        g.cgrid = (-(-(M * N) // 256), 1, 1)
        g.ctail = [[M, N, S, o_stride], [rs]]
        g.ws_need = S * M * N
    return g
