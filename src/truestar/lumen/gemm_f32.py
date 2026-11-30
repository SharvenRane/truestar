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
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import driver, gemm, mma
from .errors import LumenError, Unsupported
from .gemm import GemmConfig, _Frame, _G, _emit_swz

ZERO = "0f00000000"
MMA_TF32 = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"


@dataclass(frozen=True)
class Order32:
    """The declared accumulation order of a Lumen float32 contraction (config independent)."""
    kind: str   # "fma" (strict IEEE) or "tf32"

    @property
    def kstep(self) -> int:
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

    @property
    def pad(self) -> int:
        """float32 words of padding per shared row (v2: rows stay 16 byte aligned and the
        reads of a warp's rows land in different banks)."""
        return 4 if self.body == "v2" else 0

    @property
    def GY(self) -> int:
        return self.BM // self.TM

    @property
    def GX(self) -> int:
        return self.BN // self.TN

    @property
    def threads(self) -> int:
        return self.GX * self.GY

    def check(self, b_layout: str):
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
        _whole_slots(self, self.threads)

    def smem_bytes(self, b_layout: Optional[str] = None) -> int:
        return smem_bytes(self, b_layout)

    def __str__(self):
        s = (f"BM{self.BM}_BN{self.BN}_BK{self.BK}_T{self.TM}x{self.TN}_S{self.stages}"
             f"_G{self.group_m}")
        if self.body != "v1":
            s += f"_{self.body}"
        if self.maxreg:
            s += f"_R{self.maxreg}"
        return s


def check_tf32(cfg: GemmConfig, b_layout: str):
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

def _k_loop(g: _G, F: _Frame, compute):
    """The pipelined k loop every GEMM body shares: full tiles, then the ragged last tile.
    compute(rd, krag) emits the steps of the tile in stage rd; with krag (K left in the last
    tile) it skips the steps at or past K by uniform branches to LUMEN_EPI."""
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

    _k_loop(g, F, compute)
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

    _k_loop(g, F, compute)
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

    def compute(rd, krag):
        for kk in range(KK):
            for c in range(2):
                g(f"add.u32 {adA[kk][c]}, {rd}, {offA[kk][c]};")
                if b_layout == "nk":
                    g(f"add.u32 {adB[kk][c]}, {rd}, {offB[kk][c]};")
        if b_layout == "kn":
            for ni in range(NI):
                g(f"add.u32 {adB[ni]}, {rd}, {offB[ni]};")
        for kk in range(KK):
            if krag is not None and kk:
                ps = g.reg("p")
                g(f"setp.le.u32 {ps}, {krag}, {8 * kk};")
                g(f"@{ps} bra LUMEN_EPI;")
            for mi in range(MI):
                # a0 (g, t4), a1 (g + 8, t4), a2 (g, t4 + 4), a3 (g + 8, t4 + 4)
                for r, (ro, c) in enumerate(((0, 0), (8, 0), (0, 1), (8, 1))):
                    g(f"ld.shared.b32 {fA[mi][r]}, [{adA[kk][c]}+{(16 * mi + ro) * LA}];")
            for ni in range(NI):
                for c in range(2):       # b0 (k = t4, n = g), b1 (k = t4 + 4, n = g)
                    if b_layout == "kn":
                        g(f"ld.shared.b32 {fB[ni][c]}, [{adB[ni]}+{(8 * kk + 4 * c) * LB}];")
                    else:
                        g(f"ld.shared.b32 {fB[ni][c]}, [{adB[kk][c]}+{8 * ni * LB}];")
            for mi in range(MI):
                x = fA[mi]
                for ni in range(NI):
                    y, d = fB[ni], acc[mi][ni]
                    g(f"{MMA_TF32} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
                      f"{{{x[0]}, {x[1]}, {x[2]}, {x[3]}}}, {{{y[0]}, {y[1]}}}, "
                      f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")

    _k_loop(g, F, compute)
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


def split_workspace_elems(M: int, N: int, K: int, a_layout: str) -> int:
    """float32 elements of the split partials a strict GEMM of this shape writes (0: no split)."""
    if a_layout != "km" or K <= SPLIT_KM:
        return 0
    return -(-K // SPLIT_KM) * M * N


def order_of(a_layout: str, K: int) -> str:
    if a_layout == "km" and K > SPLIT_KM:
        return (f"split_k(chunk={SPLIT_KM}, part=fma_chain(k=ascending, init=+0, pad=none), "
                f"combine=left_to_right_add)")
    return str(ORDER_FMA)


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
             arch: str = "sm_120", a_layout: str = "mk", split: int = 0) -> str:
    """PTX of a Lumen float32 GEMM (kind "fma": strict SGEMM, cfg a SgemmConfig; kind "tf32":
    cfg a GemmConfig). Parameters: p_A, p_B, p_C (u64), M, N, K, lda, ldb, ldc (u32, element
    strides), p_bias (u64, [N]), p_res (u64, [M, N]), ldr (u32). Layouts as gemm.generate;
    a_layout "km" (strict v2 only): A stored [K, M] with a unit m stride and M a multiple of 4."""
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
            f"// declared order: {ORDERS[kind]}" + (f" on k chunk ctaid.y of {split} (split_k)" if split else "") + f", step {step}",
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
    head += ["{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;",
            f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;",
            f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    tail = ["}", ""] + ([GELU_FUNC] if epi.gelu else [])
    return "\n".join(head + g.lines + tail)


# ====================================================================== compile and launch

@dataclass
class Gemm32Kernel:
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
        return -(-M // self.cfg.BM) * -(-N // self.cfg.BN)


_cache: Dict[tuple, Gemm32Kernel] = {}
_lock = threading.Lock()
stats = {"compiles": 0, "launches": 0, "codegen_s": 0.0, "validate_s": 0.0, "assemble_s": 0.0}


def compile_gemm32(cfg, kind: str, b_layout: str = "kn", epi: Epilogue = PLAIN,
                   arch: Optional[str] = None, device: int = 0, validate: bool = True,
                   load: bool = True, a_layout: str = "mk", split: int = 0) -> Gemm32Kernel:
    """Generate, validate (gemm_validate.check32), assemble with the pinned ptxas and load.
    split: the chunk kernel of the split order (its validation runs chunk 0 and a ragged chunk 1)."""
    arch = arch or driver.arch(device)
    pa = gemm.ptxas()
    key = (cfg, kind, b_layout, epi, arch, device, pa, load, a_layout, split)
    with _lock:
        k = _cache.get(key)
    if k is not None:
        return k
    t0 = time.perf_counter()
    text = generate(cfg, kind, b_layout, epi, arch, a_layout, split)
    t1 = time.perf_counter()
    vinfo = {}
    if validate:
        from . import gemm_validate
        if split:
            M = cfg.BM - (4 if a_layout == "km" else 1) if cfg.BM > 16 else cfg.BM
            sz = (M, cfg.BN, split + cfg.BK * (cfg.stages + 1) - 4)
            vinfo = gemm_validate.check32(text, cfg, kind, b_layout, epi, sizes=sz, a_layout=a_layout,
                                          split=split, chunk=0)
            gemm_validate.check32(text, cfg, kind, b_layout, epi, sizes=sz, a_layout=a_layout,
                                  split=split, chunk=1)
        else:
            vinfo = gemm_validate.check32(text, cfg, kind, b_layout, epi, a_layout=a_layout)
    t2 = time.perf_counter()
    if kind == "fma":
        model, same = mma.IeeeFmaChain(), "every IEEE float32 device"
    else:
        model = mma.resolve(mma.Native(), arch, "tf32")
        same = mma.same_bits_archs(arch, "tf32") if arch in mma.ARCH_GEN else [arch]
    record = {"order": str(ORDERS[kind]) + (f" on chunks of {split}" if split else ""),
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
        smem = smem_bytes(cfg, b_layout, a_layout)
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
TCONFIGS = {
    "large": GemmConfig(128, 128, 16, 2, 2, 4),
    "wide": GemmConfig(128, 256, 16, 2, 4, 3),
    "deep": GemmConfig(128, 128, 32, 2, 2, 3),
    "mid": GemmConfig(64, 128, 16, 2, 2, 4),
    "small": GemmConfig(64, 64, 16, 2, 2, 4),
    "decode": GemmConfig(16, 64, 32, 1, 2, 4),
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


def default_v2(M: int, N: int, sms: int, a_layout: str = "mk") -> SgemmConfig:
    """The untimed choice (TRUESTAR_TUNE=off, or a shape whose timing failed): 64 x 64 blocks of
    128 threads, 64 x 128 when there are blocks for four waves, 32 x 64 when 64 x 64 leaves SMs idle."""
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
    declared order's whatever it picks."""
    import os
    import torch
    key = ("fma", M, N, K, b_layout, a_layout, epi)
    if key in _tuned:
        return _tuned[key]
    best = (float("inf"), None)
    if os.environ.get("TRUESTAR_TUNE", "auto").strip().lower() not in ("off", "0", "no", "false"):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for cfg in AUTO:
            if a_layout == "km" and cfg.TM % 4:
                continue
            try:
                compile_gemm32(cfg, "fma", b_layout, epi, device=device, a_layout=a_layout)
                run(cfg)
                t = float("inf")
                for _ in range(2):
                    e0.record()
                    for _ in range(3):
                        run(cfg)
                    e1.record()
                    e1.synchronize()
                    t = min(t, e0.elapsed_time(e1))
            except LumenError:
                continue
            if t < best[0]:
                best = (t, cfg)
    cfg = best[1] or default_v2(M, N, sms, a_layout)
    stats["autotunes"] = stats.get("autotunes", 0) + 1
    _tuned[key] = cfg
    return cfg


def pick_config(kind: str, M: int, N: int, K: int, sms: int = 58, b_layout: str = "kn",
                a_layout: str = "mk"):
    t = _tuned.get((kind, M, N, K))
    if t is not None and (a_layout == "mk" or getattr(t, "body", "") == "v2" and t.TM % 4 == 0):
        return t
    if kind == "fma":
        return default_v2(M, N, sms, a_layout)
    C = SCONFIGS if kind == "fma" else TCONFIGS
    if M <= 16:
        return C["decode"]
    if -(-M // 128) * -(-N // 128) >= 2 * sms:
        return C["large"]
    if -(-M // 64) * -(-N // 128) >= sms:
        return C["mid"]
    return C["small"]


def _check_operand(t, name: str):
    if t.dim() != 2:
        raise Unsupported("TS1600", f"{name}: 2D tensors only (got {t.dim()}D)")
    if t.numel() == 0:                     # nothing is read: no layout requirement
        return
    if t.shape[1] > 1 and t.stride(1) != 1:
        raise Unsupported("TS1600", f"{name}: the last axis must be contiguous")
    if (t.shape[0] > 1 and t.stride(0) % 4) or t.data_ptr() % 16:
        raise Unsupported("TS1600", f"{name}: row stride must be a multiple of 4 elements and the "
                                    f"base 16 byte aligned")


def _operands(a, b, b_layout, precision, bias, residual, out):
    """The checks of ``matmul`` on its operands (TS1600 where Lumen does not take them): (kind,
    a_layout, a_mat, M, N, K, dev). ``bind`` runs the same checks once per signature."""
    import torch
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} (strict or tf32)")
    kind = PRECISIONS[precision]
    for t, name in ((a, "a"), (b, "b"), (bias, "bias"), (residual, "residual"), (out, "out")):
        if t is not None and t.dtype != torch.float32:
            raise Unsupported("TS1600", f"{name}: float32 only (got {t.dtype})")
        if t is not None and t.device != a.device:
            raise Unsupported("TS1600", f"{name}: on {t.device}, a is on {a.device}")
    if a.device.type != "cuda":
        raise Unsupported("TS1600", "Lumen GEMM runs on CUDA devices")
    a_layout, a_mat = "mk", a
    if a.dim() == 2 and a.numel() and a.shape[1] > 1 and a.stride(1) != 1 and \
            (a.shape[0] == 1 or a.stride(0) == 1) and kind == "fma":
        a_layout, a_mat = "km", a.t()      # A stored [K, M] (a transposed view): unit m stride
        if a.shape[0] % 4:
            raise Unsupported("TS1600", f"an A stored [K, M] needs M a multiple of 4 (got M={a.shape[0]})")
    _check_operand(a_mat, "a")
    _check_operand(b, "b")
    M, K = a.shape
    if b_layout == "kn":
        K2, N = b.shape
    elif b_layout == "nk":
        N, K2 = b.shape
    else:
        raise Unsupported("TS1600", f"b_layout {b_layout!r} (kn or nk)")
    if K != K2:
        raise ValueError(f"inner sizes differ: {K} and {K2}")
    if K % 4 or N % 4:
        raise Unsupported("TS1600", f"K and N must be multiples of 4 (got K={K}, N={N})")
    dev = a.device
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != N
                             or (N > 1 and bias.stride(0) != 1) or bias.data_ptr() % 4):
        raise Unsupported("TS1600", f"bias must be a contiguous [{N}] vector")
    for t, name in ((residual, "residual"), (out, "out")):
        if t is not None and (tuple(t.shape) != (M, N) or (N > 1 and t.stride(1) != 1)
                              or t.data_ptr() % 4):
            raise Unsupported("TS1600", f"{name} must be [{M}, {N}] with a contiguous last axis")
    return kind, a_layout, a_mat, M, N, K, dev


def matmul(a, b, b_layout: str = "kn", precision: str = "strict", bias=None, residual=None,
           relu: bool = False, config=None, out=None, validate: bool = True, gelu: bool = False,
           workspace=None):
    """C = epilogue(A @ B) on CUDA float32 tensors (b_layout kn: b [K, N]; nk: b [N, K], A @
    B.T). precision "strict": IEEE float32 in ORDER_FMA; "tf32": tensor cores in ORDER_TF32,
    only when named. bias [N], residual [M, N] and relu make the declared Epilogue. workspace: a
    float32 buffer of at least ``split_workspace_elems(M, N, K, a_layout)`` elements for the
    split partials (else they are allocated here)."""
    import torch
    kind, a_layout, a_mat, M, N, K, dev = _operands(a, b, b_layout, precision, bias, residual, out)
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32, device=dev)
    if M == 0 or N == 0:
        return out
    if K == 0:                             # acc = +0.0 everywhere: the epilogue alone, no launch
        if gelu:
            raise Unsupported("TS1600", "K = 0 with the GELU epilogue")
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

    S = -(-K // SPLIT_KM) if (a_layout == "km" and kind == "fma" and K > SPLIT_KM) else 1
    stream = torch.cuda.current_stream(dev).cuda_stream

    def launch(cfg, dst):
        if S == 1:
            k = compile_gemm32(cfg, kind, b_layout, epi, device=di, validate=validate, a_layout=a_layout)
            k.launcher((k.grid(M, N), 1, 1), (cfg.threads, 1, 1),
                       [a.data_ptr(), b.data_ptr(), dst.data_ptr(), M, N, K, a_mat.stride(0), b.stride(0),
                        dst.stride(0), bias.data_ptr() if bias is not None else 0,
                        residual.data_ptr() if residual is not None else 0,
                        residual.stride(0) if residual is not None else 0],
                       stream, smem=k.smem)
            return
        # the split order: S chunk partials into a workspace [S][M][N], then the left to right combine
        k = compile_gemm32(cfg, kind, b_layout, PLAIN, device=di, validate=validate, a_layout=a_layout,
                           split=SPLIT_KM)
        if workspace is not None and dst is out:
            if workspace.numel() < S * M * N or workspace.dtype != torch.float32:
                raise Unsupported("TS1600", f"workspace of {workspace.numel()} elements, the split needs {S * M * N}")
            ws = workspace.view(-1)[:S * M * N]
        else:
            ws = torch.empty((S, M, N), dtype=torch.float32, device=dev)
        k.launcher((k.grid(M, N), S, 1), (cfg.threads, 1, 1),
                   [a.data_ptr(), b.data_ptr(), ws.data_ptr(), M, N, K, a_mat.stride(0), b.stride(0), N,
                    0, 0, 0], stream, smem=k.smem)
        _, _, comb = _combine_kernel(epi, di)
        comb((-(-(M * N) // 256), 1, 1), (256, 1, 1),
             [ws.data_ptr(), dst.data_ptr(), M, N, S, dst.stride(0),
              bias.data_ptr() if bias is not None else 0, residual.data_ptr() if residual is not None else 0,
              residual.stride(0) if residual is not None else 0], stream)
    cfg = config
    if cfg is None and kind == "fma":
        cfg = _tuned.get(("fma", M, N, K, b_layout, a_layout, epi))
        if cfg is not None:
            pass                         # timed before: no scratch, nothing allocated but the call's own
        elif torch.cuda.is_current_stream_capturing():
            cfg = default_v2(M, N, driver.sm_count(di), a_layout)
        else:
            scratch = torch.empty((M, N), dtype=torch.float32, device=dev)   # out may be the residual
            cfg = autotune(lambda c: launch(c, scratch), M, N, K, b_layout, a_layout, epi, di,
                           driver.sm_count(di))
    elif cfg is None:
        cfg = pick_config(kind, M, N, K, driver.sm_count(di), b_layout, a_layout)
    launch(cfg, out)
    stats["launches"] += 1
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
    8, the arch's native model; a_layout "km" with K > SPLIT_KM: the split order, chunk chains
    then left to right float32 adds), then the declared epilogue in float32. a, b: float32 arrays
    (a as [M, K] whatever its layout). Returns float32."""
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if b_layout == "nk":
        b = b.T
    if kind == "fma" and a_layout == "km" and a.shape[1] > SPLIT_KM:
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
    S = -(-K // SPLIT_KM) if (a_layout == "km" and kind == "fma" and K > SPLIT_KM) else 1
    if kind == "fma":
        cfg = _tuned.get(("fma", M, N, K, b_layout, a_layout, epi))
        if cfg is None:
            return None
    else:
        cfg = pick_config(kind, M, N, K, driver.sm_count(di), b_layout, a_layout)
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
    if S == 1:
        g.k = compile_gemm32(cfg, kind, b_layout, epi, device=di, a_layout=a_layout)
        g.grid = (g.k.grid(M, N), 1, 1)
        g.smem = g.k.smem
        g.tail = [[M, N, K, a_mat.stride(0), b.stride(0), o_stride], [], [rs]]
    else:
        g.k = compile_gemm32(cfg, kind, b_layout, PLAIN, device=di, a_layout=a_layout, split=SPLIT_KM)
        g.grid = (g.k.grid(M, N), S, 1)
        g.smem = g.k.smem
        g.tail = [[M, N, K, a_mat.stride(0), b.stride(0), N, 0, 0, 0]]
        _, _, g.comb = _combine_kernel(epi, di)
        g.cgrid = (-(-(M * N) // 256), 1, 1)
        g.ctail = [[M, N, S, o_stride], [rs]]
        g.ws_need = S * M * N
    return g
