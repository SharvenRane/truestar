"""Lumen E2: the contraction backend. C = A @ B on tensor cores through mma.sync, with ldmatrix
fragment loads from swizzled shared memory and a cp.async multistage pipeline (the Ampere style
microkernel; sm_80 to sm_120 all have it, sm_120 has no wgmma or tcgen05).

    from truestar import lumen
    c = lumen.matmul(a, b)                  # a [M, K], b [K, N] float16 or bfloat16, cuda
    c = lumen.matmul(a, w, b_layout="nk")   # w [N, K] (a linear layer's weight): a @ w.T

**The accumulation order is part of the kernel's type** (`ORDER`): every output element is

    acc = +0.0 (float32)
    for s in 0 .. ceil(K / 16) - 1, ascending:
        acc = mma_native(acc, A[i, 16s : 16s + 16], B[16s : 16s + 16, j])

one mma.sync m16n8k16 per step, with the k index of the instruction equal to the logical k
offset inside the step (K is padded with exact zeros to a multiple of 16). No split K, no
atomics. The order depends on K only: the tile shape, warps, pipeline depth, swizzle and block
raster are schedule parameters that cannot change a bit (the translation validator checks it for
every config, gemm_validate.py), so tuning over them is free. The instruction's internal sum is
the arch's native fused dot product model (mma.native_model); the chips on which a kernel
compiled here gives identical bits are mma.same_bits_archs(arch, fmt), and the CPU replay of the
bits is mma.emulate_chain.

Bitwise rules (duet blockers (d)): the only float ops are mma.sync and the epilogue cvt.rn
narrowing; no .approx, no .ftz; ptxas runs with --fmad=false and is the pinned one bundled with
Triton (its version is part of the compile record and the module cache key); the driver JIT is
used only when no ptxas is found, and the record says so.

Opt in only: nothing in the executor routes here by default.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from . import driver, mma
from .errors import I32_MAX, LumenError, Unsupported, refuse_over_i32, require_sm80_forms

DTYPES = {"float16": "f16", "bfloat16": "bf16"}
OUT_ESIZE = {"float16": 2, "bfloat16": 2, "float32": 4}


@dataclass(frozen=True)
class Order:
    """The declared accumulation order of a Lumen contraction (config independent)."""
    kstep: int = 16
    k_order: str = "ascending"
    init: str = "+0"
    pad: str = "zeros"
    split_k: int = 1

    def __str__(self):
        return (f"mma_chain(kstep={self.kstep}, k={self.k_order}, init={self.init}, "
                f"pad={self.pad}, split_k={self.split_k})")


ORDER = Order()


@dataclass(frozen=True)
class GemmConfig:
    """Schedule parameters only: none of them appears in the declared order."""
    BM: int = 128
    BN: int = 128
    BK: int = 32
    WM: int = 2
    WN: int = 2
    stages: int = 4
    group_m: int = 8
    # fragpipe: the ldmatrix fragments of k step kk + 1 are read (into a second register set) before
    # the mmas of step kk, and the wait and barrier of the next tile come before the last step's
    # mmas, so the shared memory latency of a tile's first fragments is hidden behind mmas instead
    # of after every barrier. Schedule only: the mmas run in the same order on the same operands.
    fragpipe: bool = False

    def __repr__(self):     # the field list of the dataclass repr; fragpipe only when on (repr keys caches)
        s = (f"GemmConfig(BM={self.BM}, BN={self.BN}, BK={self.BK}, WM={self.WM}, WN={self.WN}, "
             f"stages={self.stages}, group_m={self.group_m}")
        return s + (", fragpipe=True)" if self.fragpipe else ")")

    @property
    def warps(self) -> int:
        """Warps per block, ``WM * WN``."""
        return self.WM * self.WN

    @property
    def threads(self) -> int:
        """Threads per block, 32 per warp."""
        return 32 * self.warps

    def check(self, b_layout: str):
        """Refuse a config the half precision MMA kernel cannot run.

        Args:
            b_layout: the layout of B, ``"kn"`` or ``"nk"``.

        Raises:
            Unsupported: TS1600 when the block is not divisible by the warp grid, the warp tile is not a
                multiple of 16 x 16, BK is not a multiple of 16 of at least 32, a shared row has no
                swizzle, there are fewer than 2 stages, or there are too many warps.
        """
        BM, BN, BK, WM, WN = self.BM, self.BN, self.BK, self.WM, self.WN
        if BM % WM or BN % WN:
            raise Unsupported("TS1600", f"{self}: block not divisible by the warp grid")
        if (BM // WM) % 16 or (BN // WN) % 16:
            raise Unsupported("TS1600", f"{self}: warp tile must be a multiple of 16 x 16")
        if BK % 16 or BK < 32:
            raise Unsupported("TS1600", f"{self}: BK must be a multiple of 16, at least 32")
        for L in (BK * 2, (BN * 2 if b_layout == "kn" else BK * 2)):
            if not (L == 64 or L % 128 == 0):
                raise Unsupported("TS1600", f"{self}: shared row of {L} bytes has no swizzle")
        if self.stages < 2:
            raise Unsupported("TS1600", f"{self}: at least 2 pipeline stages")
        if self.warps > 16:
            raise Unsupported("TS1600", f"{self}: at most 16 warps")
        if self.fragpipe and BK % 32:
            raise Unsupported("TS1600", f"{self}: the fragment pipeline needs an even number of k steps per tile")

    def smem_bytes(self) -> int:
        """Shared memory for every stage of the A and B tiles, 2 bytes per element.

        Returns:
            The bytes.
        """
        return self.stages * (self.BM * self.BK + self.BK * self.BN) * 2

    def __str__(self):
        return (f"BM{self.BM}_BN{self.BN}_BK{self.BK}_W{self.WM}x{self.WN}_S{self.stages}"
                f"_G{self.group_m}" + ("_F" if self.fragpipe else ""))


def swz_chunk(row: int, chunk: int, L: int, mode: str = "x") -> int:
    """Physical 16 byte chunk of logical (row, chunk) in a shared row of L bytes. Mode "x" is
    the XOR swizzle under which 8 consecutive rows read at one chunk land in 8 distinct bank
    groups (one ldmatrix phase, or 8 rows of float32 fragment words); "p4" spreads 4 consecutive
    rows read at two adjacent chunks (the kn B fragment of a float32 MMA); "none" is the plain
    layout."""
    if mode == "none":
        return chunk
    if mode == "p4":
        return chunk ^ ((row & 3) << 1)
    if L == 64:
        return chunk ^ ((row >> 1) & 3)
    return chunk ^ (row & 7)


# ====================================================================== PTX generation

class _G:
    def __init__(self):
        self.lines: List[str] = []
        self.n = {"r": 0, "rd": 0, "p": 0, "f": 0}

    def reg(self, kind: str) -> str:
        self.n[kind] += 1
        return f"%{kind}{self.n[kind]}"

    def __call__(self, s: str):
        self.lines.append("    " + s)

    def label(self, s: str):
        self.lines.append(s + ":")

    def comment(self, s: str):
        self.lines.append("    // " + s)


def _emit_swz(g: _G, row: str, chunk: str, L: int, mode: str = "x") -> str:
    """PTX for the byte offset row * L + 16 * swz_chunk(row, chunk, L, mode) (32 bit registers)."""
    c = None
    if mode == "none":
        c = g.reg("r")
        g(f"shl.b32 {c}, {chunk}, 4;")
    else:
        s = g.reg("r")
        if mode == "p4":
            g(f"and.b32 {s}, {row}, 3;")
            g(f"shl.b32 {s}, {s}, 1;")
        elif L == 64:
            g(f"shr.u32 {s}, {row}, 1;")
            g(f"and.b32 {s}, {s}, 3;")
        else:
            g(f"and.b32 {s}, {row}, 7;")
        c = g.reg("r")
        g(f"xor.b32 {c}, {chunk}, {s};")
        g(f"shl.b32 {c}, {c}, 4;")
    o = g.reg("r")
    g(f"mad.lo.u32 {o}, {row}, {L}, {c};")
    return o


class _Frame:
    """What every Lumen GEMM shares: the parameters, the grouped block raster and the cp.async
    multistage pipeline into the shared tiles. `es` is the operand element size in bytes (a
    cp.async chunk is 16 bytes: 8 half precision or 4 float32 elements); `swz` gives the swizzle
    mode of the A and of the B tile (swz_chunk). None of it appears in a declared order."""

    def __init__(self, g: _G, cfg, b_layout: str, es: int, threads: int, WN: int = 1,
                 swz: Tuple[str, str] = ("x", "x"), pad: int = 0, a_layout: str = "mk"):
        self.g, self.cfg, self.b_layout, self.es, self.T, self.WN, self.swz = \
            g, cfg, b_layout, es, threads, WN, swz
        self.a_layout = a_layout        # "mk": A [M, K], unit k stride; "km": A [K, M], unit m stride
        BM, BN, BK = cfg.BM, cfg.BN, cfg.BK
        self.S = cfg.stages
        # pad: elements after every shared row (a row stays a whole number of 16 byte chunks)
        self.WA = (BK if a_layout == "mk" else BM) * es     # bytes of data per shared row
        self.WB = BN * es if b_layout == "kn" else BK * es
        self.LA = self.WA + pad * es                        # row strides
        self.LB = self.WB + pad * es
        self.A_BYTES = (BM if a_layout == "mk" else BK) * self.LA
        self.STAGE = self.A_BYTES + (BK if b_layout == "kn" else BN) * self.LB
        self.slots: List[tuple] = []   # (shared offset, global pointer, validity, k offset, which)

    def setup(self):
        g, cfg = self.g, self.cfg
        BM, BN = cfg.BM, cfg.BN
        pA, pB, pC = g.reg("rd"), g.reg("rd"), g.reg("rd")
        rM, rN, rK, lda, ldb, ldc = (g.reg("r") for _ in range(6))
        for r_, n_ in ((pA, "p_A"), (pB, "p_B"), (pC, "p_C")):
            g(f"ld.param.u64 {r_}, [{n_}];")
            g(f"cvta.to.global.u64 {r_}, {r_};")
        for r_, n_ in ((rM, "M"), (rN, "N"), (rK, "K"), (lda, "lda"), (ldb, "ldb"), (ldc, "ldc")):
            g(f"ld.param.u32 {r_}, [{n_}];")
        tid, warp, lane, wm, wn = (g.reg("r") for _ in range(5))
        g(f"mov.u32 {tid}, %tid.x;")
        g(f"shr.u32 {warp}, {tid}, 5;")
        g(f"and.b32 {lane}, {tid}, 31;")
        g(f"div.u32 {wm}, {warp}, {self.WN};")
        g(f"rem.u32 {wn}, {warp}, {self.WN};")
        g.comment("block raster: groups of group_m block rows (L2 reuse); schedule only")
        pid, npm, npn, wdt, grp, first, gsz, pidw, pm, pn, m0, n0 = (g.reg("r") for _ in range(12))
        g(f"mov.u32 {pid}, %ctaid.x;")
        g(f"add.u32 {npm}, {rM}, {BM - 1};")
        g(f"div.u32 {npm}, {npm}, {BM};")
        g(f"add.u32 {npn}, {rN}, {BN - 1};")
        g(f"div.u32 {npn}, {npn}, {BN};")
        g(f"mul.lo.u32 {wdt}, {npn}, {cfg.group_m};")
        g(f"div.u32 {grp}, {pid}, {wdt};")
        g(f"mul.lo.u32 {first}, {grp}, {cfg.group_m};")
        g(f"sub.u32 {gsz}, {npm}, {first};")
        g(f"min.u32 {gsz}, {gsz}, {cfg.group_m};")
        g(f"rem.u32 {pidw}, {pid}, {wdt};")
        g(f"rem.u32 {pm}, {pidw}, {gsz};")
        g(f"add.u32 {pm}, {pm}, {first};")
        g(f"div.u32 {pn}, {pidw}, {gsz};")
        g(f"mul.lo.u32 {m0}, {pm}, {BM};")
        g(f"mul.lo.u32 {n0}, {pn}, {BN};")
        if getattr(self, "split", 0):
            # chunk z = ctaid.y of a fixed size split: k in [z CH, min(K, (z + 1) CH)), the partial
            # stored to slab z of the workspace (C is [S][M][ldc]); schedule independent by construction
            CH, es = self.split, self.es
            zy, kb, t = g.reg("r"), g.reg("r"), g.reg("rd")
            g(f"mov.u32 {zy}, %ctaid.y;")
            g(f"mul.lo.u32 {kb}, {zy}, {CH};")
            g(f"sub.u32 {rK}, {rK}, {kb};")
            g(f"min.u32 {rK}, {rK}, {CH};")
            if self.a_layout == "km":
                g(f"mul.wide.u32 {t}, {kb}, {lda};")
            else:
                g(f"cvt.u64.u32 {t}, {kb};")
            g(f"mad.lo.u64 {pA}, {t}, {es}, {pA};")
            if self.b_layout == "kn":
                g(f"mul.wide.u32 {t}, {kb}, {ldb};")
            else:
                g(f"cvt.u64.u32 {t}, {kb};")
            g(f"mad.lo.u64 {pB}, {t}, {es}, {pB};")
            mz = g.reg("r")
            g(f"mul.lo.u32 {mz}, {zy}, {rM};")
            g(f"mul.wide.u32 {t}, {mz}, {ldc};")
            g(f"mad.lo.u64 {pC}, {t}, 4, {pC};")
        sbase = g.reg("r")
        g(f"mov.u32 {sbase}, lumen_smem;")
        self.pA, self.pB, self.pC = pA, pB, pC
        self.rM, self.rN, self.rK, self.lda, self.ldb, self.ldc = rM, rN, rK, lda, ldb, ldc
        self.tid, self.warp, self.lane, self.wm, self.wn = tid, warp, lane, wm, wn
        self.m0, self.n0, self.sbase = m0, n0, sbase

    def make_slots(self, which: str):
        """One slot = one 16 byte chunk a thread copies per k tile."""
        g, cfg, es, T, b_layout = self.g, self.cfg, self.es, self.T, self.b_layout
        BM, BN, BK = cfg.BM, cfg.BN, cfg.BK
        tid, sbase, m0, n0 = self.tid, self.sbase, self.m0, self.n0
        ksh = (16 // es).bit_length() - 1          # elements per chunk, as a shift
        if which == "A":
            rows_ = BM if self.a_layout == "mk" else BK
            L, W, base_off, mode = self.LA, self.WA, 0, self.swz[0]
        elif b_layout == "kn":
            rows_, L, W, base_off, mode = BK, self.LB, self.WB, self.A_BYTES, self.swz[1]
        else:
            rows_, L, W, base_off, mode = BN, self.LB, self.WB, self.A_BYTES, self.swz[1]
        cpr = W // 16
        chunks = rows_ * cpr
        for i in range(-(-chunks // T)):
            q = g.reg("r")
            g(f"add.u32 {q}, {tid}, {i * T};")
            qp = None
            if (i + 1) * T > chunks:
                qp = g.reg("p")
                g(f"setp.lt.u32 {qp}, {q}, {chunks};")
                g(f"min.u32 {q}, {q}, {chunks - 1};")
            row, c = g.reg("r"), g.reg("r")
            g(f"shr.u32 {row}, {q}, {cpr.bit_length() - 1};")
            g(f"and.b32 {c}, {q}, {cpr - 1};")
            off = _emit_swz(g, row, c, L, mode)
            g(f"add.u32 {off}, {off}, {sbase};")
            if base_off:
                g(f"add.u32 {off}, {off}, {base_off};")
            ptr, t32 = g.reg("rd"), g.reg("r")
            fixed = g.reg("p")
            kcol = g.reg("r")
            if which == "A" and self.a_layout == "km":   # row = k, chunk = m
                cm = g.reg("r")
                g(f"shl.b32 {cm}, {c}, {ksh};")
                g(f"add.u32 {cm}, {cm}, {m0};")
                g(f"setp.lt.u32 {fixed}, {cm}, {self.rM};")
                g(f"mov.u32 {kcol}, {row};")
                g(f"mad.lo.u32 {t32}, {row}, {self.lda}, {cm};")
                g(f"mul.wide.u32 {ptr}, {t32}, {es};")
                g(f"add.s64 {ptr}, {ptr}, {self.pA};")
            elif which == "A":        # row = m, chunk = k
                g(f"add.u32 {t32}, {m0}, {row};")
                g(f"setp.lt.u32 {fixed}, {t32}, {self.rM};")
                g(f"mul.lo.u32 {t32}, {t32}, {self.lda};")
                g(f"shl.b32 {kcol}, {c}, {ksh};")
                g(f"add.u32 {t32}, {t32}, {kcol};")
                g(f"mul.wide.u32 {ptr}, {t32}, {es};")
                g(f"add.s64 {ptr}, {ptr}, {self.pA};")
            elif b_layout == "kn":    # row = k, chunk = n
                cn = g.reg("r")
                g(f"shl.b32 {cn}, {c}, {ksh};")
                g(f"add.u32 {cn}, {cn}, {n0};")
                g(f"setp.lt.u32 {fixed}, {cn}, {self.rN};")
                g(f"mov.u32 {kcol}, {row};")
                g(f"mad.lo.u32 {t32}, {row}, {self.ldb}, {cn};")
                g(f"mul.wide.u32 {ptr}, {t32}, {es};")
                g(f"add.s64 {ptr}, {ptr}, {self.pB};")
            else:                     # nk: row = n, chunk = k
                g(f"add.u32 {t32}, {n0}, {row};")
                g(f"setp.lt.u32 {fixed}, {t32}, {self.rN};")
                g(f"mul.lo.u32 {t32}, {t32}, {self.ldb};")
                g(f"shl.b32 {kcol}, {c}, {ksh};")
                g(f"add.u32 {t32}, {t32}, {kcol};")
                g(f"mul.wide.u32 {ptr}, {t32}, {es};")
                g(f"add.s64 {ptr}, {ptr}, {self.pB};")
            if qp is not None:
                g(f"and.pred {fixed}, {fixed}, {qp};")
            self.slots.append((off, ptr, fixed, kcol, which))

    def pipeline(self):
        """Slots, per tile pointer steps, the K counter and the prologue (tiles 0 .. stages-2)."""
        g, BK, es = self.g, self.cfg.BK, self.es
        self.make_slots("A")
        self.make_slots("B")
        self.stepA = g.reg("rd")
        if self.a_layout == "km":
            g(f"mul.wide.u32 {self.stepA}, {self.lda}, {BK * es};")
        else:
            g(f"mov.u64 {self.stepA}, {BK * es};")
        self.stepB = g.reg("rd")
        if self.b_layout == "kn":
            g(f"mul.wide.u32 {self.stepB}, {self.ldb}, {BK * es};")
        else:
            g(f"mov.u64 {self.stepB}, {BK * es};")
        self.krem, self.wr = g.reg("r"), g.reg("r")   # K left at the next tile; its shared stage
        g(f"mov.u32 {self.krem}, {self.rK};")
        g(f"mov.u32 {self.wr}, 0;")
        g.comment("pipeline prologue: tiles 0 .. stages-2")
        for s in range(self.S - 1):
            self.issue_tile()
            self.advance_stage(self.wr)

    def issue_tile(self):
        """cp.async of the tile at krem into stage wr, then advance pointers."""
        g, krem, wr, BK = self.g, self.krem, self.wr, self.cfg.BK
        for off, ptr, fixed, kcol, which in self.slots:
            p = g.reg("p")
            g(f"setp.lt.u32 {p}, {kcol}, {krem};")
            g(f"and.pred {p}, {p}, {fixed};")
            sz, dst, src = g.reg("r"), g.reg("r"), g.reg("rd")
            g(f"selp.u32 {sz}, 16, 0, {p};")
            g(f"selp.b64 {src}, {ptr}, {self.pA if which == 'A' else self.pB}, {p};")
            g(f"add.u32 {dst}, {wr}, {off};")
            g(f"cp.async.cg.shared.global [{dst}], [{src}], 16, {sz};")
        g("cp.async.commit_group;")
        for off, ptr, fixed, kcol, which in self.slots:
            g(f"add.s64 {ptr}, {ptr}, {self.stepA if which == 'A' else self.stepB};")
        # krem = max(krem - BK, 0) keeps the unsigned compare right past the end of K
        g(f"max.u32 {krem}, {krem}, {BK};")
        g(f"sub.u32 {krem}, {krem}, {BK};")

    def advance_stage(self, reg: str):
        g = self.g
        p = g.reg("p")
        g(f"add.u32 {reg}, {reg}, {self.STAGE};")
        g(f"setp.ge.u32 {p}, {reg}, {self.S * self.STAGE};")
        g(f"selp.u32 {reg}, 0, {reg}, {p};")


def generate(cfg: GemmConfig, dtype: str, b_layout: str, out_dtype: str, arch: str) -> str:
    """PTX of a Lumen GEMM. Parameters: p_A, p_B, p_C (u64), M, N, K, lda, ldb, ldc (u32,
    element strides). A is [M, K] with unit k stride; B is [K, N] with unit n stride (kn) or
    [N, K] with unit k stride (nk); C is [M, N] with unit n stride."""
    from .ptx import ptx_version
    if dtype not in DTYPES:
        raise Unsupported("TS1600", f"Lumen GEMM operand dtype {dtype} (float16, bfloat16)")
    if b_layout not in ("kn", "nk"):
        raise Unsupported("TS1600", f"b_layout {b_layout!r} (kn or nk)")
    if out_dtype not in OUT_ESIZE:
        raise Unsupported("TS1600", f"output dtype {out_dtype}")
    cfg.check(b_layout)
    fmt = DTYPES[dtype]
    BM, BN, BK, WM, WN, S = cfg.BM, cfg.BN, cfg.BK, cfg.WM, cfg.WN, cfg.stages
    T = cfg.threads
    WTM, WTN = BM // WM, BN // WN
    MI, NI = WTM // 16, WTN // 8
    KK = BK // 16
    LA = BK * 2
    LB = BN * 2 if b_layout == "kn" else BK * 2
    A_BYTES = BM * BK * 2
    STAGE = (BM * BK + BK * BN) * 2
    esz = OUT_ESIZE[out_dtype]
    g = _G()

    # ------------------------------------------------------------------ setup and pipeline
    F = _Frame(g, cfg, b_layout, 2, T, WN)
    F.setup()
    F.pipeline()
    pC, rM, rN, rK, ldc = F.pC, F.rM, F.rN, F.rK, F.ldc
    lane, wm, wn, m0, n0, sbase, wr = F.lane, F.wm, F.wn, F.m0, F.n0, F.sbase, F.wr
    issue_tile, advance_stage = F.issue_tile, F.advance_stage
    # ------------------------------------------------------------------ ldmatrix lane offsets
    g.comment("ldmatrix lane addresses (swizzle depends on the lane only)")
    l16, lhi = g.reg("r"), g.reg("r")
    g(f"and.b32 {l16}, {lane}, 15;")
    g(f"shr.u32 {lhi}, {lane}, 4;")
    arow = g.reg("r")
    g(f"mad.lo.u32 {arow}, {wm}, {WTM}, {l16};")       # A row of this lane (mi = 0)
    offA = []
    for kk in range(KK):
        c = g.reg("r")
        g(f"add.u32 {c}, {lhi}, {2 * kk};")
        o = _emit_swz(g, arow, c, LA)                   # includes arow * LA
        g(f"add.u32 {o}, {o}, {sbase};")
        offA.append(o)
    l8, j = g.reg("r"), g.reg("r")
    g(f"and.b32 {l8}, {lane}, 7;")
    g(f"shr.u32 {j}, {lane}, 3;")
    jlo, jhi = g.reg("r"), g.reg("r")
    g(f"and.b32 {jlo}, {j}, 1;")
    g(f"shr.u32 {jhi}, {j}, 1;")
    offB = []
    if b_layout == "kn":
        # matrix j: k rows (j % 2) * 8 + l8, n chunk wn * WTN / 8 + 2 * ni2 + j // 2
        brow = g.reg("r")
        g(f"mad.lo.u32 {brow}, {jlo}, 8, {l8};")
        cb = g.reg("r")
        g(f"mul.lo.u32 {cb}, {wn}, {WTN // 8};")
        g(f"add.u32 {cb}, {cb}, {jhi};")
        for ni2 in range(NI // 2):
            c = g.reg("r")
            g(f"add.u32 {c}, {cb}, {2 * ni2};")
            o = _emit_swz(g, brow, c, LB)
            g(f"add.u32 {o}, {o}, {A_BYTES};")
            g(f"add.u32 {o}, {o}, {sbase};")
            offB.append(o)
    else:
        # matrix j: n rows wn * WTN + (j // 2) * 8 + l8, k chunk 2 * kk + j % 2
        brow = g.reg("r")
        g(f"mad.lo.u32 {brow}, {jhi}, 8, {l8};")
        g(f"mad.lo.u32 {brow}, {wn}, {WTN}, {brow};")
        for kk in range(KK):
            c = g.reg("r")
            g(f"add.u32 {c}, {jlo}, {2 * kk};")
            o = _emit_swz(g, brow, c, LB)
            g(f"add.u32 {o}, {o}, {A_BYTES};")
            g(f"add.u32 {o}, {o}, {sbase};")
            offB.append(o)

    acc = [[[g.reg("f") for _ in range(4)] for _ in range(NI)] for _ in range(MI)]
    for mi in range(MI):
        for ni in range(NI):
            for x in acc[mi][ni]:
                g(f"mov.f32 {x}, 0f00000000;")

    rd, kt = g.reg("r"), g.reg("r")
    g(f"mov.u32 {rd}, 0;")
    g(f"mov.u32 {kt}, 0;")
    KTF, krag = g.reg("r"), g.reg("r")      # full k tiles, K left in the ragged last tile
    g(f"div.u32 {KTF}, {rK}, {BK};")
    g(f"rem.u32 {krag}, {rK}, {BK};")
    instr = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
    fA = [[g.reg("r") for _ in range(4)] for _ in range(MI)]
    fB = [[g.reg("r") for _ in range(4)] for _ in range(NI // 2)]
    adA = [g.reg("r") for _ in range(KK)]
    adB = [g.reg("r") for _ in range(len(offB))]
    if cfg.fragpipe:
        # tile 0 landed and visible before the first fragment read (and before the ragged tail when
        # there is no full tile)
        g(f"cp.async.wait_group {S - 2};")
        g("bar.sync 0;")
    pz = g.reg("p")
    g(f"setp.eq.u32 {pz}, {KTF}, 0;")
    g(f"@{pz} bra LUMEN_TAIL;")

    def addresses():
        for kk in range(KK):
            g(f"add.u32 {adA[kk]}, {rd}, {offA[kk]};")
        for x, o in zip(adB, offB):
            g(f"add.u32 {x}, {rd}, {o};")

    def load(kk: int, fa, fb):
        """ldmatrix of the A and B fragments of k step kk of the tile in stage rd (addresses())."""
        for mi in range(MI):
            a = fa[mi]
            g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
              f"[{adA[kk]}+{mi * 16 * LA}];")
        for ni2 in range(NI // 2):
            b = fb[ni2]
            if b_layout == "kn":
                g(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                  f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{adB[ni2]}+{kk * 16 * LB}];")
            else:
                g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                  f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{adB[kk]}+{ni2 * 16 * LB}];")

    def mmas(fa, fb):
        for mi in range(MI):
            a = fa[mi]
            for ni in range(NI):
                b = fb[ni // 2][(ni % 2) * 2:(ni % 2) * 2 + 2]
                d = acc[mi][ni]
                g(f"{instr} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
                  f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, {{{b[0]}, {b[1]}}}, "
                  f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")

    def compute(tail: bool):
        """The k steps of the tile in stage rd. In the ragged last tile the steps at or past K
        are skipped (uniform branch), so every config runs exactly ceil(K / 16) steps."""
        for kk in range(KK):
            g(f"add.u32 {adA[kk]}, {rd}, {offA[kk]};")
        for x, o in zip(adB, offB):
            g(f"add.u32 {x}, {rd}, {o};")
        for kk in range(KK):
            if tail and kk:
                ps = g.reg("p")
                g(f"setp.le.u32 {ps}, {krag}, {16 * kk};")
                g(f"@{ps} bra LUMEN_EPI;")
            for mi in range(MI):
                imm = mi * 16 * LA
                a = fA[mi]
                g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
                  f"[{adA[kk]}+{imm}];")
            for ni2 in range(NI // 2):
                b = fB[ni2]
                if b_layout == "kn":
                    base, imm = adB[ni2], kk * 16 * LB
                    g(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                      f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{base}+{imm}];")
                else:
                    base, imm = adB[kk], ni2 * 16 * LB
                    g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                      f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{base}+{imm}];")
            for mi in range(MI):
                a = fA[mi]
                for ni in range(NI):
                    b = fB[ni // 2][(ni % 2) * 2:(ni % 2) * 2 + 2]
                    d = acc[mi][ni]
                    g(f"{instr} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
                      f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, {{{b[0]}, {b[1]}}}, "
                      f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")

    if not cfg.fragpipe:
        # -------------------------------------------------------------- main loop (full tiles)
        g.label("LUMEN_LOOP")
        g(f"cp.async.wait_group {S - 2};")
        g("bar.sync 0;")
        issue_tile()
        advance_stage(wr)
        compute(False)
        advance_stage(rd)
        g(f"add.u32 {kt}, {kt}, 1;")
        pl = g.reg("p")
        g(f"setp.lt.u32 {pl}, {kt}, {KTF};")
        g(f"@{pl} bra LUMEN_LOOP;")

        # -------------------------------------------------------------- ragged last tile
        g.label("LUMEN_TAIL")
        pt = g.reg("p")
        g(f"setp.eq.u32 {pt}, {krag}, 0;")
        g(f"@{pt} bra LUMEN_EPI;")
        g(f"cp.async.wait_group {S - 2};")
        g("bar.sync 0;")
        compute(True)
    else:
        # -------------------------------------------------------------- fragment pipeline
        # Tile kt's first fragments are read before the loop (or at the end of the trip of tile kt - 1);
        # in the trip of tile kt: the copy of tile kt + S - 1 into the stage of tile kt - 1 (every read
        # of it came before the last barrier), then for each step kk the fragments of kk + 1 and the
        # mmas of kk; before the last step's mmas the wait for tile kt + 1, the barrier, and its step 0
        # fragments. The ragged tail reads its own fragments after the last barrier.
        fA2 = [fA, [[g.reg("r") for _ in range(4)] for _ in range(MI)]]
        fB2 = [fB, [[g.reg("r") for _ in range(4)] for _ in range(NI // 2)]]
        addresses()
        load(0, fA2[0], fB2[0])
        g.label("LUMEN_LOOP")
        issue_tile()
        advance_stage(wr)
        for kk in range(KK):
            nb = (kk + 1) % 2
            if kk < KK - 1:
                load(kk + 1, fA2[nb], fB2[nb])
            else:
                g(f"cp.async.wait_group {S - 2};")
                g("bar.sync 0;")
                advance_stage(rd)
                addresses()
                load(0, fA2[nb], fB2[nb])
            mmas(fA2[kk % 2], fB2[kk % 2])
        g(f"add.u32 {kt}, {kt}, 1;")
        pl = g.reg("p")
        g(f"setp.lt.u32 {pl}, {kt}, {KTF};")
        g(f"@{pl} bra LUMEN_LOOP;")

        g.label("LUMEN_TAIL")
        pt = g.reg("p")
        g(f"setp.eq.u32 {pt}, {krag}, 0;")
        g(f"@{pt} bra LUMEN_EPI;")
        compute(True)

    # ------------------------------------------------------------------ epilogue
    g.label("LUMEN_EPI")
    g("cp.async.wait_group 0;")
    gq, t4 = g.reg("r"), g.reg("r")
    g(f"shr.u32 {gq}, {lane}, 2;")
    g(f"and.b32 {t4}, {lane}, 3;")
    row0, col0 = g.reg("r"), g.reg("r")
    g(f"mad.lo.u32 {row0}, {wm}, {WTM}, {gq};")
    g(f"add.u32 {row0}, {row0}, {m0};")
    g(f"shl.b32 {col0}, {t4}, 1;")
    g(f"mad.lo.u32 {col0}, {wn}, {WTN}, {col0};")
    g(f"add.u32 {col0}, {col0}, {n0};")
    pcol = []
    for ni in range(NI):
        p, c = g.reg("p"), g.reg("r")
        g(f"add.u32 {c}, {col0}, {ni * 8};")
        g(f"setp.lt.u32 {p}, {c}, {rN};")
        pcol.append(p)
    t32, cp0 = g.reg("r"), g.reg("rd")
    g(f"mad.lo.u32 {t32}, {row0}, {ldc}, {col0};")
    g(f"mul.wide.u32 {cp0}, {t32}, {esz};")
    g(f"add.s64 {cp0}, {cp0}, {pC};")
    rowstep = g.reg("rd")
    g(f"mul.wide.u32 {rowstep}, {ldc}, {8 * esz};")
    cvt = {"float16": "cvt.rn.f16x2.f32", "bfloat16": "cvt.rn.bf16x2.f32"}.get(out_dtype)
    prow = cp0
    for mi in range(MI):
        for h in range(2):
            r, pr = g.reg("r"), g.reg("p")
            g(f"add.u32 {r}, {row0}, {mi * 16 + 8 * h};")
            g(f"setp.lt.u32 {pr}, {r}, {rM};")
            for ni in range(NI):
                p = g.reg("p")
                g(f"and.pred {p}, {pr}, {pcol[ni]};")
                d = acc[mi][ni]
                lo, hi = d[2 * h], d[2 * h + 1]
                if cvt:
                    pk = g.reg("r")
                    g(f"{cvt} {pk}, {hi}, {lo};")
                    g(f"@{p} st.global.b32 [{prow}+{ni * 8 * esz}], {pk};")
                else:
                    g(f"@{p} st.global.v2.f32 [{prow}+{ni * 8 * esz}], {{{lo}, {hi}}};")
            nxt = g.reg("rd")
            g(f"add.s64 {nxt}, {prow}, {rowstep};")
            prow = nxt
    g("ret;")

    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen E2 GEMM {dtype} b_{b_layout} -> {out_dtype}, {cfg}",
            f"// declared order: {ORDER}, instruction {instr}",
            ".extern .shared .align 128 .b8 lumen_smem[];", "",
            ".visible .entry lumen_gemm(",
            "    .param .u64 p_A, .param .u64 p_B, .param .u64 p_C,",
            "    .param .u32 M, .param .u32 N, .param .u32 K,",
            "    .param .u32 lda, .param .u32 ldb, .param .u32 ldc)",
            f".maxntid {T}, 1, 1",
            "{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;",
            f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;",
            f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    return "\n".join(head + g.lines + ["}", ""])


# ====================================================================== pinned ptxas

_PTXAS: Optional[Tuple[str, str]] = None


def ptxas() -> Optional[Tuple[str, str]]:
    """(path, version) of the pinned ptxas (the one bundled with Triton; TRUESTAR_PTXAS
    overrides), or None (the driver JIT is then used and the record says so)."""
    global _PTXAS
    if _PTXAS is not None:
        return _PTXAS if _PTXAS[0] else None
    path = os.environ.get("TRUESTAR_PTXAS")
    if not path:
        try:
            import triton
            d = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
            for n in ("ptxas.exe", "ptxas"):
                if os.path.exists(os.path.join(d, n)):
                    path = os.path.join(d, n)
                    break
        except Exception:
            path = None
    if not path:
        _PTXAS = ("", "")
        return None
    out = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
    m = re.search(r"V(\d+\.\d+\.\d+)", out)
    _PTXAS = (path, m.group(1) if m else out.strip().splitlines()[-1])
    return _PTXAS


# ====================================================================== disk cache (2026-11-30)
#
# Every Lumen kernel used to be generated, validated and assembled again in every process: 11 timed
# schedules per float32 GEMM shape, about 0.12 s of validation and 0.1 s of ptxas each, so a small
# MLP's first result took 5.5 s of library duels and every warm restart paid them again (PROVISIONAL:
# profiled single processes 2026-11-30, not a locked bench; reports/compile_memory_0.3.md). Both
# results are pure functions of their inputs, so they are kept on disk next to Triton's binaries
# (TRUESTAR_CACHE_DIR/lumen):
#   * a validation is keyed on the exact PTX text, every argument of the validator and the sha256 of
#     gemm_validate.py's source: the same text under the same validator is the same proof (a changed
#     validator or generator gives a new key, and only passes are stored);
#   * a cubin is keyed on the exact PTX text, the arch, the pinned ptxas path and version and its
#     flags, and is stored with its own sha256, checked on every read.
# TRUESTAR_LUMEN_DISK_CACHE=0 turns both off. The float64 first call check of the program that
# launches the kernel is not affected: it runs in every process.

_VALIDATOR_ID: Optional[str] = None


def disk_cache_on() -> bool:
    """False when ``TRUESTAR_LUMEN_DISK_CACHE`` is 0, off, no or false; True otherwise (the default)."""
    return os.environ.get("TRUESTAR_LUMEN_DISK_CACHE", "1").strip().lower() not in ("0", "off", "no", "false")


def _disk_dir():
    from ..kernel.compiler import cache_dir
    return cache_dir() / "lumen"


# Every source a Lumen validation reads (the validator, the generators whose constants it reads:
# smem_bytes, ORDERS and their kstep, DTYPES, ORDER; the MMA models; the error types). A change to
# any of them gives every stored pass a new key (2026-11-30: a pass keyed on gemm_validate.py alone
# survived an edit of gemm_f32.smem_bytes).
#
# The key holds what decides a validation's verdict and nothing else (2026-12-08): the PTX text (the
# kernel itself, with its .target, so the device capability and every arch dependent choice of the
# generator are in it), the tag (the check and all its other arguments: config, layouts, epilogue,
# smem bytes, kstep, order) and these sources. Not the Truestar version: a version bump changes no
# kernel and no validator, and keying on it made every release miss its whole shipped library (the
# first call of a pip install validated every schedule again). Not the NumPy version: the validator
# runs the PTX symbolically on int64 and bool arrays only (addresses, leaf and node ids, all below
# 2**51), no float arithmetic, and NumPy's int64 arithmetic is exact and the same in every version,
# so a verdict cannot depend on it (another NumPy could only raise, never pass a wrong kernel). Not
# the Triton version: Lumen writes its own PTX and the validator never calls Triton (Triton's ptxas
# assembles the cubin, keyed on its version in ``assemble``). Line endings of the sources are
# normalized, so a checkout with CRLF files gives the key of the LF package.
_PROOF_SOURCES = ("gemm_validate.py", "gemm_f32.py", "gemm.py", "mma.py", "errors.py", "driver.py")
_PROOF_KEY_FORMAT = "lumen proof 2"
ASSEMBLE_FLAGS = ("-O3", "--fmad=false")


def _validator_id() -> str:
    global _VALIDATOR_ID
    if _VALIDATOR_ID is None:
        h = hashlib.sha256(f"{_PROOF_KEY_FORMAT}|".encode())
        here = os.path.dirname(os.path.abspath(__file__))
        for name in _PROOF_SOURCES:
            with open(os.path.join(here, name), "rb") as f:
                src = f.read().replace(b"\r\n", b"\n")
            h.update(name.encode() + b"|" + hashlib.sha256(src).digest())
        _VALIDATOR_ID = h.hexdigest()[:32]
    return _VALIDATOR_ID


def _write_atomic(path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def validated(ptx_text: str, tag: str, run) -> Dict:
    """``run()`` (a gemm_validate check of ``ptx_text``; it raises on a failure) or, when this exact
    text passed the same check under the same validator source before, its stored result
    (``"cached": True``). ``tag`` names the check and all its other arguments."""
    import json
    if not disk_cache_on():
        return run()
    key = hashlib.sha256(f"{tag}|{_validator_id()}|".encode() + ptx_text.encode()).hexdigest()[:40]
    path = _disk_dir() / f"v_{key}.json"
    try:
        with open(path) as f:
            d = json.load(f)
        if d.get("key") == key and d.get("passed") is True:
            stats["validations_cached"] = stats.get("validations_cached", 0) + 1
            return dict(d.get("info") or {}, cached=True)
    except (OSError, ValueError):
        pass
    got = _shipped_json(f"v_{key}.json")
    if got is not None and got.get("key") == key and got.get("passed") is True:
        stats["validations_shipped"] = stats.get("validations_shipped", 0) + 1
        return dict(got.get("info") or {}, cached=True)
    info = run()
    body = json.dumps({"key": key, "passed": True, "info": info}, default=str).encode()
    try:
        _write_atomic(path, body)
    except OSError:
        pass
    _ship_record(f"v_{key}.json", body)
    return info


# Validations and cubins built ahead of time and shipped with the package (package data, read only:
# not a cache, so a new TRUESTAR_CACHE_DIR still finds them, as every install does). The schedules'
# PTX does not depend on the GEMM's shape, so the entries serve every model whose GEMMs time the
# same schedules. A validation entry is the one validated() stores, under the same key (the PTX
# text, the check and the validator's own sources, see _validator_id); a cubin entry is keyed on the
# arch, the ptxas version, the flags and the PTX text (``p_``: no install path in the key) and
# carries its sha256. Built by scripts/build_aot_library.py (TRUESTAR_AOT_RECORD); after an edit of
# a proof source only, scripts/rekey_lumen_validations.py validates the shipped entries again on the
# CPU under the new key. TRUESTAR_AOT=0 turns them off.
#
# Validations do not depend on the stack (see _PROOF_SOURCES) and sit in ``shipped/`` itself; a
# cubin is the work of one ptxas (Triton's bundled one) for one arch, so cubins sit in that ptxas
# and arch's directory ``shipped/ptxas-<version>_<arch>/``, and each release build machine adds its
# own without touching another's. The name needs no Triton import: prebuild workers get the pinned
# ptxas from their parent and never import Triton (an import there cost every process with Lumen
# GEMMs about 0.13 s of its first result, L40S, 2026-12-09).
SHIPPED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shipped")
_shipped_names = None
_stack_names: Dict[str, frozenset] = {}


def _stack_sub(arch: str) -> str:
    """The directory (under SHIPPED) of the cubins the pinned ptxas makes for ``arch``."""
    pa = ptxas()
    if pa is None:
        return "_no_ptxas"
    return re.sub(r"[^A-Za-z0-9.+_-]", "_", f"ptxas-{pa[1]}_{arch}")


def _stack_has(sub: str, name: str) -> bool:
    if not _shipped_on():
        return False
    d = os.path.join(SHIPPED, sub)          # listed once per process and directory
    got = _stack_names.get(d)
    if got is None:
        try:
            got = frozenset(os.listdir(d))
        except OSError:
            got = frozenset()
        _stack_names[d] = got
    return name in got


def _shipped_on() -> bool:
    return os.environ.get("TRUESTAR_AOT", "1").strip().lower() not in ("0", "off", "false", "no")


def _shipped_has(name: str) -> bool:
    global _shipped_names
    if not _shipped_on():
        return False
    if _shipped_names is None:
        try:
            _shipped_names = frozenset(os.listdir(SHIPPED))
        except OSError:
            _shipped_names = frozenset()
    return name in _shipped_names


def _shipped_json(name: str):
    import json
    if not _shipped_has(name):
        return None
    try:
        with open(os.path.join(SHIPPED, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _ship_record(name: str, data: bytes, sub: str = "") -> None:
    """Builder only: the entry into TRUESTAR_AOT_RECORD/lumen (a cubin into its stack's ``sub``)."""
    out = os.environ.get("TRUESTAR_AOT_RECORD")
    if not out:
        return
    try:
        from pathlib import Path
        d = Path(out) / "lumen" / sub
        d.mkdir(parents=True, exist_ok=True)
        _write_atomic(d / name, data)
    except OSError:
        pass


def assemble(ptx_text: str, arch: str) -> Tuple[bytes, Dict]:
    """ptx -> cubin with the pinned ptxas, --fmad=false -O3. Fails (TS1605) on register spills.
    A cubin this ptxas made from the same text for the same arch is read back from the disk cache."""
    import json
    pa = ptxas()
    if pa is None:
        raise LumenError("TS1605", "no ptxas found (Triton's bundled ptxas or TRUESTAR_PTXAS)")
    path = None
    if disk_cache_on():
        key = hashlib.sha256(f"{arch}|{pa[0]}|{pa[1]}|{' '.join(ASSEMBLE_FLAGS)}|".encode() + ptx_text.encode()).hexdigest()[:40]
        path = _disk_dir() / f"a_{key}"
        try:
            with open(str(path) + ".json") as f:
                d = json.load(f)
            with open(str(path) + ".cubin", "rb") as f:
                image = f.read()
            if d.get("key") == key and d.get("sha256") == hashlib.sha256(image).hexdigest():
                stats["assembles_cached"] = stats.get("assembles_cached", 0) + 1
                return image, dict(d["info"])
        except (OSError, ValueError, KeyError):
            pass
    pkey = hashlib.sha256(f"{arch}|{pa[1]}|{' '.join(ASSEMBLE_FLAGS)}|".encode() + ptx_text.encode()).hexdigest()[:40]
    sub = _stack_sub(arch)
    got = None
    if _stack_has(sub, f"p_{pkey}.json") and _stack_has(sub, f"p_{pkey}.cubin"):
        try:
            with open(os.path.join(SHIPPED, sub, f"p_{pkey}.json")) as f:
                got = json.load(f)
        except (OSError, ValueError):
            got = None
    if got is not None and got.get("key") == pkey:
        try:
            with open(os.path.join(SHIPPED, sub, f"p_{pkey}.cubin"), "rb") as f:
                image = f.read()
            if got.get("sha256") == hashlib.sha256(image).hexdigest():
                stats["assembles_shipped"] = stats.get("assembles_shipped", 0) + 1
                return image, dict(got["info"])
        except (OSError, KeyError):
            pass
    image, info = _assemble(ptx_text, arch, pa)
    if os.environ.get("TRUESTAR_AOT_RECORD"):
        _ship_record(f"p_{pkey}.cubin", image, sub)
        _ship_record(f"p_{pkey}.json", json.dumps(
            {"key": pkey, "sha256": hashlib.sha256(image).hexdigest(), "info": info}).encode(), sub)
    if path is not None:
        try:
            from pathlib import Path
            _write_atomic(Path(str(path) + ".cubin"), image)
            _write_atomic(Path(str(path) + ".json"), json.dumps(
                {"key": key, "sha256": hashlib.sha256(image).hexdigest(), "info": info}).encode())
        except OSError:
            pass
    return image, info


def _ptxas_run(ptx_text: str, arch: str, pa) -> Tuple[bytes, str]:
    """(cubin image, ptxas -v log) of the pinned ptxas with ASSEMBLE_FLAGS; TS1605 when it fails."""
    with tempfile.TemporaryDirectory(prefix="lumen_") as d:
        src, dst = os.path.join(d, "k.ptx"), os.path.join(d, "k.cubin")
        with open(src, "w") as f:
            f.write(ptx_text)
        r = subprocess.run([pa[0], f"-arch={arch}", *ASSEMBLE_FLAGS, "-v", src, "-o", dst],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise LumenError("TS1605", f"ptxas failed: {r.stderr.strip()[-2000:]}")
        with open(dst, "rb") as f:
            image = f.read()
    return image, r.stderr + r.stdout


def _assemble(ptx_text: str, arch: str, pa) -> Tuple[bytes, Dict]:
    image, log = _ptxas_run(ptx_text, arch, pa)
    regs = re.search(r"Used (\d+) registers", log)
    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    info = {"ptxas": pa[1], "flags": " ".join(ASSEMBLE_FLAGS), "regs": int(regs.group(1)) if regs else None,
            "spill_stores": int(spill.group(1)) if spill else 0}
    if info["spill_stores"]:
        raise LumenError("TS1605", f"ptxas spilled {info['spill_stores']} bytes of registers")
    from . import fuseaudit                 # 05-35: the machine code keeps the PTX's fused ops only
    rec = fuseaudit.check(ptx_text, image, f"{arch} kernel",
                          reassemble=lambda text: _ptxas_run(text, arch, pa)[0])
    info["fma_audit"] = rec["status"] if rec["status"] != "checked" else ",".join(
        f"{k}:{v}" for k, v in rec["verdict"].items())
    return image, info


# ====================================================================== compile and launch

@dataclass
class GemmKernel:
    """A built half precision Lumen GEMM: its config, dtypes, B layout, target arch, PTX, the build
    record and, once loaded, the CUDA function, launcher and module.
    """
    cfg: GemmConfig
    dtype: str
    b_layout: str
    out_dtype: str
    arch: str
    ptx: str
    record: Dict
    fn: "driver.Function" = None
    launcher: "driver.Launcher" = None
    module: "driver.Module" = None

    def grid(self, M: int, N: int) -> int:
        """The number of blocks for an M x N output.

        Args:
            M: rows.
            N: columns.

        Returns:
            The block count.
        """
        return -(-M // self.cfg.BM) * -(-N // self.cfg.BN)


_cache: Dict[tuple, GemmKernel] = {}
_lock = threading.Lock()
stats = {"compiles": 0, "codegen_s": 0.0, "validate_s": 0.0, "assemble_s": 0.0}


def compile_gemm(cfg: GemmConfig, dtype: str, b_layout: str = "kn", out_dtype: Optional[str] = None,
                 arch: Optional[str] = None, device: int = 0, validate: bool = True,
                 load: bool = True) -> GemmKernel:
    """Generate, validate (gemm_validate.check), assemble with the pinned ptxas and load."""
    out_dtype = out_dtype or dtype
    arch = arch or driver.arch(device)
    pa = ptxas()
    key = (cfg, dtype, b_layout, out_dtype, arch, device, pa, load)
    with _lock:
        k = _cache.get(key)
    if k is not None:
        return k
    t0 = time.perf_counter()
    text = generate(cfg, dtype, b_layout, out_dtype, arch)
    require_sm80_forms(text, arch, f"{dtype} GEMM {cfg}")
    t1 = time.perf_counter()
    vinfo = {}
    if validate:
        from . import gemm_validate
        vinfo = validated(text, f"check|{cfg!r}|{dtype}|{b_layout}|{out_dtype}|smem {cfg.smem_bytes()}|{ORDER}",
                          lambda: gemm_validate.check(text, cfg, dtype, b_layout, out_dtype))
    t2 = time.perf_counter()
    model = mma.resolve(mma.Native(), arch, DTYPES[dtype])
    record = {"order": str(ORDER), "sem": str(model), "config": str(cfg), "arch": arch,
              "same_bits_archs": mma.same_bits_archs(arch, DTYPES[dtype]) if arch in mma.ARCH_GEN
              else [arch], "ptx_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "validated": bool(validate), "validator": vinfo}
    k = GemmKernel(cfg, dtype, b_layout, out_dtype, arch, text, record)
    if load:
        if pa is not None:
            image, info = assemble(text, arch)
            record.update(info)
            record["assembler"] = "ptxas"
            k.module = driver.Module(image, device)
        else:
            record["assembler"] = "driver jit (no pinned ptxas found)"
            k.module = driver.Module(text, device)
        k.fn = k.module.function("lumen_gemm")
        smem = cfg.smem_bytes()
        if smem > 48 * 1024:
            k.fn.set_max_dynamic_smem(smem)
        k.launcher = driver.Launcher(k.fn, ["p", "p", "p", "i", "i", "i", "i", "i", "i"])
    t3 = time.perf_counter()
    stats["compiles"] += 1
    stats["codegen_s"] += t1 - t0
    stats["validate_s"] += t2 - t1
    stats["assemble_s"] += t3 - t2
    record["fingerprint"] = hashlib.sha256(
        f"{ORDER}|{model}|{record.get('ptxas', '')}|{record['ptx_sha256']}".encode()).hexdigest()[:16]
    with _lock:
        _cache[key] = k
    return k


# Default schedules (measured on an L4 and the RTX 5070 Ti, docs/LUMEN.md section 10). Every one
# gives the same bits as every other: the order does not mention them.
# 12-04 (L40S, CUDA graph timing, same bits): the fragment pipeline is 3 to 23% faster on every
# large and mid block measured, and 256 x 128 blocks in raster groups of 16 are the fastest big
# block (0.94 to 0.96x cuBLAS on 4096 x 11008 x 4096, from 0.85 to 0.87x).
CONFIGS = {
    "huge": GemmConfig(256, 128, 32, 4, 2, 3, group_m=16, fragpipe=True),
    "large": GemmConfig(128, 128, 32, 2, 2, 4, fragpipe=True),
    "wide": GemmConfig(128, 256, 32, 2, 4, 3),
    "mid": GemmConfig(64, 128, 32, 2, 2, 4, fragpipe=True),
    "small": GemmConfig(64, 64, 64, 2, 2, 4),
    "decode": GemmConfig(16, 64, 64, 1, 2, 6),
    "decode32": GemmConfig(32, 64, 64, 1, 2, 6),
}

_tuned: Dict[tuple, GemmConfig] = {}


def pick_config(M: int, N: int, K: int, sms: int = 58) -> GemmConfig:
    """The config for a GEMM shape: a tuned one when known, else a default chosen from M and the block
    count against the SM count.

    Args:
        M: rows.
        N: columns.
        K: the summed length.
        sms: the SM count of the GPU.

    Returns:
        The config.
    """
    t = _tuned.get((M, N, K))
    if t is not None:
        return t
    if M <= 16:
        return CONFIGS["decode"]
    if M <= 32:
        return CONFIGS["decode32"]
    if -(-M // 256) * -(-N // 128) >= 4 * sms:
        return CONFIGS["huge"]
    tiles = -(-M // 128) * -(-N // 128)
    if tiles >= 2 * sms:
        return CONFIGS["large"]
    if -(-M // 64) * -(-N // 128) >= sms:
        return CONFIGS["mid"]
    return CONFIGS["small"]


def _check_operand(t, name: str):
    if t.dim() != 2:
        raise Unsupported("TS1600", f"{name}: 2D tensors only (got {t.dim()}D)")
    refuse_over_i32(t, name)               # element offsets are 32 bit in the PTX
    if t.stride(1) != 1:
        raise Unsupported("TS1600", f"{name}: the last axis must be contiguous")
    if t.stride(0) % 8 or t.data_ptr() % 16:
        raise Unsupported("TS1600", f"{name}: row stride must be a multiple of 8 elements and the "
                                    f"base 16 byte aligned")


# The launch of a signature that passed every check of ``matmul`` before (2026-12-04: the checks,
# the kernel lookup and the stream query were 20 us of host time per call, more than the kernel of
# a 1024 cubed GEMM). Keyed on everything those checks read except the data pointers: dtypes,
# devices, shapes, strides, the layout, the output's dtype and the schedule. The pointer checks (16
# byte aligned operands) run on every call; a miss or a failed pointer check takes the full path.
_launches: Dict[tuple, tuple] = {}
_LAUNCHES_MAX = 4096


def _signature(a, b, b_layout, out_dtype, config, out, validate):
    return (a.dtype, b.dtype, a.device, b.device, a.shape, a.stride(), b.shape, b.stride(), b_layout,
            out_dtype, config, validate,
            None if out is None else (out.dtype, out.device, out.shape, out.stride()))


def matmul(a, b, b_layout: str = "kn", out_dtype: Optional[str] = None,
           config: Optional[GemmConfig] = None, out=None, validate: bool = True):
    """C = A @ B (b_layout kn, b [K, N]) or A @ B.T (nk, b [N, K]) on CUDA float16 / bfloat16
    tensors with float32 accumulation in the declared order ORDER; returns C in out_dtype
    (default: the operand dtype; "float32" keeps the accumulator)."""
    import torch
    sig = _signature(a, b, b_layout, out_dtype, config, out, validate) if config is not None else None
    hit = _launches.get(sig) if sig is not None else None
    if hit is not None:
        k, grid, threads, smem, M, N, K, lda, ldb, odt, di, oal = hit
        pa, pb = a.data_ptr(), b.data_ptr()
        if out is None:
            out = torch.empty((M, N), dtype=odt, device=a.device)
        pc = out.data_ptr()
        if not (pa % 16 or pb % 16 or pc % oal):
            driver.ensure_context(di)
            k.launcher((grid, 1, 1), (threads, 1, 1), [pa, pb, pc, M, N, K, lda, ldb, out.stride(0)],
                       torch._C._cuda_getCurrentRawStream(di), smem=smem)
            return out
    dt = str(a.dtype).replace("torch.", "")
    if dt not in DTYPES or str(b.dtype).replace("torch.", "") != dt:
        raise Unsupported("TS1600", f"Lumen GEMM takes float16 or bfloat16 operands of one dtype "
                                    f"(got {a.dtype}, {b.dtype})")
    _check_operand(a, "a")
    _check_operand(b, "b")
    M, K = a.shape
    if b_layout == "kn":
        K2, N = b.shape
    else:
        N, K2 = b.shape
    if K != K2:
        raise ValueError(f"[TS023] inner sizes differ: {K} and {K2}")
    if K % 8 or N % 8:
        raise Unsupported("TS1600", f"K and N must be multiples of 8 (got K={K}, N={N})")
    if M * N > I32_MAX:                    # C offsets are 32 bit in the PTX
        raise Unsupported("TS1600", f"{M} x {N} outputs do not fit 32 bit offsets")
    if b.device != a.device:
        raise Unsupported("TS1600", f"b: on {b.device}, a is on {a.device}")
    out_dtype = out_dtype or dt
    if out_dtype not in OUT_ESIZE:
        raise Unsupported("TS1600", f"output dtype {out_dtype}")
    dev = a.device
    odt = getattr(torch, out_dtype)
    if out is not None:
        # the kernel stores out_dtype elements, 2 per store, at row stride out.stride(0): anything
        # else would be written as the wrong type or out of place
        refuse_over_i32(out, "out")
        if out.dtype != odt or tuple(out.shape) != (M, N) or out.device != dev:
            raise Unsupported("TS1600", f"out must be a [{M}, {N}] {out_dtype} tensor on {dev} "
                                        f"(got {list(out.shape)} {out.dtype} on {out.device})")
        if N > 1 and (out.stride(1) != 1 or (M > 1 and out.stride(0) % 2)):
            raise Unsupported("TS1600", "out: the last axis must be contiguous and the row stride even")
    if out is None:
        out = torch.empty((M, N), dtype=odt, device=dev)
    if M == 0 or N == 0:
        return out
    if out.data_ptr() % (2 * OUT_ESIZE[out_dtype]):
        raise Unsupported("TS1600", f"out: base not {2 * OUT_ESIZE[out_dtype]} byte aligned")
    di = dev.index or 0
    cfg = config or pick_config(M, N, K, driver.sm_count(di))
    k = compile_gemm(cfg, dt, b_layout, out_dtype, device=di, validate=validate)
    driver.ensure_context(di)
    k.launcher((k.grid(M, N), 1, 1), (cfg.threads, 1, 1),
               [a.data_ptr(), b.data_ptr(), out.data_ptr(), M, N, K, a.stride(0), b.stride(0),
                out.stride(0)], torch._C._cuda_getCurrentRawStream(di), smem=cfg.smem_bytes())
    if sig is not None and len(_launches) < _LAUNCHES_MAX:
        _launches[sig] = (k, k.grid(M, N), cfg.threads, cfg.smem_bytes(), M, N, K, a.stride(0), b.stride(0),
                          odt, di, 2 * OUT_ESIZE[out_dtype])
    return out


def spec(a, b, arch: str, dtype: str = "float16", b_layout: str = "kn",
         out_dtype: Optional[str] = None):
    """CPU spec bits of matmul: mma.emulate_chain under the arch's native model in ORDER (K
    padded with zeros to a multiple of 16), then the epilogue cvt.rn. a, b: float arrays holding
    operand values. Returns float64 values of out_dtype."""
    import numpy as np
    from .types import round_to
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if b_layout == "nk":
        b = b.T
    K = a.shape[1]
    pad = (-K) % ORDER.kstep
    if pad:
        a = np.concatenate([a, np.zeros((a.shape[0], pad))], 1)
        b = np.concatenate([b, np.zeros((pad, b.shape[1]))], 0)
    accv = mma.emulate_chain(a, b, mma.Native(), arch, DTYPES[dtype]).astype(np.float64)
    out_dtype = out_dtype or dtype
    if out_dtype == "float32":
        return accv
    return round_to({"float16": "f16", "bfloat16": "bf16"}[out_dtype], accv, "rne")
