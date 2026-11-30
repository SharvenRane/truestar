"""Lumen decode attention: o = softmax(scale * q k^T) v for a few query rows against a long KV
cache, written directly in PTX (mma.sync bf16 / f16, ldmatrix, cp.async, an ordered split KV
combine inside the same kernel).

    from truestar.lumen import decode
    o = decode.attention(q, k, v, scale)    # q [..., R, D], k / v [..., N, D], R <= 16

Shape (the decode of a grouped query model): one program (CTA) owns one KV head of one batch
entry and one chunk of keys. Every query row that reads that KV head (the G query heads of grouped
query attention times the T query positions, at most 16 rows) is one row of a single m16n8k16
tile, so the keys and values of a head are read once for all its query heads ("packed GQA").

**Declared order (DECODE_ORDER), the whole numerics of one output row.** With scale2 =
fl(scale * log2(e)) and N keys:

1. Chunks: keys are cut into chunks of C = kv_chunk(N) keys (about 4 chunks up to 2048 keys,
   about 16 above), S = ceil(N / C) chunks. C depends
   on N only (never on the batch, the head count, the SM count or the mode), so the result of a
   row does not depend on what else is in the launch (batch invariant).
2. Inside a chunk, the 16 key groups g = 0, 1, ... (16 consecutive keys each) are dealt to the W
   warps round robin (group g to warp g mod W). Each warp runs an online softmax over its groups
   in ascending order: s = fl(dot * scale2) where dot is the mma.sync chain over the head dim in
   ascending 16 element steps from +0 (the arch's native fused dot model, mma.native_model);
   masked keys (past the chunk) are -inf; m' = max(m, rowmax(s)); a = ex2(m - m');
   p = ex2(s - m'); l = fma(l, a, ((p0 + p1) + p2) + p3) per lane (4 lanes of a row hold 4 keys
   each of a group, in key order 2t, 2t + 1, 8 + 2t, 9 + 2t); acc = acc * a, then
   acc += mma(bf16(p), v) (p rounded to the value dtype, the instruction's native sum).
   At the end of the chunk a row's 4 lane sums combine as (l + l^1) then (+ l^2) (butterfly).
3. Warps of a chunk combine in warp order 0 .. W-1: M = max of m_w; weight w_w = ex2(m_w - M);
   L = fma(l_w, w_w, L) and O = fma(o_w, w_w, O) from +0, ascending w.
4. Chunks combine the same way in chunk order 0 .. S-1 (step 3 with chunks for warps), by the
   last program of the head to finish (an atomic ticket elects it; the order never depends on
   which program is last). With S = 1 this step is skipped.
5. o = div.rn(O, L), rounded to the output dtype (cvt.rn).

Exponentials are ex2.approx.f32 (no ftz), a native approximation named as such; every other float
op carries .rn and ptxas runs with --fmad=false, so the assembler cannot fuse or reorder anything.
W (warps per CTA, part of the order) is pinned per head dim in CONFIGS; the pipeline depth
(stages) is a schedule parameter that cannot change a bit. A row's bits are therefore a function
of (its q row, the head's K and V, N, D, dtype, arch) only: run to run, alone or batched, and with
any number of other query rows in the tile (mma rows are independent).

Opt in: TRUESTAR_LUMEN_DECODE=1 (or TRUESTAR_LUMEN=1) routes a compiled decode attention kernel
(kernel IR attention plan, docs/KERNEL_IR.md) here (route_decode); Triton stays the default.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import driver
from .errors import LumenError, Unsupported
from .gemm import _G, assemble, ptxas

DTYPES = {"float16": "f16", "bfloat16": "bf16"}
LOG2E = 1.4426950408889634
NEG_INF = "0fFF800000"
ZERO = "0f00000000"
GROUP = 16                 # keys per warp step (one m16n8k16 k extent of the P @ V product)
MAX_ROWS = 16              # query rows per program (one mma tile)
SPLIT_PARTS = 16           # most chunks per head (the long context side of split_parts)
SHORT_PARTS = 4            # chunks per head up to SHORT_KEYS keys
SHORT_KEYS = 2048
# split_parts(N) chosen 2026-11-28 on the RTX 5070 Ti from a sweep over 4, 8, 16, 32 chunks on
# 1024, 4096 and 16384 keys at batch 1 and 8 (score: geomean against graphed cuDNN SDPA), checked
# on held out 1536, 3072 and 6144 keys (0.888x against 0.866x for a flat 16). It may depend on N
# only: batch 1 wants many chunks (programs to fill the GPU), batch 8 few (combine cost), and at
# 3072 to 4096 keys no rule of N serves both (batch 8 at 3072 keys stays 0.64x).
HEAD_DIMS = (64, 128)


@dataclass(frozen=True)
class DecodeConfig:
    """warps is part of the declared order (step 2 deals key groups to warps); stages is the
    per warp cp.async ring depth, a schedule parameter only."""
    warps: int = 4
    stages: int = 2

    @property
    def threads(self) -> int:
        return 32 * self.warps

    def __str__(self):
        return f"W{self.warps}_S{self.stages}"


# Pinned per head dim (the order names W, so it may never be chosen by timing or by the GPU).
CONFIGS = {64: DecodeConfig(4, 3), 128: DecodeConfig(4, 3)}


def kv_chunk(N: int, warps: int = 4) -> int:
    """Keys per chunk for a context of N keys: a multiple of one CTA tile (16 keys per warp),
    about split_parts(N) chunks. A pure function of N (and the pinned warp count)."""
    tile = GROUP * warps
    return tile * max(1, -(-N // (tile * split_parts(N))))


def split_parts(N: int) -> int:
    """Target chunk count of a context of N keys (see SHORT_KEYS)."""
    return SHORT_PARTS if N <= SHORT_KEYS else SPLIT_PARTS


def order_text(D: int) -> str:
    cfg = CONFIGS[D]
    return (f"decode_online_softmax(chunk=kv_chunk(N, {cfg.warps}), group={GROUP}, "
            f"warps={cfg.warps} round robin, warp combine ascending, chunk combine ascending, "
            f"dot=mma_chain(kstep=16, k=ascending, init=+0), exp=ex2.approx, p=cvt.rn)")


# ====================================================================== PTX generation

def _smem_bytes(D: int, cfg: DecodeConfig) -> int:
    ring = cfg.warps * cfg.stages * 2 * GROUP * D * 2
    comb = cfg.warps * _comb_warp_bytes(D) + 16
    return max(ring, comb)


def _comb_row(D: int) -> int:
    """Floats per row of a warp's combine area (padded against bank conflicts)."""
    return D + 8


def _comb_warp_bytes(D: int) -> int:
    return (32 + MAX_ROWS * _comb_row(D)) * 4


PARAMS = (["p_q", "p_k", "p_v", "p_o", "p_ws", "p_tk"],
          ["N", "R", "T", "C", "S", "nb1", "nb2", "scale2",
           "sq0", "sq1", "sq2", "sqf", "sqi", "sk0", "sk1", "sk2", "skj",
           "sv0", "sv1", "sv2", "svj", "so0", "so1", "so2", "sof", "soi"])


def generate(D: int, dtype: str, cfg: DecodeConfig, arch: str) -> str:
    """PTX of the decode attention kernel for head dim D (64 or 128), operand dtype dtype."""
    from .ptx import ptx_version
    if dtype not in DTYPES:
        raise Unsupported("TS1600", f"Lumen decode attention dtype {dtype} (float16, bfloat16)")
    if D not in HEAD_DIMS:
        raise Unsupported("TS1600", f"Lumen decode attention head dim {D} (64 or 128)")
    fmt = DTYPES[dtype]
    W, ST = cfg.warps, cfg.stages
    L = D * 2                      # bytes per shared row (one key)
    KT = GROUP * L                 # bytes of one K (or V) group tile
    STAGE = 2 * KT
    CPR = D // 8                   # 16 byte chunks per row
    RPP = 32 // CPR                # rows per pass of a warp's 32 lanes
    PASSES = GROUP // RPP
    KK = D // 16
    NT = D // 8                    # n tiles of the P @ V product
    CR = _comb_row(D)
    CWB = _comb_warp_bytes(D)
    FLAG = W * CWB
    PART = 32 + MAX_ROWS * D       # floats of one chunk's partial in the workspace
    mma = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
    cvt = f"cvt.rn.{fmt}x2.f32"
    g = _G()
    R_ = g.reg

    # ------------------------------------------------------------------ parameters
    ptr = {}
    for n in PARAMS[0]:
        r = R_("rd")
        g(f"ld.param.u64 {r}, [{n}];")
        g(f"cvta.to.global.u64 {r}, {r};")
        ptr[n] = r
    u = {}
    for n in PARAMS[1]:
        r = R_("r")
        g(f"ld.param.u32 {r}, [{n}];")
        u[n] = r
    scale2 = R_("f")
    g(f"mov.b32 {scale2}, {u['scale2']};")
    tid, warp, lane = R_("r"), R_("r"), R_("r")
    g(f"mov.u32 {tid}, %tid.x;")
    g(f"shr.u32 {warp}, {tid}, 5;")
    g(f"and.b32 {lane}, {tid}, 31;")
    sidx, bh = R_("r"), R_("r")
    g(f"mov.u32 {sidx}, %ctaid.x;")
    g(f"mov.u32 {bh}, %ctaid.y;")
    g.comment("batch indices of this program: bh = (b0 * nb1 + b1) * nb2 + b2")
    b0, b1, b2, t1 = R_("r"), R_("r"), R_("r"), R_("r")
    g(f"rem.u32 {b2}, {bh}, {u['nb2']};")
    g(f"div.u32 {t1}, {bh}, {u['nb2']};")
    g(f"rem.u32 {b1}, {t1}, {u['nb1']};")
    g(f"div.u32 {b0}, {t1}, {u['nb1']};")

    def base(p: str, s0: str, s1: str, s2: str) -> str:
        """p + 2 * (b0 * s0 + b1 * s1 + b2 * s2) as a 64 bit address."""
        acc = R_("rd")
        g(f"mul.wide.u32 {acc}, {b0}, {u[s0]};")
        for bi, sn in ((b1, s1), (b2, s2)):
            t = R_("rd")
            g(f"mul.wide.u32 {t}, {bi}, {u[sn]};")
            g(f"add.s64 {acc}, {acc}, {t};")
        g(f"shl.b64 {acc}, {acc}, 1;")
        g(f"add.s64 {acc}, {acc}, {ptr[p]};")
        return acc

    qb = base("p_q", "sq0", "sq1", "sq2")
    kb = base("p_k", "sk0", "sk1", "sk2")
    vb = base("p_v", "sv0", "sv1", "sv2")
    ob = base("p_o", "so0", "so1", "so2")

    g.comment("this program's chunk of keys [j0, j1)")
    j0, j1, nk, ng, nsteps = R_("r"), R_("r"), R_("r"), R_("r"), R_("r")
    g(f"mul.lo.u32 {j0}, {sidx}, {u['C']};")
    g(f"add.u32 {j1}, {j0}, {u['C']};")
    g(f"min.u32 {j1}, {j1}, {u['N']};")
    g(f"sub.u32 {nk}, {j1}, {j0};")
    g(f"add.u32 {ng}, {nk}, {GROUP - 1};")
    g(f"shr.u32 {ng}, {ng}, 4;")
    pe = R_("p")
    g(f"mov.u32 {nsteps}, 0;")
    g(f"setp.gt.u32 {pe}, {ng}, {warp};")
    tq = R_("r")
    g(f"sub.u32 {tq}, {ng}, {warp};")
    g(f"add.u32 {tq}, {tq}, {W - 1};")
    g(f"div.u32 {tq}, {tq}, {W};")
    g(f"selp.u32 {nsteps}, {tq}, 0, {pe};")

    # ------------------------------------------------------------------ fragment lane indices
    gq, t4 = R_("r"), R_("r")
    g(f"shr.u32 {gq}, {lane}, 2;")
    g(f"and.b32 {t4}, {lane}, 3;")

    def row_off(r: str, sf: str, si: str) -> str:
        """element offset f * sf + i * si of query row r = f * T + i (32 bit)."""
        f, i, o = R_("r"), R_("r"), R_("r")
        g(f"div.u32 {f}, {r}, {u['T']};")
        g(f"rem.u32 {i}, {r}, {u['T']};")
        g(f"mul.lo.u32 {o}, {f}, {u[sf]};")
        g(f"mad.lo.u32 {o}, {i}, {u[si]}, {o};")
        return o

    g.comment("q fragments (A operand, rows g and g + 8), straight from global; rows >= R are 0")
    qa = [[R_("r") for _ in range(4)] for _ in range(KK)]
    for h in range(2):
        r = R_("r")
        g(f"add.u32 {r}, {gq}, {8 * h};")
        pr = R_("p")
        g(f"setp.lt.u32 {pr}, {r}, {u['R']};")
        o = row_off(r, "sqf", "sqi")
        g(f"shl.b32 {o}, {o}, 1;")
        cb = R_("r")
        g(f"shl.b32 {cb}, {t4}, 2;")          # 2 elements of 2 bytes per lane
        g(f"add.u32 {o}, {o}, {cb};")
        a = R_("rd")
        g(f"cvt.u64.u32 {a}, {o};")
        g(f"add.s64 {a}, {a}, {qb};")
        for kk in range(KK):
            for hi in range(2):
                reg = qa[kk][h + 2 * hi]
                g(f"mov.b32 {reg}, 0;")
                g(f"@{pr} ld.global.nc.b32 {reg}, [{a}+{(kk * 16 + 8 * hi) * 2}];")

    # ------------------------------------------------------------------ per lane cp.async slots
    g.comment("cp.async slots: pass i copies row i * RPP + lr of the 16 key group, chunk lc")
    lr, lc = R_("r"), R_("r")
    g(f"shr.u32 {lr}, {lane}, {CPR.bit_length() - 1};")
    g(f"and.b32 {lc}, {lane}, {CPR - 1};")
    sbase = R_("r")
    g(f"mov.u32 {sbase}, lumen_smem;")
    ring = R_("r")
    g(f"mul.lo.u32 {ring}, {warp}, {ST * STAGE};")
    g(f"add.u32 {ring}, {ring}, {sbase};")
    soff = []
    for i in range(PASSES):
        row, x, o = R_("r"), R_("r"), R_("r")
        g(f"add.u32 {row}, {lr}, {i * RPP};")
        g(f"and.b32 {x}, {row}, 7;")
        g(f"xor.b32 {x}, {x}, {lc};")
        g(f"shl.b32 {x}, {x}, 4;")
        g(f"mad.lo.u32 {o}, {row}, {L}, {x};")
        g(f"add.u32 {o}, {o}, {ring};")
        soff.append(o)

    def lane_ptr(bp: str, sj: str) -> Tuple[str, str, str]:
        """(pointer of pass 0 of this warp's first group, byte step per pass, byte step per
        group step of this warp)."""
        e = R_("r")
        g(f"mad.lo.u32 {e}, {warp}, {GROUP}, {lr};")
        g(f"add.u32 {e}, {e}, {j0};")
        a = R_("rd")
        g(f"mul.wide.u32 {a}, {e}, {u[sj]};")
        c8 = R_("rd")
        g(f"mul.wide.u32 {c8}, {lc}, 8;")
        g(f"add.s64 {a}, {a}, {c8};")
        g(f"shl.b64 {a}, {a}, 1;")
        g(f"add.s64 {a}, {a}, {bp};")
        ps, ss = R_("rd"), R_("rd")
        g(f"mul.wide.u32 {ps}, {u[sj]}, {2 * RPP};")
        g(f"mul.wide.u32 {ss}, {u[sj]}, {2 * GROUP * W};")
        return a, ps, ss

    kp, kps, kss = lane_ptr(kb, "skj")
    vp, vps, vss = lane_ptr(vb, "svj")

    # ldmatrix lane offsets inside a stage: K (no trans) and V (trans); swizzle = chunk ^ (row & 7)
    l8, jm = R_("r"), R_("r")
    g(f"and.b32 {l8}, {lane}, 7;")
    g(f"shr.u32 {jm}, {lane}, 3;")
    jlo, jhi = R_("r"), R_("r")
    g(f"and.b32 {jlo}, {jm}, 1;")
    g(f"shr.u32 {jhi}, {jm}, 1;")
    rowk, rowv = R_("r"), R_("r")
    g(f"mad.lo.u32 {rowk}, {jhi}, 8, {l8};")
    g(f"mad.lo.u32 {rowv}, {jlo}, 8, {l8};")
    offk, offv = [], []
    for kk in range(KK):
        c, o = R_("r"), R_("r")
        g(f"add.u32 {c}, {jlo}, {2 * kk};")
        g(f"xor.b32 {c}, {c}, {l8};")
        g(f"shl.b32 {c}, {c}, 4;")
        g(f"mad.lo.u32 {o}, {rowk}, {L}, {c};")
        g(f"add.u32 {o}, {o}, {ring};")
        offk.append(o)
    for n2 in range(KK):
        c, o = R_("r"), R_("r")
        g(f"add.u32 {c}, {jhi}, {2 * n2};")
        g(f"xor.b32 {c}, {c}, {l8};")
        g(f"shl.b32 {c}, {c}, 4;")
        g(f"mad.lo.u32 {o}, {rowv}, {L}, {c};")
        g(f"add.u32 {o}, {o}, {ring};")
        g(f"add.u32 {o}, {o}, {KT};")
        offv.append(o)

    # ------------------------------------------------------------------ state
    mrow = [R_("f"), R_("f")]
    lrow = [R_("f"), R_("f")]
    for x in mrow:
        g(f"mov.f32 {x}, {NEG_INF};")
    for x in lrow:
        g(f"mov.f32 {x}, {ZERO};")
    acc = [[R_("f") for _ in range(4)] for _ in range(NT)]
    for n in range(NT):
        for x in acc[n]:
            g(f"mov.f32 {x}, {ZERO};")
    wr, rd, ti, tc = R_("r"), R_("r"), R_("r"), R_("r")   # issue stage, read stage, steps issued, done
    g(f"mov.u32 {wr}, 0;")
    g(f"mov.u32 {rd}, 0;")
    g(f"mov.u32 {ti}, 0;")
    g(f"mov.u32 {tc}, 0;")
    lab = [0]

    def label(s: str) -> str:
        lab[0] += 1
        return f"LD_{s}_{lab[0]}"

    def advance(reg: str):
        p = R_("p")
        g(f"add.u32 {reg}, {reg}, {STAGE};")
        g(f"setp.ge.u32 {p}, {reg}, {ST * STAGE};")
        g(f"selp.u32 {reg}, 0, {reg}, {p};")

    def issue():
        """cp.async of step ti (group ti * W + warp of the chunk) into stage wr, then commit."""
        skip = label("skip")
        p = R_("p")
        g(f"setp.ge.u32 {p}, {ti}, {nsteps};")
        g(f"@{p} bra {skip};")
        rem, t = R_("r"), R_("r")
        g(f"mad.lo.u32 {t}, {ti}, {W}, {warp};")
        g(f"shl.b32 {t}, {t}, 4;")
        g(f"sub.u32 {rem}, {nk}, {t};")
        for base_p, pstep, tensor_off, head in ((kp, kps, 0, kb), (vp, vps, KT, vb)):
            cur = R_("rd")
            g(f"mov.b64 {cur}, {base_p};")
            for i in range(PASSES):
                pv, rr, sz, src, dst = R_("p"), R_("r"), R_("r"), R_("rd"), R_("r")
                g(f"add.u32 {rr}, {lr}, {i * RPP};")
                g(f"setp.lt.u32 {pv}, {rr}, {rem};")
                g(f"selp.u32 {sz}, 16, 0, {pv};")
                # a copy of 0 bytes still names a valid address: the head's first key
                g(f"selp.b64 {src}, {cur}, {head}, {pv};")
                g(f"add.u32 {dst}, {soff[i]}, {wr};")
                g(f"cp.async.cg.shared.global [{dst}+{tensor_off}], [{src}], 16, {sz};")
                if i + 1 < PASSES:
                    g(f"add.s64 {cur}, {cur}, {pstep};")
        g.label(skip)
        g("cp.async.commit_group;")
        g(f"add.s64 {kp}, {kp}, {kss};")
        g(f"add.s64 {vp}, {vp}, {vss};")
        g(f"add.u32 {ti}, {ti}, 1;")
        advance(wr)

    def compute():
        """One 16 key group of this warp from stage rd (step tc)."""
        rem, t = R_("r"), R_("r")
        g(f"mad.lo.u32 {t}, {tc}, {W}, {warp};")
        g(f"shl.b32 {t}, {t}, 4;")
        g(f"sub.u32 {rem}, {nk}, {t};")
        sacc = [[R_("f") for _ in range(4)] for _ in range(2)]
        for n in range(2):
            for x in sacc[n]:
                g(f"mov.f32 {x}, {ZERO};")
        b = [R_("r") for _ in range(4)]
        for kk in range(KK):
            ad = R_("r")
            g(f"add.u32 {ad}, {offk[kk]}, {rd};")
            g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{ad}];")
            a = qa[kk]
            for n in range(2):
                d = sacc[n]
                g(f"{mma} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, {{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
                  f"{{{b[2 * n]}, {b[2 * n + 1]}}}, {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")
        g.comment("scores: s = dot * scale2, keys past the chunk are -inf")
        col = R_("r")
        g(f"shl.b32 {col}, {t4}, 1;")
        for n in range(2):
            for e in range(4):
                x = sacc[n][e]
                g(f"mul.rn.f32 {x}, {x}, {scale2};")
                kc, pv = R_("r"), R_("p")
                g(f"add.u32 {kc}, {col}, {8 * n + (e & 1)};")
                g(f"setp.lt.u32 {pv}, {kc}, {rem};")
                g(f"selp.f32 {x}, {x}, {NEG_INF}, {pv};")
        alpha = [R_("f"), R_("f")]
        p = [[R_("f") for _ in range(4)] for _ in range(2)]
        for h in range(2):
            e0, e1 = 2 * h, 2 * h + 1
            mx, o = R_("f"), R_("f")
            g(f"max.f32 {mx}, {sacc[0][e0]}, {sacc[0][e1]};")
            g(f"max.f32 {o}, {sacc[1][e0]}, {sacc[1][e1]};")
            g(f"max.f32 {mx}, {mx}, {o};")
            for dist in (1, 2):
                sh = R_("f")
                g(f"shfl.sync.bfly.b32 {sh}, {mx}, {dist}, 31, 0xffffffff;")
                g(f"max.f32 {mx}, {mx}, {sh};")
            mn = R_("f")
            g(f"max.f32 {mn}, {mrow[h]}, {mx};")
            g(f"sub.rn.f32 {alpha[h]}, {mrow[h]}, {mn};")
            g(f"ex2.approx.f32 {alpha[h]}, {alpha[h]};")
            g(f"mov.f32 {mrow[h]}, {mn};")
            for n in range(2):
                for e in (e0, e1):
                    g(f"sub.rn.f32 {p[n][e]}, {sacc[n][e]}, {mn};")
                    g(f"ex2.approx.f32 {p[n][e]}, {p[n][e]};")
            ps = R_("f")
            g(f"add.rn.f32 {ps}, {p[0][e0]}, {p[0][e1]};")
            g(f"add.rn.f32 {ps}, {ps}, {p[1][e0]};")
            g(f"add.rn.f32 {ps}, {ps}, {p[1][e1]};")
            g(f"fma.rn.f32 {lrow[h]}, {lrow[h]}, {alpha[h]}, {ps};")
        for n in range(NT):
            for e in range(4):
                g(f"mul.rn.f32 {acc[n][e]}, {acc[n][e]}, {alpha[e // 2]};")
        pa = [R_("r") for _ in range(4)]
        g(f"{cvt} {pa[0]}, {p[0][1]}, {p[0][0]};")
        g(f"{cvt} {pa[1]}, {p[0][3]}, {p[0][2]};")
        g(f"{cvt} {pa[2]}, {p[1][1]}, {p[1][0]};")
        g(f"{cvt} {pa[3]}, {p[1][3]}, {p[1][2]};")
        for n2 in range(KK):
            ad = R_("r")
            g(f"add.u32 {ad}, {offv[n2]}, {rd};")
            g(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
              f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{ad}];")
            for h in range(2):
                d = acc[2 * n2 + h]
                g(f"{mma} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, {{{pa[0]}, {pa[1]}, {pa[2]}, {pa[3]}}}, "
                  f"{{{b[2 * h]}, {b[2 * h + 1]}}}, {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")
        g(f"add.u32 {tc}, {tc}, 1;")
        advance(rd)

    # ------------------------------------------------------------------ pipeline
    g.comment("prologue: steps 0 .. stages-2 (empty groups past this warp's steps)")
    for _ in range(ST - 1):
        issue()
    pz = R_("p")
    g(f"setp.eq.u32 {pz}, {nsteps}, 0;")
    g(f"@{pz} bra LD_AFTER;")
    g.label("LD_LOOP")
    g(f"cp.async.wait_group {ST - 2};")
    g("bar.warp.sync 0xffffffff;")
    issue()
    compute()
    pl = R_("p")
    g(f"setp.lt.u32 {pl}, {tc}, {nsteps};")
    g(f"@{pl} bra LD_LOOP;")
    g.label("LD_AFTER")
    g("cp.async.wait_group 0;")

    # ------------------------------------------------------------------ warp partials to shared
    g.comment("row sums over the 4 lanes of a row: (l + l^1) + l^2")
    for h in range(2):
        for dist in (1, 2):
            sh = R_("f")
            g(f"shfl.sync.bfly.b32 {sh}, {lrow[h]}, {dist}, 31, 0xffffffff;")
            g(f"add.rn.f32 {lrow[h]}, {lrow[h]}, {sh};")
    g("bar.sync 0;")
    cw = R_("r")
    g(f"mad.lo.u32 {cw}, {warp}, {CWB}, {sbase};")
    pt0 = R_("p")
    g(f"setp.eq.u32 {pt0}, {t4}, 0;")
    for h in range(2):
        a = R_("r")
        g(f"add.u32 {a}, {gq}, {8 * h};")
        g(f"shl.b32 {a}, {a}, 2;")
        g(f"add.u32 {a}, {a}, {cw};")
        g(f"@{pt0} st.shared.f32 [{a}], {mrow[h]};")
        g(f"@{pt0} st.shared.f32 [{a}+64], {lrow[h]};")
    for h in range(2):
        a = R_("r")
        g(f"add.u32 {a}, {gq}, {8 * h};")
        g(f"mul.lo.u32 {a}, {a}, {CR};")
        c = R_("r")
        g(f"shl.b32 {c}, {t4}, 1;")
        g(f"add.u32 {a}, {a}, {c};")
        g(f"shl.b32 {a}, {a}, 2;")
        g(f"add.u32 {a}, {a}, {cw};")
        for n in range(NT):
            g(f"st.shared.v2.f32 [{a}+{128 + 32 * n}], {{{acc[n][2 * h]}, {acc[n][2 * h + 1]}}};")
    g("bar.sync 0;")

    # ------------------------------------------------------------------ combine loops
    # pairs e = r * (D / 2) + d / 2 of the R real rows, strided over the CTA's threads
    DH = D // 2
    npairs = R_("r")
    g(f"mul.lo.u32 {npairs}, {u['R']}, {DH};")
    pmulti = R_("p")
    g(f"setp.gt.u32 {pmulti}, {u['S']}, 1;")
    wsb = R_("rd")                          # this chunk's partial
    t64 = R_("rd")
    tt = R_("r")
    g(f"mad.lo.u32 {tt}, {bh}, {u['S']}, {sidx};")
    g(f"mul.wide.u32 {t64}, {tt}, {PART * 4};")
    g(f"add.s64 {wsb}, {ptr['p_ws']}, {t64};")

    def store_out(r: str, d: str, O0: str, O1: str, Lr: str):
        o0, o1, pk = R_("f"), R_("f"), R_("r")
        g(f"div.rn.f32 {o0}, {O0}, {Lr};")
        g(f"div.rn.f32 {o1}, {O1}, {Lr};")
        g(f"{cvt} {pk}, {o1}, {o0};")
        o = row_off(r, "sof", "soi")
        g(f"add.u32 {o}, {o}, {d};")
        a = R_("rd")
        g(f"mul.wide.u32 {a}, {o}, 2;")
        g(f"add.s64 {a}, {a}, {ob};")
        g(f"st.global.b32 [{a}], {pk};")

    e = R_("r")
    g(f"mov.u32 {e}, {tid};")
    g(f"setp.ge.u32 {pz}, {e}, {npairs};")
    g(f"@{pz} bra LD_C1_END;")
    g.label("LD_C1")
    r, d = R_("r"), R_("r")
    g(f"shr.u32 {r}, {e}, {DH.bit_length() - 1};")
    g(f"and.b32 {d}, {e}, {DH - 1};")
    g(f"shl.b32 {d}, {d}, 1;")
    ma, oa = R_("r"), R_("r")              # shared address of m[r] of warp 0, of o[r][d] of warp 0
    g(f"shl.b32 {ma}, {r}, 2;")
    g(f"add.u32 {ma}, {ma}, {sbase};")
    g(f"mad.lo.u32 {oa}, {r}, {CR}, {d};")
    g(f"shl.b32 {oa}, {oa}, 2;")
    g(f"add.u32 {oa}, {oa}, {sbase};")
    M = R_("f")
    g(f"mov.f32 {M}, {NEG_INF};")
    mw = [R_("f") for _ in range(W)]
    for w in range(W):
        g(f"ld.shared.f32 {mw[w]}, [{ma}+{w * CWB}];")
        g(f"max.f32 {M}, {M}, {mw[w]};")
    Lc, O0, O1 = R_("f"), R_("f"), R_("f")
    for x in (Lc, O0, O1):
        g(f"mov.f32 {x}, {ZERO};")
    for w in range(W):
        wt, lw, x0, x1 = R_("f"), R_("f"), R_("f"), R_("f")
        g(f"sub.rn.f32 {wt}, {mw[w]}, {M};")
        g(f"ex2.approx.f32 {wt}, {wt};")
        g(f"ld.shared.f32 {lw}, [{ma}+{w * CWB + 64}];")
        g(f"ld.shared.v2.f32 {{{x0}, {x1}}}, [{oa}+{w * CWB + 128}];")
        g(f"fma.rn.f32 {Lc}, {lw}, {wt}, {Lc};")
        g(f"fma.rn.f32 {O0}, {x0}, {wt}, {O0};")
        g(f"fma.rn.f32 {O1}, {x1}, {wt}, {O1};")
    g(f"@{pmulti} bra LD_C1_PART;")
    store_out(r, d, O0, O1, Lc)
    g("bra.uni LD_C1_NEXT;")
    g.label("LD_C1_PART")
    pd0 = R_("p")
    g(f"setp.eq.u32 {pd0}, {d}, 0;")
    a = R_("rd")
    g(f"mul.wide.u32 {a}, {r}, 4;")
    g(f"add.s64 {a}, {a}, {wsb};")
    g(f"@{pd0} st.global.f32 [{a}], {M};")
    g(f"@{pd0} st.global.f32 [{a}+64], {Lc};")
    oi = R_("r")
    g(f"mad.lo.u32 {oi}, {r}, {D}, {d};")
    a2 = R_("rd")
    g(f"mul.wide.u32 {a2}, {oi}, 4;")
    g(f"add.s64 {a2}, {a2}, {wsb};")
    g(f"st.global.v2.f32 [{a2}+128], {{{O0}, {O1}}};")
    g.label("LD_C1_NEXT")
    g(f"add.u32 {e}, {e}, {W * 32};")
    pn = R_("p")
    g(f"setp.lt.u32 {pn}, {e}, {npairs};")
    g(f"@{pn} bra LD_C1;")
    g.label("LD_C1_END")
    pone = R_("p")
    g(f"setp.le.u32 {pone}, {u['S']}, 1;")
    g(f"@{pone} bra LD_RET;")

    # ------------------------------------------------------------------ ticket: last chunk merges
    g("membar.gl;")
    g("bar.sync 0;")
    flag = R_("r")
    ptid0 = R_("p")
    g(f"setp.eq.u32 {ptid0}, {tid}, 0;")
    tka = R_("rd")
    t64b = R_("rd")
    g(f"mul.wide.u32 {t64b}, {bh}, 4;")
    g(f"add.s64 {tka}, {ptr['p_tk']}, {t64b};")
    fl_addr = R_("r")
    g(f"add.u32 {fl_addr}, {sbase}, {FLAG};")
    g(f"@!{ptid0} bra LD_TK_WAIT;")
    old, sm1 = R_("r"), R_("r")
    g(f"atom.global.add.u32 {old}, [{tka}], 1;")
    g(f"sub.u32 {sm1}, {u['S']}, 1;")
    plast = R_("p")
    g(f"setp.eq.u32 {plast}, {old}, {sm1};")
    g(f"selp.u32 {flag}, 1, 0, {plast};")
    g(f"st.shared.u32 [{fl_addr}], {flag};")
    g(f"@{plast} atom.global.exch.b32 {old}, [{tka}], 0;")
    g.label("LD_TK_WAIT")
    g("bar.sync 0;")
    g(f"ld.shared.u32 {flag}, [{fl_addr}];")
    pnl = R_("p")
    g(f"setp.eq.u32 {pnl}, {flag}, 0;")
    g(f"@{pnl} bra LD_RET;")
    g("membar.gl;")
    wh = R_("rd")                           # partial of chunk 0 of this head
    g(f"mul.lo.u32 {tt}, {bh}, {u['S']};")
    g(f"mul.wide.u32 {t64}, {tt}, {PART * 4};")
    g(f"add.s64 {wh}, {ptr['p_ws']}, {t64};")
    pstride = R_("rd")
    g(f"mov.u64 {pstride}, {PART * 4};")
    g(f"mov.u32 {e}, {tid};")
    g(f"setp.ge.u32 {pz}, {e}, {npairs};")
    g(f"@{pz} bra LD_RET;")
    g.label("LD_C2")
    g(f"shr.u32 {r}, {e}, {DH.bit_length() - 1};")
    g(f"and.b32 {d}, {e}, {DH - 1};")
    g(f"shl.b32 {d}, {d}, 1;")
    am, ao = R_("rd"), R_("rd")
    g(f"mul.wide.u32 {am}, {r}, 4;")
    g(f"add.s64 {am}, {am}, {wh};")
    g(f"mad.lo.u32 {oi}, {r}, {D}, {d};")
    g(f"mul.wide.u32 {ao}, {oi}, 4;")
    g(f"add.s64 {ao}, {ao}, {wh};")
    g(f"mov.f32 {M}, {NEG_INF};")
    cnt, cur = R_("r"), R_("rd")
    ms = R_("f")
    g(f"mov.u32 {cnt}, 0;")
    g(f"mov.b64 {cur}, {am};")
    g.label("LD_C2M")
    g(f"ld.global.cg.f32 {ms}, [{cur}];")
    g(f"max.f32 {M}, {M}, {ms};")
    g(f"add.s64 {cur}, {cur}, {pstride};")
    g(f"add.u32 {cnt}, {cnt}, 1;")
    pm = R_("p")
    g(f"setp.lt.u32 {pm}, {cnt}, {u['S']};")
    g(f"@{pm} bra LD_C2M;")
    for x in (Lc, O0, O1):
        g(f"mov.f32 {x}, {ZERO};")
    cura, curo = R_("rd"), R_("rd")
    g(f"mov.u32 {cnt}, 0;")
    g(f"mov.b64 {cura}, {am};")
    g(f"mov.b64 {curo}, {ao};")
    g.label("LD_C2S")
    wt, ls, x0, x1 = R_("f"), R_("f"), R_("f"), R_("f")
    g(f"ld.global.cg.f32 {ms}, [{cura}];")
    g(f"ld.global.cg.f32 {ls}, [{cura}+64];")
    g(f"ld.global.cg.v2.f32 {{{x0}, {x1}}}, [{curo}+128];")
    g(f"sub.rn.f32 {wt}, {ms}, {M};")
    g(f"ex2.approx.f32 {wt}, {wt};")
    g(f"fma.rn.f32 {Lc}, {ls}, {wt}, {Lc};")
    g(f"fma.rn.f32 {O0}, {x0}, {wt}, {O0};")
    g(f"fma.rn.f32 {O1}, {x1}, {wt}, {O1};")
    g(f"add.s64 {cura}, {cura}, {pstride};")
    g(f"add.s64 {curo}, {curo}, {pstride};")
    g(f"add.u32 {cnt}, {cnt}, 1;")
    g(f"setp.lt.u32 {pm}, {cnt}, {u['S']};")
    g(f"@{pm} bra LD_C2S;")
    store_out(r, d, O0, O1, Lc)
    g(f"add.u32 {e}, {e}, {W * 32};")
    g(f"setp.lt.u32 {pn}, {e}, {npairs};")
    g(f"@{pn} bra LD_C2;")
    g.label("LD_RET")
    g("ret;")

    plist = [f"    .param .u64 {n}" for n in PARAMS[0]] + [f"    .param .u32 {n}" for n in PARAMS[1]]
    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen decode attention {dtype} D{D} {cfg}",
            f"// declared order: {order_text(D)}",
            ".extern .shared .align 128 .b8 lumen_smem[];", "",
            ".visible .entry lumen_decode_attn(",
            ",\n".join(plist) + ")",
            f".maxntid {cfg.threads}, 1, 1",
            "{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;",
            f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;",
            f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    return "\n".join(head + g.lines + ["}", ""])


# ====================================================================== compile and launch

@dataclass
class DecodeKernel:
    D: int
    dtype: str
    cfg: DecodeConfig
    arch: str
    ptx: str
    record: Dict
    smem: int
    fn: "driver.Function" = None
    launcher: "driver.Launcher" = None
    module: "driver.Module" = None


_cache: Dict[tuple, DecodeKernel] = {}
_lock = threading.Lock()
stats = {"compiles": 0, "codegen_s": 0.0, "validate_s": 0.0, "assemble_s": 0.0, "launches": 0}


def compile_decode(D: int, dtype: str, cfg: Optional[DecodeConfig] = None, arch: Optional[str] = None,
                   device: int = 0, load: bool = True, validate: bool = True) -> DecodeKernel:
    """Generate, validate (decode_validate.check: the PTX computes DECODE_ORDER), assemble with
    the pinned ptxas and load. Nothing runs when the validator rejects the PTX (TS1603)."""
    cfg = cfg or CONFIGS[D]
    arch = arch or driver.arch(device)
    pa = ptxas()
    key = (D, dtype, cfg, arch, device, pa, load, validate)
    with _lock:
        k = _cache.get(key)
    if k is not None:
        return k
    t0 = time.perf_counter()
    text = generate(D, dtype, cfg, arch)
    t1 = time.perf_counter()
    smem = _smem_bytes(D, cfg)
    vinfo = {}
    if validate:
        from . import decode_validate
        vinfo = decode_validate.check(text, D, dtype, cfg.warps, smem)
    tv = time.perf_counter()
    stats["validate_s"] += tv - t1
    t1 = tv
    record = {"order": order_text(D), "config": str(cfg), "arch": arch, "smem": smem,
              "ptx_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "validated": bool(validate), "validator": vinfo}
    k = DecodeKernel(D, dtype, cfg, arch, text, record, smem)
    if load:
        if pa is not None:
            image, info = assemble(text, arch)
            record.update(info)
            record["assembler"] = "ptxas"
            k.module = driver.Module(image, device)
        else:
            record["assembler"] = "driver jit (no pinned ptxas found)"
            k.module = driver.Module(text, device)
        k.fn = k.module.function("lumen_decode_attn")
        if smem > 48 * 1024:
            k.fn.set_max_dynamic_smem(smem)
        k.launcher = driver.Launcher(k.fn, ["p"] * len(PARAMS[0]) + ["i"] * len(PARAMS[1]))
    t2 = time.perf_counter()
    stats["compiles"] += 1
    stats["codegen_s"] += t1 - t0
    stats["assemble_s"] += t2 - t1
    with _lock:
        _cache[key] = k
    return k


def _f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]


@dataclass
class Layout:
    """Element strides of one launch. Batch axes (at most 3, padded with size 1) index the
    program grid; rows are r = f * T + i (f the folded query heads, i the query positions)."""
    nb: Tuple[int, int, int]
    R: int
    T: int
    N: int
    D: int
    sq: Tuple[int, int, int, int, int]     # b0 b1 b2 f i (c stride 1)
    sk: Tuple[int, int, int, int]          # b0 b1 b2 j
    sv: Tuple[int, int, int, int]
    so: Tuple[int, int, int, int, int]


class Workspaces:
    """Per launch signature: the float32 partials of the split chunks and the int32 tickets
    (zeroed once; the program that merges resets its ticket). Never freed or resized while the
    owner lives, so a CUDA graph that captured a launch keeps valid pointers."""

    def __init__(self):
        self._by: Dict[tuple, tuple] = {}

    def get(self, key, BH: int, S: int, device):
        import torch
        got = self._by.get(key)
        if got is None:
            if torch.cuda.is_current_stream_capturing():
                raise Unsupported("TS1600", "decode workspace first needed inside a CUDA graph "
                                            "capture; the Triton launch runs this signature")
            ws = torch.empty(max(1, BH * S * (32 + MAX_ROWS * 128)), dtype=torch.float32, device=device)
            tk = torch.zeros(max(1, BH), dtype=torch.int32, device=device)
            got = (ws, tk)
            self._by[key] = got
        return got


def launch(k: DecodeKernel, q, kc, vc, o, lay: Layout, scale: float, ws, tk, stream: int):
    """Launch on raw tensors (pointers read here). C and S follow kv_chunk(N)."""
    C = kv_chunk(lay.N, k.cfg.warps)
    S = -(-lay.N // C)
    BH = lay.nb[0] * lay.nb[1] * lay.nb[2]
    vals = [q.data_ptr(), kc.data_ptr(), vc.data_ptr(), o.data_ptr(), ws.data_ptr(), tk.data_ptr(),
            lay.N, lay.R, lay.T, C, S, lay.nb[1], lay.nb[2], _f32_bits(scale * LOG2E),
            *lay.sq, *lay.sk, *lay.sv, *lay.so]
    k.launcher((S, BH, 1), (k.cfg.threads, 1, 1), vals, stream, smem=k.smem)
    stats["launches"] += 1


def splits(N: int, D: int = 128) -> Tuple[int, int]:
    """(chunk keys C, chunk count S) of a decode over N keys."""
    C = kv_chunk(N, CONFIGS[D].warps)
    return C, -(-N // C)


# ====================================================================== explicit API

def attention(q, k, v, scale: Optional[float] = None, out=None):
    """softmax(scale * q k^T) v on the Lumen decode kernel. q [*B, R, D] (R <= 16 query rows that
    share the keys, e.g. the query heads of one KV head), k and v [*B, N, D] with the same batch
    shape (at most 3 batch dims), float16 or bfloat16 CUDA tensors with a contiguous last axis,
    16 byte aligned bases and key row strides that are multiples of 8 elements."""
    import torch
    dt = str(q.dtype).replace("torch.", "")
    if dt not in DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise Unsupported("TS1600", f"Lumen decode attention takes one float16 or bfloat16 dtype")
    if q.dim() < 2 or k.dim() != q.dim() or v.dim() != q.dim():
        raise Unsupported("TS1600", "q, k, v must have the same number of dims")
    Bs = tuple(q.shape[:-2])
    if tuple(k.shape[:-2]) != Bs or tuple(v.shape[:-2]) != Bs or len(Bs) > 3:
        raise Unsupported("TS1600", "batch dims must match (at most 3)")
    R, D = q.shape[-2], q.shape[-1]
    N = k.shape[-2]
    if k.shape[-1] != D or v.shape[-1] != D or v.shape[-2] != N:
        raise Unsupported("TS1600", "k and v must be [*B, N, D] with q's D")
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    pad = (1,) * (3 - len(Bs))

    def st(t, n):
        s = tuple(t.stride()[:n])
        return (0,) * (3 - n) + s
    nb = pad + Bs
    lay = Layout(nb, R, 1, N, D, st(q, len(Bs)) + (q.stride(-2), 0), st(k, len(Bs)) + (k.stride(-2),),
                 st(v, len(Bs)) + (v.stride(-2),), st(out, len(Bs)) + (out.stride(-2), 0))
    check_layout(lay, q, k, v, out)
    if scale is None:
        scale = D ** -0.5
    dev = q.device.index or 0
    kern = compile_decode(D, dt, device=dev)
    C, S = splits(N, D)
    BH = nb[0] * nb[1] * nb[2]
    ws, tk = _explicit_ws.get((dev, BH, S), BH, S, q.device)
    driver.ensure_context(dev)
    launch(kern, q, k, v, out, lay, scale, ws, tk, torch.cuda.current_stream(q.device).cuda_stream)
    return out


_explicit_ws = Workspaces()


def check_layout(lay: Layout, q, k, v, o):
    """Raise Unsupported unless the launch meets the kernel's alignment rules."""
    if lay.D not in HEAD_DIMS:
        raise Unsupported("TS1600", f"head dim {lay.D} (64 or 128)")
    if not 1 <= lay.R <= MAX_ROWS:
        raise Unsupported("TS1600", f"{lay.R} query rows per KV head (1 to {MAX_ROWS})")
    if lay.N < 1:
        raise Unsupported("TS1600", "no keys")
    if any(n > 65535 for n in (lay.nb[0] * lay.nb[1] * lay.nb[2],)):
        raise Unsupported("TS1600", "more than 65535 programs on the batch axis")
    for t in (q, k, v, o):
        if t.data_ptr() % 16:
            raise Unsupported("TS1600", "operands must be 16 byte aligned")
    if lay.sk[3] % 8 or lay.sv[3] % 8:
        raise Unsupported("TS1600", "key and value row strides must be multiples of 8 elements")
    if lay.sq[3] % 2 or lay.sq[4] % 2 or lay.so[3] % 2 or lay.so[4] % 2:
        raise Unsupported("TS1600", "query and output row strides must be even")
    for s in lay.sq + lay.sk + lay.sv + lay.so:
        if s < 0 or s >= 1 << 31:
            raise Unsupported("TS1600", "strides must be non negative 32 bit values")
    for t in (q, k, v, o):
        if t.numel() and t.storage_offset() + _span(t) >= 1 << 31:
            raise Unsupported("TS1600", "tensor too large for 32 bit row offsets")


def _span(t) -> int:
    return sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 0)


# ====================================================================== routing (kernel IR plans)

def decode_enabled() -> bool:
    """TRUESTAR_LUMEN_DECODE=1, or TRUESTAR_LUMEN=1, routes decode attention kernels here."""
    return os.environ.get("TRUESTAR_LUMEN_DECODE") == "1" or os.environ.get("TRUESTAR_LUMEN") == "1"


@dataclass(frozen=True)
class Form:
    """A kernel IR attention plan this kernel computes: o = softmax(scale * q.k) v over keys j,
    no masks, one softmax term. maps: per canonical buffer, (axis name or None, constant) per
    dim (None: a constant index)."""
    q: str
    k: str
    v: str
    scale: float
    D: int
    dtype: str
    batch: Tuple[str, ...]
    fold: Optional[str]
    i: str
    j: str
    c: str
    d: str
    maps: Tuple[Tuple[str, Tuple[Tuple[Optional[str], int], ...]], ...]
    out_axes: Tuple[str, ...]
    sizes: Tuple[Tuple[str, int], ...]      # static sizes of the fold and query axes


def decode_form(ck, p) -> Tuple[Optional[Form], str]:
    """(Form, "") when Lumen's decode kernel computes plan p of canonical kernel ck, else
    (None, reason)."""
    from ..kernel import ir as kir
    if p is None or getattr(p, "kind", None) != "attention":
        return None, "not an attention plan"
    if len(p.terms) != 1:
        return None, "more than one softmax term"
    t = p.terms[0]
    if not (isinstance(t.coef, kir.Const) and t.coef.value == 1.0):
        return None, "softmax coefficient is not 1"
    if p.lo_off is not None or p.hi_off is not None:
        return None, "masked keys"
    sc = t.score
    scale = None
    if isinstance(sc, kir.Binary) and sc.op == "mul":
        for a, b in ((sc.a, sc.b), (sc.b, sc.a)):
            if isinstance(a, kir.Placeholder) and isinstance(b, kir.Const) and \
                    not isinstance(b.value, bool):
                scale = float(b.value)
    elif isinstance(sc, kir.Placeholder):
        scale = 1.0
    if scale is None or not math.isfinite(scale) or scale <= 0:
        return None, "the score is not dot * a positive constant"
    loads = (t.q, t.kk, p.v)
    if not all(isinstance(x, kir.Load) for x in loads):
        return None, "q, k or v is not a plain load"
    dts = {x.buffer.dtype for x in loads}
    out = ck.outputs[0]
    if len(dts) != 1 or out.dtype not in dts or out.dtype not in DTYPES:
        return None, "operands and output are not one float16 / bfloat16 dtype"
    fold = tuple(getattr(p, "fold", ()))
    if len(p.batch) > 3 or len(fold) > 1:
        return None, "more than 3 batch axes or more than one folded axis"
    for a in fold + (p.i, t.c, p.d):
        if not isinstance(a.size, int):
            return None, f"axis {a} has a symbolic size"
    D = t.c.size
    if p.d.size != D or D not in HEAD_DIMS:
        return None, f"head dims {D} / {p.d.size} (64 or 128, equal)"
    rows = p.i.size * (fold[0].size if fold else 1)
    if rows > MAX_ROWS:
        return None, f"{rows} query rows per program (at most {MAX_ROWS})"
    names = [x.buffer.name for x in loads]
    if len(set(names)) != 3:
        return None, "q, k and v are not three distinct inputs"
    allowed = {names[0]: set(p.batch) | set(fold) | {p.i, t.c},
               names[1]: set(p.batch) | {p.j, t.c},
               names[2]: set(p.batch) | {p.j, p.d}}
    need = {names[0]: {t.c}, names[1]: {p.j, t.c}, names[2]: {p.j, p.d}}
    maps = []
    for x in loads:
        m, seen = [], set()
        for a in x.index:
            if isinstance(a, kir.Axis):
                if a not in allowed[x.buffer.name] or a in seen:
                    return None, f"{x.buffer.name} index {a} is not a plain view axis"
                seen.add(a)
                m.append((a.name, 0))
            elif isinstance(a, int) and not isinstance(a, bool):
                m.append((None, a))
            else:
                return None, f"{x.buffer.name} has a strided index"
        if not need[x.buffer.name] <= seen:
            return None, f"{x.buffer.name} misses a contraction or key axis"
        maps.append((x.buffer.name, tuple(m)))
    oax = tuple(a.name for a in out.axes)
    if set(oax) != {a.name for a in tuple(p.batch) + fold + (p.i, p.d)}:
        return None, "output axes are not batch, rows and the value axis"
    sizes = tuple((a.name, a.size) for a in fold + (p.i,))
    return Form(names[0], names[1], names[2], scale, D, out.dtype,
                tuple(a.name for a in p.batch), fold[0].name if fold else None, p.i.name,
                p.j.name, t.c.name, p.d.name, tuple(maps), oax, sizes), ""


def _axis_strides(t, index_map) -> Tuple[Dict[str, int], int]:
    """(stride per axis name, constant element offset) of tensor t read through index_map. A dim
    of size 1 contributes stride 0 (its index is always 0)."""
    st: Dict[str, int] = {}
    off = 0
    for dim, (name, c) in enumerate(index_map):
        if name is None:
            off += c * t.stride(dim)
        else:
            st[name] = st.get(name, 0) + (t.stride(dim) if t.shape[dim] > 1 else 0)
    return st, off


class _Prepared:
    __slots__ = ("kern", "lay", "ws", "tk", "names", "C", "S", "BH", "consts")


def _prepare_launch(self, got, L, outs):
    """The Lumen launch of one signature (cached on the Triton launch record L), or None."""
    import torch
    f: Form = self._lumen_form
    canon = {self.in_map[n]: v for n, v in got.items()}
    ts = {}
    for name, m in f.maps:
        t = canon.get(name)
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return None
        ts[name] = (t, m)
    o = outs[0]
    sizes = dict(f.sizes)
    env = dict(zip(f.out_axes, o.shape))
    for name, (t, m) in ts.items():
        for dim, (ax, _) in enumerate(m):
            if ax is not None:
                env[ax] = max(env.get(ax, 1), t.shape[dim])
    N = env.get(f.j, 0)
    (tq, mq), (tk_, mk), (tv, mv) = ts[f.q], ts[f.k], ts[f.v]
    stq, offq = _axis_strides(tq, mq)
    stk, offk = _axis_strides(tk_, mk)
    stv, offv = _axis_strides(tv, mv)
    ost = {a: (o.stride(dim) if o.shape[dim] > 1 else 0) for dim, a in enumerate(f.out_axes)}
    D = f.D
    unit = all(st.get(ax, 1) == 1 for st, ax in ((stq, f.c), (stk, f.c), (stv, f.d), (ost, f.d)))
    nb = (1,) * (3 - len(f.batch)) + tuple(env.get(b, 1) for b in f.batch)

    def bs(st):
        return (0,) * (3 - len(f.batch)) + tuple(st.get(b, 0) for b in f.batch)
    T = sizes[f.i]
    R = T * (sizes[f.fold] if f.fold else 1)
    lay = Layout(nb, R, T, N, D,
                 bs(stq) + (stq.get(f.fold, 0) if f.fold else 0, stq.get(f.i, 0)),
                 bs(stk) + (stk.get(f.j, 0),), bs(stv) + (stv.get(f.j, 0),),
                 bs(ost) + (ost.get(f.fold, 0) if f.fold else 0, ost.get(f.i, 0)))
    try:
        if offq or offk or offv:
            raise Unsupported("TS1600", "constant index offsets")
        if not unit:
            raise Unsupported("TS1600", "the head dim must be the contiguous axis")
        check_layout(lay, tq, tk_, tv, o)
        dev = o.device.index or 0
        kern = compile_decode(D, f.dtype, device=dev)
        C, S = splits(N, D)
        BH = nb[0] * nb[1] * nb[2]
        ws, tkt = self._lumen_ws.get((dev, BH, S), BH, S, o.device)
    except Unsupported as e:
        import warnings
        warnings.warn(f"[TS1610] kernel {self.name}: {e}; Triton runs it", stacklevel=3)
        return None
    P = _Prepared()
    P.kern, P.lay, P.ws, P.tk, P.names = kern, lay, ws, tkt, (f.q, f.k, f.v)
    P.C, P.S, P.BH = C, S, BH
    P.consts = [N, lay.R, lay.T, C, S, nb[1], nb[2], _f32_bits(f.scale * LOG2E),
                *lay.sq, *lay.sk, *lay.sv, *lay.so]
    return P


def _lumen_run(self, got, L, outs):
    import torch
    P = getattr(L, "lumen", None)
    if P is False:
        return None
    if outs is None:
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
    if P is None:
        P = _prepare_launch(self, got, L, outs)
        L.lumen = P if P is not None else False
        if P is None:
            return None
    canon = self._lumen_canon
    q, k, v = (got[canon[n]] for n in P.names)
    o = outs[0]
    driver.ensure_context(o.device.index or 0)
    P.kern.launcher((P.S, P.BH, 1), (P.kern.cfg.threads, 1, 1),
                    [q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), P.ws.data_ptr(),
                     P.tk.data_ptr()] + P.consts,
                    torch.cuda.current_stream(o.device).cuda_stream, smem=P.kern.smem)
    self.lumen_launches += 1
    stats["launches"] += 1
    return {spec[0]: t for spec, t in zip(L.out_specs, outs)}


_SUB: Dict[type, type] = {}


def _subclass(cls: type) -> type:
    sub = _SUB.get(cls)
    if sub is not None:
        return sub

    def key(self):
        return cls.key.fget(self) + ":lumen_decode1"

    def _run_triton(self, got, L, outs=None, chk=None):
        if chk is None and L.lib is None:
            r = _lumen_run(self, got, L, outs)
            if r is not None:
                return r
        return cls._run_triton(self, got, L, outs, chk)

    sub = type(f"LumenDecode{cls.__name__}", (cls,),
               {"key": property(key), "_run_triton": _run_triton, "lumen_backend": "lumen_decode"})
    _SUB[cls] = sub
    return sub


def route_decode(tk, opts: Dict):
    """Hook of kernel.compile under decode_enabled(): a compiled Triton attention kernel whose plan
    decode_form accepts runs its launches on the Lumen decode kernel (per signature; a signature
    the layout rules refuse stays on Triton with warning TS1610). Truestar's first call float64
    verification checks the Lumen output (the launch is what the check sees) under its own key,
    so a Triton verification of the same kernel never stands in for it."""
    if set(opts) - {"deterministic", "allow_tf32"} or not driver.available():
        return tk
    try:
        form, _ = decode_form(tk.ck, tk.art.plan)
    except Exception:
        return tk
    if form is None:
        return tk
    tk.__class__ = _subclass(type(tk))
    tk._lumen_form = form
    tk._lumen_ws = Workspaces()
    tk._lumen_canon = {c: u for u, c in tk.in_map.items()}
    tk.lumen_launches = 0
    return tk
