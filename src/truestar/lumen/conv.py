"""Lumen tap conv: a 2D convolution of 16 bit operands on tensor cores through mma.sync, with
the input read in place through a cp.async multistage pipeline (zero fill for the padding) and
ldmatrix fragments from swizzled shared memory.

    out[n, o, i, j] = sum over (u, v, c) of x[n, c, i sh - ph + u dh, j sw - pw + v dw] * w[u, v, c, o]

**The order is the Triton tap mode conv's** (kernel/triton_conv.py gen_conv, tap_mode): every
output element is

    acc = +0.0 (float32)
    for t in 0 .. KH KW - 1, ascending (u = t // KW, v = t % KW):
        for s in 0 .. C / 16 - 1, ascending:
            acc = mma_native(acc, x[.., 16 s : 16 s + 16 at tap t], w[u, v, 16 s : 16 s + 16, o])

one mma.sync m16n8k16 per step, the instruction's k index equal to the channel offset inside the
step, then one cvt.rn to the output dtype. That is the chain the Triton kernel's ``tl.dot`` calls
run (each BK slab of a tap is BK / 16 such steps in channel order, and an out of image pixel is a
zero row in both), so the two give the same bits for every tile shape here and every BK of the
Triton kernel (tests/test_lumen_conv.py checks it bitwise over resnet18's layers and random
shapes). Tiles, warps, pipeline depth, swizzle and raster are schedule parameters only.

Taken: float16 / bfloat16 x and w of one dtype, x with a unit channel stride (channels last),
w stored [KH, KW, C, O] with a unit o stride, C a multiple of 32, O a multiple of 8, element
offsets within 32 bits. Anything else keeps the Triton kernel (route_conv).
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import driver, launch_digests
from .. import _binsink
from .errors import I32_MAX, LumenError, Unsupported, require_sm80_forms
from .gemm import DTYPES, OUT_ESIZE, _emit_swz, assemble, ptxas


@dataclass(frozen=True)
class ConvGeom:
    """The per image problem (no batch): fixed in the PTX."""
    C: int
    O: int
    H: int
    W: int
    OH: int
    OW: int
    KH: int
    KW: int
    sh: int = 1
    sw: int = 1
    ph: int = 0
    pw: int = 0
    dh: int = 1
    dw: int = 1

    @property
    def taps(self) -> int:
        """Kernel taps per input channel: KH * KW."""
        return self.KH * self.KW


@dataclass(frozen=True)
class TapConfig:
    """Schedule parameters only: none of them changes a bit."""
    BM: int = 128
    BN: int = 64
    BK: int = 32
    WM: int = 2
    WN: int = 2
    stages: int = 4
    group_m: int = 8
    fragpipe: bool = True

    @property
    def threads(self) -> int:
        """Threads per block: 32 per warp, WM * WN warps."""
        return 32 * self.WM * self.WN

    def smem_bytes(self) -> int:
        """Shared memory of the operand stages in bytes (16 bit A and B tiles, ``stages`` deep)."""
        return self.stages * (self.BM * self.BK + self.BK * self.BN) * 2

    def check(self, geo: ConvGeom):
        """Raise Unsupported (TS1600) when this config cannot run the convolution ``geo``: warp
        tiles not multiples of 16 x 16, BK not 32 or 64 or not dividing C, a B row with no swizzle,
        fewer than 2 stages or more than 16 warps."""
        BM, BN, BK, WM, WN = self.BM, self.BN, self.BK, self.WM, self.WN
        if BM % WM or BN % WN or (BM // WM) % 16 or (BN // WN) % 16:
            raise Unsupported("TS1600", f"{self}: warp tile must be a multiple of 16 x 16")
        if BK not in (32, 64) or geo.C % BK:
            raise Unsupported("TS1600", f"{self}: BK must be 32 or 64 and divide C={geo.C}")
        if not (BN * 2 == 64 or (BN * 2) % 128 == 0):
            raise Unsupported("TS1600", f"{self}: a shared B row of {BN * 2} bytes has no swizzle")
        if self.stages < 2 or WM * WN > 16:
            raise Unsupported("TS1600", f"{self}: 2 or more stages, at most 16 warps")

    def __str__(self):
        return (f"BM{self.BM}_BN{self.BN}_BK{self.BK}_W{self.WM}x{self.WN}_S{self.stages}"
                f"_G{self.group_m}" + ("_F" if self.fragpipe else ""))


class _G:
    def __init__(self):
        self.lines: List[str] = []
        self.n = {"r": 0, "rd": 0, "p": 0, "f": 0, "h": 0}
        self.labels = 0

    def reg(self, kind: str) -> str:
        self.n[kind] += 1
        return f"%{kind}{self.n[kind]}"

    def __call__(self, s: str):
        self.lines.append("    " + s)

    def label(self, s: str):
        self.lines.append(s + ":")

    def fresh(self, s: str) -> str:
        self.labels += 1
        return f"{s}_{self.labels}"

    def comment(self, s: str):
        self.lines.append("    // " + s)


PARAMS = ("p_X", "p_W", "p_O", "NB", "sxn", "sxc", "sxh", "sxw", "swu", "swv", "swc", "son", "soo", "soh", "sow")
KINDS = ["p", "p", "p"] + ["i"] * 12


def generate(geo: ConvGeom, cfg: TapConfig, dtype: str, out_dtype: str, out_cl: bool, arch: str,
             xc: int = 0, ovec: bool = False) -> str:
    """PTX of one tap conv. Parameters (PARAMS): x, w, out pointers; the batch; element strides of
    x (n, c, h, w), of w (u, v, c; o is 1) and of out (n, o, h, w).

    ``xc`` 0: x has a unit channel stride (channels last) and its A tiles are copied by cp.async in
    16 byte chunks of 8 channels, S stages ahead with the B tiles. ``xc`` > 0: x's channel stride
    is xc elements (NCHW read in place, the stride fixed in the PTX); each thread loads one tile
    row's channels (a pixel; consecutive threads take consecutive pixels, so a warp's loads are
    contiguous) into registers one tile ahead and stores them as 16 byte chunks of the same shared
    layout. Either way the shared tiles hold the same values, so the mmas see the same operands.
    ``out_cl``: out's o stride is 1 (pairs of outputs stored as one word), else every output is
    stored on its own. ``ovec`` (16 bit outputs, NCHW with the pixels of an image contiguous and
    every 8 pixel group 16 byte aligned: ``vec_out``): the rounded tile goes through shared memory
    and leaves as 16 byte stores of 8 consecutive pixels of one channel. The rounding is the same
    cvt per output either way."""
    from .ptx import ptx_version
    if dtype not in DTYPES:
        raise Unsupported("TS1600", f"Lumen conv operand dtype {dtype} (float16, bfloat16)")
    if out_dtype not in OUT_ESIZE:
        raise Unsupported("TS1600", f"output dtype {out_dtype}")
    cfg.check(geo)
    if geo.O % 8:
        raise Unsupported("TS1600", f"O={geo.O} is not a multiple of 8")
    fmt = DTYPES[dtype]
    BM, BN, BK, WM, WN, S = cfg.BM, cfg.BN, cfg.BK, cfg.WM, cfg.WN, cfg.stages
    T = cfg.threads
    WTM, WTN = BM // WM, BN // WN
    MI, NI = WTM // 16, WTN // 8
    KK = BK // 16
    LA, LB = BK * 2, BN * 2
    A_BYTES = BM * BK * 2
    STAGE = (BM * BK + BK * BN) * 2
    KT = geo.taps * (geo.C // BK)
    OHW = geo.OH * geo.OW
    esz = OUT_ESIZE[out_dtype]
    regA = xc > 0
    if regA:
        G = max(1, T // BM)                 # channel groups per tile row
        R = max(1, BM // T)                 # tile rows per thread
        CPT = BK // G
        if (G > 1 and T % BM) or (R > 1 and BM % T) or CPT % 8 or CPT < 8:
            raise Unsupported("TS1600", f"{cfg}: the register A path needs BM and the thread count to "
                                        f"divide one another and 8 or more channels per thread")
    if cfg.fragpipe and KK % 2:
        raise Unsupported("TS1600", "the fragment pipeline needs an even number of k steps per tile")
    g = _G()

    # ------------------------------------------------------------------ parameters, raster
    pX, pW, pO = g.reg("rd"), g.reg("rd"), g.reg("rd")
    for r_, n_ in ((pX, "p_X"), (pW, "p_W"), (pO, "p_O")):
        g(f"ld.param.u64 {r_}, [{n_}];")
        g(f"cvta.to.global.u64 {r_}, {r_};")
    P = {}
    for n_ in PARAMS[3:]:
        P[n_] = g.reg("r")
        g(f"ld.param.u32 {P[n_]}, [{n_}];")
    rM = g.reg("r")
    g(f"mul.lo.u32 {rM}, {P['NB']}, {OHW};")
    tid, warp, lane, wm, wn = (g.reg("r") for _ in range(5))
    g(f"mov.u32 {tid}, %tid.x;")
    g(f"shr.u32 {warp}, {tid}, 5;")
    g(f"and.b32 {lane}, {tid}, 31;")
    g(f"div.u32 {wm}, {warp}, {WN};")
    g(f"rem.u32 {wn}, {warp}, {WN};")
    g.comment("block raster: groups of group_m block rows; schedule only")
    npn = -(-geo.O // BN)
    pid, npm, grp, first, gsz, pidw, pm, pn, m0, n0 = (g.reg("r") for _ in range(10))
    wdt = npn * cfg.group_m
    g(f"mov.u32 {pid}, %ctaid.x;")
    g(f"add.u32 {npm}, {rM}, {BM - 1};")
    g(f"div.u32 {npm}, {npm}, {BM};")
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
    sbase = g.reg("r")
    g(f"mov.u32 {sbase}, lumen_smem;")

    def pixel(row: str, c8: Optional[str], live: Optional[str]):
        """(ih0, iw0, valid, base pointer) of tile row ``row``: x[n, c8, ih0, iw0] (c8 the chunk's
        first channel within the block, or None for channel 0)."""
        m, nimg, rem, oh, ow, ih0, iw0 = (g.reg("r") for _ in range(7))
        g(f"add.u32 {m}, {m0}, {row};")
        pv = g.reg("p")
        g(f"setp.lt.u32 {pv}, {m}, {rM};")
        if live is not None:
            g(f"and.pred {pv}, {pv}, {live};")
        g(f"div.u32 {nimg}, {m}, {OHW};")
        g(f"rem.u32 {rem}, {m}, {OHW};")
        g(f"div.u32 {oh}, {rem}, {geo.OW};")
        g(f"rem.u32 {ow}, {rem}, {geo.OW};")
        g(f"mad.lo.s32 {ih0}, {oh}, {geo.sh}, {-geo.ph};")
        g(f"mad.lo.s32 {iw0}, {ow}, {geo.sw}, {-geo.pw};")
        e, t = g.reg("rd"), g.reg("rd")
        g(f"mul.wide.u32 {e}, {nimg}, {P['sxn']};")
        g(f"mul.wide.s32 {t}, {ih0}, {P['sxh']};")
        g(f"add.s64 {e}, {e}, {t};")
        g(f"mul.wide.s32 {t}, {iw0}, {P['sxw']};")
        g(f"add.s64 {e}, {e}, {t};")
        if c8 is not None:
            g(f"mul.wide.u32 {t}, {c8}, {P['sxc']};")
            g(f"add.s64 {e}, {e}, {t};")
        g(f"shl.b64 {e}, {e}, 1;")
        g(f"add.s64 {e}, {e}, {pX};")
        return ih0, iw0, pv, e

    # ------------------------------------------------------------------ A slots
    slotsA = []
    if not regA:
        # cp.async: row = output pixel, chunk = 8 channels
        cpa = BK // 8
        chunks = BM * cpa
        for i in range(-(-chunks // T)):
            q = g.reg("r")
            g(f"add.u32 {q}, {tid}, {i * T};")
            live = None
            if (i + 1) * T > chunks:
                live = g.reg("p")
                g(f"setp.lt.u32 {live}, {q}, {chunks};")
                g(f"min.u32 {q}, {q}, {chunks - 1};")
            row, c = g.reg("r"), g.reg("r")
            g(f"shr.u32 {row}, {q}, {cpa.bit_length() - 1};")
            g(f"and.b32 {c}, {q}, {cpa - 1};")
            off = _emit_swz(g, row, c, LA)
            g(f"add.u32 {off}, {off}, {sbase};")
            c8 = g.reg("r")
            g(f"shl.b32 {c8}, {c}, 3;")
            ih0, iw0, pv, e = pixel(row, c8, live)
            slotsA.append((off, e, ih0, iw0, pv))
    else:
        # registers: thread = (tile row, channel group); its CPT channels from cg * CPT
        cg = g.reg("r")
        if G > 1:
            g(f"div.u32 {cg}, {tid}, {BM};")
        else:
            g(f"mov.u32 {cg}, 0;")
        c0 = g.reg("r")
        g(f"mul.lo.u32 {c0}, {cg}, {CPT};")
        for r in range(R):
            row = g.reg("r")
            if G > 1:
                g(f"rem.u32 {row}, {tid}, {BM};")
            else:
                g(f"add.u32 {row}, {tid}, {r * T};")
            offs = []
            for j in range(CPT // 8):
                ch = g.reg("r")
                g(f"mad.lo.u32 {ch}, {cg}, {CPT // 8}, {j};")
                off = _emit_swz(g, row, ch, LA)
                g(f"add.u32 {off}, {off}, {sbase};")
                offs.append(off)
            ih0, iw0, pv, e = pixel(row, c0, None)
            slotsA.append((offs, e, ih0, iw0, pv, [g.reg("h") for _ in range(CPT)]))

    # ------------------------------------------------------------------ B slots
    slotsB = []
    cpb = BN // 8
    chunks = BK * cpb
    for i in range(-(-chunks // T)):
        q = g.reg("r")
        g(f"add.u32 {q}, {tid}, {i * T};")
        live = None
        if (i + 1) * T > chunks:
            live = g.reg("p")
            g(f"setp.lt.u32 {live}, {q}, {chunks};")
            g(f"min.u32 {q}, {q}, {chunks - 1};")
        row, c = g.reg("r"), g.reg("r")
        g(f"shr.u32 {row}, {q}, {cpb.bit_length() - 1};")
        g(f"and.b32 {c}, {q}, {cpb - 1};")
        off = _emit_swz(g, row, c, LB)
        g(f"add.u32 {off}, {off}, {sbase};")
        g(f"add.u32 {off}, {off}, {A_BYTES};")
        col, t32 = g.reg("r"), g.reg("r")
        g(f"shl.b32 {col}, {c}, 3;")
        g(f"add.u32 {col}, {col}, {n0};")
        pv = g.reg("p")
        g(f"setp.lt.u32 {pv}, {col}, {geo.O};")
        if live is not None:
            g(f"and.pred {pv}, {pv}, {live};")
        g(f"mad.lo.u32 {t32}, {row}, {P['swc']}, {col};")
        e = g.reg("rd")
        g(f"mul.wide.u32 {e}, {t32}, 2;")
        g(f"add.s64 {e}, {e}, {pW};")
        slotsB.append((off, e, pv))

    # ------------------------------------------------------------------ tile walks (uniform)
    sxh_d, sxw_d = g.reg("r"), g.reg("r")
    g(f"mul.lo.s32 {sxh_d}, {P['sxh']}, {geo.dh};")
    g(f"mul.lo.s32 {sxw_d}, {P['sxw']}, {geo.dw};")

    class Walk:
        """The tap (u, v) and channel block cb of the next tile of one copy stream, its element
        offsets in x (aoff) and w (woff) and the tile count issued."""

        def __init__(self):
            self.u, self.v, self.cb, self.du, self.dv, self.aoff, self.woff, self.n = (g.reg("r") for _ in range(8))
            for r_ in (self.u, self.v, self.cb, self.du, self.dv, self.aoff, self.woff, self.n):
                g(f"mov.u32 {r_}, 0;")

        def step(self):
            pc, pvv = g.reg("p"), g.reg("p")
            u, v, cb = self.u, self.v, self.cb
            g(f"add.u32 {self.n}, {self.n}, 1;")
            g(f"add.u32 {cb}, {cb}, {BK};")
            g(f"setp.eq.u32 {pc}, {cb}, {geo.C};")
            g(f"selp.u32 {cb}, 0, {cb}, {pc};")
            g(f"@{pc} add.u32 {v}, {v}, 1;")
            g(f"setp.eq.and.u32 {pvv}, {v}, {geo.KW}, {pc};")
            g(f"@{pvv} mov.u32 {v}, 0;")
            g(f"@{pvv} add.u32 {u}, {u}, 1;")
            g(f"mul.lo.s32 {self.du}, {u}, {geo.dh};")
            g(f"mul.lo.s32 {self.dv}, {v}, {geo.dw};")
            g(f"mul.lo.s32 {self.aoff}, {u}, {sxh_d};")
            g(f"mad.lo.s32 {self.aoff}, {v}, {sxw_d}, {self.aoff};")
            g(f"mad.lo.s32 {self.aoff}, {cb}, {P['sxc']}, {self.aoff};")
            g(f"mul.lo.u32 {self.woff}, {u}, {P['swu']};")
            g(f"mad.lo.u32 {self.woff}, {v}, {P['swv']}, {self.woff};")
            g(f"mad.lo.u32 {self.woff}, {cb}, {P['swc']}, {self.woff};")

    wB = Walk()
    wA = Walk() if regA else wB
    wr = g.reg("r")
    g(f"mov.u32 {wr}, 0;")

    def advance_stage(reg: str):
        p = g.reg("p")
        g(f"add.u32 {reg}, {reg}, {STAGE};")
        g(f"setp.ge.u32 {p}, {reg}, {S * STAGE};")
        g(f"selp.u32 {reg}, 0, {reg}, {p};")

    def a_valid(slot, wk):
        ih0, iw0, pv = slot[2], slot[3], slot[4]
        ih, iw, p = g.reg("r"), g.reg("r"), g.reg("p")
        g(f"add.s32 {ih}, {ih0}, {wk.du};")
        g(f"add.s32 {iw}, {iw0}, {wk.dv};")
        g(f"setp.lt.u32 {p}, {ih}, {geo.H};")
        g(f"setp.lt.and.u32 {p}, {iw}, {geo.W}, {p};")
        g(f"and.pred {p}, {p}, {pv};")
        return p

    def issue_tile():
        """cp.async of the next tile of walk wB (and wA when the A tiles are copied too) into stage
        wr, when one is left (the group is committed either way), then the walk steps."""
        skip = g.fresh("CONV_SKIP")
        pl = g.reg("p")
        g(f"setp.ge.u32 {pl}, {wB.n}, {KT};")
        g(f"@{pl} bra {skip};")
        if not regA:
            ao = g.reg("rd")
            g(f"mul.wide.s32 {ao}, {wB.aoff}, 2;")
            for slot in slotsA:
                off, base = slot[0], slot[1]
                p = a_valid(slot, wB)
                sz, dst, src = g.reg("r"), g.reg("r"), g.reg("rd")
                g(f"selp.u32 {sz}, 16, 0, {p};")
                g(f"add.s64 {src}, {base}, {ao};")
                g(f"selp.b64 {src}, {src}, {pX}, {p};")
                g(f"add.u32 {dst}, {wr}, {off};")
                g(f"cp.async.cg.shared.global [{dst}], [{src}], 16, {sz};")
        wo = g.reg("rd")
        g(f"mul.wide.u32 {wo}, {wB.woff}, 2;")
        for off, base, pv in slotsB:
            sz, dst, src = g.reg("r"), g.reg("r"), g.reg("rd")
            g(f"selp.u32 {sz}, 16, 0, {pv};")
            g(f"add.s64 {src}, {base}, {wo};")
            g(f"selp.b64 {src}, {src}, {pW}, {pv};")
            g(f"add.u32 {dst}, {wr}, {off};")
            g(f"cp.async.cg.shared.global [{dst}], [{src}], 16, {sz};")
        g.label(skip)
        g("cp.async.commit_group;")
        wB.step()

    def a_load():
        """Registers: the next A tile of walk wA (zeros outside the image or past the last tile)."""
        pl = g.reg("p")
        g(f"setp.lt.u32 {pl}, {wA.n}, {KT};")
        ao = g.reg("rd")
        g(f"mul.wide.s32 {ao}, {wA.aoff}, 2;")
        for slot in slotsA:
            base, hs = slot[1], slot[5]
            p = a_valid(slot, wA)
            g(f"and.pred {p}, {p}, {pl};")
            src = g.reg("rd")
            g(f"add.s64 {src}, {base}, {ao};")
            for c, h in enumerate(hs):
                g(f"mov.b16 {h}, 0;")
                g(f"@{p} ld.global.nc.b16 {h}, [{src}+{c * xc * 2}];")
        wA.step()

    def a_store(stage: str):
        """The registers of a_load into the A tile of the stage at ``stage``."""
        for slot in slotsA:
            offs, hs = slot[0], slot[5]
            for j, off in enumerate(offs):
                ws = []
                for q in range(4):
                    w_ = g.reg("r")
                    g(f"mov.b32 {w_}, {{{hs[8 * j + 2 * q]}, {hs[8 * j + 2 * q + 1]}}};")
                    ws.append(w_)
                dst = g.reg("r")
                g(f"add.u32 {dst}, {stage}, {off};")
                g(f"st.shared.v4.b32 [{dst}], {{{ws[0]}, {ws[1]}, {ws[2]}, {ws[3]}}};")

    g.comment("pipeline prologue: tiles 0 .. stages-2")
    for _ in range(S - 1):
        issue_tile()
        advance_stage(wr)
    rd, kt = g.reg("r"), g.reg("r")
    g(f"mov.u32 {rd}, 0;")
    g(f"mov.u32 {kt}, 0;")
    nxt = None
    if regA:
        a_load()
        a_store(rd)
        nxt = g.reg("r")       # the stage of tile kt + 1

    # ------------------------------------------------------------------ ldmatrix lane offsets
    l16, lhi = g.reg("r"), g.reg("r")
    g(f"and.b32 {l16}, {lane}, 15;")
    g(f"shr.u32 {lhi}, {lane}, 4;")
    arow = g.reg("r")
    g(f"mad.lo.u32 {arow}, {wm}, {WTM}, {l16};")
    offA = []
    for kk in range(KK):
        c = g.reg("r")
        g(f"add.u32 {c}, {lhi}, {2 * kk};")
        o = _emit_swz(g, arow, c, LA)
        g(f"add.u32 {o}, {o}, {sbase};")
        offA.append(o)
    l8, j = g.reg("r"), g.reg("r")
    g(f"and.b32 {l8}, {lane}, 7;")
    g(f"shr.u32 {j}, {lane}, 3;")
    jlo, jhi = g.reg("r"), g.reg("r")
    g(f"and.b32 {jlo}, {j}, 1;")
    g(f"shr.u32 {jhi}, {j}, 1;")
    brow = g.reg("r")
    g(f"mad.lo.u32 {brow}, {jlo}, 8, {l8};")
    cbn = g.reg("r")
    g(f"mul.lo.u32 {cbn}, {wn}, {WTN // 8};")
    g(f"add.u32 {cbn}, {cbn}, {jhi};")
    offB = []
    for ni2 in range(NI // 2):
        c = g.reg("r")
        g(f"add.u32 {c}, {cbn}, {2 * ni2};")
        o = _emit_swz(g, brow, c, LB)
        g(f"add.u32 {o}, {o}, {A_BYTES};")
        g(f"add.u32 {o}, {o}, {sbase};")
        offB.append(o)

    acc = [[[g.reg("f") for _ in range(4)] for _ in range(NI)] for _ in range(MI)]
    for mi in range(MI):
        for ni in range(NI):
            for x in acc[mi][ni]:
                g(f"mov.f32 {x}, 0f00000000;")
    instr = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
    adA = [g.reg("r") for _ in range(KK)]
    adB = [g.reg("r") for _ in range(len(offB))]

    def addresses():
        for kk in range(KK):
            g(f"add.u32 {adA[kk]}, {rd}, {offA[kk]};")
        for x, o in zip(adB, offB):
            g(f"add.u32 {x}, {rd}, {o};")

    def load(kk: int, fa, fb):
        for mi in range(MI):
            a = fa[mi]
            g(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
              f"[{adA[kk]}+{mi * 16 * LA}];")
        for ni2 in range(NI // 2):
            b = fb[ni2]
            g(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
              f"{{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{adB[ni2]}+{kk * 16 * LB}];")

    def mmas(fa, fb):
        for mi in range(MI):
            a = fa[mi]
            for ni in range(NI):
                b = fb[ni // 2][(ni % 2) * 2:(ni % 2) * 2 + 2]
                d = acc[mi][ni]
                g(f"{instr} {{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
                  f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, {{{b[0]}, {b[1]}}}, "
                  f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}};")

    def next_stage():
        g(f"mov.u32 {nxt}, {rd};")
        advance_stage(nxt)

    fA = [[g.reg("r") for _ in range(4)] for _ in range(MI)]
    fB = [[g.reg("r") for _ in range(4)] for _ in range(NI // 2)]
    if not cfg.fragpipe:
        g.label("CONV_LOOP")
        g(f"cp.async.wait_group {S - 2};")
        g("bar.sync 0;")
        issue_tile()
        advance_stage(wr)
        if regA:
            a_load()
        addresses()
        for kk in range(KK):
            load(kk, fA, fB)
            mmas(fA, fB)
        if regA:
            next_stage()
            a_store(nxt)
        advance_stage(rd)
    else:
        # the fragments of step kk + 1 are read before the mmas of step kk; the next tile's wait,
        # barrier and step 0 fragments come before the last step's mmas (gemm.py fragpipe)
        fA2 = [fA, [[g.reg("r") for _ in range(4)] for _ in range(MI)]]
        fB2 = [fB, [[g.reg("r") for _ in range(4)] for _ in range(NI // 2)]]
        g(f"cp.async.wait_group {S - 2};")
        g("bar.sync 0;")
        addresses()
        load(0, fA2[0], fB2[0])
        g.label("CONV_LOOP")
        issue_tile()
        advance_stage(wr)
        if regA:
            a_load()
        for kk in range(KK):
            nb = (kk + 1) % 2
            if kk < KK - 1:
                load(kk + 1, fA2[nb], fB2[nb])
            else:
                if regA:
                    next_stage()
                    a_store(nxt)
                g(f"cp.async.wait_group {S - 2};")
                g("bar.sync 0;")
                advance_stage(rd)
                addresses()
                load(0, fA2[nb], fB2[nb])
            mmas(fA2[kk % 2], fB2[kk % 2])
    g(f"add.u32 {kt}, {kt}, 1;")
    pl = g.reg("p")
    g(f"setp.lt.u32 {pl}, {kt}, {KT};")
    g(f"@{pl} bra CONV_LOOP;")

    # ------------------------------------------------------------------ epilogue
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
    pcol, coff = [], []
    for ni in range(NI):
        p, c, co = g.reg("p"), g.reg("r"), g.reg("r")
        g(f"add.u32 {c}, {col0}, {ni * 8};")
        g(f"setp.lt.u32 {p}, {c}, {geo.O};")
        g(f"mul.lo.u32 {co}, {c}, {P['soo']};")
        pcol.append(p)
        coff.append(co)
    cvt2 = {"float16": "cvt.rn.f16x2.f32", "bfloat16": "cvt.rn.bf16x2.f32"}.get(out_dtype)
    cvt1 = {"float16": "cvt.rn.f16.f32", "bfloat16": "cvt.rn.bf16.f32"}.get(out_dtype)
    if ovec:
        if out_cl or cvt1 is None or OHW % 8 or BM % 8 or BN * (BM + 8) * 2 > S * STAGE:
            raise Unsupported("TS1600", "the staged NCHW store needs 16 bit NCHW outputs and 8 | OH OW")
        LO = (BM + 8) * 2            # bytes per shared output column (BM pixels and a pad)
        g("bar.sync 0;")
        rl, cl_ = g.reg("r"), g.reg("r")
        g(f"mad.lo.u32 {rl}, {wm}, {WTM}, {gq};")
        g(f"shl.b32 {cl_}, {t4}, 1;")
        g(f"mad.lo.u32 {cl_}, {wn}, {WTN}, {cl_};")
        sb = g.reg("r")
        g(f"mad.lo.u32 {sb}, {cl_}, {LO}, {sbase};")
        g(f"shl.b32 {rl}, {rl}, 1;")
        g(f"add.u32 {sb}, {sb}, {rl};")
        for mi in range(MI):
            for h in range(2):
                for ni in range(NI):
                    d = acc[mi][ni]
                    h0, h1 = g.reg("h"), g.reg("h")
                    g(f"{cvt1} {h0}, {d[2 * h]};")
                    g(f"{cvt1} {h1}, {d[2 * h + 1]};")
                    o = ni * 8 * LO + (mi * 16 + 8 * h) * 2
                    g(f"st.shared.b16 [{sb}+{o}], {h0};")
                    g(f"st.shared.b16 [{sb}+{o + LO}], {h1};")
        g("bar.sync 0;")
        R8 = BM // 8
        nch = BN * R8
        for i in range(-(-nch // T)):
            q = g.reg("r")
            g(f"add.u32 {q}, {tid}, {i * T};")
            pq = g.reg("p")
            g(f"setp.lt.u32 {pq}, {q}, {nch};")
            c, r8 = g.reg("r"), g.reg("r")
            g(f"div.u32 {c}, {q}, {R8};")
            g(f"rem.u32 {r8}, {q}, {R8};")
            sa = g.reg("r")
            g(f"mul.lo.u32 {sa}, {c}, {LO};")
            g(f"mad.lo.u32 {sa}, {r8}, 16, {sa};")
            g(f"add.u32 {sa}, {sa}, {sbase};")
            gc, m, nimg, rem = (g.reg("r") for _ in range(4))
            g(f"add.u32 {gc}, {c}, {n0};")
            g(f"mad.lo.u32 {m}, {r8}, 8, {m0};")
            g(f"setp.lt.and.u32 {pq}, {gc}, {geo.O}, {pq};")
            g(f"setp.lt.and.u32 {pq}, {m}, {rM}, {pq};")
            g(f"div.u32 {nimg}, {m}, {OHW};")
            g(f"rem.u32 {rem}, {m}, {OHW};")
            eo = g.reg("r")
            g(f"mad.lo.u32 {eo}, {nimg}, {P['son']}, {rem};")
            g(f"mad.lo.u32 {eo}, {gc}, {P['soo']}, {eo};")
            ad = g.reg("rd")
            g(f"mul.wide.u32 {ad}, {eo}, 2;")
            g(f"add.s64 {ad}, {ad}, {pO};")
            v = [g.reg("r") for _ in range(4)]
            skip = g.fresh("CONV_OSKIP")
            g(f"@!{pq} bra {skip};")
            g(f"ld.shared.v4.b32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{sa}];")
            g(f"st.global.v4.b32 [{ad}], {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}};")
            g.label(skip)
        g("ret;")
    so = None
    if not out_cl:
        so = g.reg("rd")
        g(f"mul.wide.u32 {so}, {P['soo']}, {esz};")
    for mi in range(MI):
        for h in range(2):
            r, pr = g.reg("r"), g.reg("p")
            g(f"add.u32 {r}, {row0}, {mi * 16 + 8 * h};")
            g(f"setp.lt.u32 {pr}, {r}, {rM};")
            nimg, rem, oh, ow, ro = (g.reg("r") for _ in range(5))
            g(f"div.u32 {nimg}, {r}, {OHW};")
            g(f"rem.u32 {rem}, {r}, {OHW};")
            g(f"div.u32 {oh}, {rem}, {geo.OW};")
            g(f"rem.u32 {ow}, {rem}, {geo.OW};")
            g(f"mul.lo.u32 {ro}, {nimg}, {P['son']};")
            g(f"mad.lo.u32 {ro}, {oh}, {P['soh']}, {ro};")
            g(f"mad.lo.u32 {ro}, {ow}, {P['sow']}, {ro};")
            for ni in range(NI):
                p = g.reg("p")
                g(f"and.pred {p}, {pr}, {pcol[ni]};")
                d = acc[mi][ni]
                lo, hi = d[2 * h], d[2 * h + 1]
                eo, ad = g.reg("r"), g.reg("rd")
                g(f"add.u32 {eo}, {ro}, {coff[ni]};")
                g(f"mul.wide.u32 {ad}, {eo}, {esz};")
                g(f"add.s64 {ad}, {ad}, {pO};")
                if out_cl:
                    if cvt2:
                        pk = g.reg("r")
                        g(f"{cvt2} {pk}, {hi}, {lo};")
                        g(f"@{p} st.global.b32 [{ad}], {pk};")
                    else:
                        g(f"@{p} st.global.v2.f32 [{ad}], {{{lo}, {hi}}};")
                else:
                    a2 = g.reg("rd")
                    g(f"add.s64 {a2}, {ad}, {so};")
                    if cvt1:
                        h0, h1 = g.reg("h"), g.reg("h")
                        g(f"{cvt1} {h0}, {lo};")
                        g(f"{cvt1} {h1}, {hi};")
                        g(f"@{p} st.global.b16 [{ad}], {h0};")
                        g(f"@{p} st.global.b16 [{a2}], {h1};")
                    else:
                        g(f"@{p} st.global.f32 [{ad}], {lo};")
                        g(f"@{p} st.global.f32 [{a2}], {hi};")
    g("ret;")

    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen tap conv {dtype} -> {out_dtype}, {geo}, {cfg}, out_cl={out_cl}, xc={xc}, ovec={ovec}",
            f"// order: taps ascending, then channel steps of 16 ascending, instruction {instr}",
            ".extern .shared .align 128 .b8 lumen_smem[];", "",
            ".visible .entry lumen_tapconv(",
            "    .param .u64 p_X, .param .u64 p_W, .param .u64 p_O,",
            "    " + ", ".join(f".param .u32 {n}" for n in PARAMS[3:]) + ")",
            f".maxntid {T}, 1, 1",
            "{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;",
            f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;",
            f"    .reg .f32 %f<{g.n['f'] + 1}>;",
            f"    .reg .b16 %h<{g.n['h'] + 1}>;"]
    return "\n".join(head + g.lines + ["}", ""])


# ====================================================================== compile and launch

@dataclass
class ConvKernel:
    """A compiled tap convolution: its geometry and config, dtypes, layout, the PTX and its record,
    and the loaded module, function and launcher."""

    geo: ConvGeom
    cfg: TapConfig
    dtype: str
    out_dtype: str
    out_cl: bool
    xc: int
    arch: str
    ptx: str
    record: Dict
    module: "driver.Module" = None
    fn: "driver.Function" = None
    launcher: "driver.Launcher" = None

    def grid(self, NB: int) -> int:
        """Blocks of a launch on a batch of NB images: output row tiles times output channel tiles."""
        M = NB * self.geo.OH * self.geo.OW
        return -(-M // self.cfg.BM) * -(-self.geo.O // self.cfg.BN)


_cache: Dict[tuple, ConvKernel] = {}
_lock = threading.Lock()
stats = {"compiles": 0, "launches": 0}


def compile_conv(geo: ConvGeom, cfg: TapConfig, dtype: str, out_dtype: str, out_cl: bool,
                 device: int = 0, xc: int = 0, ovec: bool = False) -> ConvKernel:
    """The tap conv for one problem and schedule (``generate``), assembled by the pinned ptxas and
    loaded (cached per process)."""
    arch = driver.arch(device)
    key = (geo, cfg, dtype, out_dtype, out_cl, xc, ovec, arch, device)
    with _lock:
        k = _cache.get(key)
    if k is not None:
        return k
    text = generate(geo, cfg, dtype, out_dtype, out_cl, arch, xc, ovec)
    require_sm80_forms(text, arch, f"{dtype} tap conv {cfg}")
    record = {"config": str(cfg), "arch": arch, "ptx_sha256": hashlib.sha256(text.encode()).hexdigest()}
    k = ConvKernel(geo, cfg, dtype, out_dtype, out_cl, xc, arch, text, record)
    if ptxas() is None:
        raise LumenError("TS1605", "no ptxas found (Triton's bundled ptxas or TRUESTAR_PTXAS)")
    image, info = assemble(text, arch)
    record.update(info)
    k.module = driver.Module(image, device)
    k.fn = k.module.function("lumen_tapconv")
    smem = cfg.smem_bytes()
    if smem > 48 * 1024:
        k.fn.set_max_dynamic_smem(smem)
    k.launcher = driver.Launcher(k.fn, KINDS)
    stats["compiles"] += 1
    with _lock:
        _cache[key] = k
    return k


def _span(t) -> int:
    return sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 1)


def takes(x, w, out, geo: ConvGeom, cfg: Optional[TapConfig] = None) -> Optional[str]:
    """None when the tap conv takes these tensors (x [N, C, H, W], w [KH, KW, C, O], out
    [N, O, OH, OW], all logical shapes), else the reason it does not."""
    dt = str(x.dtype).replace("torch.", "")
    if dt not in DTYPES or str(w.dtype).replace("torch.", "") != dt:
        return f"operand dtypes {x.dtype}, {w.dtype}"
    if str(out.dtype).replace("torch.", "") not in OUT_ESIZE:
        return f"output dtype {out.dtype}"
    if x.device.type != "cuda" or w.device != x.device or out.device != x.device:
        return "not one CUDA device"
    if geo.C % 32 or geo.O % 8:
        return f"C={geo.C} (a multiple of 32) or O={geo.O} (of 8)"
    if w.shape[3] > 1 and w.stride(3) != 1:
        return "w's o stride is not 1"
    cl = x_channels_last(x)
    if cl and (x.stride(0) % 8 or x.stride(2) % 8 or x.stride(3) % 8):
        return "a stride of x is not a multiple of 8 elements (16 byte copies)"
    if not cl and (cfg is None or not _reg_a_ok(cfg)):
        return "x is read with its channel stride and the schedule has no register A path"
    if w.stride(0) % 8 or w.stride(1) % 8 or w.stride(2) % 8:
        return "a stride of w is not a multiple of 8 elements (16 byte copies)"
    if x.data_ptr() % (16 if cl else 2) or w.data_ptr() % 16:
        return "an operand base is not aligned"
    oal = 4 if (out.shape[1] == 1 or out.stride(1) == 1) else 2
    if out.data_ptr() % (oal if str(out.dtype) != "torch.float32" else 8):
        return "the output base is not aligned"
    for t, n in ((x, "x"), (w, "w"), (out, "out")):
        if _span(t) > I32_MAX or any(s < 0 for s in t.stride()):
            return f"{n}: offsets past 32 bits or a negative stride"
    # the corner offsets of a padded pixel: (oh sh - ph) sxh etc. as signed 32 bit
    lo = geo.ph * x.stride(2) + geo.pw * x.stride(3)
    if lo > I32_MAX or _span(x) + lo > I32_MAX:
        return "x's padded offsets do not fit 32 bits"
    return None


def x_channels_last(x) -> bool:
    """True when x [N, C, H, W] has a unit channel stride (its A tiles are copied by cp.async)."""
    return x.shape[1] == 1 or x.stride(1) == 1


# False writes the tap conv output without the staged 16 byte stores (a measurement hook, not an environment switch since 2026-12-09: tests and benchmarks set it).
OVEC = True


def vec_out(out, geo: ConvGeom, cfg: TapConfig) -> bool:
    """True when out [N, O, OH, OW] (16 bit) takes the staged 16 byte stores: NCHW with the pixels of
    an image contiguous, 8 | OH OW, the image and channel strides multiples of 8, a 16 byte base."""
    if not OVEC:
        return False
    if out.element_size() != 2 or (out.shape[1] == 1 or out.stride(1) == 1):
        return False
    so = out.stride()
    return ((geo.OH * geo.OW) % 8 == 0 and cfg.BM % 8 == 0 and so[3] == 1 and so[2] == geo.OW
            and so[0] % 8 == 0 and so[1] % 8 == 0 and out.data_ptr() % 16 == 0
            and cfg.BN * (cfg.BM + 8) * 2 <= cfg.smem_bytes())


def _reg_a_ok(cfg: TapConfig) -> bool:
    T, BM = cfg.threads, cfg.BM
    G, R = max(1, T // BM), max(1, BM // T)
    return (T % BM == 0 if G > 1 else True) and (BM % T == 0 if R > 1 else True) and         (cfg.BK // G) % 8 == 0 and cfg.BK // G >= 8


def conv_fwd(x, w, out, geo: ConvGeom, cfg: TapConfig, stream: Optional[int] = None):
    """out = the tap conv of x and w (shapes as in ``takes``, which the caller has checked)."""
    import torch
    dt = str(x.dtype).replace("torch.", "")
    odt = str(out.dtype).replace("torch.", "")
    out_cl = out.shape[1] == 1 or out.stride(1) == 1
    dev = x.device.index or 0
    k = compile_conv(geo, cfg, dt, odt, out_cl, dev, 0 if x_channels_last(x) else int(x.stride(1)),
                     vec_out(out, geo, cfg))
    NB = int(x.shape[0])
    if NB == 0:
        return out
    driver.ensure_context(dev)
    sx, sw_, so = x.stride(), w.stride(), out.stride()
    k.launcher((k.grid(NB), 1, 1), (cfg.threads, 1, 1),
               [x.data_ptr(), w.data_ptr(), out.data_ptr(), NB, sx[0], 1 if x_channels_last(x) else sx[1], sx[2],
                sx[3], sw_[0], sw_[1], sw_[2],
                so[0], so[1], so[2], so[3]],
               torch._C._cuda_getCurrentRawStream(dev) if stream is None else stream, smem=cfg.smem_bytes())
    stats["launches"] += 1
    return out


# ====================================================================== route (kernel.compile hook)

@dataclass(frozen=True)
class ConvForm:
    """Where the parts of a tap mode conv kernel sit: buffer names (canonical) and, per tensor, the
    buffer dim of each logical dim. x: (n, c, h, w); w: (u, v, c, o); out: (n, o, h, w). ``swap``:
    the kernel's outer tap axis walks the width (the views then swap h and w, so the tap conv's
    outer tap is the IR's outer tap)."""
    x: str
    w: str
    xd: Tuple[int, int, int, int]
    wd: Tuple[int, int, int, int]
    od: Tuple[int, int, int, int]
    KH: int
    KW: int
    sh: int
    sw: int
    ph: int
    pw: int
    dh: int
    dw: int


def _strided_pair(e, out_ax, tap_ax):
    """(stride, dilation, pad) of a load index ``out_ax * s + tap_ax * d - pad``, or None."""
    from ..kernel.ir import Strided
    if not isinstance(e, Strided) or e.exact != 1 or len(e.terms) != 2:
        return None
    co = {}
    for t in e.terms:
        if t.mul != 1 or t.div != 1 or t.mod:
            return None
        co[t.axis] = t.coeff
    if set(co) != {out_ax, tap_ax} or co[out_ax] < 1 or co[tap_ax] < 1:
        return None
    return co[out_ax], co[tap_ax], -e.offset


def conv_form(k, p) -> Optional[ConvForm]:
    """The ConvForm of canonical kernel ``k`` with conv plan ``p`` (kernel/triton_conv.py), or None
    when it is not a plain 2D tap conv of two 16 bit loads with the sum as its output."""
    from ..kernel import triton_conv
    from ..kernel.ir import Axis, Load
    if getattr(p, "kind", None) != "conv" or p.batch or not triton_conv.tap_mode(p):
        return None
    if len(k.outputs) != 1 or len(p.chain) != 3 or len(p.ns) != 1 or len(p.ms) != 3:
        return None
    o = k.outputs[0]
    if o.expr is not p.red:
        from ..kernel.ir import to_text
        if to_text(o.expr) != to_text(p.red):
            return None
    a, b = p.a, p.b
    if not (isinstance(a, Load) and isinstance(b, Load)) or a.buffer.name == b.buffer.name:
        return None
    if a.buffer.dtype not in DTYPES or b.buffer.dtype != a.buffer.dtype or len(a.index) != 4 or len(b.index) != 4:
        return None
    if a.pad not in (None, 0.0):
        return None
    ch, t1, t2 = p.chain
    oaxes = tuple(o.axes)
    if len(oaxes) != 4:
        return None
    (on,) = [x for x in p.ms if x in set(a.axes()) and any(isinstance(i, Axis) and i == x for i in a.index)] or [None]
    if on is None:
        return None
    rest = [x for x in p.ms if x is not on]       # the two output pixel axes
    oo = p.ns[0]
    # x: one plain batch dim, one plain channel dim, two strided pixel dims
    xd = {}
    pair = {}
    for d, e in enumerate(a.index):
        if isinstance(e, Axis) and e == on:
            xd["n"] = d
        elif isinstance(e, Axis) and e == ch:
            xd["c"] = d
        else:
            for oa in rest:
                for ta in (t1, t2):
                    r = _strided_pair(e, oa, ta)
                    if r is not None:
                        pair[d] = (oa, ta, r)
    if set(xd) != {"n", "c"} or len(pair) != 2:
        return None
    (dA, (oaA, taA, rA)), (dB, (oaB, taB, rB)) = sorted(pair.items())
    if oaA == oaB or taA == taB:
        return None
    # the outer tap (t1) is the tap conv's u: its dim is the "h" of the views
    if taA == t1:
        hdim, wdim, hp, wp, oh_ax, ow_ax = dA, dB, rA, rB, oaA, oaB
    else:
        hdim, wdim, hp, wp, oh_ax, ow_ax = dB, dA, rB, rA, oaB, oaA
    # w: plain (t1, t2, ch, o) in some dim order
    wpos = {}
    for d, e in enumerate(b.index):
        if not isinstance(e, Axis):
            return None
        wpos[e] = d
    if set(wpos) != {t1, t2, ch, oo}:
        return None
    if not all(isinstance(x.size, int) for x in (t1, t2, ch, oo, oh_ax, ow_ax)):
        return None
    od = (oaxes.index(on), oaxes.index(oo), oaxes.index(oh_ax), oaxes.index(ow_ax))
    return ConvForm(a.buffer.name, b.buffer.name, (xd["n"], xd["c"], hdim, wdim),
                    (wpos[t1], wpos[t2], wpos[ch], wpos[oo]), od, int(t1.size), int(t2.size),
                    hp[0], wp[0], hp[2], wp[2], hp[1], wp[1])


# Per layer schedules (one image's problem and the dtype class: never the batch), the fastest of
# the sweep on an L40S at 1500 MHz, batch 32 (2026-12-07, scripts in reports): schedules only, the
# bits are every schedule's. Key: (C, O, H, W, KH, KW, sh, sw).
LAYER_CONFIGS: Dict[tuple, TapConfig] = {
    (64, 64, 56, 56, 3, 3, 1, 1): TapConfig(256, 64, 32, 4, 2, 3),       # l1_3x3
    (64, 128, 56, 56, 3, 3, 2, 2): TapConfig(64, 128, 32, 2, 2, 4),      # l2_3x3s2
    (128, 256, 28, 28, 3, 3, 2, 2): TapConfig(64, 64, 32, 2, 2, 4),      # l3_3x3s2
    (128, 128, 28, 28, 3, 3, 1, 1): TapConfig(128, 64, 32, 2, 2, 4),     # l2_3x3
    (256, 256, 14, 14, 3, 3, 1, 1): TapConfig(64, 64, 32, 2, 2, 4),      # l3_3x3
    (256, 512, 14, 14, 3, 3, 2, 2): TapConfig(64, 64, 64, 2, 2, 3),      # l4_3x3s2
    (512, 512, 7, 7, 3, 3, 1, 1): TapConfig(64, 64, 64, 2, 2, 3),        # l4_3x3
}
DEFAULT = TapConfig(128, 64, 32, 2, 2, 4, fragpipe=True)


def _layer_key(geo: ConvGeom) -> tuple:
    return (geo.C, geo.O, geo.H, geo.W, geo.KH, geo.KW, geo.sh, geo.sw)


def pick_config(geo: ConvGeom) -> TapConfig:
    """The measured config of this layer (LAYER_CONFIGS), else DEFAULT when its BK divides C, else a
    BK 32 config."""
    c = LAYER_CONFIGS.get(_layer_key(geo))
    if c is not None:
        return c
    return DEFAULT if geo.C % DEFAULT.BK == 0 else TapConfig(128, 64, 32, 2, 2, 4, fragpipe=True)


# Which 16 bit tap mode convs run on the tap conv (the same bits either way): "measured" (the layers of
# LAYER_CONFIGS), "all" (every shape it takes: the tests' setting) or "off" (the Triton kernels, for timing).
ROUTE = "measured"


def enabled() -> bool:
    """ROUTE is not "off": bf16 / fp16 tap mode convs of the measured layers (LAYER_CONFIGS) run on
    the tap conv (same bits); "all": every conv the tap conv takes."""
    return ROUTE != "off"


def route_all() -> bool:
    """ROUTE == "all": route every shape the tap conv takes, not only the measured layers (the
    tests' setting: the bits are the same, only the speed of an unmeasured shape is unknown)."""
    return ROUTE == "all"


class _Prep:
    """A launch prepared once per signature: the kernel, its own parameter block with every int set
    (batch and strides are fixed by the signature), the grid, and the pointer alignments the variant
    needs; a call only writes the three pointers and launches."""
    __slots__ = ("geo", "cfg", "names", "launcher", "grid", "block", "smem", "xal", "oal", "dev", "slots", "lfn",
                 "params")


def _prepare(self, got, L, outs) -> Optional[_Prep]:
    f = self._conv_form
    canon = self._lumen_canon
    x = got[canon[f.x]].permute(*f.xd)
    w = got[canon[f.w]].permute(*f.wd)
    out = outs[0].permute(*f.od)
    geo = ConvGeom(int(x.shape[1]), int(w.shape[3]), int(x.shape[2]), int(x.shape[3]), int(out.shape[2]),
                   int(out.shape[3]), f.KH, f.KW, f.sh, f.sw, f.ph, f.pw, f.dh, f.dw)
    if tuple(w.shape) != (f.KH, f.KW, geo.C, geo.O) or int(out.shape[1]) != geo.O:
        return None
    if not route_all() and _layer_key(geo) not in LAYER_CONFIGS:
        return None      # a layer not measured faster keeps the Triton kernel (1 x 1 convs measured slower)
    cfg = pick_config(geo)
    try:
        cfg.check(geo)
    except Unsupported:
        return None
    if takes(x, w, out, geo, cfg) is not None:
        return None
    P = _Prep()
    P.geo, P.cfg, P.names = geo, cfg, (canon[f.x], canon[f.w])
    dt = str(x.dtype).replace("torch.", "")
    odt = str(out.dtype).replace("torch.", "")
    out_cl = out.shape[1] == 1 or out.stride(1) == 1
    cl = x_channels_last(x)
    ov = vec_out(out, geo, cfg)
    P.dev = x.device.index or 0
    k = compile_conv(geo, cfg, dt, odt, out_cl, P.dev, 0 if cl else int(x.stride(1)), ov)
    sx, sw_, so = x.stride(), w.stride(), out.stride()
    lau = driver.Launcher(k.fn, KINDS)
    ints = [int(x.shape[0]), sx[0], 1 if cl else sx[1], sx[2], sx[3], sw_[0], sw_[1], sw_[2], so[0], so[1], so[2], so[3]]
    for s_, v in zip(lau.slots[3:], ints):
        s_.value = int(v)
    P.launcher, P.slots, P.lfn, P.params = lau, lau.slots[:3], k.fn.handle, lau.params
    P.grid, P.block, P.smem = k.grid(int(x.shape[0])), cfg.threads, cfg.smem_bytes()
    P.xal = 16 if cl else 2
    P.oal = 16 if ov else (4 if out_cl else 2)
    if int(x.shape[0]) == 0:
        return None
    return P


def _sig_ok(x, w, out) -> bool:
    """The per call checks of ``takes`` that depend on the pointers (the rest is fixed by the
    signature the launch was prepared for)."""
    return not (x.data_ptr() % (16 if x_channels_last(x) else 2) or w.data_ptr() % 16 or out.data_ptr() % 4)


def _launch(P, stream):
    if _binsink.SINK[0] is not None:     # the binary, for a check receipt
        launch_digests.note(P.launcher.fn)
    rc = driver._lib.cuLaunchKernel(P.lfn, P.grid, 1, 1, P.block, 1, 1, P.smem, stream or None, P.params, None)
    if rc != 0:
        driver._check(rc, "cuLaunchKernel(lumen_tapconv)")


def _conv_run(self, got, L, outs):
    import torch
    P = getattr(L, "tapconv", None)
    if P is False:
        return None
    if outs is None:
        from ..kernel.compiler import _out_empty
        outs = [_out_empty(shape, dt, L.device) for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
    if P is None:
        try:
            P = _prepare(self, got, L, outs)
        except Exception:   # noqa: BLE001 (anything unexpected keeps the Triton launch)
            P = None
        L.tapconv = P if P is not None else False
        if P is None:
            return None
    xp, wp, op = got[P.names[0]].data_ptr(), got[P.names[1]].data_ptr(), outs[0].data_ptr()
    if xp % P.xal or wp % 16 or op % P.oal:
        return None          # another alignment than the prepared variant's: the Triton launch
    s0, s1, s2 = P.slots
    s0.value, s1.value, s2.value = xp, wp, op
    if L.device.index is not None and L.device.index != torch.cuda.current_device():
        with torch.cuda.device(L.device):
            driver.ensure_context(P.dev)
            _launch(P, torch._C._cuda_getCurrentRawStream(P.dev))
    else:
        _launch(P, torch._C._cuda_getCurrentRawStream(P.dev))
    self.lumen_launches += 1
    return {spec[0]: t for spec, t in zip(L.out_specs, outs)}


_SUB: Dict[type, type] = {}


def _bind(self, L):
    """The bound launch of a verified signature whose tap conv is prepared (kernel/compiler.py
    _bind_launch): the output allocated as _run_args_unbound allocates it, the three pointers
    written, one cuLaunchKernel; anything else (a flag buffer, another alignment) takes
    _run_args_unbound, the same launch through _run_triton. None until the signature is prepared."""
    import torch
    P = getattr(L, "tapconv", None)
    if not P or L.lib is not None or L.wide or len(L.out_specs) != 1:
        return None
    from ..kernel.compiler import _out_empty
    names = list(self._in_names)
    ix, iw = names.index(P.names[0]), names.index(P.names[1])
    (_, _, shape, _), dt = L.out_specs[0], L.torch_dtypes[0]
    dev, ck = L.device, self
    s0, s1, s2 = P.slots
    raw = torch._C._cuda_getCurrentRawStream
    cur = torch.cuda.current_device
    want = dev.index

    def go(args, chk, env):
        if chk is not None or (want is not None and want != cur()):
            return ck._run_args_unbound(args, chk, L)
        xp, wp = args[ix].data_ptr(), args[iw].data_ptr()
        out = _out_empty(shape, dt, dev)
        op = out.data_ptr()
        if xp % P.xal or wp % 16 or op % P.oal:
            return ck._run_args_unbound(args, chk, L)
        s0.value, s1.value, s2.value = xp, wp, op
        _launch(P, raw(P.dev))
        ck.lumen_launches += 1
        return out
    return go


def _subclass(cls: type) -> type:
    sub = _SUB.get(cls)
    if sub is not None:
        return sub

    def key(self):
        return cls.key.fget(self) + ":lumen_tapconv1"

    def _run_triton(self, got, L, outs=None, chk=None):
        if chk is None and L.lib is None and not L.wide:
            r = _conv_run(self, got, L, outs)
            if r is not None:
                return r
        return cls._run_triton(self, got, L, outs, chk)

    sub = type(f"LumenTapConv{cls.__name__}", (cls,),
               {"key": property(key), "_run_triton": _run_triton, "lumen_backend": "lumen_tapconv",
                "_lumen_bind": _bind})
    _SUB[cls] = sub
    return sub


def route_conv(tk, opts: Dict):
    """Hook of kernel.compile (ROUTE, default on): a compiled Triton conv kernel whose
    plan conv_form accepts runs its launches on the tap conv, per signature (one the layout rules
    refuse stays on Triton). The tap conv sums every output in the Triton kernel's order, so the bits
    are the same either way (tests/test_lumen_conv.py); the first call float64 check runs as for
    any launch. Compiled in checks, portable tensor cores and AMD targets keep Triton."""
    if set(opts) - {"deterministic", "allow_tf32", "mixed"} or not driver.available():
        return tk
    try:
        form = conv_form(tk.ck, tk.art.plan)
    except Exception:   # noqa: BLE001
        return tk
    if form is None:
        return tk
    tk.__class__ = _subclass(type(tk))
    tk._conv_form = form
    tk._lumen_canon = {c: u for u, c in tk.in_map.items()}
    tk.lumen_launches = 0
    return tk
