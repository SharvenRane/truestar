"""Kiln: Lumen tile programs as AMDGPU LLVM IR text (pointwise, single pass and looped row reductions).

Kiln is the AMD half of Lumen's own code generation (ROADMAP 06-05, P0). It reads the same
`tile.Program` and `ptx.TileSchedule` the PTX generator reads and writes LLVM IR for the AMDGPU
backend, so that one program has one declared arithmetic on both vendors. The schedule, the thread
to element map and the reduction tree are the PTX generator's (ptx.py module doc): a work group of
W groups of 32 work items ("warps" below, whatever the hardware wave size is) owns BR rows by BC
columns, and a row reduction folds a work item's elements, then lanes by a butterfly over distances
tc/2 .. 1, then warps through LDS by halving. The tree is therefore `S.tree()`, the one the
program declares and the spec emulator evaluates.

Rules the emitted text keeps (each one is checked by `sieve.lint_ir` and, after compilation, by the
ISA sieve on the code object):

* no fast math flag on any instruction, no `!fpmath`, no `llvm.fmuladd`: the IR asks for exactly
  the IEEE operations of the program (LangRef, floating point semantics). An fma node is an explicit
  `llvm.fma.f32` call; nothing else may fuse.
* every function carries IEEE denormal handling for f32 and f16/f64 (`denormal_attr`) and the
  IEEE mode attribute; the code object's kernel descriptor is checked for the resulting bits.
* no backend chosen approximation: the native ops of a tile program (ex2_approx, rsqrt_approx,
  sqrt_approx, div_full and the rcp form of an fma) have no declared bits and are refused with
  TS1601 instead of being mapped to v_exp_f32, v_rsq_f32 or v_rcp_f32. Division is a plain `fdiv`
  and square root `llvm.sqrt.f32`, both correctly rounded in IR semantics.
* max and min are written out as compares and selects with the PTX max.NaN / min.NaN rule
  (a NaN operand gives NaN, +0.0 is above -0.0), not left to a target instruction's NaN and signed
  zero conventions. A NaN result is the fixed pattern 0x7FC00000.
* a float32 result stored as float16 or bfloat16 is rounded to nearest even in integer arithmetic on
  its bit pattern (`_round_f16`, `_round_bf16`), so no `fptrunc` exists for the backend to fold into
  a mixed precision multiply add (the v_fma_mixlo_f16 fold needs no fast math flag). Float16 loads
  are widened the same way (`_widen_f16`): an ``fpext`` feeding a multiply is folded into
  v_fma_mix_f32, a fused form the program did not ask for.
* cross lane moves are integer `llvm.amdgcn.ds.bpermute` calls inside an aligned group of 32 work
  items, so the tree is the same in wave32 and wave64; cross group partials go through LDS with a
  work group barrier between the write and the reads. No float atomics, no wave reduction intrinsic.
* control flow is uniform except for one shape: a conditional branch to a block that only stores
  and branches back to the join block (a masked store). Loads are made safe by selecting an
  in bounds index under the mask and selecting 0.0 for masked lanes, as the PTX does.

The output is deterministic: it depends only on the program, the schedule, the specializations
and the target record (no dict order of unhashed sets, no ids, no time).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..errors import LumenError, Unsupported
from ..ptx import TileSchedule
from ..tile import NATIVE_OPS, Program

ESIZE = {"float32": 4, "float16": 2, "bfloat16": 2}

TRIPLE = "amdgcn-amd-amdhsa"
CANON_NAN = 0x7FC00000


@dataclass(frozen=True)
class Target:
    """One AMD GPU target: its processor name, native wave size and whether it has the IEEE and
    DX10 clamp mode bits (GFX9 to GFX11 have them, GFX12 does not)."""
    gfx: str
    wave: int
    ieee_bits: bool
    family: str     # cdna3 | cdna4 | rdna3 | rdna4

    @property
    def mcpu(self) -> str:
        """The processor name passed to llc and llvm-objdump."""
        return self.gfx


# The targets P0 compiles for. Wave sizes are the default code generation of each processor
# (AMDGPUUsage: gfx9 is wave64 only; gfx11 and gfx12 default to wave32).
TARGETS: Dict[str, Target] = {
    "gfx942": Target("gfx942", 64, True, "cdna3"),     # MI300X
    "gfx950": Target("gfx950", 64, True, "cdna4"),     # MI355X
    "gfx1100": Target("gfx1100", 32, True, "rdna3"),   # RX 7900
    "gfx1103": Target("gfx1103", 32, True, "rdna3"),   # Radeon 780M
    "gfx1200": Target("gfx1200", 32, False, "rdna4"),
    "gfx1201": Target("gfx1201", 32, False, "rdna4"),
}


def target(name: str) -> Target:
    """The `Target` record of a processor name.

    Raises:
        Unsupported: TS1600 for a processor P0 does not emit for.
    """
    t = TARGETS.get(name)
    if t is None:
        raise Unsupported("TS1600", f"AMD target {name} is not in Kiln P0 ({', '.join(sorted(TARGETS))})")
    return t


def denormal_attr(style: str) -> str:
    """The function attribute text that pins IEEE denormals for f32 and for f16/f64.

    Args:
        style: ``"fpenv"`` for the first class attribute of LLVM 23 and later
            (``denormal_fpenv(ieee|ieee)``, LangRef), ``"strings"`` for the older string pair.
    """
    if style == "fpenv":
        return "denormal_fpenv(ieee|ieee, float: ieee|ieee)"
    if style == "strings":
        return '"denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee"'
    raise ValueError(f"TS1613: unknown denormal attribute style {style!r} (the pinned LLVM takes 'fpenv' or 'strings')")


def _fconst(v: float) -> str:
    """LLVM text of a float constant: the hex form of the double that holds the float32 value."""
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", v))[0]


def _f32_bits_const(bits: int) -> str:
    return _fconst(struct.unpack("<f", struct.pack("<I", bits))[0])


def _log2(n: int) -> int:
    k = int(math.log2(n))
    if 1 << k != n:
        raise Unsupported("TS1600", f"schedule size {n} is not a power of two")
    return k


class _Kiln:
    def __init__(self, prog: Program, S: TileSchedule, spec: Dict, tgt: Target, name: str):
        self.P, self.S, self.spec, self.T, self.name = prog, S, spec, tgt, name
        self.lines: List[str] = []
        self.n = 0
        self.nlabel = 0
        self.block = "entry"
        self.lds: List[str] = []
        self.used: Dict[str, str] = {}
        self.scal: Dict[int, str] = {}
        self.rowv: Dict[Tuple[int, int], str] = {}
        self.elem: Dict[Tuple[int, int, int], str] = {}
        self.ptr_cache: Dict[Tuple, str] = {}
        self.col_cache: Dict[int, str] = {}
        self.lmask_cache: Dict[int, str] = {}
        self.nk = S.reps_c * S.v
        if S.tc > 32 or 32 % S.tc:
            raise Unsupported("TS1600", f"schedule lanes {S.tc} do not divide 32")

    # ------------------------------------------------------------------ text
    def tmp(self) -> str:
        self.n += 1
        return f"%t{self.n}"

    def ins(self, s: str) -> None:
        self.lines.append("  " + s)

    def op(self, rhs: str) -> str:
        r = self.tmp()
        self.ins(f"{r} = {rhs}")
        return r

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.block = name

    def newlabel(self, stem: str) -> str:
        self.nlabel += 1
        return f"{stem}{self.nlabel}"

    def declare(self, name: str, decl: str) -> None:
        self.used.setdefault(name, decl)

    def call(self, ret: str, fn: str, args: str, decl: str) -> str:
        self.declare(fn, decl)
        if ret == "void":
            self.ins(f"call void @{fn}({args})")
            return ""
        return self.op(f"call {ret} @{fn}({args})")

    # ------------------------------------------------------------------ header
    def params(self) -> List[Tuple[str, str]]:
        P = self.P
        ps = [(f"p_{n}", "ptr") for n, _, _ in P.inputs]
        ps += [(f"p_{o.name}", "ptr") for o in P.outputs]
        for n, shape, _ in P.inputs:
            ps += [(f"st_{n}_{d}", "i32") for d in range(len(shape))]
        for o in P.outputs:
            ps += [(f"st_{o.name}_{d}", "i32") for d in range(len(o.index))]
        ps += [(f"S_{s}", "i32") for s in P.symbols]
        ps += [("ROWS", "i32"), ("LANES", "i32")]
        return ps

    def build(self, denormals: str) -> str:
        S = self.S
        self.thread_coords()
        if S.mode == "looped":
            self.body_looped()
        else:
            self.body_single()
        self.ins("ret void")
        sig = []
        for n, ty in self.params():
            sig.append(f"ptr addrspace(1) %{n}" if ty == "ptr" else f"i32 %{n}")
        threads = S.W * 32
        out = ["; Lumen Kiln AMDGPU IR (truestar.lumen.amd.kiln)",
               f"; target {self.T.gfx} wave{self.T.wave}; schedule {S}",
               f'target triple = "{TRIPLE}"', ""]
        out += self.lds
        if self.lds:
            out.append("")
        out.append(f"define amdgpu_kernel void @{self.name}({', '.join(sig)}) #0 {{")
        out.append("entry:")
        out += self.lines
        out.append("}")
        out.append("")
        for k in sorted(self.used):
            out.append(self.used[k])
        out.append("")
        attrs = [f'"amdgpu-flat-work-group-size"="{threads},{threads}"', '"uniform-work-group-size"="true"',
                 denormal_attr(denormals)]
        if self.T.ieee_bits:
            attrs.append('"amdgpu-ieee"="true"')
        out.append(f"attributes #0 = {{ {' '.join(attrs)} }}")
        out.append("")
        return "\n".join(out)

    # ------------------------------------------------------------------ thread coordinates
    def thread_coords(self) -> None:
        S = self.S
        tid = self.call("i32", "llvm.amdgcn.workitem.id.x", "", "declare i32 @llvm.amdgcn.workitem.id.x()")
        self.tid = tid
        lane = self.op(f"and i32 {tid}, 31")
        warp = self.op(f"lshr i32 {tid}, 5")
        lc = self.op(f"and i32 {lane}, {S.tc - 1}")
        lr = self.op(f"lshr i32 {lane}, {_log2(S.tc)}")
        wcr = self.op(f"and i32 {warp}, {S.wc - 1}")
        wrr = self.op(f"lshr i32 {warp}, {_log2(S.wc)}")
        self.lane_c, self.warp_c = lc, wcr
        a = self.op(f"mul i32 {wcr}, {S.v * S.tc}")
        b = self.op(f"mul i32 {lc}, {S.v}")
        col0 = self.op(f"add i32 {a}, {b}")
        if S.mode == "pointwise":
            by = self.call("i32", "llvm.amdgcn.workgroup.id.y", "",
                           "declare i32 @llvm.amdgcn.workgroup.id.y()")
            c = self.op(f"mul i32 {by}, {S.BC}")
            col0 = self.op(f"add i32 {c}, {col0}")
        self.col0 = col0
        t = self.op(f"mul i32 {wrr}, {S.tr}")
        rl0 = self.op(f"add i32 {t}, {lr}")
        if S.tr * S.wr > S.BR:          # more row slots than rows: replicate (wrap), as the PTX does
            rl0 = self.op(f"and i32 {rl0}, {S.BR - 1}")
        bx = self.call("i32", "llvm.amdgcn.workgroup.id.x", "", "declare i32 @llvm.amdgcn.workgroup.id.x()")
        self.row_local, self.row, self.rmask, self.ridx = [], [], [], []
        for rr in range(S.reps_r):
            rl = rl0 if rr == 0 else self.op(f"add i32 {rl0}, {rr * S.tr * S.wr}")
            m = self.op(f"mul i32 {bx}, {S.BR}")
            row = self.op(f"add i32 {m}, {rl}")
            pm = self.op(f"icmp slt i32 {row}, %ROWS")
            self.row_local.append(rl)
            self.row.append(row)
            self.rmask.append(pm)
            self.ridx.append(self.decompose(row))

    def size_reg(self, s) -> str:
        if isinstance(s, int):
            return str(s)
        return f"%S_{s.name}"

    def decompose(self, row: str) -> List[str]:
        sizes = list(self.P.rows)
        out: List[Optional[str]] = [None] * len(sizes)
        rest = row
        for k in range(len(sizes) - 1, -1, -1):
            if k == 0:
                out[k] = rest
                break
            sz = self.size_reg(sizes[k])
            out[k] = self.op(f"srem i32 {rest}, {sz}")
            rest = self.op(f"sdiv i32 {rest}, {sz}")
        return out

    # ------------------------------------------------------------------ columns and masks
    def col(self, k: int) -> str:
        c = self.col_cache.get(k)
        if c is None:
            rc, e = divmod(k, self.S.v)
            c = self.op(f"add i32 {self.colbase}, {rc * self.S.span + e}")
            self.col_cache[k] = c
        return c

    def lmask(self, k: int) -> str:
        p = self.lmask_cache.get(k)
        if p is None:
            p = self.op(f"icmp slt i32 {self.col(k)}, %LANES")
            self.lmask_cache[k] = p
        return p

    # ------------------------------------------------------------------ values
    def val(self, nid: int, rr: int = 0, k: int = 0) -> str:
        n = self.P.nodes[nid]
        if n.space == "scalar":
            if nid not in self.scal:
                self.scal[nid] = self.compute(nid, rr, k)
            return self.scal[nid]
        if n.space == "row":
            key = (nid, rr)
            if key not in self.rowv:
                if n.op == "reduce":
                    self.reduce_single(nid)
                else:
                    self.rowv[key] = self.compute(nid, rr, k)
            return self.rowv[key]
        key3 = (nid, rr, k)
        if key3 not in self.elem:
            if n.op == "load":
                self.elem[key3] = self.load(nid, rr, k)
            else:
                self.elem[key3] = self.compute(nid, rr, k)
        return self.elem[key3]

    def compute(self, nid: int, rr: int, k: int) -> str:
        P = self.P
        n = P.nodes[nid]
        op = n.op
        if op in NATIVE_OPS or (op == "fma" and len(n.attr) > 2 and n.attr[2]):
            raise Unsupported("TS1601", f"{op} is a native approximation with no declared bits; Kiln "
                                        f"does not map it to an AMD instruction (program {P.name})")
        if op == "const":
            c = P.const_value(nid)
            if n.ty == "f32":
                return _fconst(c)
            if n.ty == "pred":
                return "true" if c else "false"
            return str(int(c))
        if op == "sym":
            return f"%S_{n.attr[0]}"
        if op == "rowidx":
            return self.ridx[rr][n.attr[0]]
        if op == "lane":
            return self.col(k)
        if op == "lmask":
            return self.lmask(k)
        if op == "load":            # row or scalar space load
            return self.load_row(nid, rr)
        if op == "reduce":
            raise LumenError("TS1600", "internal: reduce computed out of order")
        a = [self.val(x, rr, k) for x in n.args]
        if n.ty == "pred":
            if op == "cmp":
                cop, kind = n.attr
                if kind == "f32":
                    pred = {"lt": "olt", "le": "ole", "gt": "ogt", "ge": "oge", "eq": "oeq", "ne": "une"}[cop]
                    return self.op(f"fcmp {pred} float {a[0]}, {a[1]}")
                pred = {"lt": "slt", "le": "sle", "gt": "sgt", "ge": "sge", "eq": "eq", "ne": "ne"}[cop]
                return self.op(f"icmp {pred} i32 {a[0]}, {a[1]}")
            if op in ("and", "or"):
                return self.op(f"{op} i1 {a[0]}, {a[1]}")
            if op == "not":
                return self.op(f"xor i1 {a[0]}, true")
            raise Unsupported("TS1600", f"predicate op {op}")
        if n.ty == "i32":
            if op == "select":
                return self.op(f"select i1 {a[0]}, i32 {a[1]}, i32 {a[2]}")
            ins = {"add_i": "add", "sub_i": "sub", "mul_i": "mul"}.get(op)
            if ins is None:
                raise Unsupported("TS1601", f"integer op {op}")
            return self.op(f"{ins} i32 {a[0]}, {a[1]}")
        if op in ("add", "sub", "mul"):
            return self.op(f"f{op} float {a[0]}, {a[1]}")
        if op == "fma":
            x, y, z = a
            if n.attr[0]:
                x = self.op(f"fneg float {x}")
            if n.attr[1]:
                z = self.op(f"fneg float {z}")
            return self.call("float", "llvm.fma.f32", f"float {x}, float {y}, float {z}",
                             "declare float @llvm.fma.f32(float, float, float)")
        if op == "div_rn":
            return self.op(f"fdiv float {a[0]}, {a[1]}")
        if op == "sqrt_rn":
            return self.call("float", "llvm.sqrt.f32", f"float {a[0]}", "declare float @llvm.sqrt.f32(float)")
        if op in ("max", "min"):
            return self.maxmin(op, a[0], a[1])
        if op == "abs":
            return self.call("float", "llvm.fabs.f32", f"float {a[0]}", "declare float @llvm.fabs.f32(float)")
        if op == "cvt_f32_s32":
            return self.op(f"sitofp i32 {a[0]} to float")
        if op == "select":
            return self.op(f"select i1 {a[0]}, float {a[1]}, float {a[2]}")
        raise Unsupported("TS1601", f"no AMD lowering for op {op}")

    def maxmin(self, op: str, a: str, b: str) -> str:
        """max.NaN / min.NaN written out: NaN if either operand is NaN, the larger (smaller) value
        otherwise, and for equal values the AND (OR) of the bit patterns, which is +0.0 (-0.0) for a
        pair of zeros of opposite signs and the value itself otherwise."""
        uno = self.op(f"fcmp uno float {a}, {b}")
        pick = self.op(f"fcmp {'ogt' if op == 'max' else 'olt'} float {a}, {b}")
        eq = self.op(f"fcmp oeq float {a}, {b}")
        ia = self.op(f"bitcast float {a} to i32")
        ib = self.op(f"bitcast float {b} to i32")
        j = self.op(f"{'and' if op == 'max' else 'or'} i32 {ia}, {ib}")
        z = self.op(f"bitcast i32 {j} to float")
        s1 = self.op(f"select i1 {pick}, float {a}, float {b}")
        s2 = self.op(f"select i1 {eq}, float {z}, float {s1}")
        return self.op(f"select i1 {uno}, float {_f32_bits_const(CANON_NAN)}, float {s2}")

    # ------------------------------------------------------------------ memory
    def _stride(self, buf: str, d: int) -> Optional[str]:
        if self.spec.get(f"unit_{buf}_{d}"):
            return None
        return f"%st_{buf}_{d}"

    def row_offset(self, buf: str, index, rr: int) -> str:
        key = ("off", buf, index, rr)
        if key in self.ptr_cache:
            return self.ptr_cache[key]
        off: Optional[str] = None
        for d, ix in enumerate(index):
            if ix[0] == "lane" or (ix[0] == "const" and ix[1] == 0):
                continue
            st = self._stride(buf, d)
            term = self.ridx[rr][ix[1]] if ix[0] == "row" else str(int(ix[1]))
            t = term if st is None else self.op(f"mul i32 {term}, {st}")
            off = t if off is None else self.op(f"add i32 {off}, {t}")
        if off is None:
            off = "0"
        self.ptr_cache[key] = off
        return off

    def elem_offset(self, buf: str, index, rr: int, k: int) -> str:
        """Element offset (i32) of element k of row rep rr in a buffer."""
        lane_d = next((d for d, ix in enumerate(index) if ix[0] == "lane"), None)
        off = self.row_offset(buf, index, rr)
        if lane_d is None:
            return off
        st = self._stride(buf, lane_d)
        c = self.col(k)
        t = c if st is None else self.op(f"mul i32 {c}, {st}")
        return self.op(f"add i32 {off}, {t}")

    def gep(self, buf: str, off: str, esize: int) -> str:
        w = self.op(f"sext i32 {off} to i64")
        ty = "float" if esize == 4 else "i16"
        return self.op(f"getelementptr {ty}, ptr addrspace(1) %p_{buf}, i64 {w}")

    def _mask(self, rr: int, k: int) -> str:
        key = ("m", rr, k)
        if key not in self.ptr_cache:
            self.ptr_cache[key] = self.op(f"and i1 {self.rmask[rr]}, {self.lmask(k)}")
        return self.ptr_cache[key]

    def _masked_load(self, buf: str, dtype: str, off: str, mask: str) -> str:
        """Load with every masked lane reading 0.0: the index is replaced by 0 under the mask, so no
        lane reads out of bounds, and the value is replaced by 0.0 after the load."""
        safe = self.op(f"select i1 {mask}, i32 {off}, i32 0")
        es = ESIZE[dtype]
        p = self.gep(buf, safe, es)
        if dtype == "float32":
            raw = self.op(f"load float, ptr addrspace(1) {p}, align 4")
            return self.op(f"select i1 {mask}, float {raw}, float 0.0")
        raw = self.op(f"load i16, ptr addrspace(1) {p}, align 2")
        h = self.op(f"select i1 {mask}, i16 {raw}, i16 0")
        if dtype == "float16":
            return self._widen_f16(h)
        z = self.op(f"zext i16 {h} to i32")          # bfloat16 -> float32 is exact: the bits move up 16
        s = self.op(f"shl i32 {z}, 16")
        return self.op(f"bitcast i32 {s} to float")

    def _widen_f16(self, h: str) -> str:
        """float16 bits -> float32, exact, in integer arithmetic. ``fpext`` is avoided because the
        backend folds it into a mixed source fma (v_fma_mix_f32) of the multiply that reads it.

        Normal: rebias the exponent by 112 and move the 10 bit fraction up 13. Subnormal (exponent 0,
        fraction m != 0, value m * 2^-24): with p the index of m's top bit, the exponent field is
        p + 103 and the fraction m << (23 - p) without its top bit. Exponent 31: infinity or NaN, the
        fraction moved up 13."""
        u = self.op(f"zext i16 {h} to i32")
        sg = self.op(f"and i32 {u}, 32768")
        sgn = self.op(f"shl i32 {sg}, 16")
        e0 = self.op(f"lshr i32 {u}, 10")
        e = self.op(f"and i32 {e0}, 31")
        m = self.op(f"and i32 {u}, 1023")
        mf = self.op(f"shl i32 {m}, 13")
        en = self.op(f"add i32 {e}, 112")
        ef = self.op(f"shl i32 {en}, 23")
        normal = self.op(f"or i32 {ef}, {mf}")
        special = self.op(f"or i32 {mf}, 2139095040")
        lz = self.call("i32", "llvm.ctlz.i32", f"i32 {m}, i1 false", "declare i32 @llvm.ctlz.i32(i32, i1)")
        p = self.op(f"sub i32 31, {lz}")
        se = self.op(f"add i32 {p}, 103")
        sef = self.op(f"shl i32 {se}, 23")
        sh0 = self.op(f"sub i32 23, {p}")
        big = self.op(f"icmp ugt i32 {sh0}, 31")          # m = 0: p = -1, shift 24; never above 31
        sh = self.op(f"select i1 {big}, i32 31, i32 {sh0}")
        sm0 = self.op(f"shl i32 {m}, {sh}")
        sm = self.op(f"and i32 {sm0}, 8388607")
        sub = self.op(f"or i32 {sef}, {sm}")
        ez = self.op(f"icmp eq i32 {e}, 0")
        mz = self.op(f"icmp eq i32 {m}, 0")
        e31 = self.op(f"icmp eq i32 {e}, 31")
        x0 = self.op(f"select i1 {mz}, i32 0, i32 {sub}")
        x1 = self.op(f"select i1 {ez}, i32 {x0}, i32 {normal}")
        x2 = self.op(f"select i1 {e31}, i32 {special}, i32 {x1}")
        x3 = self.op(f"or i32 {x2}, {sgn}")
        return self.op(f"bitcast i32 {x3} to float")

    def load(self, nid: int, rr: int, k: int) -> str:
        info = self.P.loads[nid]
        off = self.elem_offset(info.buffer, info.index, rr, k)
        return self._masked_load(info.buffer, info.dtype, off, self._mask(rr, k))

    def load_row(self, nid: int, rr: int) -> str:
        info = self.P.loads[nid]
        off = self.row_offset(info.buffer, info.index, rr)
        return self._masked_load(info.buffer, info.dtype, off, self.rmask[rr])

    def _masked_store(self, mask: str, ptr: str, ty: str, value: str, align: int) -> None:
        st, join = self.newlabel("st"), self.newlabel("j")
        self.ins(f"br i1 {mask}, label %{st}, label %{join}")
        self.label(st)
        self.ins(f"store {ty} {value}, ptr addrspace(1) {ptr}, align {align}")
        self.ins(f"br label %{join}")
        self.label(join)

    def _round_f16(self, v: str) -> str:
        """float32 -> float16 bits, round to nearest even, written in integer arithmetic (no fptrunc).

        Normal results rebias the exponent and round on the 13 dropped bits; results below 2^-14 shift
        the 24 bit significand right by 126 - e (capped at 31, where every input rounds to 0) and round on
        the dropped bits; |v| >= 65520 (the tie above the largest half, which rounds up to the even
        infinity) gives infinity; a NaN gives the quiet NaN 0x7E00 with the input's sign."""
        u = self.op(f"bitcast float {v} to i32")
        sh = self.op(f"lshr i32 {u}, 16")
        sgn = self.op(f"and i32 {sh}, 32768")
        a = self.op(f"and i32 {u}, 2147483647")
        isnan = self.op(f"icmp ugt i32 {a}, 2139095040")
        big = self.op(f"icmp uge i32 {a}, 1199566848")
        norm = self.op(f"icmp uge i32 {a}, 947912704")
        # normal half results
        hn = self.op(f"sub i32 {a}, 939524096")
        hq = self.op(f"lshr i32 {hn}, 13")
        rem = self.op(f"and i32 {a}, 8191")
        hnorm = self._round_up(hq, rem, "4096")
        # subnormal half results (and zero)
        e = self.op(f"lshr i32 {a}, 23")
        m0 = self.op(f"and i32 {a}, 8388607")
        has = self.op(f"icmp ne i32 {e}, 0")
        imp = self.op(f"select i1 {has}, i32 8388608, i32 0")
        m = self.op(f"or i32 {m0}, {imp}")
        s0 = self.op(f"sub i32 126, {e}")
        # s in [1, 31] on every lane, so no shift below is poison: 126 - e is 0 for e = 126 and wraps
        # for e > 126, both normal half results that take the other arm
        over = self.op(f"icmp ugt i32 {s0}, 31")
        s5 = self.op(f"select i1 {over}, i32 31, i32 {s0}")
        zero = self.op(f"icmp eq i32 {s5}, 0")
        s = self.op(f"select i1 {zero}, i32 1, i32 {s5}")
        q = self.op(f"lshr i32 {m}, {s}")
        one = self.op(f"shl i32 1, {s}")
        msk = self.op(f"sub i32 {one}, 1")
        r = self.op(f"and i32 {m}, {msk}")
        s1 = self.op(f"sub i32 {s}, 1")
        half = self.op(f"shl i32 1, {s1}")
        hsub = self._round_up(q, r, half)
        x1 = self.op(f"select i1 {norm}, i32 {hnorm}, i32 {hsub}")
        x2 = self.op(f"select i1 {big}, i32 31744, i32 {x1}")
        x3 = self.op(f"select i1 {isnan}, i32 32256, i32 {x2}")
        x4 = self.op(f"or i32 {x3}, {sgn}")
        return self.op(f"trunc i32 {x4} to i16")

    def _round_up(self, q: str, r: str, half: str) -> str:
        """q plus one when the dropped part r is above half, or equal to it with q odd (ties to even)."""
        gt = self.op(f"icmp ugt i32 {r}, {half}")
        tie = self.op(f"icmp eq i32 {r}, {half}")
        odd = self.op(f"trunc i32 {q} to i1")
        t = self.op(f"and i1 {tie}, {odd}")
        up = self.op(f"or i1 {gt}, {t}")
        z = self.op(f"zext i1 {up} to i32")
        return self.op(f"add i32 {q}, {z}")

    def _round_bf16(self, v: str) -> str:
        """float32 -> bfloat16 bits, round to nearest even in integer arithmetic: add 0x7FFF plus the
        lowest kept bit, keep the high half (a carry into the exponent is the correct rounding, up to
        infinity); a NaN keeps its high half with the quiet bit set."""
        u = self.op(f"bitcast float {v} to i32")
        a = self.op(f"and i32 {u}, 2147483647")
        isnan = self.op(f"icmp ugt i32 {a}, 2139095040")
        hi = self.op(f"lshr i32 {u}, 16")
        lsb = self.op(f"and i32 {hi}, 1")
        bias = self.op(f"add i32 {lsb}, 32767")
        s = self.op(f"add i32 {u}, {bias}")
        r = self.op(f"lshr i32 {s}, 16")
        qn = self.op(f"or i32 {hi}, 64")
        x = self.op(f"select i1 {isnan}, i32 {qn}, i32 {r}")
        return self.op(f"trunc i32 {x} to i16")

    def _store_value(self, mask: str, buf: str, off: str, dtype: str, v: str) -> None:
        p = self.gep(buf, off, ESIZE[dtype])
        if dtype == "float32":
            self._masked_store(mask, p, "float", v, 4)
        else:
            h = self._round_f16(v) if dtype == "float16" else self._round_bf16(v)
            self._masked_store(mask, p, "i16", h, 2)

    def store(self, o, rr: int) -> None:
        if not o.lane:
            v = self.val(o.value, rr, 0)
            off = self.row_offset(o.name, o.index, rr)
            c0 = self.op(f"icmp eq i32 {self.col(0)}, 0")
            m = self.op(f"and i1 {c0}, {self.rmask[rr]}")
            self._store_value(m, o.name, off, o.dtype, v)
            return
        for k in range(self.nk):
            v = self.val(o.value, rr, k)
            off = self.elem_offset(o.name, o.index, rr, k)
            self._store_value(self._mask(rr, k), o.name, off, o.dtype, v)

    # ------------------------------------------------------------------ reductions
    def combine(self, op: str, a: str, b: str) -> str:
        if op == "sum":
            return self.op(f"fadd float {a}, {b}")
        return self.maxmin(op, a, b)

    def lane_move(self, acc: str, d: int) -> str:
        """The value of work item tid ^ d (d < 32: the same aligned group of 32, so the same hardware
        wave in wave32 and wave64), moved as integer bits by ds_bpermute."""
        bits = self.op(f"bitcast float {acc} to i32")
        p = self.op(f"xor i32 {self.tid}, {d}")
        pl = self.op(f"and i32 {p}, {self.T.wave - 1}")
        addr = self.op(f"shl i32 {pl}, 2")
        got = self.call("i32", "llvm.amdgcn.ds.bpermute", f"i32 {addr}, i32 {bits}",
                        "declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)")
        return self.op(f"bitcast i32 {got} to float")

    def barrier(self) -> None:
        self.ins('fence syncscope("workgroup") release')
        self.call("void", "llvm.amdgcn.s.barrier", "", "declare void @llvm.amdgcn.s.barrier()")
        self.ins('fence syncscope("workgroup") acquire')

    def _lds(self, ridx: int) -> str:
        name = f"@lsm{ridx}"
        n = self.S.BR * self.S.wc
        decl = f"{name} = internal unnamed_addr addrspace(3) global [{n} x float] poison, align 16"
        if decl not in self.lds:
            self.lds.append(decl)
        return name

    def lds_ptr(self, ridx: int, idx: str) -> str:
        n = self.S.BR * self.S.wc
        return self.op(f"getelementptr [{n} x float], ptr addrspace(3) {self._lds(ridx)}, i32 0, i32 {idx}")

    def block_reduce(self, nid: int, looped: bool) -> List[str]:
        S, P = self.S, self.P
        info = P.red[nid]
        ridx = P.reduces.index(nid)
        parts = []
        for rr in range(S.reps_r):
            vals = [self.val(info.operand, rr, k) for k in range(self.nk)]
            if S.fold == "pairwise":
                while len(vals) > 1:
                    vals = [self.combine(info.op, vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
                acc = vals[0]
            else:
                acc = vals[0]
                for v in vals[1:]:
                    acc = self.combine(info.op, acc, v)
            d = S.tc // 2
            while d >= 1:
                t = self.lane_move(acc, d)
                acc = self.combine(info.op, acc, t)
                d //= 2
            parts.append(acc)
        if S.wc == 1:
            return parts
        st_p = self.op(f"icmp eq i32 {self.lane_c}, 0")
        bases = []
        for rr in range(S.reps_r):
            base = self.op(f"mul i32 {self.row_local[rr]}, {S.wc}")
            bases.append(base)
            slot = self.op(f"add i32 {base}, {self.warp_c}")
            p = self.lds_ptr(ridx, slot)
            st, join = self.newlabel("st"), self.newlabel("j")
            self.ins(f"br i1 {st_p}, label %{st}, label %{join}")
            self.label(st)
            self.ins(f"store float {parts[rr]}, ptr addrspace(3) {p}, align 4")
            self.ins(f"br label %{join}")
            self.label(join)
        self.barrier()
        out = []
        for rr in range(S.reps_r):
            ws = []
            for w in range(S.wc):
                idx = self.op(f"add i32 {bases[rr]}, {w}")
                p = self.lds_ptr(ridx, idx)
                ws.append(self.op(f"load float, ptr addrspace(3) {p}, align 4"))
            while len(ws) > 1:
                h = len(ws) // 2
                ws = [self.combine(info.op, ws[i], ws[i + h]) for i in range(h)]
            out.append(ws[0])
        if looped:
            self.barrier()        # the next block reuses this LDS
        return out

    def reduce_single(self, nid: int) -> None:
        for rr, r in enumerate(self.block_reduce(nid, looped=False)):
            self.rowv[(nid, rr)] = r

    # ------------------------------------------------------------------ bodies
    def body_single(self) -> None:
        self.colbase = self.col0
        for rid in self.P.reduces:
            for rr in range(self.S.reps_r):
                self.val(rid, rr)
        for rr in range(self.S.reps_r):
            for o in self.P.outputs:
                self.store(o, rr)

    def _snapshot(self):
        return (dict(self.scal), dict(self.rowv), dict(self.elem), dict(self.ptr_cache),
                dict(self.col_cache), dict(self.lmask_cache))

    def _restore(self, snap) -> None:
        (self.scal, self.rowv, self.elem, self.ptr_cache, self.col_cache, self.lmask_cache) = snap

    def _loop(self, body, carried: List[str]) -> List[str]:
        """for off in range(0, LANES, BC): carried = body(carried). Returns the header phis, which hold
        the final carried values after the loop. Every value computed in the body is forgotten after it
        (it does not dominate the exit), so later uses recompute."""
        S = self.S
        pre = self.block
        head, body_l, done = self.newlabel("lh"), self.newlabel("lb"), self.newlabel("lx")
        self.ins(f"br label %{head}")
        self.label(head)
        off = self.tmp()
        phis = [self.tmp() for _ in carried]
        at = len(self.lines)
        self.lines.append(None)        # phi lines, filled in below
        c = self.op(f"icmp sge i32 {off}, %LANES")
        self.ins(f"br i1 {c}, label %{done}, label %{body_l}")
        self.label(body_l)
        snap = self._snapshot()
        self.elem, self.col_cache, self.lmask_cache = {}, {}, {}
        self.ptr_cache = {k: v for k, v in self.ptr_cache.items() if k[0] == "off"}
        self.colbase = self.op(f"add i32 {self.col0}, {off}")
        nxt = body(phis)
        offn = self.op(f"add i32 {off}, {S.BC}")
        end = self.block
        self.ins(f"br label %{head}")
        lines = [f"  {off} = phi i32 [ 0, %{pre} ], [ {offn}, %{end} ]"]
        for p, init, new in zip(phis, carried, nxt):
            lines.append(f"  {p} = phi float [ {init}, %{pre} ], [ {new}, %{end} ]")
        self.lines[at:at + 1] = lines
        self.label(done)
        self._restore(snap)
        return phis

    def body_looped(self) -> None:
        P = self.P
        for rid in P.reduces:
            info = P.red[rid]

            def body(acc, rid=rid, info=info):
                part = self.block_reduce(rid, looped=True)[0]
                return [self.combine(info.op, acc[0], part)]
            (acc,) = self._loop(body, [_fconst(info.neutral)])
            self.rowv[(rid, 0)] = acc
        if any(o.lane for o in P.outputs):
            def stores(_):
                for o in P.outputs:
                    if o.lane:
                        self.store(o, 0)
                return []
            self._loop(stores, [])
        self.colbase = self.col0
        for o in P.outputs:
            if not o.lane:
                self.store(o, 0)


def emit(prog: Program, S: TileSchedule, gfx: str, spec: Optional[Dict] = None, name: str = "lumen_kern",
         denormals: str = "fpenv") -> str:
    """LLVM IR text of a tile program under schedule S for one AMD target.

    Sets the declared tree of every reduction to ``S.tree()`` (as ptx.generate does), so the spec
    emulator evaluates the same order the IR computes.

    Args:
        prog: the tile program (tile.lower_tile, after tile.for_mode).
        S: the schedule; its mode is ``"pointwise"``, ``"single"`` or ``"looped"``.
        gfx: the target processor (``TARGETS``).
        spec: compile time specializations, ``unit_<buffer>_<dim>`` for unit strides.
        name: the kernel symbol.
        denormals: the denormal attribute style of the pinned LLVM (``denormal_attr``).

    Raises:
        Unsupported: TS1601 for a native approximation (no declared bits), TS1600 for a schedule or
            target Kiln does not cover.
    """
    tgt = target(gfx)
    if S.mode not in ("pointwise", "single", "looped"):
        raise Unsupported("TS1600", f"schedule mode {S.mode}")
    if S.mode == "looped" and S.reps_r != 1:
        raise Unsupported("TS1600", "a looped row reduction owns one row per thread row slot (reps_r 1)")
    if S.mode != "pointwise":
        tree = S.tree()
        for rid in prog.reduces:
            prog.red[rid].tree = tree
    return _Kiln(prog, S, spec or {}, tgt, name).build(denormals)
