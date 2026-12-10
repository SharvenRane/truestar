"""PTX code generation for Lumen tile programs (pointwise, single pass and looped row reductions).

Register tiled layout (the schedule): a CTA of W warps owns BR rows by BC columns. Columns are
split as v consecutive elements per thread, tc lanes, wc warps and reps_c repetitions; rows as tr
lanes, wr warps and reps_r repetitions (tc * tr = 32, wc * wr = W). Thread (warp w, lane l) owns

    row = rr * (tr * wr) + w_r * tr + l_r
    col = rc * (v * tc * wc) + w_c * (v * tc) + l_c * v + e

A row reduction folds a thread's elements in (rc, e) order (a running sum, or adjacent pairs level by
level when the schedule's fold is pairwise, see `thread_fold`), then lanes by shfl.sync.bfly with
distances tc/2 .. 1, then warps: each warp's lane 0 writes its partial to shared memory and every
thread combines the wc partials of its row by the butterfly tree. That is the tree
`trees.gpu_row(v, tc, wc, reps_c, fold)` declared in the program (`chain(BC, ...)` for looped rows),
and validate.py checks the emitted PTX computes exactly it.

The layout rule (v from alignment, tc and wc from BC and W) is the one Triton's blocked layouts
follow for the same block and warps, so the default trees, and the bits, equal the Triton
backend's (measured, docs/LUMEN.md). Every float add, sub and mul carries .rn, so ptxas cannot
contract anything; contraction already happened, explicitly, in tile.contract.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import trees as T
from .errors import LumenError, Unsupported
from .tile import Program

ESIZE = {"float32": 4, "float16": 2, "bfloat16": 2}


@dataclass(frozen=True)
class TileSchedule:
    """How a tile program maps a block of BR rows and BC columns onto W warps with v elements per thread."""
    mode: str       # pointwise | single | looped
    BR: int
    BC: int
    W: int
    v: int
    fold: str = "seq"   # how a thread folds its own elements of a row: seq or pairwise (thread_fold)

    @property
    def tc(self) -> int:
        """Threads along the columns of a warp (at most 32)."""
        return min(32, max(1, self.BC // self.v))

    @property
    def tr(self) -> int:
        """Threads along the rows of a warp, ``32 // tc``."""
        return 32 // self.tc

    @property
    def wc(self) -> int:
        """Warps along the columns."""
        return min(self.W, max(1, self.BC // (self.v * self.tc)))

    @property
    def wr(self) -> int:
        """Warps along the rows, ``W // wc``."""
        return self.W // self.wc

    @property
    def reps_c(self) -> int:
        """Repetitions along the columns to cover BC."""
        return max(1, self.BC // (self.v * self.tc * self.wc))

    @property
    def reps_r(self) -> int:
        """Repetitions along the rows to cover BR."""
        return max(1, self.BR // (self.tr * self.wr))

    @property
    def span(self) -> int:
        """Columns covered in one repetition, ``v * tc * wc``."""
        return self.v * self.tc * self.wc

    def tree(self) -> T.Kind:
        """The summation order of a row under this schedule: ``gpu_row``, chained over blocks of BC when looped.

        Returns:
            The tree kind.
        """
        row = T.gpu_row(self.v, self.tc, self.wc, self.reps_c, self.fold)
        return T.chain(self.BC, row) if self.mode == "looped" else row


def vector_width(BR: int, BC: int, W: int, esize: int, aligned: bool) -> int:
    """Elements per thread along a row: 16 bytes when every lane indexed access is aligned (unit
    lane stride, row strides multiples of 16 elements), capped by the elements per thread."""
    if not aligned:
        return 1
    return max(1, min(16 // esize, (BR * BC) // (32 * W)))


def thread_fold(version: Optional[str] = None) -> str:
    """How the installed Triton's tl.sum folds the elements one thread holds of a row, which Lumen
    must follow to give the Triton backend's bits (the routing contract, docs/LUMEN.md 3 and 6).

    Measured on an L40S (sm_89), 2026-12-09, rowsum over (64, 1024), (37, 1000) and (16, 4096) float32:
    Triton 3.8.0 and 3.9.0 add a thread's (rc, e) elements as adjacent pairs level by level (every row
    equal to that model, 26 to 45 of the rows equal to the running sum); Triton 3.7.1 adds them as a
    running sum (Lumen's E1 gate, every row equal, RTX 5070 Ti and L4).

    Args:
        version: a Triton version text; None reads the installed one.

    Returns:
        ``"pairwise"`` from Triton 3.8 on (and when the version cannot be read: the newest rule),
        else ``"seq"``.
    """
    if version is None:
        try:
            import triton
            version = triton.__version__
        except Exception:
            return "pairwise"
    try:
        major, minor = (int("".join(ch for ch in part if ch.isdigit()) or 0) for part in version.split(".")[:2])
    except ValueError:
        return "pairwise"
    return "seq" if (major, minor) < (3, 8) else "pairwise"


def _hexf(v: float) -> str:
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", v))[0]


def ptx_version(arch: str) -> str:
    """The PTX ISA version emitted for an arch: 8.7 from sm_120, 8.6 from sm_100, 8.0 from sm_90, else 7.8.

    Args:
        arch: the arch such as ``"sm_89"``.

    Returns:
        The version text.
    """
    cc = int(arch.split("_")[1])
    return "8.7" if cc >= 120 else ("8.6" if cc >= 100 else ("8.0" if cc >= 90 else "7.8"))


class _Gen:
    def __init__(self, prog: Program, S: TileSchedule, spec: Dict, arch: str):
        self.P, self.S, self.spec, self.arch = prog, S, spec, arch
        self.lines: List[str] = []
        self.cnt = {"f": 0, "r": 0, "p": 0, "rd": 0, "h": 0}
        self.scal: Dict[int, str] = {}
        self.rowv: Dict[Tuple[int, int], str] = {}
        self.elem: Dict[Tuple[int, int, int], str] = {}
        self.ptr_cache: Dict[Tuple, str] = {}
        self.col_cache: Dict[int, str] = {}
        self.lmask_cache: Dict[int, str] = {}
        self.smem: List[str] = []
        self.label = 0
        self.nk = S.reps_c * S.v                       # elements per thread per row rep
        self.ext = None                                # register: extent of the lane axis

    # ------------------------------------------------------------------ registers
    def reg(self, cls: str) -> str:
        n = self.cnt[cls]
        self.cnt[cls] += 1
        return f"%{cls}{n}"

    def emit(self, s: str):
        self.lines.append("\t" + s)

    # ------------------------------------------------------------------ header
    def params(self) -> List[Tuple[str, str]]:
        P = self.P
        ps = [(f"p_{n}", "u64") for n, _, _ in P.inputs]
        ps += [(f"p_{o.name}", "u64") for o in P.outputs]
        for n, shape, _ in P.inputs:
            ps += [(f"st_{n}_{d}", "s32") for d in range(len(shape))]
        for o in P.outputs:
            ps += [(f"st_{o.name}_{d}", "s32") for d in range(len(o.index))]
        ps += [(f"S_{s}", "s32") for s in P.symbols]
        ps += [("ROWS", "s32"), ("LANES", "s32")]
        return ps

    def build(self) -> str:
        S = self.S
        self.preg = {}
        for name, ty in self.params():
            r = self.reg("rd") if ty == "u64" else self.reg("r")
            self.emit(f"ld.param.{'u64' if ty == 'u64' else 's32'} {r}, [{name}];")
            if ty == "u64":
                g = self.reg("rd")
                self.emit(f"cvta.to.global.u64 {g}, {r};")
                r = g
            self.preg[name] = r
        self.thread_coords()
        if S.mode == "looped":
            self.body_looped()
        else:
            self.body_single()
        self.emit("ret;")
        head = [f".version {ptx_version(self.arch)}", f".target {self.arch}", ".address_size 64", ""]
        for s in self.smem:
            head.append(s)
        sig = ",\n".join(f"\t.param .{ty} {n}" for n, ty in self.params())
        head.append(f".visible .entry lumen_kern(\n{sig}\n)")
        head.append(f".maxntid {S.W * 32}, 1, 1")
        head.append("{")
        decl = {"f": ".f32", "r": ".b32", "p": ".pred", "rd": ".b64", "h": ".b16"}
        for c, n in self.cnt.items():
            if n:
                head.append(f"\t.reg {decl[c]} %{c}<{n}>;")
        return "\n".join(head + self.lines + ["}", ""])

    # ------------------------------------------------------------------ thread coordinates
    def thread_coords(self):
        S = self.S
        tid, lane, warp = self.reg("r"), self.reg("r"), self.reg("r")
        self.emit(f"mov.u32 {tid}, %tid.x;")
        self.emit(f"and.b32 {lane}, {tid}, 31;")
        self.emit(f"shr.u32 {warp}, {tid}, 5;")
        lc, lr, wc_, wr_ = (self.reg("r") for _ in range(4))
        self.emit(f"and.b32 {lc}, {lane}, {S.tc - 1};")
        self.emit(f"shr.u32 {lr}, {lane}, {int(math.log2(S.tc))};")
        self.emit(f"and.b32 {wc_}, {warp}, {S.wc - 1};")
        self.emit(f"shr.u32 {wr_}, {warp}, {int(math.log2(S.wc))};")
        self.lane_c, self.warp_c = lc, wc_
        # column of element 0 within the block
        col0 = self.reg("r")
        self.emit(f"mul.lo.s32 {col0}, {wc_}, {S.v * S.tc};")
        t = self.reg("r")
        self.emit(f"mul.lo.s32 {t}, {lc}, {S.v};")
        self.emit(f"add.s32 {col0}, {col0}, {t};")
        if S.mode == "pointwise":
            by = self.reg("r")
            self.emit(f"mov.u32 {by}, %ctaid.y;")
            self.emit(f"mad.lo.s32 {col0}, {by}, {S.BC}, {col0};")
        self.col0 = col0
        # rows
        rl0 = self.reg("r")
        self.emit(f"mad.lo.s32 {rl0}, {wr_}, {S.tr}, {lr};")
        if S.tr * S.wr > S.BR:          # more row slots than rows: replicate (wrap)
            self.emit(f"and.b32 {rl0}, {rl0}, {S.BR - 1};")
        bx = self.reg("r")
        self.emit(f"mov.u32 {bx}, %ctaid.x;")
        self.row_local, self.row, self.rmask, self.ridx = [], [], [], []
        for rr in range(S.reps_r):
            rl = rl0
            if rr:
                rl = self.reg("r")
                self.emit(f"add.s32 {rl}, {rl0}, {rr * S.tr * S.wr};")
            row = self.reg("r")
            self.emit(f"mad.lo.s32 {row}, {bx}, {S.BR}, {rl};")
            pm = self.reg("p")
            self.emit(f"setp.lt.s32 {pm}, {row}, {self.preg['ROWS']};")
            self.row_local.append(rl)
            self.row.append(row)
            self.rmask.append(pm)
            self.ridx.append(self.decompose(row))
        self.ext = self.preg["LANES"]

    def size_reg(self, s) -> str:
        if isinstance(s, int):
            return str(s)
        return self.preg[f"S_{s.name}"]

    def decompose(self, row: str) -> List[str]:
        sizes = list(self.P.rows)
        out = [None] * len(sizes)
        rest = row
        for k in range(len(sizes) - 1, -1, -1):
            if k == 0:
                out[k] = rest
                break
            q, r = self.reg("r"), self.reg("r")
            sz = self.size_reg(sizes[k])
            self.emit(f"rem.s32 {r}, {rest}, {sz};")
            self.emit(f"div.s32 {q}, {rest}, {sz};")
            out[k] = r
            rest = q
        return out

    # ------------------------------------------------------------------ columns and masks
    def col(self, k: int) -> str:
        """Register with the column (lane axis index) of this thread's element k."""
        c = self.col_cache.get(k)
        if c is None:
            rc, e = divmod(k, self.S.v)
            off = rc * self.S.span + e
            c = self.reg("r")
            self.emit(f"add.s32 {c}, {self.colbase}, {off};")
            self.col_cache[k] = c
        return c

    def lmask(self, k: int) -> str:
        p = self.lmask_cache.get(k)
        if p is None:
            p = self.reg("p")
            self.emit(f"setp.lt.s32 {p}, {self.col(k)}, {self.ext};")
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
        key = (nid, rr, k)
        if key not in self.elem:
            if n.op == "load":
                self.load(nid, rr, k)
            else:
                self.elem[key] = self.compute(nid, rr, k)
        return self.elem[key]

    def compute(self, nid: int, rr: int, k: int) -> str:
        P = self.P
        n = P.nodes[nid]
        op = n.op
        if op == "const":
            c = P.const_value(nid)
            if n.ty == "f32":
                r = self.reg("f")
                self.emit(f"mov.f32 {r}, {_hexf(c)};")
                return r
            if n.ty == "pred":
                t, r = self.reg("r"), self.reg("p")
                self.emit(f"mov.u32 {t}, {1 if c else 0};")
                self.emit(f"setp.ne.u32 {r}, {t}, 0;")
                return r
            r = self.reg("r")
            self.emit(f"mov.s32 {r}, {int(c)};")
            return r
        if op == "sym":
            return self.preg[f"S_{n.attr[0]}"]
        if op == "rowidx":
            return self.ridx[rr][n.attr[0]]
        if op == "lane":
            return self.col(k)
        if op == "lmask":
            return self.lmask(k)
        if op == "load":     # row or scalar space load
            return self.load_scalar(nid, rr)
        a = [self.val(x, rr, k) for x in n.args]
        if op == "reduce":
            raise LumenError("TS1600", "internal: reduce computed out of order")
        if n.ty == "pred":
            r = self.reg("p")
            if op == "cmp":
                cop, kind = n.attr
                cop = {"ne": "neu"}.get(cop, cop) if kind == "f32" else cop
                self.emit(f"setp.{cop}.{kind} {r}, {a[0]}, {a[1]};")
            elif op in ("and", "or"):
                self.emit(f"{op}.pred {r}, {a[0]}, {a[1]};")
            elif op == "not":
                self.emit(f"not.pred {r}, {a[0]};")
            else:
                raise Unsupported("TS1600", f"predicate op {op}")
            return r
        if n.ty == "i32":
            r = self.reg("r")
            if op == "select":
                self.emit(f"selp.b32 {r}, {a[1]}, {a[2]}, {a[0]};")
            else:
                ins = {"add_i": "add.s32", "sub_i": "sub.s32", "mul_i": "mul.lo.s32"}[op]
                self.emit(f"{ins} {r}, {a[0]}, {a[1]};")
            return r
        r = self.reg("f")
        if op in ("add", "sub", "mul"):
            self.emit(f"{op}.rn.f32 {r}, {a[0]}, {a[1]};")
        elif op == "fma":
            x, y, z = a
            if len(n.attr) > 2 and n.attr[2]:
                t = self.reg("f")
                self.emit(f"rcp.approx.f32 {t}, {y};")
                y = t
            if n.attr[0]:
                t = self.reg("f")
                self.emit(f"neg.f32 {t}, {x};")
                x = t
            if n.attr[1]:
                t = self.reg("f")
                self.emit(f"neg.f32 {t}, {z};")
                z = t
            self.emit(f"fma.rn.f32 {r}, {x}, {y}, {z};")
        elif op == "div_full":
            self.emit(f"div.full.f32 {r}, {a[0]}, {a[1]};")
        elif op == "div_rn":
            self.emit(f"div.rn.f32 {r}, {a[0]}, {a[1]};")
        elif op in ("max", "min"):
            self.emit(f"{op}.NaN.f32 {r}, {a[0]}, {a[1]};")     # NaN propagating (sm_80+), as Triton's _ts_max
        elif op == "abs":
            self.emit(f"abs.f32 {r}, {a[0]};")
        elif op == "ex2_approx":
            self.emit(f"ex2.approx.f32 {r}, {a[0]};")
        elif op == "rsqrt_approx":
            self.emit(f"rsqrt.approx.ftz.f32 {r}, {a[0]};")
        elif op == "sqrt_approx":
            self.emit(f"sqrt.approx.ftz.f32 {r}, {a[0]};")
        elif op == "sqrt_rn":
            self.emit(f"sqrt.rn.f32 {r}, {a[0]};")
        elif op == "cvt_f32_s32":
            self.emit(f"cvt.rn.f32.s32 {r}, {a[0]};")
        elif op == "select":
            self.emit(f"selp.f32 {r}, {a[1]}, {a[2]}, {a[0]};")
        else:
            raise Unsupported("TS1601", f"no PTX for op {op}")
        return r

    # ------------------------------------------------------------------ memory
    def _stride(self, buf: str, d: int) -> Optional[str]:
        """Register of a stride, or None when specialized to 1 (unit lane stride)."""
        if self.spec.get(f"unit_{buf}_{d}"):
            return None
        return self.preg[f"st_{buf}_{d}"]

    def row_offset(self, buf: str, index, rr: int) -> str:
        key = ("off", buf, index, rr)
        if key in self.ptr_cache:
            return self.ptr_cache[key]
        off = None
        for d, ix in enumerate(index):
            if ix[0] == "lane":
                continue
            if ix[0] == "const" and ix[1] == 0:
                continue
            st = self._stride(buf, d)
            t = self.reg("r")
            if ix[0] == "row":
                term = self.ridx[rr][ix[1]]
                if st is None:
                    self.emit(f"mov.s32 {t}, {term};" if off is None else f"add.s32 {t}, {term}, {off};")
                else:
                    self.emit(f"mul.lo.s32 {t}, {term}, {st};" if off is None
                              else f"mad.lo.s32 {t}, {term}, {st}, {off};")
            else:
                c = int(ix[1])
                if st is None:
                    self.emit(f"mov.s32 {t}, {c};" if off is None else f"add.s32 {t}, {off}, {c};")
                else:
                    self.emit(f"mul.lo.s32 {t}, {st}, {c};" if off is None
                              else f"mad.lo.s32 {t}, {st}, {c}, {off};")
            off = t
        if off is None:
            off = self.reg("r")
            self.emit(f"mov.s32 {off}, 0;")
        self.ptr_cache[key] = off
        return off

    def address(self, buf: str, index, rr: int, k: int, esize: int) -> Tuple[str, int]:
        """(64 bit register, immediate byte offset) of element k of row rep rr."""
        lane_d = next((d for d, ix in enumerate(index) if ix[0] == "lane"), None)
        off = self.row_offset(buf, index, rr)
        if lane_d is None:
            key = ("ptr", buf, index, rr, -1)
            if key not in self.ptr_cache:
                self.ptr_cache[key] = self._ptr(buf, off, esize)
            return self.ptr_cache[key], 0
        st = self._stride(buf, lane_d)
        if st is None:      # unit stride: one pointer per (buffer, row rep), immediates per element
            key = ("ptr", buf, index, rr, "base")
            if key not in self.ptr_cache:
                t = self.reg("r")
                self.emit(f"add.s32 {t}, {off}, {self.colbase};")
                self.ptr_cache[key] = self._ptr(buf, t, esize)
            rc, e = divmod(k, self.S.v)
            return self.ptr_cache[key], (rc * self.S.span + e) * esize
        t = self.reg("r")
        self.emit(f"mad.lo.s32 {t}, {self.col(k)}, {st}, {off};")
        return self._ptr(buf, t, esize), 0

    def _ptr(self, buf: str, off: str, esize: int) -> str:
        w, a = self.reg("rd"), self.reg("rd")
        self.emit(f"mul.wide.s32 {w}, {off}, {esize};")
        self.emit(f"add.s64 {a}, {self.preg['p_' + buf]}, {w};")
        return a

    def _mask(self, rr: int, k: int, lane: bool) -> str:
        if not lane:
            return self.rmask[rr]
        key = ("m", rr, k)
        if key not in self.ptr_cache:
            p = self.reg("p")
            self.emit(f"and.pred {p}, {self.rmask[rr]}, {self.lmask(k)};")
            self.ptr_cache[key] = p
        return self.ptr_cache[key]

    def _cvt_in(self, raw: str, dtype: str) -> str:
        if dtype == "float32":
            return raw
        f = self.reg("f")
        if dtype == "float16":
            self.emit(f"cvt.f32.f16 {f}, {raw};")
        else:   # bfloat16 -> float32 is exact: the bits move up 16
            t = self.reg("r")
            self.emit(f"cvt.u32.u16 {t}, {raw};")
            self.emit(f"shl.b32 {t}, {t}, 16;")
            self.emit(f"mov.b32 {f}, {t};")
        return f

    def load(self, nid: int, rr: int, k: int):
        info = self.P.loads[nid]
        es = ESIZE[info.dtype]
        S = self.S
        vec = S.v if self.spec.get("vec_ok") and self._unit_lane(info.buffer, info.index) else 1
        e0 = k - (k % vec)
        ks = list(range(e0, e0 + vec))
        ptr, imm = self.address(info.buffer, info.index, rr, e0, es)
        mask = self._mask(rr, e0, True)
        if info.dtype == "float32":
            regs = [self.reg("f") for _ in ks]
            for r in regs:
                self.emit(f"mov.f32 {r}, 0f00000000;")
            body = regs[0] if vec == 1 else "{" + ", ".join(regs) + "}"
            vs = "" if vec == 1 else f".v{vec}"
            self.emit(f"@{mask} ld.global{vs}.f32 {body}, [{ptr}+{imm}];")
            vals = regs
        else:
            hs = [self.reg("h") for _ in ks]
            for h in hs:
                self.emit(f"mov.b16 {h}, 0;")
            if vec == 1:
                self.emit(f"@{mask} ld.global.b16 {hs[0]}, [{ptr}+{imm}];")
            else:
                words = [self.reg("r") for _ in range(vec // 2)]
                for w in words:
                    self.emit(f"mov.b32 {w}, 0;")
                vs = "" if len(words) == 1 else f".v{len(words)}"
                body = words[0] if len(words) == 1 else "{" + ", ".join(words) + "}"
                self.emit(f"@{mask} ld.global{vs}.b32 {body}, [{ptr}+{imm}];")
                for j, w in enumerate(words):
                    self.emit(f"mov.b32 {{{hs[2 * j]}, {hs[2 * j + 1]}}}, {w};")
            vals = [self._cvt_in(h, info.dtype) for h in hs]
        for kk, r in zip(ks, vals):
            self.elem[(nid, rr, kk)] = r

    def load_scalar(self, nid: int, rr: int) -> str:
        info = self.P.loads[nid]
        es = ESIZE[info.dtype]
        ptr, imm = self.address(info.buffer, info.index, rr, 0, es)
        raw = self.reg("f") if info.dtype == "float32" else self.reg("h")
        self.emit(f"mov.{'f32' if info.dtype == 'float32' else 'b16'} {raw}, "
                  f"{'0f00000000' if info.dtype == 'float32' else '0'};")
        self.emit(f"@{self.rmask[rr]} ld.global.{'f32' if info.dtype == 'float32' else 'b16'} "
                  f"{raw}, [{ptr}+{imm}];")
        return self._cvt_in(raw, info.dtype)

    def _unit_lane(self, buf: str, index) -> bool:
        d = next((d for d, ix in enumerate(index) if ix[0] == "lane"), None)
        return d is not None and self.spec.get(f"unit_{buf}_{d}", False)

    def store(self, o, rr: int):
        S = self.S
        es = ESIZE[o.dtype]
        index = o.index
        if not o.lane:
            # one value per row: the threads of the row's first column store it
            v = self.val(o.value, rr, 0)
            ptr, imm = self.address(o.name, index, rr, 0, es)
            p = self.reg("p")
            self.emit(f"setp.eq.s32 {p}, {self.col(0)}, 0;")
            self.emit(f"and.pred {p}, {p}, {self.rmask[rr]};")
            self._st(p, ptr, imm, [v], o.dtype)
            return
        nd = next(d for d, ix in enumerate(index) if ix[0] == "lane")
        vec = S.v if self.spec.get("vec_ok") and self.spec.get(f"unit_{o.name}_{nd}") else 1
        for k0 in range(0, self.nk, vec):
            vals = [self.val(o.value, rr, k) for k in range(k0, k0 + vec)]
            ptr, imm = self.address(o.name, index, rr, k0, es)
            self._st(self._mask(rr, k0, True), ptr, imm, vals, o.dtype)

    def _st(self, mask: str, ptr: str, imm: int, vals: List[str], dtype: str):
        if dtype == "float32":
            per = 4
            for j in range(0, len(vals), per):
                chunk = vals[j:j + per]
                body = chunk[0] if len(chunk) == 1 else "{" + ", ".join(chunk) + "}"
                vs = "" if len(chunk) == 1 else f".v{len(chunk)}"
                self.emit(f"@{mask} st.global{vs}.f32 [{ptr}+{imm + 4 * j}], {body};")
            return
        hs = []
        for v in vals:
            h = self.reg("h")
            self.emit(f"cvt.rn.{'f16' if dtype == 'float16' else 'bf16'}.f32 {h}, {v};")
            hs.append(h)
        if len(hs) == 1:
            self.emit(f"@{mask} st.global.b16 [{ptr}+{imm}], {hs[0]};")
            return
        words = []
        for j in range(0, len(hs), 2):
            w = self.reg("r")
            self.emit(f"mov.b32 {w}, {{{hs[j]}, {hs[j + 1]}}};")
            words.append(w)
        for j in range(0, len(words), 4):
            chunk = words[j:j + 4]
            body = chunk[0] if len(chunk) == 1 else "{" + ", ".join(chunk) + "}"
            vs = "" if len(chunk) == 1 else f".v{len(chunk)}"
            self.emit(f"@{mask} st.global{vs}.b32 [{ptr}+{imm + 4 * j}], {body};")

    # ------------------------------------------------------------------ reductions
    def _combine(self, op: str, a: str, b: str) -> str:
        r = self.reg("f")
        if op == "sum":
            self.emit(f"add.rn.f32 {r}, {a}, {b};")
        else:
            self.emit(f"{op}.NaN.f32 {r}, {a}, {b};")     # max and min keep a NaN, as Triton's _ts_max
        return r

    def _smem(self, idx: int) -> str:
        name = f"lsm{idx}"
        decl = f".shared .align 16 .b8 {name}[{self.S.BR * self.S.wc * 4}];"
        if decl not in self.smem:
            self.smem.append(decl)
        return name

    def block_reduce(self, nid: int, looped: bool) -> List[str]:
        """Reduce this block's elements of every row rep: returns one register per rep."""
        S, P = self.S, self.P
        info = P.red[nid]
        ridx = P.reduces.index(nid)
        parts = []
        for rr in range(S.reps_r):
            vals = [self.val(info.operand, rr, k) for k in range(self.nk)]
            for k, v in enumerate(vals):
                self.emit(f"// @leaf {ridx} {v} {self.row[rr]} {self.col(k)}")
            if S.fold == "pairwise":
                while len(vals) > 1:
                    vals = [self._combine(info.op, vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
                acc = vals[0]
            else:
                acc = vals[0]
                for v in vals[1:]:
                    acc = self._combine(info.op, acc, v)
            d = S.tc // 2
            while d >= 1:
                t = self.reg("f")
                self.emit(f"shfl.sync.bfly.b32 {t}, {acc}, {d}, 31, -1;")
                acc = self._combine(info.op, acc, t)
                d //= 2
            parts.append(acc)
        if S.wc == 1:
            return parts
        name = self._smem(ridx)
        base = self.reg("r")
        self.emit(f"mov.u32 {base}, {name};")
        st_p = self.reg("p")
        self.emit(f"setp.eq.s32 {st_p}, {self.lane_c}, 0;")
        addrs = []
        for rr in range(S.reps_r):
            a = self.reg("r")
            self.emit(f"mad.lo.s32 {a}, {self.row_local[rr]}, {S.wc * 4}, {base};")
            addrs.append(a)
            w = self.reg("r")
            self.emit(f"mad.lo.s32 {w}, {self.warp_c}, 4, {a};")
            self.emit(f"@{st_p} st.shared.f32 [{w}], {parts[rr]};")
        self.emit("bar.sync 0;")
        out = []
        for rr in range(S.reps_r):
            ws = []
            for w in range(S.wc):
                r = self.reg("f")
                self.emit(f"ld.shared.f32 {r}, [{addrs[rr]}+{4 * w}];")
                ws.append(r)
            while len(ws) > 1:
                h = len(ws) // 2
                ws = [self._combine(info.op, ws[i], ws[i + h]) for i in range(h)]
            out.append(ws[0])
        if looped:
            self.emit("bar.sync 0;")     # the next block reuses this shared memory
        return out

    def reduce_single(self, nid: int):
        out = self.block_reduce(nid, looped=False)
        ridx = self.P.reduces.index(nid)
        for rr, r in enumerate(out):
            self.rowv[(nid, rr)] = r
            self.emit(f"// @result {ridx} {r} {self.row[rr]}")

    # ------------------------------------------------------------------ bodies
    def body_single(self):
        self.colbase = self.col0
        for rid in self.P.reduces:
            for rr in range(self.S.reps_r):
                self.val(rid, rr)
        for rr in range(self.S.reps_r):
            for o in self.P.outputs:
                self.store(o, rr)

    def _loop(self, body):
        """for off in range(0, LANES, BC): body(); with the element caches reset per block."""
        S = self.S
        off = self.reg("r")
        self.emit(f"mov.s32 {off}, 0;")
        top, done = f"$L{self.label}", f"$L{self.label + 1}"
        self.label += 2
        self.lines.append(f"{top}:")
        p = self.reg("p")
        self.emit(f"setp.ge.s32 {p}, {off}, {self.ext};")
        self.emit(f"@{p} bra.uni {done};")
        self.colbase = self.reg("r")
        self.emit(f"add.s32 {self.colbase}, {self.col0}, {off};")
        saved = (dict(self.elem), dict(self.col_cache), dict(self.lmask_cache), dict(self.ptr_cache),
                 dict(self.rowv))
        self.elem, self.col_cache, self.lmask_cache = {}, {}, {}
        self.ptr_cache = {k: v for k, v in self.ptr_cache.items() if k[0] == "off"}
        body()
        self.elem, self.col_cache, self.lmask_cache, self.ptr_cache, self.rowv = saved
        self.emit(f"add.s32 {off}, {off}, {S.BC};")
        self.emit(f"bra.uni {top};")
        self.lines.append(f"{done}:")

    def body_looped(self):
        P = self.P
        for rid in P.reduces:
            info = P.red[rid]
            acc = self.reg("f")
            self.emit(f"mov.f32 {acc}, {_hexf(info.neutral)};")

            def body(rid=rid, acc=acc, info=info):
                part = self.block_reduce(rid, looped=True)[0]
                r = self._combine(info.op, acc, part)
                self.emit(f"mov.f32 {acc}, {r};")
            self._loop(body)
            ridx = P.reduces.index(rid)
            self.rowv[(rid, 0)] = acc
            self.emit(f"// @result {ridx} {acc} {self.row[0]}")
        if any(o.lane for o in P.outputs):
            self._loop(lambda: [self.store(o, 0) for o in P.outputs if o.lane])
        self.colbase = self.col0
        for o in P.outputs:
            if not o.lane:
                self.store(o, 0)


def generate(prog: Program, S: TileSchedule, spec: Dict, arch: str) -> str:
    """PTX text of the program under schedule S. spec: compile time specializations
    (unit_<buffer>_<dim> for unit strides, vec_ok when vector accesses are legal)."""
    if S.mode != "pointwise":
        tree = S.tree()
        for rid in prog.reduces:
            prog.red[rid].tree = tree
    return _Gen(prog, S, spec, arch).build()
