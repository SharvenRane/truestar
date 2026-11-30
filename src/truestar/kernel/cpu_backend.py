"""CPU backend: generate a numba loop nest from any kernel.

Every kernel is schedulable on CPU. Each output gets a loop nest over its axes; the outermost loop
runs in parallel (prange). A reduction is computed once at the shallowest loop depth where all the
axes it depends on are bound, so softmax statistics are computed once per row, not once per
element. Elementwise subexpressions are inlined and left to LLVM to simplify.

Arithmetic is mixed inside the loops: numba computes two float32 loads in float32, and anything
with a Python float literal, a reduction's accumulator or a helper's result in float64. The result
is rounded to the output dtype on store, and a float32 value fused into another value's kernel is
rounded where its store would have been (round32, emitted by compiler/lower.py), so a kernel
gives the same bits whether its operands were stored or fused. float16 and bfloat16 inputs are
widened to float32 before the call, since numba has no half precision arithmetic.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence, Set

from . import checks as _checks
from . import ir
from .ir import Axis, Binary, Const, Dim, Expr, Index, Kernel, Load, Reduce, Unary, Where, free_axes

TILE_VERSION = "3"   # in the cache key of every numba kernel while tiling is on (kernel/compiler._key_text)
TILE_ROWS = 4         # rows per tile of the vector form
TILE_COLS = 128       # columns per tile of the vector form (float64 accumulators: 4 KiB per tile)
UNROLL = 8            # columns per tile of the scalar form
HOIST_ROWS = 16       # below this many rows a hoisted inner contraction is one tiled product (emit_hoisted)
HOIST_ELEMS = 1 << 21  # float64 entries per hoisted product buffer in a shared kernel (16 MiB), by row chunks


def tile_enabled() -> bool:
    """TRUESTAR_CPU_TILE=0 brings back the plain loop nests (same bits, slower)."""
    return os.environ.get("TRUESTAR_CPU_TILE", "1") != "0"


HEADER = '''import math
import numba
import numpy as np
OS_BITS = 39   # kernel/ordersum.PRECISION_BITS (tests/test_ordersum.py checks they match)
OS_SHIFT = OS_BITS - 24


@numba.njit(inline="always")
def _max(a, b):
    return a if (a >= b or a != a) else b


@numba.njit(inline="always")
def _min(a, b):
    return a if (a <= b or a != a) else b


@numba.njit(inline="always")
def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


@numba.njit(inline="always")
def _rsqrt(x):
    return 1.0 / math.sqrt(x) if x > 0 else (math.inf if x == 0 else math.nan)


@numba.njit(inline="always")
def _rnd16(x, p, emin, big):
    # x as float32, rounded to nearest even at p significand bits (ir.ROUND_OPS): the exponent of
    # the smallest normal number is emin (below it the spacing is fixed), above big it is infinite
    f = float(np.float32(x))
    if f != f or f == 0.0 or f == math.inf or f == -math.inf:
        return f
    m, e = math.frexp(f)
    q = max(e, emin + 1) - p
    r = math.ldexp(np.rint(math.ldexp(f, -q)), q)
    if abs(r) > big:
        return math.copysign(math.inf, f)
    return r


@numba.njit(inline="always")
def _rnd_bfloat16(x):
    return _rnd16(x, 8, -126, 3.3895313892515355e38)


@numba.njit(inline="always")
def _rnd_float16(x):
    return _rnd16(x, 11, -14, 65504.0)


@numba.njit(inline="always")
def _log(x):
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


@numba.njit(inline="always")
def _sqrt(x):
    return math.sqrt(x) if x >= 0 else math.nan


@numba.njit(inline="always")
def _div(a, b):
    if b != 0:
        return a / b
    if a != a or a == 0:
        return math.nan
    return math.inf if (a > 0) == (math.copysign(1.0, b) > 0) else -math.inf


@numba.njit(inline="always")
def _divc(a, b, chk):
    if b == 0:
        chk[3] = 1
    return _div(a, b)


# order free sum (kernel/ordersum.py): exponent field of a float32 value held in a float64
@numba.njit(inline="always")
def _os_exp(v):
    if v != v or v == 0.0 or abs(v) == math.inf:
        return 1
    fe = math.frexp(abs(v))[1]
    return max(fe + 126, 1)


@numba.njit(inline="always")
def _os_q(v, emax):
    if v != v or v == 0.0 or abs(v) == math.inf:
        return 0
    a = abs(v)
    ee = max(math.frexp(a)[1] + 126, 1)
    m = np.int64(math.ldexp(a, 150 - ee))
    sh = ee - emax + OS_SHIFT
    if sh >= 0:
        q = m << sh
    else:
        s = min(-sh, 62)
        hi = m >> s
        rem = m & ((np.int64(1) << s) - 1)
        half = np.int64(1) << (s - 1)
        q = hi + (1 if (rem > half or (rem == half and (hi & 1) == 1)) else 0)
    return -q if v < 0 else q


@numba.njit(inline="always")
def _os_finish(tot, emax, nan, pinf, ninf):
    if nan > 0 or (pinf > 0 and ninf > 0):
        return math.nan
    if pinf > 0:
        return math.inf
    if ninf > 0:
        return -math.inf
    if tot == 0:
        return 0.0
    f = np.float32(tot)
    L = emax - 126 - OS_BITS
    if L < -126:
        r = f * np.float32(math.ldexp(1.0, L + 64))
        r = r * np.float32(2.0 ** -64)
    else:
        r = f * np.float32(math.ldexp(1.0, L))
    return float(r)


'''


class _Gen:
    def __init__(self, k: Kernel, opts):
        self.k = k
        self.opts = opts
        self.lines: List[str] = []
        self.ind = 1
        self.n = 0
        self.loopvar: Dict[Axis, str] = {}
        self.values: Dict[Expr, str] = {}
        self.checks = frozenset(c for c in str(opts.get("checks", "")).split(",") if c)
        self.tile = tile_enabled()
        self.local: Set[str] = set()   # hoisted buffers written like outputs (emit_hoisted)
        self.uses_shared = False       # calls kernel/cpu_shared.py (emit_shared)
        self.flat_row = ""              # the row index of the current emit_flat loop

    def line(self, s):
        self.lines.append("    " * self.ind + s)

    def size(self, s):
        return str(s) if isinstance(s, int) else f"S_{s.name}"

    def fresh(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def ex(self, e: Expr) -> str:
        if e in self.values:
            v = self.values[e]
            return v() if callable(v) else v   # a hoisted reduction: its buffer at the current loop variables
        if isinstance(e, Const):
            if isinstance(e.value, bool):
                return "True" if e.value else "False"
            v = e.value
            if math.isinf(v):
                return "math.inf" if v > 0 else "(-math.inf)"
            if math.isnan(v):
                return "math.nan"
            return f"({v!r})"
        if isinstance(e, Dim):
            return f"float({self.size(e.size)})"
        if isinstance(e, Index):
            return self.loopvar[e.axis]
        if isinstance(e, Load):
            if e.is_strided:
                return self.strided_load(e)
            ix = ", ".join(self.loopvar[a] if isinstance(a, Axis) else str(a) for a in e.index)
            return f"{e.buffer.name}[{ix}]"
        if isinstance(e, Unary):
            x = self.ex(e.x)
            code = {"neg": f"(-{x})", "exp": f"math.exp({x})", "log": f"_log({x})",
                    "sqrt": f"_sqrt({x})", "rsqrt": f"_rsqrt({x})", "sigmoid": f"_sigmoid({x})",
                    "tanh": f"math.tanh({x})", "abs": f"abs({x})", "not": f"(not {x})",
                    "erf": f"math.erf({x})", "cos": f"math.cos({x})", "sin": f"math.sin({x})",
                    "expm1": f"math.expm1({x})",
                    # the rounding of a float32 store, for a value fused into this kernel (ir.UNARY_OPS)
                    "round32": f"np.float32({x})",

                    "rnd_bfloat16": f"_rnd_bfloat16({x})", "rnd_float16": f"_rnd_float16({x})"}[e.op]
            if self.opts.get("math") == "round_once":
                # docs/ROUND_ONCE.md: the same float64 sequence as the GPU, rounded once to float32;
                # sqrt of a float32 value in float64 rounded to float32 is the IEEE float32 sqrt
                if e.op in _ROUND_ONCE:
                    code = f"_ro_{e.op}({x})"
                elif e.op == "sqrt":
                    code = f"np.float32(math.sqrt(np.float64(np.float32({x}))))"
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](x)
            return code
        if isinstance(e, Binary):
            a, b = self.ex(e.a), self.ex(e.b)
            sym = {"add": "+", "sub": "-", "mul": "*", "lt": "<", "le": "<=", "gt": ">",
                   "ge": ">=", "eq": "==", "ne": "!=", "and": "and", "or": "or"}
            if e.op in sym:
                code = f"({a} {sym[e.op]} {b})"
            elif e.op == "div" and "div" in self.checks and _checks.may_be_zero(e.b):
                code = f"_divc({a}, {b}, chk)"
            elif e.op == "div":
                code = f"_div({a}, {b})"
            elif e.op == "maximum":
                code = f"_max({a}, {b})"
            else:
                code = f"_min({a}, {b})"
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](a, b)
            return code
        if isinstance(e, Where):
            return f"({self.ex(e.a)} if {self.ex(e.cond)} else {self.ex(e.b)})"
        if isinstance(e, Reduce):
            raise ir.IRError("internal: reduction used before it was computed")
        raise ir.IRError(f"cpu backend cannot emit {type(e).__name__}")

    def strided_load(self, e: Load) -> str:
        """buf[...] where every strided index is exact and in range, else the load's pad value.
        Python integer semantics (floor division, nonnegative modulo), as in the reference."""
        ix, conds = [], []
        for d, a in enumerate(e.index):
            if isinstance(a, Axis):
                ix.append(self.loopvar[a])
                continue
            if isinstance(a, int):
                ix.append(str(a))
                continue
            parts = []
            for t in a.terms:
                v = self.loopvar[t.axis] if t.mul == 1 else f"({self.loopvar[t.axis]} * {t.mul})"
                if t.div != 1:
                    v = f"({v} // {t.div})"
                if t.mod:
                    v = f"({v} % {t.mod})"
                parts.append(v if t.coeff == 1 else f"({t.coeff} * {v})")
            num = " + ".join(parts + [str(a.offset)])
            if a.exact != 1:
                conds.append(f"({num}) % {a.exact} == 0")
                num = f"({num}) // {a.exact}"
            v = f"({num})"
            size = self.size(e.buffer.shape[d])
            if not a.always_valid(e.buffer.shape[d]):
                conds.append(f"0 <= {v} < {size}")
            ix.append(v)
        load = f"{e.buffer.name}[{', '.join(ix)}]"
        if not conds or e.pad is None:
            return load
        pad = e.pad
        pv = "math.inf" if pad == math.inf else "(-math.inf)" if pad == -math.inf else \
            "math.nan" if pad != pad else f"({pad!r})"
        return f"({load} if ({' and '.join(conds)}) else {pv})"

    def pending(self, roots: Sequence[Expr], bound: Set[Axis]) -> List[Reduce]:
        """Reductions needed by roots, computable with the bound axes, not yet computed."""
        out: List[Reduce] = []
        seen = set()

        def go(n):
            if n in seen or n in self.values:
                return
            seen.add(n)
            if isinstance(n, Reduce):
                if free_axes(n) <= bound:
                    go(n.body)     # nested reductions that do not need its axis come first
                    out.append(n)  # the rest are computed inside its loop
                    return
                go(n.body)  # depends on a deeper axis; look for hoistable parts inside
                return
            for c in n.children():
                go(c)

        for r in roots:
            go(r)
        return out

    def emit_reduce(self, r: Reduce, bound: Set[Axis]):
        if r.op == "osum":
            return self.emit_osum(r, bound)
        acc = self.fresh("acc")
        init = {"sum": "0.0", "max": "-math.inf", "min": "math.inf"}[r.op]
        self.line(f"{acc} = {init}")
        lv = self.fresh("r")
        self.loopvar[r.axis] = lv
        self.line(f"for {lv} in range({self.size(r.axis.size)}):")
        self.ind += 1
        inner = bound | {r.axis}
        saved = dict(self.values)
        for sub in self.pending([r.body], inner):
            self.emit_reduce(sub, inner)
        v = self.ex(r.body)
        if r.op == "sum":
            self.line(f"{acc} += {v}")
        elif r.op == "max":
            self.line(f"{acc} = _max({acc}, {v})")
        else:
            self.line(f"{acc} = _min({acc}, {v})")
        self.values = saved  # values computed inside the loop are not visible outside
        self.ind -= 1
        self.values[r] = acc

    def emit_osum(self, r: Reduce, bound: Set[Axis]):
        """Order free sum (kernel/ordersum.py): the body is rounded to float32, the anchor
        exponent is found in a first pass, the exact int64 total in a second."""
        emax, tot, nan, pinf, ninf = (self.fresh(p) for p in ("oe", "ot", "on", "op", "om"))
        self.line(f"{emax} = 1")
        for v in (tot, nan, pinf, ninf):
            self.line(f"{v} = np.int64(0)")
        inner = bound | {r.axis}
        for step in (0, 1):
            lv = self.fresh("r")
            self.loopvar[r.axis] = lv
            self.line(f"for {lv} in range({self.size(r.axis.size)}):")
            self.ind += 1
            saved = dict(self.values)
            for sub in self.pending([r.body], inner):
                self.emit_reduce(sub, inner)
            v = self.fresh("ov")
            self.line(f"{v} = float(np.float32({self.ex(r.body)}))")
            if step == 0:
                self.line(f"{emax} = max({emax}, _os_exp({v}))")
            else:
                self.line(f"{tot} += _os_q({v}, {emax})")
                self.line(f"if {v} != {v}:")
                self.line(f"    {nan} += 1")
                self.line(f"elif {v} == math.inf:")
                self.line(f"    {pinf} += 1")
                self.line(f"elif {v} == -math.inf:")
                self.line(f"    {ninf} += 1")
            self.values = saved
            self.ind -= 1
        acc = self.fresh("acc")
        self.line(f"{acc} = _os_finish({tot}, {emax}, {nan}, {pinf}, {ninf})")
        self.values[r] = acc

    # ------------------------------------------------------------------ tiled contractions
    # An output whose reductions are plain sums at the innermost loop level (a matmul, a batched
    # matmul, a fused linear layer, the twin products of a gated MLP, a convolution) is written as tiles instead of one
    # element at a time. Every element still starts its float64 accumulator from 0.0 and adds the
    # same body terms in the same order of the reduction axis, so its bits are the bits of the
    # plain loop nest; only the order in which elements are computed changes. Two forms:
    #
    # * vector form: a tile of TILE_ROWS rows by up to TILE_COLS columns of the last output axis
    #   keeps its accumulators in a small float64 array; the inner loop runs along the columns, so
    #   LLVM vectorizes it (every lane is a different element, no reassociation). A load whose
    #   column index is not its last dimension reads a copy with that dimension moved last, made
    #   once per call (the weight of x @ w.T).
    # * scalar form: UNROLL columns at once, each with its own accumulator, so consecutive adds do
    #   not wait on each other. Used when a load cannot be read along the columns (a strided
    #   convolution window) and when the vector form would need a copy but there are fewer rows
    #   than TILE_ROWS (one decode token): the copy would cost as much as the product.
    #
    # The parallel loop runs over all tiles, so a one row output (batch 1) is still parallel.

    def tiled_reduces(self, o: ir.Output):
        """The reduction chains of an output the tiled forms apply to, else None. A chain is a
        sum whose body holds exactly one further sum, down to a body with none (a convolution:
        channels, then kernel rows, then kernel columns; a matmul is a chain of one). Every chain
        sits at the innermost loop level and depends on the last output axis; there may be up
        to four (a gated MLP's two products, a convolution and its downsampling shortcut)."""
        if not o.axes or self.checks or self.opts.get("_break"):
            return None
        j = o.axes[-1]
        tops = [r for r in ir.top_reduces(o.expr) if r not in self.values]
        if not tops or len(tops) > 4:
            return None
        chains = []
        for r in tops:
            chain = [r]
            while True:
                c = chain[-1]
                if c.op != "sum" or c in self.values:
                    return None
                inner = [x for x in ir.top_reduces(c.body) if x not in self.values]
                if not inner:
                    break
                if len(inner) != 1 or len(chain) >= 4:
                    return None
                chain.append(inner[0])
            if j not in free_axes(chain[-1].body) or set(free_axes(r)) - set(o.axes):
                return None
            chains.append(chain)
        if self.pending([o.expr], set(o.axes[:-1])):
            return None
        return chains

    def column_loads(self, rs: Sequence[Reduce], j: Axis):
        """For the vector form: [(load, dim of j)] for loads in the bodies that index j, or None
        when one of them cannot be read along j (a strided load)."""
        out = []
        for r in rs:
            for n in ir.walk(r.body):
                if isinstance(n, Load) and j in n.axes() and all(n is not m for m, _ in out):
                    pos = [d for d, a in enumerate(n.index) if a == j]
                    if n.is_strided or len(pos) != 1:
                        return None
                    out.append((n, pos[0]))
        return out

    def vector_column(self, o: ir.Output, chains):
        """(column axis, column loads) for the vector form, or None. The last output axis when its
        loads allow it, else another output axis every chain's innermost body indexes (the output
        channels of a convolution, whose window loads are strided in the spatial axes). The
        levels above the innermost must be the plain nest (a level's body is the next sum)."""
        for ch in chains:
            for a, b in zip(ch, ch[1:]):
                if a.body is not b:
                    return None
        order = [o.axes[-1]] + [a for a in reversed(o.axes[:-1])]
        for c in order:
            if not all(c in free_axes(ch[-1].body) for ch in chains):
                continue
            cols = self.column_loads([ch[-1] for ch in chains], c)
            if cols is not None:
                return c, cols
        return None

    def hoistable(self, e: Expr, j: Axis) -> List[Expr]:
        """Largest subexpressions of e that do not depend on j (computed once per reduction step
        instead of once per column). Every load in range or guarded, every helper total: an
        expression computed outside its branch cannot fail."""
        out: List[Expr] = []
        seen = set()

        def go(n):
            if n in seen or n in self.values:
                return
            seen.add(n)
            if j not in free_axes(n):
                if not isinstance(n, (Const, Dim)):
                    out.append(n)
                return
            for c in n.children():
                go(c)

        go(e)
        return out

    def emit_rows(self, outer: Sequence[Axis], q: str) -> Dict[Axis, str]:
        """Index variables of row q of the outer axes (row major, the last outer axis fastest)."""
        names: Dict[Axis, str] = {}
        t = self.fresh("t")
        self.line(f"{t} = {q}")
        for a in reversed(outer[1:]):
            nm, t2 = self.fresh("i"), self.fresh("t")
            self.line(f"{nm} = {t} % {self.size(a.size)}")
            self.line(f"{t2} = {t} // {self.size(a.size)}")   # a new name: numba refuses a reassigned loop index
            names[a] = nm
            t = t2
        if outer:
            names[outer[0]] = t
        return names

    def _rows_count(self, axes) -> str:
        return " * ".join(self.size(a.size) for a in axes) if axes else "1"

    @staticmethod
    def _static_rows(axes):
        """The number of rows when every axis has a fixed size, else None. Branches on a fixed
        row count are decided here, so the kernel holds only the form it runs: less code for
        numba to compile."""
        n = 1
        for a in axes:
            if not isinstance(a.size, int):
                return None
            n *= a.size
        return n

    def emit_tiled(self, o: ir.Output, chains):
        if self.emit_shared(o, chains):
            return
        outer, j = list(o.axes[:-1]), o.axes[-1]
        vec = self.vector_column(o, chains)
        self.line(f"# tiled contraction ({'vector and scalar' if vec is not None else 'scalar'} forms)")
        saved = dict(self.values)
        nr = self.fresh("nr")
        self.line(f"{nr} = {self._rows_count(outer)}")
        if vec is not None:
            c, cols = vec
            rest = [a for a in o.axes if a != c]
            moved = [(ld, d) for ld, d in cols if d != len(ld.index) - 1]
            nv = self.fresh("nr")
            self.line(f"{nv} = {self._rows_count(rest)}")
            fixed = self._static_rows(rest)
            if not moved or (fixed is not None and fixed >= TILE_ROWS):
                # no copy to pay for, or rows enough for it at a fixed size: only the vector form
                self.emit_vector(o, chains, c, rest, nv, cols, moved)
                self.values = saved
                return
            if fixed is not None:        # fewer fixed rows than a tile: only the scalar form
                vec = None
            else:
                self.line(f"if {nv} >= {TILE_ROWS}:")
                self.ind += 1
                self.emit_vector(o, chains, c, rest, nv, cols, moved)
                self.ind -= 1
                self.line("else:")
                self.ind += 1
        self.values = dict(saved)
        self.emit_scalar(o, chains, outer, j, self.size(j.size), nr)
        if vec is not None:
            self.ind -= 1
        self.values = saved

    def _bind(self, rs, lv):
        for r in rs:
            self.loopvar[r.axis] = lv

    def emit_chains(self, chains, j: Axis, jvals: Sequence[str], base) -> List[List[str]]:
        """The nested sums of every chain for the columns jvals, each column with its own
        accumulators at every level, in the loop order of emit_reduce: a level's accumulator
        starts from 0.0 inside the loop of the level above and is added to it once its own loop
        ends. Chains of one shape share their loops. Returns the outermost accumulators,
        [column][chain]."""
        groups: Dict[tuple, list] = {}
        for i, ch in enumerate(chains):
            groups.setdefault(tuple(c.axis.size for c in ch), []).append(i)
        top = [[None] * len(chains) for _ in jvals]
        for idx in groups.values():
            got = self._emit_chain_group([chains[i] for i in idx], j, jvals, base)
            for u in range(len(jvals)):
                for k, i in enumerate(idx):
                    top[u][i] = got[u][k]
        self.values = dict(base)
        return top

    def _emit_chain_group(self, chains, j, jvals, base):
        depth = len(chains[0])
        accs = [[[self.fresh("acc") for _ in chains] for _ in jvals] for _ in range(depth)]

        def level(k):
            for col in accs[k]:
                for a in col:
                    self.line(f"{a} = 0.0")
            lv = self.fresh("r")
            self._bind([c[k] for c in chains], lv)
            self.line(f"for {lv} in range({self.size(chains[0][k].axis.size)}):")
            self.ind += 1
            if k + 1 < depth:
                level(k + 1)
            for u, jv in enumerate(jvals):
                self.values = dict(base)
                self.loopvar[j] = jv
                for c, chain in enumerate(chains):
                    if k + 1 < depth:
                        self.values[chain[k + 1]] = accs[k + 1][u][c]
                    self.line(f"{accs[k][u][c]} += {self.ex(chain[k].body)}")
            self.ind -= 1

        level(0)
        return accs[0]

    def emit_scalar(self, o, chains, outer, j, N, nr):
        nct, f, q, j0 = self.fresh("nct"), self.fresh("f"), self.fresh("q"), self.fresh("j")
        U = max(2, UNROLL // (len(chains) * len(chains[0])))
        self.line(f"{nct} = ({N} + {U - 1}) // {U}")
        self.line(f"for {f} in numba.prange({nr} * {nct}):")
        self.ind += 1
        self.line(f"{q} = {f} // {nct}")
        self.line(f"{j0} = ({f} % {nct}) * {U}")
        self.loopvar.update(self.emit_rows(outer, q))
        base = dict(self.values)
        ix = ", ".join(self.loopvar[a] for a in outer)
        self.line(f"if {j0} + {U} <= {N}:")
        self.ind += 1
        jvals = [f"({j0} + {u})" if u else j0 for u in range(U)]
        accs = self.emit_chains(chains, j, jvals, base)
        for jv, col in zip(jvals, accs):
            self.values = dict(base)
            self.loopvar[j] = jv
            for chain, a in zip(chains, col):
                self.values[chain[0]] = a
            self.store(o, f"{ix + ', ' if ix else ''}{jv}", self.ex(o.expr))
        self.ind -= 1
        self.line("else:")
        self.ind += 1
        jj = self.fresh("j")
        self.line(f"for {jj} in range({j0}, {N}):")
        self.ind += 1
        accs = self.emit_chains(chains, j, [jj], base)
        self.loopvar[j] = jj
        for chain, a in zip(chains, accs[0]):
            self.values[chain[0]] = a
        self.store(o, f"{ix + ', ' if ix else ''}{jj}", self.ex(o.expr))
        self.ind -= 3

    def emit_vector(self, o, chains, c, rest, nr, cols, moved):
        """Vector form over column axis c; rest = the other output axes, flattened into rows."""
        N = self.size(c.size)
        copies: Dict[tuple, str] = {}
        for ld, d in moved:
            perm = tuple(x for x in range(len(ld.index)) if x != d) + (d,)
            key = (ld.buffer.name, d)
            if key in copies:
                continue
            nm = self.fresh("tb")
            shp = [self.size(ld.buffer.shape[x]) for x in perm]
            self.line(f"{nm} = np.empty(({', '.join(shp)},), dtype={ld.buffer.name}.dtype)")
            qs = [self.fresh("c") for _ in perm]
            for k2, (qv, s) in enumerate(zip(qs, shp)):
                self.line(f"for {qv} in {'numba.prange' if k2 == 0 else 'range'}({s}):")
                self.ind += 1
            src = [""] * len(perm)
            for qv, x in zip(qs, perm):
                src[x] = qv
            self.line(f"{nm}[{', '.join(qs)}] = {ld.buffer.name}[{', '.join(src)}]")
            self.ind -= len(perm)
            copies[key] = nm
        nct, nrt, f, q0, j0, n, nv = (self.fresh(p) for p in ("nct", "nrt", "f", "q", "j", "n", "nv"))
        nacc = sum(len(ch) for ch in chains)
        # rows per tile: fewer for several chains or a deep chain (a convolution), whose unrolled
        # rows would multiply the code numba compiles; one when a fixed row count is below it
        rows = max(1, TILE_ROWS // (len(chains) * (2 if len(chains[0]) > 1 else 1)))
        fixed = self._static_rows(rest)
        if fixed is not None and fixed < rows:
            rows = 1
        self.line(f"{nct} = ({N} + {TILE_COLS - 1}) // {TILE_COLS}")
        self.line(f"{nrt} = ({nr} + {rows - 1}) // {rows}")
        self.line(f"for {f} in numba.prange({nrt} * {nct}):")
        self.ind += 1
        self.line(f"{q0} = ({f} // {nct}) * {rows}")
        self.line(f"{j0} = ({f} % {nct}) * {TILE_COLS}")
        self.line(f"{n} = min({TILE_COLS}, {N} - {j0})")
        self.line(f"{nv} = min({rows}, {nr} - {q0})")
        accm = self.fresh("acc")
        self.line(f"{accm} = np.empty(({rows * nacc}, {TILE_COLS}))")
        base = dict(self.values)
        tile = (o, chains, c, rest, accm, j0, n, cols, copies, base)
        whole = rows > 1 and fixed is not None and fixed % rows == 0   # never a partial tile
        vv = self.fresh("v")
        if whole:
            self.emit_vector_rows(tile, [f"({q0} + {v})" if v else q0 for v in range(rows)],
                                  [str(v * nacc) for v in range(rows)])
        else:
            if rows > 1:
                self.line(f"if {nv} == {rows}:")
                self.ind += 1
                self.emit_vector_rows(tile, [f"({q0} + {v})" if v else q0 for v in range(rows)],
                                      [str(v * nacc) for v in range(rows)])
                self.ind -= 1
                self.line("else:")
                self.ind += 1
            self.line(f"for {vv} in range({nv}):")
            self.ind += 1
            self.emit_vector_rows(tile, [f"({q0} + {vv})"], [f"{vv} * {nacc}"])
            self.ind -= 1 + (1 if rows > 1 else 0)
        # the stores, one loop for every row of the tile (row v keeps its arrays at v * nacc)
        self.values = dict(base)
        self.line(f"for {vv} in range({nv}):")
        self.ind += 1
        self.loopvar.update(self.emit_rows(rest, f"({q0} + {vv})"))
        u = self.fresh("u")
        self.loopvar[c] = f"({j0} + {u})"
        self.line(f"for {u} in range({n}):")
        self.ind += 1
        tops, off = [], 0
        for ch in chains:
            t = self.fresh("a")
            self.line(f"{t} = {accm}[{vv} * {nacc} + {off}, {u}]")
            tops.append(t)
            off += len(ch)
        for ch, t in zip(chains, tops):
            self.values[ch[0]] = t
        ix = ", ".join(self.loopvar[a] for a in o.axes)
        self.store(o, ix, self.ex(o.expr))
        self.ind -= 3
        self.values = base

    def emit_vector_rows(self, tile, qs, slots):
        """One tile: rows qs (row expressions), the columns j0 .. j0 + n of axis c. Every chain
        level keeps one float64 array per row; a level's array starts at 0.0 inside the loop of
        the level above and is added to it after its own loop, element by element (emit_chains)."""
        o, chains, c, rest, accm, j0, n, cols, copies, base = tile
        rows = [self.emit_rows(rest, q) for q in qs]
        # accs[v][chain][level]
        accs = []
        for v in range(len(qs)):
            per, slot = [], 0
            for ch in chains:
                lv_names = []
                for _ in ch:
                    a = self.fresh("av")
                    self.line(f"{a} = {accm}[{slots[v]} + {slot}]")
                    slot += 1
                    lv_names.append(a)
                per.append(lv_names)
            accs.append(per)
        u = self.fresh("u")
        for ci, ch in enumerate(chains):
            self._vector_level(tile, rows, accs, ci, 0, u)

    def _vector_level(self, tile, rows, accs, ci, k, u):
        o, chains, c, rest, accm, j0, n, cols, copies, base = tile
        ch = chains[ci]
        self.line(f"for {u} in range({n}):")
        for v in range(len(rows)):
            self.line(f"    {accs[v][ci][k]}[{u}] = 0.0")
        lv = self.fresh("r")
        self.loopvar[ch[k].axis] = lv
        self.line(f"for {lv} in range({self.size(ch[k].axis.size)}):")
        self.ind += 1
        if k + 1 < len(ch):
            self._vector_level(tile, rows, accs, ci, k + 1, u)
            self.line(f"for {u} in range({n}):")
            for v in range(len(rows)):
                self.line(f"    {accs[v][ci][k]}[{u}] += {accs[v][ci][k + 1]}[{u}]")
            self.ind -= 1
            return
        bodies = []
        slices: Dict[str, str] = {}
        for v, rv in enumerate(rows):
            self.values = dict(base)
            self.loopvar.update(rv)
            self.loopvar[ch[k].axis] = lv
            self.loopvar[c] = f"({j0} + {u})"
            # a slice along the columns for every load that indexes c: read as sl[u]
            for ld, d in cols:
                if ld not in set(ir.walk(ch[k].body)):
                    continue
                if d != len(ld.index) - 1:
                    nm = copies[(ld.buffer.name, d)]
                    idx = [a for x, a in enumerate(ld.index) if x != d]
                else:
                    nm, idx = ld.buffer.name, list(ld.index[:-1])
                parts = [self._index_text(ld, a) for a in idx]
                text = f"{nm}[{', '.join(parts + [f'{j0}:{j0} + {n}'])}]"
                sl = slices.get(text)
                if sl is None:          # rows that read the same slice (a weight) share it
                    sl = slices[text] = self.fresh("sl")
                    self.line(f"{sl} = {text}")
                self.values[ld] = f"{sl}[{u}]"
            for h in self.hoistable(ch[k].body, c):
                hv = self.fresh("h")
                self.line(f"{hv} = {self.ex(h)}")
                self.values[h] = hv
            bodies.append(self.ex(ch[k].body))
        self.line(f"for {u} in range({n}):")
        for v, b in enumerate(bodies):
            self.line(f"    {accs[v][ci][k]}[{u}] += {b}")
        self.ind -= 1

    def _index_text(self, ld: Load, a) -> str:
        if isinstance(a, Axis):
            return self.loopvar[a]
        if isinstance(a, int):
            return str(a)
        raise ir.IRError("internal: strided index in a column load")

    # ------------------------------------------------------------------ flat rows, hoisted products
    # flat rows: the axes before the last one run as one parallel loop over all their rows, so an
    # output with a batch of 1 in front ([1, T, D]) is still parallel. Row statistics are computed
    # once per row as before.
    # hoisted inner contractions: a plain sum nested in another reduction (the matmul inside a
    # fused residual plus RMSNorm, the attention scores inside the softmax max, sum and weighted
    # sum) is computed inside every loop that needs it, so the same dot products run two or three
    # times. Each distinct one is computed once into a float64 buffer and read from there: the
    # same accumulator values, so the same bits. Below HOIST_ROWS rows the buffer holds every row
    # and is computed as one tiled product (parallel over its columns); from HOIST_ROWS rows on
    # every row computes its own slice inside the parallel row loop.

    def flat_ok(self, o: ir.Output) -> bool:
        if len(o.axes) < 2:
            return False
        return not any(self.pending([o.expr], set(o.axes[:d])) for d in range(len(o.axes) - 1))

    def inner_groups(self, o: ir.Output):
        """[(canonical reduction, its column axis, [(reduction, column axis)])] for the inner
        contractions of o worth hoisting, or []."""
        outer = set(o.axes[:-1])
        nested = set()
        for n in ir.walk(o.expr):
            if isinstance(n, Reduce):
                for m in ir.walk(n.body):
                    if isinstance(m, Reduce):
                        nested.add(m)
        groups: Dict[Expr, list] = {}
        canon_of: Dict[tuple, Axis] = {}
        for n in ir.walk(o.expr):
            if not isinstance(n, Reduce) or n.op != "sum" or ir.contains_reduce(n.body) or n in self.values:
                continue
            extra = set(free_axes(n)) - outer
            if len(extra) != 1:
                continue
            c = next(iter(extra))
            ca = canon_of.setdefault((c.size,), Axis(f"_hc{len(canon_of)}", c.size))
            key = ir.substitute(n, {c: ca})
            groups.setdefault(key, [ca, []])[1].append((n, c))
        out = []
        for key, (ca, members) in groups.items():
            if any(m in nested for m, _ in members):
                out.append((key, ca, members))
        return out

    def emit_hoisted_shared(self, o: ir.Output, groups) -> bool:
        """Every hoisted product in a shared kernel, by chunks of rows: one form at every size,
        the buffer bounded (HOIST_ELEMS float64 per product)."""
        outer = list(o.axes[:-1])
        if len(outer) > 3:
            return False
        plans = []
        for key, ca, members in groups:
            plan = self.shared_plan(ir.Output("_hoist", outer + [ca], key), [[key]])
            if plan is None or plan[0][0] != "gemm":
                return False
            plans.append(plan[0][2])
        self.uses_shared = True
        pad_outer = [None] * (3 - len(outer)) + outer
        nr, ch, q0, qn = self.fresh("nr"), self.fresh("ch"), self.fresh("q"), self.fresh("qn")
        self.line("# hoisted inner contractions in shared kernels, by chunks of rows")
        self.line(f"{nr} = {self._rows_count(outer)}")
        widest = " , ".join(self.size(ca.size) for _, ca, _ in groups)
        self.line(f"{ch} = max(1, min({nr}, {HOIST_ELEMS} // max(1, {widest if len(groups) == 1 else 'max(' + widest + ')'})))")
        saved = dict(self.values)
        bufs = []
        for (key, ca, members), (a, b) in zip(groups, plans):
            va = self._view(a, pad_outer + [key.axis])
            vb = self._view(b, pad_outer + [key.axis, ca])
            pb = self.fresh("pb")
            self.line(f"{pb} = np.empty(({ch}, {self.size(ca.size)}))")
            bufs.append((pb, va, vb))
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{self.flat_row}, {self.loopvar[c]}]")
        self.line(f"for {q0} in range(0, {nr}, {ch}):")
        self.ind += 1
        self.line(f"{qn} = min({ch}, {nr} - {q0})")
        for pb, va, vb in bufs:
            self.line(f"_sh.contract({va}, {vb}, {pb}, {q0}, {qn})")
        self.emit_flat(o, rows=(q0, qn))
        self.ind -= 1
        self.values = saved
        return True

    def emit_hoisted(self, o: ir.Output, groups):
        if self.emit_hoisted_shared(o, groups):
            return
        outer = list(o.axes[:-1])
        nr = self.fresh("nr")
        self.line("# hoisted inner contractions")
        self.line(f"{nr} = " + " * ".join(self.size(a.size) for a in outer))
        saved = dict(self.values)
        fixed = self._static_rows(outer)
        if fixed is not None and fixed >= HOIST_ROWS:      # a fixed size decides the branch here
            self.emit_flat(o, groups)
            self.values = saved
            return
        if fixed is None:
            self.line(f"if {nr} < {HOIST_ROWS}:")
            self.ind += 1
        for key, ca, members in groups:
            pb = self.fresh("pb")
            shp = [self.size(a.size) for a in outer] + [self.size(ca.size)]
            self.line(f"{pb} = np.empty(({', '.join(shp)},))")
            self.local.add(pb)
            self.emit_plain(ir.Output(pb, outer + [ca], key))
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{', '.join(self.loopvar[a] for a in outer)}, "
                                                     f"{self.loopvar[c]}]")
        self.emit_flat(o)
        self.values = dict(saved)
        if fixed is not None:
            self.values = saved
            return
        self.ind -= 1
        self.line("else:")
        self.ind += 1
        self.emit_flat(o, groups)
        self.ind -= 1
        self.values = saved

    # ------------------------------------------------------------------ shared contraction kernels
    # A chain that is a plain product of two loads (a matmul, a linear layer, attention scores, a
    # standard convolution window) runs in kernel/cpu_shared.py, compiled once per dtype and layout
    # signature for every kernel of the process; this kernel only builds strided views, calls it,
    # and runs its epilogue over the float64 accumulators (flat rows). Same bits as the loop nests.

    @staticmethod
    def _product_loads(body):
        if isinstance(body, Binary) and body.op == "mul" and isinstance(body.a, Load) and isinstance(body.b, Load):
            return body.a, body.b
        return None

    def _view(self, ld: Load, targets) -> str:
        """as_strided view of ld's buffer with one dim per target (an Axis, or None for a size 1
        pad dim); constant indices are sliced off first, an axis the load does not index gets
        stride 0."""
        idx = [str(a) if isinstance(a, int) else ":" for a in ld.index]
        dims = [a for a in ld.index if isinstance(a, Axis)]
        base = ld.buffer.name if all(i == ":" for i in idx) else f"{ld.buffer.name}[{', '.join(idx)}]"
        if base != ld.buffer.name:
            nm = self.fresh("bv")
            self.line(f"{nm} = {base}")
            base = nm
        shape, strides = [], []
        for t in targets:
            shape.append("1" if t is None else self.size(t.size))
            strides.append(f"{base}.strides[{dims.index(t)}]" if t is not None and t in dims else "0")
        v = self.fresh("vw")
        self.line(f"{v} = _as_strided({base}, shape=({', '.join(shape)},), strides=({', '.join(strides)},))")
        return v

    def shared_plan(self, o: ir.Output, chains):
        """[(kind, chain, details)] when every chain fits a shared kernel, else None."""
        outer, j = list(o.axes[:-1]), o.axes[-1]
        plan = []
        for ch in chains:
            loads = self._product_loads(ch[-1].body)
            if loads is None:
                return None
            if len(ch) == 1 and len(outer) <= 3:
                a, b = loads
                if j in a.axes():
                    a, b = b, a
                if j in a.axes() or j not in b.axes() or a.is_strided or b.is_strided:
                    return None
                ok = set(outer) | {ch[0].axis}
                if not set(a.axes()) <= ok or not set(b.axes()) <= ok | {j}:
                    return None
                plan.append(("gemm", ch, (a, b)))
                continue
            if len(ch) == 3 and len(o.axes) == 4:
                conv = self._conv_match(o, ch, loads)
                if conv is None:
                    return None
                plan.append(("conv", ch, conv))
                continue
            return None
        return plan

    def _conv_match(self, o, ch, loads):
        n, oc, i, jx = o.axes
        c, u, v = (r.axis for r in ch)
        for x, w in (loads, loads[::-1]):
            if not x.is_strided or w.is_strided or tuple(w.index) != (oc, c, u, v):
                continue
            if len(x.index) != 4 or x.index[0] != n or x.index[1] != c:
                continue
            win = []
            for a, out_ax, tap in ((x.index[2], i, u), (x.index[3], jx, v)):
                if not isinstance(a, ir.Strided) or a.exact != 1 or len(a.terms) != 2:
                    break
                m = {}
                for t in a.terms:
                    if t.div != 1 or t.mod:
                        break
                    m[t.axis] = t.coeff * t.mul
                if set(m) != {out_ax, tap} or m[out_ax] < 1 or m[tap] < 1:
                    break
                win.append((m[out_ax], m[tap], -a.offset))
            if len(win) != 2:
                continue
            padded = x.pad is not None
            return (x, w, win, padded)
        return None

    def emit_shared(self, o: ir.Output, chains) -> bool:
        plan = self.shared_plan(o, chains)
        if plan is None:
            return False
        self.uses_shared = True
        outer, j = list(o.axes[:-1]), o.axes[-1]
        pad_outer = [None] * (3 - len(outer)) + outer if len(outer) <= 3 else outer
        self.line("# shared contraction kernels (kernel/cpu_shared.py)")
        saved = dict(self.values)
        for kind, ch, det in plan:
            cn = self.fresh("cs")
            if kind == "gemm":
                a, b = det
                va = self._view(a, pad_outer + [ch[0].axis])
                vb = self._view(b, pad_outer + [ch[0].axis, j])
                rows = self._rows_count(outer)
                self.line(f"{cn} = np.empty(({rows}, {self.size(j.size)}))")
                self.line(f"_sh.contract({va}, {vb}, {cn}, 0, {rows})")
                self.values[ch[0]] = (lambda cn=cn: f"{cn}[{self.flat_row}, {self.loopvar[j]}]")
            else:
                x, w, win, padded = det
                (sh, dh, ph), (sw, dw, pw) = win
                shp = [self.size(a.size) for a in o.axes]
                self.line(f"{cn} = np.empty(({', '.join(shp)},))")
                pv = "0.0" if x.pad is None else repr(float(x.pad)) if x.pad == x.pad and abs(x.pad) != math.inf \
                    else ("math.nan" if x.pad != x.pad else ("math.inf" if x.pad > 0 else "(-math.inf)"))
                self.line(f"_sh.conv_{'pad' if padded else 'plain'}({x.buffer.name}, {w.buffer.name}, {cn}, "
                          f"{sh}, {sw}, {ph}, {pw}, {dh}, {dw}, {pv})")
                self.values[ch[0]] = (lambda cn=cn: f"{cn}[" + ", ".join(self.loopvar[t] for t in o.axes) + "]")
        self.emit_flat(o)
        self.values = saved
        return True

    def emit_flat(self, o: ir.Output, groups=(), rows=None):
        """rows: (first row, row count) variable names for a chunk of the rows, else all rows.
        self.flat_row is the row's index inside the loop (from 0), for buffers kept per chunk."""
        outer, j = list(o.axes[:-1]), o.axes[-1]
        saved = dict(self.values)
        nr, f = self.fresh("nr"), self.fresh("f")
        self.line(f"{nr} = {self._rows_count(outer) if rows is None else rows[1]}")
        self.line(f"for {f} in numba.prange({nr}):")
        self.ind += 1
        self.flat_row = f
        self.loopvar.update(self.emit_rows(outer, f if rows is None else f"({rows[0]} + {f})"))
        bound = set(outer)
        for key, ca, members in groups:
            pb, cc = self.fresh("pb"), self.fresh("c")
            self.line(f"{pb} = np.empty({self.size(ca.size)})")
            self.line(f"for {cc} in range({self.size(ca.size)}):")
            self.ind += 1
            self.loopvar[ca] = cc
            keep = dict(self.values)
            self.emit_reduce(key, bound | {ca})
            self.line(f"{pb}[{cc}] = {self.values[key]}")
            self.values = keep
            self.ind -= 1
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{self.loopvar[c]}]")
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        jl = self.fresh("i")
        self.loopvar[j] = jl
        self.line(f"for {jl} in range({self.size(j.size)}):")
        self.ind += 1
        bound = bound | {j}
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        ix = ", ".join(self.loopvar[a] for a in o.axes)
        self.store(o, ix, self.ex(o.expr))
        if "nan" in self.checks:
            self.line(f"if {o.name}[{ix}] != {o.name}[{ix}]:")
            self.line(f"    chk[{_checks.SLOT['nan']}] = 1")
        if "inf" in self.checks:
            self.line(f"if abs({o.name}[{ix}]) == math.inf:")
            self.line(f"    chk[{_checks.SLOT['inf']}] = 1")
        self.ind -= 2
        self.values = saved

    # ------------------------------------------------------------------ canonical NaN stores
    # The tiled, hoisted and flat forms store every NaN result as the one canonical quiet NaN
    # (0x7FC00000 in float32, 0x7FF8000000000000 in float64), written on the integer bits. LLVM
    # treats a NaN's sign and payload as free (it commutes an add of two NaNs, and folds a float
    # select between NaNs), so without this the NaN bits would depend on which form ran, and so
    # on the batch size and the machine. Every other bit is the plain loop nests'.

    def store(self, o: ir.Output, ix: str, value: str):
        if o.name in self.local or self.checks:
            # a hoisted buffer (accumulators, not a kernel output), or a kernel with compiled in
            # checks, which read the stored value back (through the float view, which numba may
            # not see written through the integer one)
            self.line(f"{o.name}[{ix}] = {value}")
            return
        v = self.fresh("sv")
        self.line(f"{v} = {value}")
        # one store per element, through the integer view for a NaN: numba may treat the two
        # views of one array as not aliasing and reorder a float store after the integer one
        self.line(f"if {v} != {v}:")
        self.line(f"    {o.name}_bits[{ix}] = {'0x7FF8000000000000' if o.dtype == 'float64' else '0x7FC00000'}")
        self.line("else:")
        self.line(f"    {o.name}[{ix}] = {v}")

    def emit_output(self, o: ir.Output):
        if self.tile and o.name not in self.local:
            self.line(f"{o.name}_bits = {o.name}.view({'np.int64' if o.dtype == 'float64' else 'np.int32'})")
        if self.tile and not self.checks and not self.opts.get("_break") and self.flat_ok(o):
            groups = self.inner_groups(o)
            if groups:
                return self.emit_hoisted(o, groups)
        return self.emit_plain(o)

    def emit_plain(self, o: ir.Output):
        if self.tile:
            rs = self.tiled_reduces(o)
            if rs is not None:
                return self.emit_tiled(o, rs)
            if self.flat_ok(o):
                return self.emit_flat(o)
        saved = dict(self.values)
        bound: Set[Axis] = set()
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        depth = 0
        for d, a in enumerate(o.axes):
            lv = self.fresh("i")
            self.loopvar[a] = lv
            rng = "numba.prange" if d == 0 else "range"
            self.line(f"for {lv} in {rng}({self.size(a.size)}):")
            self.ind += 1
            depth += 1
            bound = bound | {a}
            for r in self.pending([o.expr], bound):
                self.emit_reduce(r, bound)
        ix = ", ".join(self.loopvar[a] for a in o.axes) if o.axes else "0"
        self.line(f"{o.name}[{ix}] = {self.ex(o.expr)}")
        if "nan" in self.checks:
            self.line(f"if {o.name}[{ix}] != {o.name}[{ix}]:")
            self.line(f"    chk[{_checks.SLOT['nan']}] = 1")
        if "inf" in self.checks:
            self.line(f"if abs({o.name}[{ix}]) == math.inf:")
            self.line(f"    chk[{_checks.SLOT['inf']}] = 1")
        self.ind -= depth
        self.values = saved


_ROUND_ONCE = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid")


def generate(k: Kernel, opts) -> str:
    g = _Gen(k, opts)
    head = HEADER
    if opts.get("math") == "round_once":
        from . import roundonce
        head += "\n\n" + roundonce.numba_source(roundonce.used(k)) + "\n\n"
    args = [b.name for b in sorted(k.inputs, key=lambda b: b.name)]
    args += [o.name for o in k.outputs]
    args += [f"S_{s.name}" for s in sorted(k.symbols(), key=lambda s: s.name)]
    if g.checks:
        args.append("chk")    # int32 flag words (kernel/checks.py)
    for o in k.outputs:
        g.emit_output(o)
    body = "\n".join(g.lines)
    if g.uses_shared:
        head += ("from numpy.lib.stride_tricks import as_strided as _as_strided\n"
                 "from truestar.kernel import cpu_shared as _sh\n\n\n")
    return (head + "@numba.njit(parallel=True, cache=True, fastmath=False)\n"
            + f"def kern({', '.join(args)}):\n{body}\n")
